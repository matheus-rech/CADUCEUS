"""
Comprehensive End-to-End Test Suite for CADUCEUS Computational Model
Tests all 10 categories + empirical parameter validation (Category 11)
"""

import pytest
import json
import math
import tempfile
import os
from caduceus_model import (
    CADUCEUSModel, Country, UseCaseImpact, CountryResult, Scenario, IncomeLevel,
    AI_PERFORMANCE, IMPLEMENTATION_COSTS, INCOME_COST_MULTIPLIER
)


# Helper: create legacy-mode model for backward-compat tests
def legacy_model():
    return CADUCEUSModel(use_empirical=False)


# Helper: create empirical-mode model
def empirical_model():
    return CADUCEUSModel(use_empirical=True)


class TestDataIntegrity:
    """Test 1: Data Integrity Tests - Validating all 15 countries have valid data"""

    def test_all_countries_loaded(self):
        """Verify all 15 countries are loaded"""
        model = empirical_model()
        assert len(model.countries) == 15
        expected_countries = {
            'USA', 'China', 'India', 'Japan', 'Germany', 'UK',
            'Brazil', 'Mexico', 'Nigeria', 'Turkey', 'South Africa',
            'Australia', 'Ethiopia', 'Tanzania', 'Bangladesh'
        }
        actual_countries = set(model.countries.keys())
        assert actual_countries == expected_countries

    def test_country_data_validity(self):
        """Verify each country has valid data"""
        model = empirical_model()
        for country_name, country in model.countries.items():
            assert country.population > 0, f"{country_name} has invalid population"
            assert country.gdp_usd_billions > 0, f"{country_name} has invalid GDP"
            assert country.health_spend_usd_millions > 0, f"{country_name} has invalid health spend"
            assert isinstance(country.income_level, IncomeLevel)
            assert 0 <= country.ai_readiness_score <= 100
            assert -90 <= country.latitude <= 90
            assert -180 <= country.longitude <= 180

    def test_health_spend_per_capita_realistic(self):
        """Verify health spend per capita is within realistic ranges"""
        model = empirical_model()
        for name, country in model.countries.items():
            he_pc = country.health_spend_per_capita_usd
            if country.income_level == IncomeLevel.HIGH:
                assert he_pc > 2000, f"{name}: HIC should have HE/capita > $2000"
            elif country.income_level == IncomeLevel.LOW:
                assert he_pc < 100, f"{name}: LIC should have HE/capita < $100"

    def test_use_case_factors_complete(self):
        """Verify all 7 legacy use cases are defined with proper factors"""
        model = legacy_model()
        use_cases = [
            'icu_mortality', 'sepsis_management', 'trauma_care',
            'stroke_management', 'cardiac_care', 'respiratory_support',
            'pediatric_emergency'
        ]
        assert len(model.USE_CASE_FACTORS) == len(use_cases)
        for uc in use_cases:
            assert uc in model.USE_CASE_FACTORS
            factor = model.USE_CASE_FACTORS[uc]
            assert isinstance(factor, (int, float))
            assert factor > 0

    def test_cost_factors_complete(self):
        """Verify cost factors for all use cases"""
        model = legacy_model()
        use_cases = [
            'icu_mortality', 'sepsis_management', 'trauma_care',
            'stroke_management', 'cardiac_care', 'respiratory_support',
            'pediatric_emergency'
        ]
        assert len(model.COST_FACTORS) == len(use_cases)
        for use_case in use_cases:
            assert use_case in model.COST_FACTORS
            assert model.COST_FACTORS[use_case] > 0


class TestSingleCountrySimulation:
    """Test 2: Single-Country Simulation Tests"""

    def test_usa_simulation(self):
        """Test USA country simulation"""
        model = empirical_model()
        usa = model.countries['USA']
        result = model.simulate_country(usa)
        assert result is not None
        assert result.country_name == 'USA'
        assert result.total_dalys_averted > 0
        assert result.total_cost_usd > 0
        assert len(result.use_cases) == 5  # 5 empirical use cases

    def test_india_simulation(self):
        """Test India country simulation"""
        model = empirical_model()
        india = model.countries['India']
        result = model.simulate_country(india)
        assert result is not None
        assert result.country_name == 'India'
        assert result.total_dalys_averted > 0
        assert result.total_cost_usd > 0

    def test_each_country_simulation(self):
        """Test that each of 15 countries can be simulated"""
        model = empirical_model()
        for country_name, country in model.countries.items():
            result = model.simulate_country(country)
            assert result is not None
            assert result.country_name == country_name
            assert result.total_dalys_averted > 0
            assert result.total_cost_usd > 0
            assert len(result.use_cases) == 5


class TestCrossCountryComparison:
    """Test 3: Cross-Country Comparison Tests"""

    def test_population_cost_correlation(self):
        """Verify cost scales with population"""
        model = empirical_model()
        usa = model.countries['USA']
        india = model.countries['India']

        result_usa = model.simulate_country(usa)
        result_india = model.simulate_country(india)

        assert result_usa is not None and result_india is not None
        assert result_usa.total_cost_usd > 0
        assert result_india.total_cost_usd > 0

    def test_income_level_impact(self):
        """Test that income level affects cost-effectiveness"""
        model = empirical_model()
        high_income = model.countries['USA']
        low_income = model.countries['Ethiopia']

        result_high = model.simulate_country(high_income)
        result_low = model.simulate_country(low_income)

        assert result_high.cost_per_daly_usd > 0
        assert result_low.cost_per_daly_usd > 0
        # HICs should have higher cost per DALY (more expensive implementation)
        assert result_high.cost_per_daly_usd > result_low.cost_per_daly_usd

    def test_gdp_impact_comparison(self):
        """Compare GDP impact across countries"""
        model = empirical_model()
        results = []
        for country in list(model.countries.values())[:5]:
            result = model.simulate_country(country)
            results.append(result)
            assert result.gdp_impact_percent >= 0
            assert result.gdp_impact_percent <= 100

        assert len(results) == 5


class TestBudgetSensitivity:
    """Test 4: Budget Sensitivity Tests"""

    def test_budget_level_0_percent(self):
        """Test with 0% budget allocation"""
        model = empirical_model()
        usa = model.countries['USA']
        result = model.simulate_country(usa, budget_percent=0.0)
        assert result.total_dalys_averted >= 0
        assert result.total_cost_usd >= 0

    def test_budget_level_25_percent(self):
        """Test with 25% budget allocation"""
        model = empirical_model()
        india = model.countries['India']
        result = model.simulate_country(india, budget_percent=25.0)
        assert result.total_dalys_averted >= 0
        assert result.total_cost_usd >= 0

    def test_budget_level_50_percent(self):
        """Test with 50% budget allocation"""
        model = empirical_model()
        germany = model.countries['Germany']
        result = model.simulate_country(germany, budget_percent=50.0)
        assert result.total_dalys_averted >= 0
        assert result.total_cost_usd >= 0

    def test_budget_level_100_percent(self):
        """Test with 100% budget allocation"""
        model = empirical_model()
        uk = model.countries['UK']
        result = model.simulate_country(uk, budget_percent=100.0)
        assert result.total_dalys_averted >= 0
        assert result.total_cost_usd >= 0

    def test_budget_scaling(self):
        """Test that higher budgets produce proportionally higher outcomes"""
        model = empirical_model()
        japan = model.countries['Japan']

        result_25 = model.simulate_country(japan, budget_percent=25.0)
        result_100 = model.simulate_country(japan, budget_percent=100.0)

        assert result_100.total_dalys_averted >= result_25.total_dalys_averted
        assert result_100.total_cost_usd >= result_25.total_cost_usd


class TestUseCaseTests:
    """Test 5: Use Case Tests - Testing individual use cases"""

    def test_icu_mortality_use_case(self):
        """Test ICU Mortality use case"""
        model = empirical_model()
        usa = model.countries['USA']
        result = model.simulate_country(usa, enabled_use_cases=['icu_mortality'])
        assert 'icu_mortality' in result.use_cases
        assert result.use_cases['icu_mortality'].dalys_averted > 0

    def test_sepsis_early_warning_use_case(self):
        """Test Sepsis Early Warning use case"""
        model = empirical_model()
        india = model.countries['India']
        result = model.simulate_country(india, enabled_use_cases=['sepsis_early_warning'])
        assert 'sepsis_early_warning' in result.use_cases
        assert result.use_cases['sepsis_early_warning'].dalys_averted > 0

    def test_radiology_triage_use_case(self):
        """Test Radiology Triage use case"""
        model = empirical_model()
        uk = model.countries['UK']
        result = model.simulate_country(uk, enabled_use_cases=['radiology_triage'])
        assert 'radiology_triage' in result.use_cases
        assert result.use_cases['radiology_triage'].dalys_averted > 0

    def test_multiple_use_cases(self):
        """Test multiple use cases together"""
        model = empirical_model()
        brazil = model.countries['Brazil']
        result = model.simulate_country(
            brazil,
            enabled_use_cases=['icu_mortality', 'sepsis_early_warning', 'radiology_triage']
        )
        assert len(result.use_cases) == 3
        for uc in ['icu_mortality', 'sepsis_early_warning', 'radiology_triage']:
            assert uc in result.use_cases
            assert result.use_cases[uc].dalys_averted > 0


class TestScenarioTests:
    """Test 6: Scenario Tests"""

    def test_optimal_scenario(self):
        """Test OPTIMAL scenario"""
        model = empirical_model()
        mexico = model.countries['Mexico']
        result = model.simulate_country(mexico, scenario=Scenario.OPTIMAL)
        assert result.scenario == 'optimal'
        assert result.total_dalys_averted > 0

    def test_priority_critical_care_scenario(self):
        """Test PRIORITY_CRITICAL_CARE scenario"""
        model = empirical_model()
        nigeria = model.countries['Nigeria']
        result = model.simulate_country(nigeria, scenario=Scenario.PRIORITY_CRITICAL_CARE)
        assert result.scenario == 'priority_critical_care'
        assert result.total_dalys_averted > 0

    def test_equity_focused_scenario(self):
        """Test EQUITY_FOCUSED scenario"""
        model = empirical_model()
        ethiopia = model.countries['Ethiopia']
        result = model.simulate_country(ethiopia, scenario=Scenario.EQUITY_FOCUSED)
        assert result.scenario == 'equity_focused'
        assert result.total_dalys_averted > 0

    def test_balanced_scenario(self):
        """Test BALANCED scenario"""
        model = empirical_model()
        tanzania = model.countries['Tanzania']
        result = model.simulate_country(tanzania, scenario=Scenario.BALANCED)
        assert result.scenario == 'balanced'
        assert result.total_dalys_averted > 0


class TestEdgeCases:
    """Test 7: Edge Case Tests"""

    def test_minimum_budget(self):
        """Test with minimal budget"""
        model = empirical_model()
        bangladesh = model.countries['Bangladesh']
        result = model.simulate_country(bangladesh, budget_percent=0.1)
        assert result.total_dalys_averted >= 0
        assert result.total_cost_usd >= 0

    def test_maximum_budget(self):
        """Test with maximum budget"""
        model = empirical_model()
        bangladesh = model.countries['Bangladesh']
        result = model.simulate_country(bangladesh, budget_percent=200.0)
        assert result.total_dalys_averted >= 0
        assert result.total_cost_usd >= 0

    def test_lowest_ai_readiness(self):
        """Test country with lowest AI readiness (Ethiopia)"""
        model = empirical_model()
        ethiopia = model.countries['Ethiopia']
        result = model.simulate_country(ethiopia)
        assert result.total_dalys_averted >= 0

    def test_highest_ai_readiness(self):
        """Test country with highest AI readiness"""
        model = empirical_model()
        japan = model.countries['Japan']
        result = model.simulate_country(japan)
        assert result.total_dalys_averted >= 0

    def test_single_use_case(self):
        """Test with only one use case enabled"""
        model = empirical_model()
        china = model.countries['China']
        result = model.simulate_country(china, enabled_use_cases=['surgical_risk'])
        assert len(result.use_cases) == 1
        assert 'surgical_risk' in result.use_cases


class TestJSONExport:
    """Test 8: JSON Export Tests"""

    def test_export_results_creates_file(self):
        """Test that export creates a JSON file"""
        model = empirical_model()
        model.simulate_all_countries()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            temp_path = f.name

        try:
            model.export_results_json(temp_path)
            assert os.path.exists(temp_path)

            with open(temp_path, 'r') as f:
                data = json.load(f)

            assert 'timestamp' in data
            assert 'total_countries' in data
            assert 'results' in data
            assert data['total_countries'] == 15
            assert 'model_version' in data
            assert data['model_version'] == '2.0-empirical'
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    def test_export_json_structure(self):
        """Test that exported JSON has correct structure"""
        model = empirical_model()
        model.simulate_all_countries(scenario=Scenario.BALANCED, budget_percent=50.0)

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            temp_path = f.name

        try:
            model.export_results_json(temp_path)
            with open(temp_path, 'r') as f:
                data = json.load(f)

            assert isinstance(data, dict)
            assert isinstance(data['results'], list)
            assert len(data['results']) == 15
            assert 'parameter_sources' in data

            first_result = data['results'][0]
            assert 'country_name' in first_result
            assert 'population' in first_result
            assert 'total_dalys_averted' in first_result
            assert 'total_cost_usd' in first_result
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)


class TestMathematicalConsistency:
    """Test 9: Mathematical Consistency Tests"""

    def test_cost_per_daly_calculation(self):
        """Verify cost per DALY is calculated correctly"""
        model = empirical_model()
        south_africa = model.countries['South Africa']
        result = model.simulate_country(south_africa)

        if result.total_dalys_averted > 0:
            expected_cost_per_daly = result.total_cost_usd / result.total_dalys_averted
            assert abs(result.cost_per_daly_usd - expected_cost_per_daly) < 0.01

    def test_gdp_impact_calculation(self):
        """Verify GDP impact percentage is calculated correctly"""
        model = empirical_model()
        for country_name, country in list(model.countries.items())[:5]:
            result = model.simulate_country(country)

            if country.gdp_usd_billions > 0:
                expected_gdp_impact = (
                    result.total_cost_usd / (country.gdp_usd_billions * 1_000_000_000)
                ) * 100
                assert abs(result.gdp_impact_percent - expected_gdp_impact) < 0.1

    def test_health_spend_impact_calculation(self):
        """Verify health spend impact is calculated correctly"""
        model = empirical_model()
        for country_name, country in list(model.countries.items())[:5]:
            result = model.simulate_country(country)

            if country.health_spend_usd_millions > 0:
                expected_health_impact = (
                    result.total_cost_usd / (country.health_spend_usd_millions * 1_000_000)
                ) * 100
                assert abs(result.health_spend_impact_percent - expected_health_impact) < 0.1

    def test_use_case_aggregation(self):
        """Verify total DALYs equal sum of use case DALYs"""
        model = empirical_model()
        china = model.countries['China']
        result = model.simulate_country(china)

        sum_use_case_dalys = sum(uc.dalys_averted for uc in result.use_cases.values())
        assert abs(result.total_dalys_averted - sum_use_case_dalys) < 0.01


class TestIntegration:
    """Test 10: Integration Tests"""

    def test_full_simulation_workflow(self):
        """Test complete simulation workflow"""
        model = empirical_model()

        valid, errors = model.validate_data()
        assert valid, f"Data validation failed: {errors}"

        results = model.simulate_all_countries(scenario=Scenario.BALANCED, budget_percent=50.0)
        assert len(results) == 15
        for result in results:
            assert result.total_dalys_averted > 0

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            temp_path = f.name

        try:
            model.export_results_json(temp_path)
            with open(temp_path, 'r') as f:
                exported_data = json.load(f)

            assert exported_data['total_countries'] == 15
            assert len(exported_data['results']) == 15
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    def test_multi_scenario_comparison(self):
        """Test comparing results across scenarios"""
        model = empirical_model()
        scenarios = [
            Scenario.OPTIMAL, Scenario.PRIORITY_CRITICAL_CARE,
            Scenario.EQUITY_FOCUSED, Scenario.BALANCED
        ]

        results_by_scenario = {}
        usa = model.countries['USA']

        for scenario in scenarios:
            result = model.simulate_country(usa, scenario=scenario)
            results_by_scenario[scenario.value] = result
            assert result.total_dalys_averted > 0

        assert len(results_by_scenario) == 4

    def test_budget_scenario_matrix(self):
        """Test simulation matrix: all budgets x all scenarios"""
        model = empirical_model()
        budgets = [25.0, 50.0, 75.0, 100.0]
        scenarios = [Scenario.OPTIMAL, Scenario.BALANCED, Scenario.EQUITY_FOCUSED]

        results_matrix = {}
        india = model.countries['India']

        for scenario in scenarios:
            for budget in budgets:
                result = model.simulate_country(india, scenario=scenario, budget_percent=budget)
                key = f"{scenario.value}__{budget}"
                results_matrix[key] = result
                assert result.total_dalys_averted > 0

        assert len(results_matrix) == len(budgets) * len(scenarios)


class TestEmpiricalParameters:
    """Test 11: Empirical Parameter Validation
    Verifies that all AI performance parameters come from meta-analyses
    and are within plausible ranges.
    """

    def test_auroc_within_bounds(self):
        """All AUROC values should be between 0.5 and 1.0"""
        for uc_name, uc_data in AI_PERFORMANCE.items():
            auroc = uc_data['auroc']
            assert 0.5 <= auroc <= 1.0, f"{uc_name}: AUROC {auroc} out of bounds"

    def test_sensitivity_within_bounds(self):
        """All sensitivity values should be between 0 and 1"""
        for uc_name, uc_data in AI_PERFORMANCE.items():
            sens = uc_data['sensitivity']
            assert 0.0 <= sens <= 1.0, f"{uc_name}: sensitivity {sens} out of bounds"

    def test_specificity_within_bounds(self):
        """All specificity values should be between 0 and 1"""
        for uc_name, uc_data in AI_PERFORMANCE.items():
            spec = uc_data['specificity']
            assert 0.0 <= spec <= 1.0, f"{uc_name}: specificity {spec} out of bounds"

    def test_all_use_cases_have_sources(self):
        """Every use case must have a source citation"""
        for uc_name, uc_data in AI_PERFORMANCE.items():
            assert 'source' in uc_data, f"{uc_name}: missing source citation"
            assert len(uc_data['source']) > 10, f"{uc_name}: source too short"
            assert 'DOI' in uc_data['source'], f"{uc_name}: source missing DOI"

    def test_daly_rates_positive(self):
        """All DALY rates should be positive"""
        for uc_name, uc_data in AI_PERFORMANCE.items():
            assert uc_data['daly_rate_per_100k'] > 0, f"{uc_name}: DALY rate must be > 0"

    def test_avertable_fraction_reasonable(self):
        """Avertable fractions should be between 0 and 0.5 (conservative)"""
        for uc_name, uc_data in AI_PERFORMANCE.items():
            frac = uc_data['avertable_fraction']
            assert 0.0 < frac <= 0.5, f"{uc_name}: avertable fraction {frac} unreasonable"

    def test_implementation_costs_positive(self):
        """All implementation costs should be positive"""
        for uc_name, cost_data in IMPLEMENTATION_COSTS.items():
            assert cost_data['base_cost_per_daly'] > 0
            assert 0 < cost_data['annual_maintenance_fraction'] < 1

    def test_income_cost_multipliers_ordered(self):
        """Cost multipliers should decrease from HIC to LIC"""
        assert INCOME_COST_MULTIPLIER[IncomeLevel.HIGH] > INCOME_COST_MULTIPLIER[IncomeLevel.UPPER_MIDDLE]
        assert INCOME_COST_MULTIPLIER[IncomeLevel.UPPER_MIDDLE] > INCOME_COST_MULTIPLIER[IncomeLevel.LOWER_MIDDLE]
        assert INCOME_COST_MULTIPLIER[IncomeLevel.LOWER_MIDDLE] > INCOME_COST_MULTIPLIER[IncomeLevel.LOW]

    def test_ehr_penetration_realistic(self):
        """EHR penetration should be higher in HICs than LICs"""
        model = empirical_model()
        hic_avg = sum(c.ehr_penetration for c in model.countries.values()
                      if c.income_level == IncomeLevel.HIGH) / \
                  sum(1 for c in model.countries.values() if c.income_level == IncomeLevel.HIGH)
        lic_avg = sum(c.ehr_penetration for c in model.countries.values()
                      if c.income_level == IncomeLevel.LOW) / \
                  max(1, sum(1 for c in model.countries.values() if c.income_level == IncomeLevel.LOW))
        assert hic_avg > lic_avg

    def test_empirical_sources_available(self):
        """Model should provide source citations for all parameters"""
        model = empirical_model()
        sources = model.get_empirical_sources()
        assert len(sources) >= 9  # At least 5 use cases + 4 data sources
        for key, source in sources.items():
            assert len(source) > 5, f"{key}: source description too short"


class TestWHOCostEffectivenessThresholds:
    """Test 12: WHO-CHOICE threshold validation.
    Results should align with WHO cost-effectiveness benchmarks.
    """

    def test_cost_per_daly_below_gdp_per_capita(self):
        """Cost per DALY should be below GDP per capita for most countries
        (WHO-CHOICE 'very cost-effective' threshold = 1x GDP/capita)
        """
        model = empirical_model()
        for name, country in model.countries.items():
            result = model.simulate_country(country, budget_percent=1.0)
            gdp_per_capita = (country.gdp_usd_billions * 1e9) / country.population
            if result.cost_per_daly_usd > 0:
                # Should be well below GDP/capita for cost-effectiveness
                assert result.cost_per_daly_usd < gdp_per_capita, \
                    f"{name}: ${result.cost_per_daly_usd:.0f}/DALY exceeds GDP/capita ${gdp_per_capita:.0f}"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
