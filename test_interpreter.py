"""Tests for ClinicalInterpreter and ResultsJudge modules."""

import pytest
from caduceus_model import CADUCEUSModel, Scenario
from caduceus_interpreter import (
    ClinicalInterpreter, ResultsJudge, _ce_category, _gdp_per_capita,
    Interpretation, JudgeVerdict
)


@pytest.fixture
def model_results():
    """Run a standard simulation and return results + summary."""
    model = CADUCEUSModel(use_empirical=True)
    results = model.simulate_all_countries(scenario=Scenario.BALANCED, budget_percent=1.0)
    summary = model._compute_summary()
    return results, summary


@pytest.fixture
def interpretation(model_results):
    results, summary = model_results
    interpreter = ClinicalInterpreter()
    return interpreter.interpret(results, summary, budget_percent=1.0)


@pytest.fixture
def judge_verdict(interpretation, model_results):
    results, summary = model_results
    judge = ResultsJudge()
    return judge.validate(interpretation, results, summary)


class TestCostEffectivenessClassification:
    def test_highly_cost_effective(self):
        assert _ce_category(100, 5000) == "highly cost-effective"

    def test_very_cost_effective(self):
        assert _ce_category(3000, 5000) == "very cost-effective"

    def test_cost_effective(self):
        assert _ce_category(8000, 5000) == "cost-effective"

    def test_not_cost_effective(self):
        assert _ce_category(20000, 5000) == "not cost-effective"

    def test_zero_gdp(self):
        assert _ce_category(100, 0) == "insufficient data"


class TestClinicalInterpreter:
    def test_produces_interpretation(self, interpretation):
        assert isinstance(interpretation, Interpretation)

    def test_has_global_insight(self, interpretation):
        gi = interpretation.global_insight
        assert len(gi.headline) > 20
        assert len(gi.key_finding_1) > 50
        assert len(gi.key_finding_2) > 50
        assert len(gi.key_finding_3) > 50

    def test_has_country_insights_for_all(self, interpretation):
        assert len(interpretation.country_insights) == 15

    def test_country_insights_have_recommendations(self, interpretation):
        for ci in interpretation.country_insights:
            assert len(ci.policy_recommendation) > 20
            assert len(ci.risk_note) > 20

    def test_rankings_are_complete(self, interpretation):
        assert len(interpretation.ranking_by_impact) == 15
        assert len(interpretation.ranking_by_efficiency) == 15

    def test_has_limitations(self, interpretation):
        assert len(interpretation.limitations) >= 5

    def test_executive_summary_mentions_caveats(self, interpretation):
        summary_lower = interpretation.plain_summary.lower()
        assert any(word in summary_lower for word in ['depend', 'infrastructure', 'limitation'])

    def test_format_report_produces_text(self, interpretation):
        interp = ClinicalInterpreter()
        report = interp.format_report(interpretation)
        assert len(report) > 500
        assert "EXECUTIVE SUMMARY" in report
        assert "LIMITATIONS" in report


class TestResultsJudge:
    def test_produces_verdict(self, judge_verdict):
        assert isinstance(judge_verdict, JudgeVerdict)

    def test_checks_multiple_claims(self, judge_verdict):
        assert judge_verdict.total_claims_checked >= 30

    def test_no_errors(self, judge_verdict):
        assert judge_verdict.errors == 0, \
            f"Judge found errors: {[i for i in judge_verdict.items if i.verdict == 'ERROR']}"

    def test_overall_pass(self, judge_verdict):
        assert judge_verdict.overall_status in ("PASS", "PASS_WITH_WARNINGS")

    def test_all_rankings_confirmed(self, judge_verdict):
        ranking_items = [i for i in judge_verdict.items if "ranking" in i.claim.lower() or "top" in i.claim.lower()]
        for item in ranking_items:
            assert item.verdict != "ERROR", f"Ranking error: {item.claim}"

    def test_all_ce_classifications_confirmed(self, judge_verdict):
        ce_items = [i for i in judge_verdict.items if "CE:" in i.claim]
        for item in ce_items:
            assert item.verdict == "CONFIRMED", f"CE mismatch: {item.claim}"

    def test_format_verdict_produces_text(self, judge_verdict):
        judge = ResultsJudge()
        report = judge.format_verdict(judge_verdict)
        assert "VALIDATION REPORT" in report
        assert judge_verdict.overall_status in report


class TestJudgeCatchesErrors:
    """Test that the judge correctly catches intentionally wrong interpretations."""

    def test_catches_wrong_ranking(self, model_results):
        results, summary = model_results
        interpreter = ClinicalInterpreter()
        interpretation = interpreter.interpret(results, summary)

        # Tamper with the ranking
        interpretation.ranking_by_impact = list(reversed(interpretation.ranking_by_impact))

        judge = ResultsJudge()
        verdict = judge.validate(interpretation, results, summary)

        # Judge should catch the wrong ranking
        ranking_items = [i for i in verdict.items if "impact" in i.claim.lower()]
        assert any(i.verdict == "ERROR" for i in ranking_items)

    def test_catches_wrong_efficiency_ranking(self, model_results):
        results, summary = model_results
        interpreter = ClinicalInterpreter()
        interpretation = interpreter.interpret(results, summary)

        # Tamper with efficiency ranking
        interpretation.ranking_by_efficiency = list(reversed(interpretation.ranking_by_efficiency))

        judge = ResultsJudge()
        verdict = judge.validate(interpretation, results, summary)

        eff_items = [i for i in verdict.items if "efficiency" in i.claim.lower()]
        assert any(i.verdict == "ERROR" for i in eff_items)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
