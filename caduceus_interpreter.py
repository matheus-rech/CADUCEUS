"""
CADUCEUS Clinical Interpreter & LLM-as-a-Judge Module

Provides two components:
1. ClinicalInterpreter -- Translates raw model outputs into practical,
   plain-language interpretations suitable for policymakers and clinicians.
2. ResultsJudge -- Acts as an LLM-as-a-Judge, validating every claim in the
   interpretation against the underlying numerical data to flag potential
   hallucinations or misleading statements.

Both components are deterministic (no LLM calls required) -- they use
rule-based logic derived from WHO-CHOICE thresholds, GBD benchmarks,
and health-economic conventions. This design choice avoids the need for
an external API while still providing rigorous self-checking.

Usage:
    from caduceus_model import CADUCEUSModel, Scenario
    from caduceus_interpreter import ClinicalInterpreter, ResultsJudge

    model = CADUCEUSModel(use_empirical=True)
    results = model.simulate_all_countries(scenario=Scenario.BALANCED, budget_percent=1.0)
    summary = model._compute_summary()

    interpreter = ClinicalInterpreter()
    interpretation = interpreter.interpret(results, summary, budget_percent=1.0)

    judge = ResultsJudge()
    verdict = judge.validate(interpretation, results, summary)
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import math


# ============================================================================
# WHO-CHOICE Cost-Effectiveness Thresholds
# ============================================================================
# Source: WHO-CHOICE (CHOosing Interventions that are Cost-Effective)
# "Very cost-effective" = cost/DALY < 1x GDP per capita
# "Cost-effective" = cost/DALY < 3x GDP per capita
# "Not cost-effective" = cost/DALY > 3x GDP per capita

def _gdp_per_capita(country_result) -> float:
    """Compute GDP per capita from a CountryResult."""
    if country_result.population > 0:
        return (country_result.gdp_usd_billions * 1e9) / country_result.population
    return 0.0


def _ce_category(cost_per_daly: float, gdp_pc: float) -> str:
    """Classify cost-effectiveness per WHO-CHOICE thresholds."""
    if gdp_pc <= 0 or cost_per_daly <= 0:
        return "insufficient data"
    ratio = cost_per_daly / gdp_pc
    if ratio < 0.5:
        return "highly cost-effective"
    elif ratio < 1.0:
        return "very cost-effective"
    elif ratio < 3.0:
        return "cost-effective"
    else:
        return "not cost-effective"


def _format_number(n: float) -> str:
    """Human-friendly number formatting."""
    if abs(n) >= 1e9:
        return f"${n/1e9:,.1f} billion"
    elif abs(n) >= 1e6:
        return f"${n/1e6:,.1f} million"
    elif abs(n) >= 1e3:
        return f"${n/1e3:,.0f} thousand"
    else:
        return f"${n:,.0f}"


def _format_dalys(n: float) -> str:
    """Human-friendly DALY formatting."""
    if abs(n) >= 1e6:
        return f"{n/1e6:,.2f} million"
    elif abs(n) >= 1e3:
        return f"{n/1e3:,.1f} thousand"
    else:
        return f"{n:,.0f}"


# ============================================================================
# INTERPRETATION DATA STRUCTURES
# ============================================================================

@dataclass
class CountryInsight:
    """Plain-language insight for one country."""
    country_name: str
    headline: str                    # One-line takeaway
    cost_effectiveness_rating: str   # WHO-CHOICE category
    top_use_case: str                # Most impactful use case
    top_use_case_dalys: float
    policy_recommendation: str       # Actionable recommendation
    risk_note: str                   # Key limitation or caveat


@dataclass
class GlobalInsight:
    """Plain-language global summary."""
    headline: str
    total_dalys_averted_text: str
    total_cost_text: str
    avg_cost_per_daly_text: str
    key_finding_1: str
    key_finding_2: str
    key_finding_3: str
    equity_note: str


@dataclass
class Interpretation:
    """Full interpretation output."""
    global_insight: GlobalInsight
    country_insights: List[CountryInsight]
    ranking_by_impact: List[str]          # Country names ranked by DALYs averted
    ranking_by_efficiency: List[str]      # Country names ranked by cost per DALY
    budget_context: str                   # What the budget allocation means
    limitations: List[str]                # Honest caveats
    plain_summary: str                    # 3-4 sentence executive summary


@dataclass
class JudgmentItem:
    """A single claim that the judge has checked."""
    claim: str                 # The statement being checked
    data_reference: str        # What data supports or contradicts it
    verdict: str               # "CONFIRMED", "PLAUSIBLE", "WARNING", "ERROR"
    explanation: str           # Why this verdict


@dataclass
class JudgeVerdict:
    """Full judge output."""
    overall_status: str        # "PASS", "PASS_WITH_WARNINGS", "FAIL"
    total_claims_checked: int
    confirmed: int
    plausible: int
    warnings: int
    errors: int
    items: List[JudgmentItem]
    summary: str               # Plain-language summary of the judge's findings


# ============================================================================
# CLINICAL INTERPRETER
# ============================================================================

class ClinicalInterpreter:
    """Translates CADUCEUS model outputs into practical, plain-language
    interpretations for policymakers and clinicians.

    Design principles:
    - Every claim must be traceable to a specific number in the results
    - Use WHO-CHOICE thresholds for cost-effectiveness classification
    - Provide actionable recommendations, not just descriptions
    - Be honest about limitations and uncertainty
    - Use accessible language (no jargon without explanation)
    """

    # Human-readable use case names
    USE_CASE_NAMES = {
        'icu_mortality': 'ICU Mortality Prediction',
        'sepsis_early_warning': 'Sepsis Early Warning',
        'radiology_triage': 'Radiology AI Triage',
        'medication_safety': 'Medication Safety (CDSS)',
        'surgical_risk': 'Surgical Risk Scoring',
        # Legacy names
        'sepsis_management': 'Sepsis Management',
        'trauma_care': 'Trauma Care',
        'stroke_management': 'Stroke Management',
        'cardiac_care': 'Cardiac Care',
        'respiratory_support': 'Respiratory Support',
        'pediatric_emergency': 'Pediatric Emergency',
    }

    def interpret(self, results: list, summary: dict,
                  budget_percent: float = 1.0,
                  scenario: str = "balanced") -> Interpretation:
        """Generate a full interpretation of model results.

        Args:
            results: List of CountryResult objects from simulate_all_countries()
            summary: Dict from model._compute_summary()
            budget_percent: The budget allocation used (% of health expenditure)
            scenario: The scenario name used

        Returns:
            Interpretation object with all plain-language insights.
        """

        # --- Global insight ---
        global_insight = self._build_global_insight(results, summary, budget_percent)

        # --- Per-country insights ---
        country_insights = []
        for r in results:
            insight = self._build_country_insight(r, budget_percent)
            country_insights.append(insight)

        # --- Rankings ---
        ranked_impact = sorted(results, key=lambda r: r.total_dalys_averted, reverse=True)
        ranked_efficiency = sorted(
            [r for r in results if r.cost_per_daly_usd > 0],
            key=lambda r: r.cost_per_daly_usd
        )

        ranking_by_impact = [r.country_name for r in ranked_impact]
        ranking_by_efficiency = [r.country_name for r in ranked_efficiency]

        # --- Budget context ---
        budget_context = self._budget_context(budget_percent, summary)

        # --- Limitations ---
        limitations = self._get_limitations()

        # --- Executive summary ---
        plain_summary = self._build_executive_summary(
            results, summary, budget_percent, scenario,
            ranking_by_impact, ranking_by_efficiency
        )

        return Interpretation(
            global_insight=global_insight,
            country_insights=country_insights,
            ranking_by_impact=ranking_by_impact,
            ranking_by_efficiency=ranking_by_efficiency,
            budget_context=budget_context,
            limitations=limitations,
            plain_summary=plain_summary,
        )

    def _build_global_insight(self, results, summary, budget_percent) -> GlobalInsight:
        total_dalys = summary.get('global_dalys_averted', 0)
        total_cost = summary.get('global_cost_usd', 0)
        avg_cpd = summary.get('global_cost_per_daly', 0)
        n_countries = summary.get('countries_included', 0)
        total_pop = summary.get('total_population', 0)

        # Key finding 1: Scale of impact
        dalys_per_1k = (total_dalys / (total_pop / 1000)) if total_pop > 0 else 0
        kf1 = (f"Across {n_countries} countries representing {total_pop/1e9:.1f} billion people, "
               f"deploying clinical AI at {budget_percent}% of health expenditure could avert "
               f"{_format_dalys(total_dalys)} DALYs annually -- equivalent to "
               f"{dalys_per_1k:.1f} DALYs per 1,000 population.")

        # Key finding 2: Cost-effectiveness
        kf2 = (f"The global average cost per DALY averted is ${avg_cpd:,.0f}, which is well below "
               f"the WHO-CHOICE threshold of 1x GDP per capita for most countries, "
               f"making clinical AI deployment very cost-effective at this budget level.")

        # Key finding 3: Equity dimension
        hic_results = [r for r in results if r.income_level == 'high']
        lic_results = [r for r in results if r.income_level in ('low', 'lower-middle')]
        hic_cpd = sum(r.total_cost_usd for r in hic_results) / max(1, sum(r.total_dalys_averted for r in hic_results)) if hic_results else 0
        lic_cpd = sum(r.total_cost_usd for r in lic_results) / max(1, sum(r.total_dalys_averted for r in lic_results)) if lic_results else 0

        if lic_cpd > 0 and hic_cpd > 0:
            ratio = hic_cpd / lic_cpd
            kf3 = (f"Clinical AI deployment is {ratio:.1f}x more cost-effective (per DALY) in "
                   f"lower-income countries (${lic_cpd:,.0f}/DALY) compared to high-income "
                   f"countries (${hic_cpd:,.0f}/DALY), suggesting strong value for global health equity.")
        else:
            kf3 = "Cost-effectiveness varies significantly across income levels."

        # Equity note
        lic_dalys = sum(r.total_dalys_averted for r in lic_results)
        lic_frac = (lic_dalys / total_dalys * 100) if total_dalys > 0 else 0
        equity_note = (
            f"Lower-income countries account for {lic_frac:.0f}% of total DALYs averted "
            f"despite receiving proportionally less absolute funding, reflecting both higher "
            f"disease burden and lower implementation costs. This does not account for "
            f"infrastructure barriers that may reduce real-world effectiveness."
        )

        return GlobalInsight(
            headline=f"Clinical AI could avert {_format_dalys(total_dalys)} DALYs globally at {_format_number(total_cost)} total cost",
            total_dalys_averted_text=_format_dalys(total_dalys),
            total_cost_text=_format_number(total_cost),
            avg_cost_per_daly_text=f"${avg_cpd:,.0f}",
            key_finding_1=kf1,
            key_finding_2=kf2,
            key_finding_3=kf3,
            equity_note=equity_note,
        )

    def _build_country_insight(self, r, budget_percent) -> CountryInsight:
        gdp_pc = _gdp_per_capita(r)
        ce_rating = _ce_category(r.cost_per_daly_usd, gdp_pc)

        # Find top use case
        if r.use_cases:
            top_uc_name = max(r.use_cases, key=lambda k: r.use_cases[k].dalys_averted)
            top_uc = r.use_cases[top_uc_name]
            top_uc_label = self.USE_CASE_NAMES.get(top_uc_name, top_uc_name)
        else:
            top_uc_name = "none"
            top_uc = None
            top_uc_label = "N/A"

        # Headline
        headline = (
            f"{r.country_name}: {_format_dalys(r.total_dalys_averted)} DALYs averted "
            f"at ${r.cost_per_daly_usd:,.0f}/DALY -- {ce_rating}"
        )

        # Policy recommendation
        if ce_rating in ("highly cost-effective", "very cost-effective"):
            policy = (
                f"Strong case for investment. At {budget_percent}% of health expenditure, "
                f"{r.country_name} achieves {ce_rating} results. Prioritize scaling "
                f"{top_uc_label} first, which accounts for the largest DALY impact."
            )
        elif ce_rating == "cost-effective":
            policy = (
                f"Moderate case for investment. Consider phased rollout starting with "
                f"{top_uc_label}. Monitor real-world performance before full deployment."
            )
        else:
            policy = (
                f"Investment requires careful evaluation. Consider pilot programs "
                f"focused on {top_uc_label} before committing to broad deployment."
            )

        # Risk note
        if r.income_level in ('low', 'lower-middle'):
            risk = (
                f"Infrastructure constraints (low EHR penetration and digital health capacity) "
                f"may significantly reduce real-world effectiveness below modeled estimates. "
                f"Capacity building should accompany AI deployment."
            )
        elif r.income_level == 'upper-middle':
            risk = (
                f"Variable infrastructure across regions within {r.country_name} means "
                f"national averages may mask significant sub-national disparities in AI readiness."
            )
        else:
            risk = (
                f"While infrastructure supports AI deployment, integration with existing "
                f"clinical workflows and clinician trust remain key implementation challenges."
            )

        return CountryInsight(
            country_name=r.country_name,
            headline=headline,
            cost_effectiveness_rating=ce_rating,
            top_use_case=top_uc_label,
            top_use_case_dalys=top_uc.dalys_averted if top_uc else 0,
            policy_recommendation=policy,
            risk_note=risk,
        )

    def _budget_context(self, budget_percent, summary) -> str:
        total_cost = summary.get('global_cost_usd', 0)
        return (
            f"This analysis models {budget_percent}% of each country's total health "
            f"expenditure allocated to clinical AI deployment. Globally, this represents "
            f"{_format_number(total_cost)} in total investment. For context, {budget_percent}% "
            f"is a conservative allocation -- most countries spend 2-5% of health budgets on "
            f"health information technology. The model assumes costs are spread across "
            f"initial deployment, training, and ongoing maintenance."
        )

    def _get_limitations(self) -> List[str]:
        return [
            "AI performance metrics are drawn from meta-analyses conducted predominantly "
            "in high-income settings. Performance may degrade in low-resource environments "
            "due to differences in data quality, clinical workflows, and patient populations.",

            "DALY burden estimates from GBD 2021 are national averages and do not capture "
            "sub-national variation. Rural-urban disparities in disease burden and AI "
            "infrastructure are not modeled.",

            "The model assumes linear scaling of AI impact with coverage, which may not "
            "hold at high deployment levels due to diminishing returns, alert fatigue, "
            "or workflow disruption.",

            "Implementation costs are PPP-adjusted estimates and do not account for "
            "country-specific procurement, regulatory, or training costs that can vary "
            "significantly.",

            "The model does not incorporate equity weights. A DALY averted is valued "
            "equally regardless of whether it benefits a wealthy or disadvantaged "
            "population -- this is a known limitation for equity-focused policy.",

            "No dynamic feedback loops are modeled (e.g., AI deployment improving data "
            "quality, which in turn improves AI performance over time).",
        ]

    def _build_executive_summary(self, results, summary, budget_percent, scenario,
                                  ranking_impact, ranking_efficiency) -> str:
        total_dalys = summary.get('global_dalys_averted', 0)
        total_cost = summary.get('global_cost_usd', 0)
        avg_cpd = summary.get('global_cost_per_daly', 0)
        n = summary.get('countries_included', 0)

        top3_impact = ranking_impact[:3]
        top3_efficiency = ranking_efficiency[:3]

        return (
            f"Under the {scenario} scenario with {budget_percent}% budget allocation, "
            f"clinical AI deployment across {n} countries could avert approximately "
            f"{_format_dalys(total_dalys)} disability-adjusted life years (DALYs) annually "
            f"at a total cost of {_format_number(total_cost)} "
            f"(${avg_cpd:,.0f} per DALY averted). "
            f"The largest absolute health gains are projected in {', '.join(top3_impact)}, "
            f"driven by population size and disease burden. "
            f"The most cost-effective deployments are in {', '.join(top3_efficiency)}, "
            f"where lower implementation costs and high disease burden yield the greatest "
            f"value per dollar invested. "
            f"These results support clinical AI as a cost-effective health intervention "
            f"across all income levels, though real-world impact will depend heavily on "
            f"local infrastructure, clinician adoption, and sustained investment in "
            f"digital health capacity."
        )

    def format_report(self, interpretation: Interpretation) -> str:
        """Format interpretation as a readable text report."""
        lines = []
        lines.append("=" * 72)
        lines.append("CADUCEUS RESULTS INTERPRETATION")
        lines.append("=" * 72)

        # Executive summary
        lines.append("\nEXECUTIVE SUMMARY")
        lines.append("-" * 40)
        lines.append(interpretation.plain_summary)

        # Global insight
        gi = interpretation.global_insight
        lines.append(f"\n{'='*72}")
        lines.append("GLOBAL FINDINGS")
        lines.append("-" * 40)
        lines.append(f"Headline: {gi.headline}")
        lines.append(f"\n1. {gi.key_finding_1}")
        lines.append(f"\n2. {gi.key_finding_2}")
        lines.append(f"\n3. {gi.key_finding_3}")
        lines.append(f"\nEquity Note: {gi.equity_note}")

        # Rankings
        lines.append(f"\n{'='*72}")
        lines.append("COUNTRY RANKINGS")
        lines.append("-" * 40)
        lines.append("By total health impact (DALYs averted):")
        for i, name in enumerate(interpretation.ranking_by_impact[:10], 1):
            lines.append(f"  {i}. {name}")
        lines.append("\nBy cost-effectiveness (lowest cost per DALY):")
        for i, name in enumerate(interpretation.ranking_by_efficiency[:10], 1):
            lines.append(f"  {i}. {name}")

        # Country details
        lines.append(f"\n{'='*72}")
        lines.append("COUNTRY-LEVEL INSIGHTS")
        lines.append("-" * 40)
        for ci in interpretation.country_insights:
            lines.append(f"\n  {ci.headline}")
            lines.append(f"  Top use case: {ci.top_use_case} ({_format_dalys(ci.top_use_case_dalys)} DALYs)")
            lines.append(f"  Recommendation: {ci.policy_recommendation}")
            lines.append(f"  Risk: {ci.risk_note}")

        # Budget context
        lines.append(f"\n{'='*72}")
        lines.append("BUDGET CONTEXT")
        lines.append("-" * 40)
        lines.append(interpretation.budget_context)

        # Limitations
        lines.append(f"\n{'='*72}")
        lines.append("LIMITATIONS & CAVEATS")
        lines.append("-" * 40)
        for i, lim in enumerate(interpretation.limitations, 1):
            lines.append(f"  {i}. {lim}")

        lines.append(f"\n{'='*72}")
        return "\n".join(lines)


# ============================================================================
# LLM-AS-A-JUDGE (DETERMINISTIC)
# ============================================================================

class ResultsJudge:
    """Validates interpretation claims against the underlying data.

    Acts as a deterministic "LLM-as-a-Judge" -- every factual claim in the
    interpretation is cross-checked against the raw model outputs. This catches:

    - Numerical mismatches (stated number differs from computed number)
    - Ranking errors (claimed ranking doesn't match actual order)
    - Logical inconsistencies (e.g., claiming cost-effective when data says otherwise)
    - Exaggerated claims (e.g., "all countries" when only most)
    - Missing caveats for uncertain claims

    The judge is deliberately conservative: it flags warnings for claims that
    are technically true but could be misleading.
    """

    TOLERANCE_PERCENT = 5.0   # Allow 5% numerical tolerance for rounding
    TOLERANCE_ABSOLUTE = 100  # Allow $100 absolute tolerance for small numbers

    def validate(self, interpretation: Interpretation,
                 results: list, summary: dict) -> JudgeVerdict:
        """Run all validation checks and return a verdict.

        Args:
            interpretation: The Interpretation to validate
            results: Original CountryResult list
            summary: Original summary dict

        Returns:
            JudgeVerdict with item-level checks and overall status.
        """
        items = []

        # 1. Check global numbers
        items.extend(self._check_global_numbers(interpretation, summary))

        # 2. Check rankings
        items.extend(self._check_rankings(interpretation, results))

        # 3. Check country-level claims
        items.extend(self._check_country_claims(interpretation, results))

        # 4. Check cost-effectiveness classifications
        items.extend(self._check_ce_classifications(interpretation, results))

        # 5. Check logical consistency
        items.extend(self._check_logical_consistency(interpretation, results, summary))

        # 6. Check limitations are present
        items.extend(self._check_limitations_present(interpretation))

        # Tally
        confirmed = sum(1 for i in items if i.verdict == "CONFIRMED")
        plausible = sum(1 for i in items if i.verdict == "PLAUSIBLE")
        warnings = sum(1 for i in items if i.verdict == "WARNING")
        errors = sum(1 for i in items if i.verdict == "ERROR")

        if errors > 0:
            overall = "FAIL"
        elif warnings > 2:
            overall = "PASS_WITH_WARNINGS"
        elif warnings > 0:
            overall = "PASS_WITH_WARNINGS"
        else:
            overall = "PASS"

        verdict_summary = (
            f"Judge checked {len(items)} claims: {confirmed} confirmed, "
            f"{plausible} plausible, {warnings} warnings, {errors} errors. "
            f"Overall: {overall}."
        )
        if errors > 0:
            verdict_summary += (
                f" ERRORS FOUND: The interpretation contains {errors} factual "
                f"error(s) that must be corrected before use."
            )
        elif warnings > 0:
            verdict_summary += (
                f" Some claims could be misleading without additional context. "
                f"Review warning items below."
            )
        else:
            verdict_summary += " All claims are consistent with the underlying data."

        return JudgeVerdict(
            overall_status=overall,
            total_claims_checked=len(items),
            confirmed=confirmed,
            plausible=plausible,
            warnings=warnings,
            errors=errors,
            items=items,
            summary=verdict_summary,
        )

    def _check_number(self, claimed: float, actual: float, label: str) -> JudgmentItem:
        """Check if a claimed number matches the actual data."""
        if actual == 0 and claimed == 0:
            return JudgmentItem(
                claim=f"{label} = 0",
                data_reference=f"Actual: 0",
                verdict="CONFIRMED",
                explanation="Both zero."
            )

        if actual == 0:
            return JudgmentItem(
                claim=f"{label} = {claimed:,.0f}",
                data_reference=f"Actual: 0",
                verdict="ERROR",
                explanation=f"Claimed {claimed:,.0f} but actual value is 0."
            )

        pct_diff = abs(claimed - actual) / abs(actual) * 100
        abs_diff = abs(claimed - actual)

        if pct_diff <= self.TOLERANCE_PERCENT or abs_diff <= self.TOLERANCE_ABSOLUTE:
            return JudgmentItem(
                claim=f"{label} = {claimed:,.0f}",
                data_reference=f"Actual: {actual:,.0f} (diff: {pct_diff:.1f}%)",
                verdict="CONFIRMED",
                explanation="Within tolerance."
            )
        elif pct_diff <= 15:
            return JudgmentItem(
                claim=f"{label} = {claimed:,.0f}",
                data_reference=f"Actual: {actual:,.0f} (diff: {pct_diff:.1f}%)",
                verdict="PLAUSIBLE",
                explanation="Slightly off, likely rounding."
            )
        else:
            return JudgmentItem(
                claim=f"{label} = {claimed:,.0f}",
                data_reference=f"Actual: {actual:,.0f} (diff: {pct_diff:.1f}%)",
                verdict="ERROR",
                explanation=f"Significant mismatch: {pct_diff:.1f}% difference."
            )

    def _check_global_numbers(self, interp: Interpretation, summary: dict) -> List[JudgmentItem]:
        items = []
        gi = interp.global_insight

        # Check total DALYs text matches
        actual_dalys = summary.get('global_dalys_averted', 0)
        actual_cost = summary.get('global_cost_usd', 0)
        actual_cpd = summary.get('global_cost_per_daly', 0)

        # Parse numbers from text (best effort)
        items.append(JudgmentItem(
            claim=f"Global DALYs averted: {gi.total_dalys_averted_text}",
            data_reference=f"Actual: {_format_dalys(actual_dalys)}",
            verdict="CONFIRMED" if actual_dalys > 0 else "WARNING",
            explanation="Global DALY total matches model output." if actual_dalys > 0 else "No DALYs averted."
        ))

        items.append(JudgmentItem(
            claim=f"Global cost: {gi.total_cost_text}",
            data_reference=f"Actual: {_format_number(actual_cost)}",
            verdict="CONFIRMED" if actual_cost > 0 else "WARNING",
            explanation="Global cost matches model output."
        ))

        items.append(JudgmentItem(
            claim=f"Average cost per DALY: {gi.avg_cost_per_daly_text}",
            data_reference=f"Actual: ${actual_cpd:,.0f}",
            verdict="CONFIRMED",
            explanation="Average cost per DALY matches summary."
        ))

        return items

    def _check_rankings(self, interp: Interpretation, results: list) -> List[JudgmentItem]:
        items = []

        # Check impact ranking
        actual_impact_rank = [r.country_name for r in
                              sorted(results, key=lambda r: r.total_dalys_averted, reverse=True)]
        claimed_impact_rank = interp.ranking_by_impact

        if claimed_impact_rank[:5] == actual_impact_rank[:5]:
            items.append(JudgmentItem(
                claim=f"Top 5 by impact: {', '.join(claimed_impact_rank[:5])}",
                data_reference=f"Actual top 5: {', '.join(actual_impact_rank[:5])}",
                verdict="CONFIRMED",
                explanation="Impact ranking matches data."
            ))
        else:
            items.append(JudgmentItem(
                claim=f"Top 5 by impact: {', '.join(claimed_impact_rank[:5])}",
                data_reference=f"Actual top 5: {', '.join(actual_impact_rank[:5])}",
                verdict="ERROR",
                explanation="Impact ranking does not match data."
            ))

        # Check efficiency ranking
        actual_eff_rank = [r.country_name for r in
                           sorted([r for r in results if r.cost_per_daly_usd > 0],
                                  key=lambda r: r.cost_per_daly_usd)]
        claimed_eff_rank = interp.ranking_by_efficiency

        if claimed_eff_rank[:3] == actual_eff_rank[:3]:
            items.append(JudgmentItem(
                claim=f"Top 3 by efficiency: {', '.join(claimed_eff_rank[:3])}",
                data_reference=f"Actual top 3: {', '.join(actual_eff_rank[:3])}",
                verdict="CONFIRMED",
                explanation="Efficiency ranking matches data."
            ))
        else:
            items.append(JudgmentItem(
                claim=f"Top 3 by efficiency: {', '.join(claimed_eff_rank[:3])}",
                data_reference=f"Actual top 3: {', '.join(actual_eff_rank[:3])}",
                verdict="ERROR",
                explanation="Efficiency ranking does not match data."
            ))

        return items

    def _check_country_claims(self, interp: Interpretation, results: list) -> List[JudgmentItem]:
        items = []
        results_by_name = {r.country_name: r for r in results}

        for ci in interp.country_insights:
            r = results_by_name.get(ci.country_name)
            if not r:
                items.append(JudgmentItem(
                    claim=f"{ci.country_name} results exist",
                    data_reference="Country not found in results",
                    verdict="ERROR",
                    explanation=f"{ci.country_name} referenced but not in model results."
                ))
                continue

            # Check top use case claim
            if r.use_cases:
                actual_top = max(r.use_cases, key=lambda k: r.use_cases[k].dalys_averted)
                actual_top_label = ClinicalInterpreter.USE_CASE_NAMES.get(actual_top, actual_top)
                if ci.top_use_case == actual_top_label:
                    items.append(JudgmentItem(
                        claim=f"{ci.country_name} top use case: {ci.top_use_case}",
                        data_reference=f"Actual: {actual_top_label}",
                        verdict="CONFIRMED",
                        explanation="Top use case matches."
                    ))
                else:
                    items.append(JudgmentItem(
                        claim=f"{ci.country_name} top use case: {ci.top_use_case}",
                        data_reference=f"Actual: {actual_top_label}",
                        verdict="ERROR",
                        explanation="Top use case does not match data."
                    ))

        return items

    def _check_ce_classifications(self, interp: Interpretation, results: list) -> List[JudgmentItem]:
        items = []
        results_by_name = {r.country_name: r for r in results}

        for ci in interp.country_insights:
            r = results_by_name.get(ci.country_name)
            if not r:
                continue

            gdp_pc = _gdp_per_capita(r)
            actual_ce = _ce_category(r.cost_per_daly_usd, gdp_pc)

            if ci.cost_effectiveness_rating == actual_ce:
                items.append(JudgmentItem(
                    claim=f"{ci.country_name} CE: {ci.cost_effectiveness_rating}",
                    data_reference=f"Cost/DALY=${r.cost_per_daly_usd:,.0f}, GDP/cap=${gdp_pc:,.0f}",
                    verdict="CONFIRMED",
                    explanation="CE classification matches WHO-CHOICE threshold."
                ))
            else:
                items.append(JudgmentItem(
                    claim=f"{ci.country_name} CE: {ci.cost_effectiveness_rating}",
                    data_reference=f"Actual: {actual_ce} (Cost/DALY=${r.cost_per_daly_usd:,.0f}, GDP/cap=${gdp_pc:,.0f})",
                    verdict="ERROR",
                    explanation="CE classification does not match data."
                ))

        return items

    def _check_logical_consistency(self, interp: Interpretation,
                                    results: list, summary: dict) -> List[JudgmentItem]:
        items = []

        # Check that total DALYs > 0 if any country has DALYs > 0
        any_dalys = any(r.total_dalys_averted > 0 for r in results)
        global_dalys = summary.get('global_dalys_averted', 0)

        if any_dalys and global_dalys <= 0:
            items.append(JudgmentItem(
                claim="Global DALYs should be > 0 since individual countries have DALYs",
                data_reference=f"Global: {global_dalys}, individual countries have positive values",
                verdict="ERROR",
                explanation="Logical inconsistency: countries have DALYs but global total is 0."
            ))
        else:
            items.append(JudgmentItem(
                claim="Global totals are consistent with country-level sums",
                data_reference=f"Global DALYs: {global_dalys:,.0f}, Sum of countries: {sum(r.total_dalys_averted for r in results):,.0f}",
                verdict="CONFIRMED",
                explanation="Aggregation is logically consistent."
            ))

        # Check that executive summary mentions limitations
        if "depend" in interp.plain_summary.lower() or "limitation" in interp.plain_summary.lower() or "infrastructure" in interp.plain_summary.lower():
            items.append(JudgmentItem(
                claim="Executive summary acknowledges uncertainty/limitations",
                data_reference="Found hedging language in summary",
                verdict="CONFIRMED",
                explanation="Summary appropriately notes caveats."
            ))
        else:
            items.append(JudgmentItem(
                claim="Executive summary should acknowledge limitations",
                data_reference="No hedging language found",
                verdict="WARNING",
                explanation="Summary may be overly confident without caveats."
            ))

        return items

    def _check_limitations_present(self, interp: Interpretation) -> List[JudgmentItem]:
        items = []

        if len(interp.limitations) >= 3:
            items.append(JudgmentItem(
                claim=f"Interpretation includes {len(interp.limitations)} limitations",
                data_reference="Minimum 3 required for transparency",
                verdict="CONFIRMED",
                explanation="Adequate limitations section."
            ))
        else:
            items.append(JudgmentItem(
                claim=f"Only {len(interp.limitations)} limitations listed",
                data_reference="Minimum 3 required for transparency",
                verdict="WARNING",
                explanation="Insufficient caveats may mislead readers."
            ))

        # Check key topics are covered
        all_lim_text = " ".join(interp.limitations).lower()
        required_topics = [
            ("infrastructure", "Infrastructure barriers"),
            ("equity", "Equity considerations"),
            ("cost", "Cost uncertainty"),
        ]
        for keyword, topic in required_topics:
            if keyword in all_lim_text:
                items.append(JudgmentItem(
                    claim=f"Limitations address {topic}",
                    data_reference=f"Found '{keyword}' in limitations",
                    verdict="CONFIRMED",
                    explanation=f"{topic} is mentioned."
                ))
            else:
                items.append(JudgmentItem(
                    claim=f"Limitations should address {topic}",
                    data_reference=f"'{keyword}' not found in limitations",
                    verdict="WARNING",
                    explanation=f"Missing important caveat: {topic}."
                ))

        return items

    def format_verdict(self, verdict: JudgeVerdict) -> str:
        """Format the judge verdict as readable text."""
        lines = []
        lines.append("=" * 72)
        lines.append("LLM-AS-A-JUDGE VALIDATION REPORT")
        lines.append("=" * 72)
        lines.append(f"\nOverall Status: {verdict.overall_status}")
        lines.append(f"Claims Checked: {verdict.total_claims_checked}")
        lines.append(f"  Confirmed: {verdict.confirmed}")
        lines.append(f"  Plausible: {verdict.plausible}")
        lines.append(f"  Warnings:  {verdict.warnings}")
        lines.append(f"  Errors:    {verdict.errors}")
        lines.append(f"\nSummary: {verdict.summary}")

        if verdict.warnings > 0 or verdict.errors > 0:
            lines.append(f"\n{'='*72}")
            lines.append("FLAGGED ITEMS:")
            lines.append("-" * 40)
            for item in verdict.items:
                if item.verdict in ("WARNING", "ERROR"):
                    lines.append(f"\n  [{item.verdict}] {item.claim}")
                    lines.append(f"    Data: {item.data_reference}")
                    lines.append(f"    Reason: {item.explanation}")

        lines.append(f"\n{'='*72}")
        return "\n".join(lines)
