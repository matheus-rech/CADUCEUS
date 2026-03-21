#!/usr/bin/env python3
"""
CADUCEUS Full Pipeline Runner

Runs the complete pipeline:
  1. Model simulation (empirically-parameterized)
  2. Clinical interpretation (plain-language insights)
  3. LLM-as-a-Judge validation (hallucination check)
  4. Export all outputs

Usage:
    python3 run_caduceus.py [--budget PERCENT] [--scenario SCENARIO]

Outputs:
    caduceus_results.json        -- Raw model results
    caduceus_interpretation.txt  -- Human-readable interpretation
    caduceus_judge_report.txt   -- Judge validation report
"""

import argparse
import sys
from pathlib import Path

from caduceus_model import CADUCEUSModel, Scenario
from caduceus_interpreter import ClinicalInterpreter, ResultsJudge


def main():
    parser = argparse.ArgumentParser(description='Run CADUCEUS full pipeline')
    parser.add_argument('--budget', type=float, default=1.0,
                        help='Budget as %% of health expenditure (default: 1.0)')
    parser.add_argument('--scenario', type=str, default='balanced',
                        choices=['optimal', 'priority_critical_care', 'equity_focused', 'balanced'],
                        help='Scenario (default: balanced)')
    args = parser.parse_args()

    scenario_map = {
        'optimal': Scenario.OPTIMAL,
        'priority_critical_care': Scenario.PRIORITY_CRITICAL_CARE,
        'equity_focused': Scenario.EQUITY_FOCUSED,
        'balanced': Scenario.BALANCED,
    }
    scenario = scenario_map[args.scenario]
    budget = args.budget
    out_dir = Path(__file__).parent

    # ----------------------------------------------------------------
    # STEP 1: Model Simulation
    # ----------------------------------------------------------------
    print("=" * 72)
    print("STEP 1: Running CADUCEUS Simulation")
    print("=" * 72)

    model = CADUCEUSModel(use_empirical=True)
    valid, errors = model.validate_data()
    if not valid:
        print(f"VALIDATION FAILED: {errors}")
        sys.exit(1)
    print(f"  {len(model.countries)} countries validated.")

    results = model.simulate_all_countries(scenario=scenario, budget_percent=budget)
    summary = model._compute_summary()
    print(f"  Simulation complete: {summary['global_dalys_averted']:,.0f} DALYs averted globally")

    # Export JSON
    json_path = str(out_dir / 'caduceus_results.json')
    model.export_results_json(json_path)
    print(f"  Results saved to {json_path}")

    # ----------------------------------------------------------------
    # STEP 2: Clinical Interpretation
    # ----------------------------------------------------------------
    print(f"\n{'='*72}")
    print("STEP 2: Generating Clinical Interpretation")
    print("=" * 72)

    interpreter = ClinicalInterpreter()
    interpretation = interpreter.interpret(
        results, summary,
        budget_percent=budget,
        scenario=args.scenario
    )
    report = interpreter.format_report(interpretation)
    print(report)

    # Save interpretation
    interp_path = out_dir / 'caduceus_interpretation.txt'
    with open(interp_path, 'w') as f:
        f.write(report)
    print(f"\n  Interpretation saved to {interp_path}")

    # ----------------------------------------------------------------
    # STEP 3: LLM-as-a-Judge Validation
    # ----------------------------------------------------------------
    print(f"\n{'='*72}")
    print("STEP 3: Running LLM-as-a-Judge Validation")
    print("=" * 72)

    judge = ResultsJudge()
    verdict = judge.validate(interpretation, results, summary)
    judge_report = judge.format_verdict(verdict)
    print(judge_report)

    # Save judge report
    judge_path = out_dir / 'caduceus_judge_report.txt'
    with open(judge_path, 'w') as f:
        f.write(judge_report)
    print(f"\n  Judge report saved to {judge_path}")

    # ----------------------------------------------------------------
    # Final status
    # ----------------------------------------------------------------
    print(f"\n{'='*72}")
    if verdict.overall_status == "PASS":
        print("PIPELINE COMPLETE -- All claims validated. Interpretation is trustworthy.")
    elif verdict.overall_status == "PASS_WITH_WARNINGS":
        print(f"PIPELINE COMPLETE -- {verdict.warnings} warning(s). Review flagged items.")
    else:
        print(f"PIPELINE COMPLETE -- {verdict.errors} error(s) found. Interpretation needs correction.")
    print("=" * 72)

    return 0 if verdict.overall_status != "FAIL" else 1


if __name__ == '__main__':
    sys.exit(main())
