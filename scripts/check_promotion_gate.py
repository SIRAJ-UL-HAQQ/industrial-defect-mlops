"""CI/CD model promotion gate validating INT8 evaluation metrics."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_METRICS_PATH: Path = Path("reports/evaluation_metrics.json")
DEFAULT_MIN_MACRO_F1: float = 0.90
DEFAULT_MAX_F1_DROP: float = 0.015
DEFAULT_MAX_P95_MS: float = 100.0


@dataclass(frozen=True)
class GateResult:
    """Result of evaluating a single model promotion threshold."""

    name: str
    actual: float
    operator: str
    threshold: float
    passed: bool


def evaluate_gates(
    metrics: dict[str, Any],
    min_macro_f1: float = DEFAULT_MIN_MACRO_F1,
    max_f1_drop: float = DEFAULT_MAX_F1_DROP,
    max_p95_ms: float = DEFAULT_MAX_P95_MS,
) -> tuple[bool, list[GateResult]]:
    """Evaluate production promotion gates against evaluate.py JSON schema."""
    int8_metrics = metrics["int8"]
    macro_f1 = float(int8_metrics["macro_f1"])
    f1_drop = float(metrics["int8_macro_f1_drop"])
    p95_ms = float(int8_metrics["latency_p95_ms"])

    results = [
        GateResult(
            name="int8_macro_f1",
            actual=macro_f1,
            operator=">=",
            threshold=min_macro_f1,
            passed=macro_f1 >= min_macro_f1,
        ),
        GateResult(
            name="int8_macro_f1_drop",
            actual=f1_drop,
            operator="<=",
            threshold=max_f1_drop,
            passed=f1_drop <= max_f1_drop,
        ),
        GateResult(
            name="int8_latency_p95_ms",
            actual=p95_ms,
            operator="<=",
            threshold=max_p95_ms,
            passed=p95_ms <= max_p95_ms,
        ),
    ]
    all_passed = all(result.passed for result in results)
    return all_passed, results


def format_summary_table(results: list[GateResult]) -> str:
    """Format gate results into a concise ASCII summary table."""
    lines = [
        f"{'Gate':<24} {'Actual':>10} {'Condition':>14} {'Status':>8}",
        "-" * 60,
    ]
    for result in results:
        condition = f"{result.operator} {result.threshold:.4f}"
        status = "PASS" if result.passed else "FAIL"
        lines.append(f"{result.name:<24} {result.actual:>10.4f} {condition:>14} {status:>8}")
    return "\n".join(lines)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check model promotion gates.")
    parser.add_argument(
        "--metrics-path",
        type=Path,
        default=DEFAULT_METRICS_PATH,
        help="Path to reports/evaluation_metrics.json.",
    )
    parser.add_argument("--min-macro-f1", type=float, default=DEFAULT_MIN_MACRO_F1)
    parser.add_argument("--max-f1-drop", type=float, default=DEFAULT_MAX_F1_DROP)
    parser.add_argument("--max-p95-ms", type=float, default=DEFAULT_MAX_P95_MS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point returning 0 if all gates pass, else 1."""
    args = _parse_args(argv)
    if not args.metrics_path.is_file():
        print(f"ERROR: Metrics file not found: {args.metrics_path}", file=sys.stderr)
        return 1

    metrics = json.loads(args.metrics_path.read_text(encoding="utf-8"))
    all_passed, results = evaluate_gates(
        metrics=metrics,
        min_macro_f1=args.min_macro_f1,
        max_f1_drop=args.max_f1_drop,
        max_p95_ms=args.max_p95_ms,
    )
    print(format_summary_table(results))
    if all_passed:
        print("\nOVERALL: PASS — model is eligible for promotion.")
        return 0
    print("\nOVERALL: FAIL — model did not meet all promotion gates.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
