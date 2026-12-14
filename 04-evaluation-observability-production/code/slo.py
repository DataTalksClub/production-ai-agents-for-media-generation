"""Check a run against its per-run SLO (lesson 4.4).

    uv run python 04-evaluation-observability-production/code/slo.py --check --run <run folder>

Reads runs/04-evaluation-observability-production/<run_id>/trace_metrics.json (from lesson 4.3) when it exists,
otherwise the run's own summary.json. Writes the result into slo.md next to it, keeping anything
you wrote outside the generated block. With --check, exits 1 when any target fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

from runfolder import FIXTURE_NOTE, MODULE, load, out_dir

DEFAULT_SLO = Path(__file__).with_name("slo.yaml")
START, END = "<!-- slo-check:start -->", "<!-- slo-check:end -->"
LABELS = {
    "success_rate": "Success rate",
    "p95_time_per_asset_s": "p95 time per asset (s)",
    "cost_per_accepted_asset_usd": "Cost per accepted asset ($)",
}
DECISION = """## Go / no-go decision

The rule: **go** if the SLO passes and `readiness.md` has no red row. **Go with conditions** if
the SLO passes and every red row has an owner and a date. Otherwise **no-go**.

_Write your decision and the reason in two or three sentences._
"""


def from_traces(metrics: dict[str, Any]) -> dict[str, Any]:
    return {k: metrics.get(k) for k in LABELS}


def from_summary(summary: dict[str, Any]) -> dict[str, Any]:
    """The same three numbers from summary.json. p95 time per asset is approximated by adding up
    the per-step p95s, because summary.json has no per-record time."""
    recs, cost = summary.get("records", {}), summary.get("cost", {})
    steps = [v.get("p95") for v in summary.get("latency_s", {}).values()]
    return {
        "success_rate": round(recs["completed_accepted"] / recs["valid"], 4)
        if recs.get("valid")
        else None,
        "p95_time_per_asset_s": round(sum(steps), 3) if steps and None not in steps else None,
        "cost_per_accepted_asset_usd": cost.get("cost_per_accepted_asset_usd"),
    }


def check(actual: dict[str, Any], slo: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per target. A missing number fails: what cannot be shown does not pass."""
    rows = []
    for key, target in slo.items():
        value = actual.get(key)
        if "min" in target:
            bound, ok = f">= {target['min']}", value is not None and value >= target["min"]
        else:
            bound, ok = f"<= {target['max']}", value is not None and value <= target["max"]
        rows.append(
            {"key": key, "target": bound, "actual": value, "pass": ok, "why": target.get("why", "")}
        )
    return rows


def recovery_evidence(summary: dict[str, Any]) -> tuple[str, str]:
    """Readiness row 1 from summary.json: did a stopped run resume without redoing work?"""
    proof = summary.get("resume_proof") or {}
    before, redone = (
        proof.get("items_completed_before_resume"),
        proof.get("items_regenerated_after_resume"),
    )
    if before is None or redone is None:
        return (
            "red",
            "resume proof incomplete: fill in completed_before_interruption and regenerated_count",
        )
    if not before:
        return "red", "the run was never stopped and resumed, so recovery is untested"
    if redone:
        return "red", f"resumed after {before} items but regenerated {redone}"
    return "green", f"resumed after {before} items; items_regenerated_after_resume = 0"


def secrets_evidence(folder: Path) -> tuple[str, str]:
    scan = folder / "secrets_scan.json"
    if not scan.exists():
        return "red", "no secrets scan yet: run scan_secrets.py"
    result = json.loads(scan.read_text())
    if result.get("clean"):
        return "green", f"secrets scan clean ({result.get('files_scanned')} files)"
    return "red", f"secrets scan found {len(result.get('findings', []))} possible secrets"


def render(
    source: str, fixture: bool, rows: list[dict[str, Any]], evidence: list[str], passed: bool
) -> str:
    lines = [START, ""]
    if fixture:
        lines += [
            "> **Fixture.** A fake run: these numbers show the method, not a measurement.",
            "",
        ]
    lines += [
        f"Source: `{source}`",
        "",
        "| Target | Threshold | Actual | Result | Why this target |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        result = "PASS" if r["pass"] else "**FAIL**"
        lines.append(
            f"| {LABELS.get(r['key'], r['key'])} | {r['target']} | {r['actual']} | {result} | {r['why']} |"
        )
    failed = sum(not r["pass"] for r in rows)
    lines += [
        "",
        f"**SLO: {'PASS' if passed else f'FAIL ({failed} of {len(rows)} targets missed)'}**",
        "",
    ]
    lines += ["Evidence for `readiness.md`:", "", *[f"- {e}" for e in evidence], "", END]
    return "\n".join(lines)


def write_slo_md(path: Path, run_id: str, block: str) -> None:
    """Replace only the generated block, so the decision you wrote below it survives a re-run."""
    if path.exists() and START in (text := path.read_text()) and END in text:
        head, rest = text.split(START, 1)
        path.write_text(head + block + rest.split(END, 1)[1])
    else:
        path.write_text(f"# SLO check: {run_id}\n\n{block}\n\n{DECISION}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="run folder (contains summary.json)")
    parser.add_argument(
        "--slo", default=str(DEFAULT_SLO), help="SLO targets (default: code/slo.yaml)"
    )
    parser.add_argument("--source", choices=["auto", "traces", "summary"], default="auto")
    parser.add_argument("--out-dir", help=f"default: runs/{MODULE}/<run_id>/")
    parser.add_argument("--check", action="store_true", help="exit 1 if any target fails")
    args = parser.parse_args(argv)

    run = load(args.run)
    out = Path(args.out_dir) if args.out_dir else out_dir(run.run_id)
    out.mkdir(parents=True, exist_ok=True)
    traces_file = out / "trace_metrics.json"
    if args.source == "traces" or (args.source == "auto" and traces_file.exists()):
        actual = from_traces(json.loads(traces_file.read_text()))
        source = "trace_metrics.json (MLflow traces)"
    else:
        actual = from_summary(run.summary)
        source = "summary.json (p95 approximated from per-step p95s)"

    rows = check(actual, yaml.safe_load(Path(args.slo).read_text()))
    evidence = [
        "Recovery: {}: {}".format(*recovery_evidence(run.summary)),
        "Permissions (secrets part only; budgets and key scopes are yours to state): {}: {}".format(
            *secrets_evidence(out)
        ),
    ]
    passed = all(r["pass"] for r in rows)
    write_slo_md(out / "slo.md", run.run_id, render(source, run.fake, rows, evidence, passed))

    if run.fake:
        print(FIXTURE_NOTE)
    print(f"Source: {source}")
    print(f"{'target':<30}{'threshold':>12}{'actual':>12}   result")
    for r in rows:
        print(
            f"{LABELS.get(r['key'], r['key']):<30}{r['target']:>12}{str(r['actual']):>12}   {'PASS' if r['pass'] else 'FAIL'}"
        )
    print(f"SLO: {'PASS' if passed else 'FAIL'}. Wrote {out / 'slo.md'}")
    for line in evidence:
        print(line)
    return 1 if args.check and not passed else 0


if __name__ == "__main__":
    sys.exit(main())
