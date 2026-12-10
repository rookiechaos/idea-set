#!/usr/bin/env python3
"""Cross-tier summarizer: merges Tier-1 / Tier-2 / Tier-3 Week 4 stats & failure summaries into one comparison table."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

TIERS: tuple[str, ...] = ("tier1", "tier2", "tier3")

FAILURE_COLS: tuple[str, ...] = (
    "pct_UNVERIFIED_SUBMIT",
    "pct_REGRESSION_INTRODUCED",
    "pct_WRONG_DIAGNOSIS",
    "pct_ENV_TOOL_ERROR",
    "pct_BUDGET_EXHAUSTED",
)


def _read_csv_by_config(path: Path) -> dict[str, dict[str, str]]:
    if not path.is_file():
        return {}
    out: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cfg = (row.get("config_id") or "").strip()
            if cfg:
                out[cfg] = row
    return out


def _to_float(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if s in {"", "INF", "inf", "nan", "NaN", "None"}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _dominant_failure_summary(tr_row: dict[str, str]) -> str:
    scored: list[tuple[float, str]] = []
    short_map = {
        "pct_UNVERIFIED_SUBMIT": "UNVERIF",
        "pct_REGRESSION_INTRODUCED": "REGRESS",
        "pct_WRONG_DIAGNOSIS": "WRONG_DIAG",
        "pct_ENV_TOOL_ERROR": "ENV_ERR",
        "pct_BUDGET_EXHAUSTED": "BUDGET_EXH",
    }
    for col in FAILURE_COLS:
        pct = _to_float(tr_row.get(col))
        if pct is not None and pct > 0.0:
            scored.append((pct, f"{short_map[col]} {pct:.1f}%"))
    scored.sort(reverse=True)
    return ", ".join(label for _, label in scored[:2]) if scored else "NONE (0%)"


def build_cross_tier_rows(by_tier_root: Path) -> list[dict[str, Any]]:
    tier_w4: dict[str, dict[str, dict[str, str]]] = {}
    tier_tr: dict[str, dict[str, dict[str, str]]] = {}
    all_configs: list[str] = []
    seen_cfgs: set[str] = set()

    for tier in TIERS:
        w4_map = _read_csv_by_config(by_tier_root / tier / "week4_stats" / "week4_config_summary.csv")
        tr_map = _read_csv_by_config(by_tier_root / tier / "transitions" / "failure_distribution_summary.csv")
        tier_w4[tier] = w4_map
        tier_tr[tier] = tr_map

        for cfg in list(w4_map.keys()) + list(tr_map.keys()):
            if cfg not in seen_cfgs:
                seen_cfgs.add(cfg)
                all_configs.append(cfg)

    rows: list[dict[str, Any]] = []
    for cfg in all_configs:
        for tier in TIERS:
            w4_r = tier_w4[tier].get(cfg)
            tr_r = tier_tr[tier].get(cfg)
            if not w4_r and not tr_r:
                continue

            w4_r = w4_r or {}
            tr_r = tr_r or {}

            pass_p = _to_float(w4_r.get("pass_at_1"))
            if pass_p is None:
                pass_p = (_to_float(tr_r.get("pct_PASSED")) or 0.0) / 100.0
            pass_pct = pass_p * 100.0

            cps_val = _to_float(w4_r.get("cps_usd"))
            mean_cost = _to_float(w4_r.get("mean_cost_usd"))
            if mean_cost is None:
                mean_cost = _to_float(tr_r.get("mean_cost_usd"))

            fail_pct_vals = {
                col: (_to_float(tr_r.get(col)) or 0.0) for col in FAILURE_COLS
            }
            total_fail_pct = max(0.0, 100.0 - pass_pct)

            rows.append({
                "config_id": cfg,
                "tier": tier,
                "n_tasks": int(_to_float(w4_r.get("n_tasks")) or _to_float(tr_r.get("n_tasks")) or 0),
                "pass_at_1_pct": round(pass_pct, 2),
                "total_fail_pct": round(total_fail_pct, 2),
                "cps_usd": round(cps_val, 4) if cps_val is not None else None,
                "mean_cost_usd": round(mean_cost, 4) if mean_cost is not None else None,
                "pct_unverified": round(fail_pct_vals["pct_UNVERIFIED_SUBMIT"], 2),
                "pct_regression": round(fail_pct_vals["pct_REGRESSION_INTRODUCED"], 2),
                "pct_wrong_diag": round(fail_pct_vals["pct_WRONG_DIAGNOSIS"], 2),
                "pct_env_tool": round(fail_pct_vals["pct_ENV_TOOL_ERROR"], 2),
                "pct_budget_exh": round(fail_pct_vals["pct_BUDGET_EXHAUSTED"], 2),
                "top_failures": _dominant_failure_summary(tr_r),
            })

    return rows


def render_markdown_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "### Cross-Tier Comparison (Tier-1 vs. Tier-2 vs. Tier-3)\n",
        "| Config | Tier (N) | Pass@1 | Total Fail | CPS ($/Solved) | Mean Cost ($) | "
        "UNVERIF | REGRESS | WRONG_DIAG | ENV_ERR | BUDGET_EXH | Top Failures |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in rows:
        cps_str = f"${r['cps_usd']:.3f}" if r["cps_usd"] is not None else "INF"
        cost_str = f"${r['mean_cost_usd']:.4f}" if r["mean_cost_usd"] is not None else "-"
        lines.append(
            f"| `{r['config_id']}` | `{r['tier']}` ({r['n_tasks']}) | "
            f"**{r['pass_at_1_pct']:.1f}%** | {r['total_fail_pct']:.1f}% | "
            f"{cps_str} | {cost_str} | "
            f"{r['pct_unverified']:.1f}% | {r['pct_regression']:.1f}% | "
            f"{r['pct_wrong_diag']:.1f}% | {r['pct_env_tool']:.1f}% | "
            f"{r['pct_budget_exh']:.1f}% | {r['top_failures']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize Pass@1, CPS, and failure distribution across Tier-1, Tier-2, and Tier-3"
    )
    parser.add_argument("--by-tier-dir", type=Path, default=Path("./artifacts/by_tier"))
    parser.add_argument("--out-md", type=Path, default=Path("./artifacts/by_tier/cross_tier_comparison.md"))
    parser.add_argument("--out-csv", type=Path, default=Path("./artifacts/by_tier/cross_tier_comparison.csv"))
    args = parser.parse_args()

    rows = build_cross_tier_rows(args.by_tier_dir)
    if not rows:
        raise SystemExit(f"No tier summaries found under {args.by_tier_dir}")

    md = render_markdown_table(rows)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md, encoding="utf-8")

    with args.out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + md)
    print(f"Saved Markdown -> {args.out_md} and CSV -> {args.out_csv}")


if __name__ == "__main__":
    main()
