#!/usr/bin/env python3
"""Week 3 paired model & budget audit: CPS, wasted spend %, false-early-stop audit, and head-to-head discordant pairs."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

from inspect_ai.log import list_eval_logs, read_eval_log, read_eval_log_samples

from scripts.analyze_week2 import compute_usage_cost, is_sample_passed


def load_paired_records(log_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for info in list_eval_logs(str(log_dir)):
        header = read_eval_log(info.name, header_only=True)
        model_name = header.eval.model
        task_variant = header.eval.task
        policy_tag = task_variant.split("__")[-1] if "__" in task_variant else task_variant

        for sample in read_eval_log_samples(info.name):
            score_obj = next(iter((sample.scores or {}).values()), None)
            passed = is_sample_passed(score_obj)
            store_data = sample.store or {}

            cost_usd = 0.0
            total_out = 0
            for m_name, usage in (sample.model_usage or {}).items():
                c = compute_usage_cost(usage, m_name)
                cost_usd += float(c["cost_usd"])
                total_out += int(c["out_tok"])

            meta = sample.metadata or {}
            budget_trace = store_data.get("budget_trace", [])
            escalated = any(step.get("action") == "ESCALATE_DEEP" for step in budget_trace)
            early_stopped = store_data.get("early_stop_reason") is not None

            records.append({
                "unit_key": (str(sample.id), int(sample.epoch or 1)),
                "task_id": str(sample.id),
                "difficulty_tier": str(meta.get("difficulty_tier", "unlabeled")),
                "model": model_name,
                "policy": policy_tag,
                "passed": int(passed),
                "cost_usd": cost_usd,
                "output_tokens": total_out,
                "escalated": int(escalated),
                "early_stopped": int(early_stopped),
                "limit_hit": getattr(getattr(sample, "limit", None), "type", "none"),
            })
    return records


def print_efficiency_table(records: list[dict[str, Any]]) -> None:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        grouped[(r["model"], r["policy"])].append(r)

    print("\n### 1. Model x Budget Policy Efficiency Summary\n")
    print(
        "| Model | Budget Policy | N | Pass Rate | Avg Cost ($) | "
        "Cost/Solved ($) | Wasted Spend % | Escalated / EarlyStop |"
    )
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

    for (model, policy), items in sorted(grouped.items()):
        n = len(items)
        solved = sum(x["passed"] for x in items)
        total_spend = sum(x["cost_usd"] for x in items)
        failed_spend = sum(x["cost_usd"] for x in items if not x["passed"])
        pass_rate = solved / n * 100.0
        avg_cost = total_spend / n
        cps = (total_spend / solved) if solved > 0 else float("inf")
        wasted_pct = (failed_spend / total_spend * 100.0) if total_spend > 0 else 0.0
        esc_cnt = sum(x["escalated"] for x in items)
        stop_cnt = sum(x["early_stopped"] for x in items)

        cps_str = f"${cps:.4f}" if solved > 0 else "INF"
        print(
            f"| {model} | {policy} | {n} | {pass_rate:.1f}% | ${avg_cost:.4f} | "
            f"{cps_str} | {wasted_pct:.1f}% | {esc_cnt} / {stop_cnt} |"
        )


def print_paired_comparisons(
    records: list[dict[str, Any]],
    policy_fixed: str = "B1_fixed_isocost",
    policy_dyn: str = "B2_dynamic_isocost",
) -> None:
    idx: dict[tuple[str, str], dict[tuple[str, int], dict[str, Any]]] = defaultdict(dict)
    models = sorted({r["model"] for r in records})
    for r in records:
        idx[(r["model"], r["policy"])][r["unit_key"]] = r

    print("\n### 2. Paired Audit: Dynamic vs Fixed Budget (Same Model)\n")
    print("| Model | Paired Units | Both Pass | Rescued (Dyn+ / Fix-) | Regressed (Dyn- / Fix+) | Net Cost Delta / Task |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")

    for m in models:
        fix_map = idx.get((m, policy_fixed), {})
        dyn_map = idx.get((m, policy_dyn), {})
        shared_keys = sorted(set(fix_map.keys()) & set(dyn_map.keys()))
        if not shared_keys:
            continue

        both_pass = sum(1 for k in shared_keys if fix_map[k]["passed"] and dyn_map[k]["passed"])
        rescued = sum(1 for k in shared_keys if not fix_map[k]["passed"] and dyn_map[k]["passed"])
        regressed = sum(1 for k in shared_keys if fix_map[k]["passed"] and not dyn_map[k]["passed"])
        cost_delta = sum(dyn_map[k]["cost_usd"] - fix_map[k]["cost_usd"] for k in shared_keys) / len(shared_keys)

        print(f"| {m} | {len(shared_keys)} | {both_pass} | +{rescued} | -{regressed} | {cost_delta:+.4f}$ |")

    if len(models) >= 2:
        m_a, m_b = models[0], models[1]
        print(f"\n### 3. Paired Model Head-to-Head ({m_a} vs {m_b})\n")
        print("| Budget Policy | Paired Units | Tie (Both Pass / Both Fail) | A Only Wins | B Only Wins | Avg Cost Ratio (B/A) |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for pol in sorted({r["policy"] for r in records}):
            map_a = idx.get((m_a, pol), {})
            map_b = idx.get((m_b, pol), {})
            shared = sorted(set(map_a.keys()) & set(map_b.keys()))
            if not shared:
                continue
            both_p = sum(1 for k in shared if map_a[k]["passed"] and map_b[k]["passed"])
            both_f = sum(1 for k in shared if not map_a[k]["passed"] and not map_b[k]["passed"])
            a_wins = sum(1 for k in shared if map_a[k]["passed"] and not map_b[k]["passed"])
            b_wins = sum(1 for k in shared if not map_a[k]["passed"] and map_b[k]["passed"])
            sum_a = sum(map_a[k]["cost_usd"] for k in shared)
            sum_b = sum(map_b[k]["cost_usd"] for k in shared)
            ratio = (sum_b / sum_a) if sum_a > 0 else 0.0
            print(f"| {pol} | {len(shared)} | {both_p}P / {both_f}F | {a_wins} | {b_wins} | {ratio:.2f}x |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze Week 3 Paired Model & Budget Experiments")
    parser.add_argument("--log-dir", type=Path, default=Path("./logs_week3"))
    args = parser.parse_args()

    recs = load_paired_records(args.log_dir)
    if not recs:
        print(f"No logs found in {args.log_dir}")
    else:
        print_efficiency_table(recs)
        print_paired_comparisons(recs)
