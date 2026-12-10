#!/usr/bin/env python3
"""Week 2 Harness ablation analyzer: trajectories, cache-aware token cost, phase breakdown, and 5 failure labels."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from inspect_ai.log import list_eval_logs, read_eval_log, read_eval_log_samples

PRICING_PER_1M: dict[str, dict[str, float]] = {
    "claude-haiku-4-5": {"in": 1.00, "cache_write": 1.25, "cache_read": 0.10, "out": 5.00},
    "claude-sonnet-4-5": {"in": 3.00, "cache_write": 3.75, "cache_read": 0.30, "out": 15.00},
    "claude-opus-4-5": {"in": 15.00, "cache_write": 18.75, "cache_read": 1.50, "out": 75.00},
    "gpt-5": {"in": 1.25, "cache_write": 1.25, "cache_read": 0.125, "out": 10.00},
    "default": {"in": 2.50, "cache_write": 2.50, "cache_read": 0.25, "out": 10.00},
}


def resolve_pricing(model_name: str) -> dict[str, float]:
    lowered = model_name.lower()
    for key, table in PRICING_PER_1M.items():
        if key != "default" and key in lowered:
            return table
    return PRICING_PER_1M["default"]


def compute_usage_cost(usage: Any, model_name: str) -> dict[str, float | int]:
    prices = resolve_pricing(model_name)
    in_full = int(getattr(usage, "input_tokens", 0) or 0)
    cache_w = int(getattr(usage, "input_tokens_cache_write", 0) or 0)
    cache_r = int(getattr(usage, "input_tokens_cache_read", 0) or 0)
    out_tok = int(getattr(usage, "output_tokens", 0) or 0)
    reason_tok = int(getattr(usage, "reasoning_tokens", 0) or 0)

    total_prompt = in_full + cache_w + cache_r
    cache_hit_rate = (cache_r / total_prompt) if total_prompt > 0 else 0.0
    cost_usd = (
        in_full * prices["in"]
        + cache_w * prices["cache_write"]
        + cache_r * prices["cache_read"]
        + out_tok * prices["out"]
    ) / 1_000_000.0

    return {
        "in_full": in_full,
        "cache_write": cache_w,
        "cache_read": cache_r,
        "out_tok": out_tok,
        "reason_tok": reason_tok,
        "total_prompt": total_prompt,
        "cache_hit_rate": round(cache_hit_rate, 4),
        "cost_usd": round(cost_usd, 6),
    }


def infer_harness_label(solver_args: dict[str, Any], store_data: dict[str, Any]) -> str:
    cfg = store_data.get("harness_config") or solver_args
    plan_on = bool(cfg.get("enable_plan", False))
    verify_on = bool(cfg.get("enable_verify", False))
    if plan_on and verify_on:
        return "H2_Full_PVR"
    if plan_on and not verify_on:
        return "H1_Plan_Only"
    return "H0_Baseline"


def is_sample_passed(score_obj: Any) -> bool:
    if score_obj is None:
        return False
    val = score_obj.value
    if isinstance(val, (int, float)):
        return float(val) >= 1.0
    if isinstance(val, str):
        return val.upper() in {"C", "CORRECT", "1", "1.0", "TRUE"}
    return False


def classify_failure(
    sample: Any,
    passed: bool,
    score_meta: dict[str, Any],
    tool_total: int,
    tool_errors: int,
    trailing_tool_errors: int,
) -> str:
    if passed:
        return "NONE"

    store_data: dict[str, Any] = sample.store or {}

    if getattr(sample, "limit", None) is not None or store_data.get("exhausted_attempt_steps"):
        return "BUDGET_EXHAUSTED"

    edit_count = int(store_data.get("edit_count", 0))
    err_ratio = (tool_errors / tool_total) if tool_total > 0 else 0.0
    if getattr(sample, "error", None) is not None:
        return "ENV_TOOL_ERROR"
    if tool_total > 0 and (err_ratio >= 0.4 or trailing_tool_errors >= 3) and edit_count == 0:
        return "ENV_TOOL_ERROR"

    last_edit_seq = int(store_data.get("last_edit_seq", 0))
    last_test_seq = int(store_data.get("last_test_seq", 0))
    test_run_count = int(store_data.get("test_run_count", 0))
    if edit_count > 0 and (test_run_count == 0 or last_test_seq < last_edit_seq):
        return "UNVERIFIED_SUBMIT"

    func_pass = bool(score_meta.get("functional_pass", False))
    diag_match = bool(score_meta.get("diagnosis_match", func_pass))
    perf_num_pass = bool(score_meta.get("perf_or_numeric_pass", False))
    if func_pass and diag_match and not perf_num_pass:
        return "REGRESSION_INTRODUCED"

    return "WRONG_DIAGNOSIS"


def extract_trajectory_and_telemetry(sample: Any, default_model: str) -> dict[str, Any]:
    span_names: dict[str, str] = {}
    span_parents: dict[str, str | None] = {}
    active_span_stack: list[str] = []

    phase_cost: dict[str, float] = defaultdict(float)
    phase_tokens: dict[str, int] = defaultdict(int)
    llm_time_sec = 0.0
    tool_time_sec = 0.0
    tool_total = 0
    tool_errors = 0
    trailing_tool_errors = 0
    steps: list[dict[str, Any]] = []

    def resolve_phase(span_id: str | None) -> str:
        cur = span_id
        visited: set[str] = set()
        while cur and cur not in visited:
            visited.add(cur)
            name = span_names.get(cur, "")
            if name.startswith("phase_plan"):
                return "plan"
            if name.startswith("phase_verify"):
                return "verify"
            if name.startswith("phase_act"):
                return "act"
            cur = span_parents.get(cur)
        for sid in reversed(active_span_stack):
            name = span_names.get(sid, "")
            if name.startswith(("phase_plan", "phase_verify", "phase_act")):
                return name.split("_")[1]
        return "act"

    for idx, ev in enumerate(getattr(sample, "events", []) or []):
        ev_type = getattr(ev, "event", "")
        if ev_type == "span_begin":
            sid = str(getattr(ev, "id", f"s_{idx}"))
            span_names[sid] = str(getattr(ev, "name", ""))
            span_parents[sid] = getattr(ev, "parent_id", None)
            active_span_stack.append(sid)
        elif ev_type == "span_end":
            sid = str(getattr(ev, "id", ""))
            if sid in active_span_stack:
                active_span_stack.remove(sid)
        elif ev_type == "model":
            phase = resolve_phase(getattr(ev, "span_id", None))
            w_time = float(getattr(ev, "working_time", 0.0) or 0.0)
            llm_time_sec += w_time
            model_name = str(getattr(ev, "model", default_model) or default_model)
            output = getattr(ev, "output", None)
            usage = getattr(output, "usage", None) if output else None
            cost_info = compute_usage_cost(usage, model_name) if usage else {"cost_usd": 0.0, "out_tok": 0, "total_prompt": 0}
            phase_cost[phase] += float(cost_info["cost_usd"])
            phase_tokens[phase] += int(cost_info["total_prompt"]) + int(cost_info["out_tok"])

            completion_preview = str(getattr(output, "completion", "") or "")[:400]
            steps.append({
                "step_index": len(steps),
                "type": "model",
                "phase": phase,
                "working_time_sec": round(w_time, 3),
                "usage": cost_info,
                "completion_preview": completion_preview,
            })
        elif ev_type == "tool":
            phase = resolve_phase(getattr(ev, "span_id", None))
            w_time = float(getattr(ev, "working_time", 0.0) or 0.0)
            tool_time_sec += w_time
            tool_total += 1
            err_obj = getattr(ev, "error", None)
            has_err = err_obj is not None
            if has_err:
                tool_errors += 1
                trailing_tool_errors += 1
            else:
                trailing_tool_errors = 0

            steps.append({
                "step_index": len(steps),
                "type": "tool",
                "phase": phase,
                "function": getattr(ev, "function", ""),
                "arguments": getattr(ev, "arguments", {}),
                "error": str(err_obj) if has_err else None,
                "result_preview": str(getattr(ev, "result", "") or "")[:400],
                "working_time_sec": round(w_time, 3),
            })

    return {
        "steps": steps,
        "phase_cost": dict(phase_cost),
        "phase_tokens": dict(phase_tokens),
        "llm_time_sec": round(llm_time_sec, 3),
        "tool_time_sec": round(tool_time_sec, 3),
        "tool_total": tool_total,
        "tool_errors": tool_errors,
        "trailing_tool_errors": trailing_tool_errors,
    }


def analyze_logs(log_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_path = out_dir / "trajectories.jsonl"
    csv_path = out_dir / "sample_metrics.csv"

    rows: list[dict[str, Any]] = []
    log_infos = list_eval_logs(str(log_dir))

    with traj_path.open("w", encoding="utf-8") as traj_f:
        for info in log_infos:
            header = read_eval_log(info.name, header_only=True)
            model_name = header.eval.model
            solver_args = header.eval.solver_args or {}

            for sample in read_eval_log_samples(info.name):
                store_data = sample.store or {}
                harness = infer_harness_label(solver_args, store_data)

                score_obj = next(iter((sample.scores or {}).values()), None)
                passed = is_sample_passed(score_obj)
                score_meta = (getattr(score_obj, "metadata", None) or {}) if score_obj else {}

                agg: Counter[str] = Counter()
                total_cost = 0.0
                for m_name, m_usage in (sample.model_usage or {}).items():
                    c = compute_usage_cost(m_usage, m_name)
                    for k in ("in_full", "cache_write", "cache_read", "out_tok", "reason_tok", "total_prompt"):
                        agg[k] += int(c[k])
                    total_cost += float(c["cost_usd"])

                cache_hit = (agg["cache_read"] / agg["total_prompt"]) if agg["total_prompt"] > 0 else 0.0
                telem = extract_trajectory_and_telemetry(sample, model_name)
                failure_label = classify_failure(
                    sample=sample,
                    passed=passed,
                    score_meta=score_meta,
                    tool_total=telem["tool_total"],
                    tool_errors=telem["tool_errors"],
                    trailing_tool_errors=telem["trailing_tool_errors"],
                )

                limit_obj = getattr(sample, "limit", None)
                limit_type = getattr(limit_obj, "type", "none") if limit_obj else "none"

                row = {
                    "task_id": sample.id,
                    "epoch": sample.epoch,
                    "model": model_name,
                    "harness": harness,
                    "passed": int(passed),
                    "failure_label": failure_label,
                    "limit_hit": limit_type,
                    "retry_count": int(store_data.get("retry_count", 0)),
                    "verified_submit": bool(store_data.get("verified_submit", False)),
                    "input_full_tokens": agg["in_full"],
                    "cache_write_tokens": agg["cache_write"],
                    "cache_read_tokens": agg["cache_read"],
                    "output_tokens": agg["out_tok"],
                    "reasoning_tokens": agg["reason_tok"],
                    "cache_hit_rate": round(cache_hit, 4),
                    "total_cost_usd": round(total_cost, 6),
                    "plan_cost_usd": round(telem["phase_cost"].get("plan", 0.0), 6),
                    "act_cost_usd": round(telem["phase_cost"].get("act", 0.0), 6),
                    "verify_cost_usd": round(telem["phase_cost"].get("verify", 0.0), 6),
                    "llm_time_sec": telem["llm_time_sec"],
                    "sandbox_tool_time_sec": telem["tool_time_sec"],
                    "tool_calls": telem["tool_total"],
                    "tool_errors": telem["tool_errors"],
                }
                rows.append(row)

                traj_record = {
                    "task_id": sample.id,
                    "epoch": sample.epoch,
                    "harness": harness,
                    "passed": passed,
                    "failure_label": failure_label,
                    "initial_plan": store_data.get("initial_plan"),
                    "verify_history": store_data.get("verify_history", []),
                    "steps": telem["steps"],
                }
                traj_f.write(json.dumps(traj_record, ensure_ascii=False) + "\n")

    if not rows:
        print(f"No evaluation samples found in {log_dir}")
        return

    with csv_path.open("w", newline="", encoding="utf-8") as csv_f:
        writer = csv.DictWriter(csv_f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    _print_ablation_summary(rows)


def _print_ablation_summary(rows: list[dict[str, Any]]) -> None:
    by_harness: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_harness[r["harness"]].append(r)

    print("\n### Week 2 Harness Ablation Summary\n")
    header = (
        "| Harness | N | Pass Rate | Avg Cost ($) | Cache Hit | "
        "Avg Retries | LLM / Sandbox (s) | Top Failure Labels |"
    )
    print(header)
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")

    for h in sorted(by_harness.keys()):
        items = by_harness[h]
        n = len(items)
        pass_rate = sum(x["passed"] for x in items) / n * 100.0
        avg_cost = sum(x["total_cost_usd"] for x in items) / n
        avg_cache = sum(x["cache_hit_rate"] for x in items) / n * 100.0
        avg_retry = sum(x["retry_count"] for x in items) / n
        avg_llm_t = sum(x["llm_time_sec"] for x in items) / n
        avg_tool_t = sum(x["sandbox_tool_time_sec"] for x in items) / n

        fail_counts = Counter(x["failure_label"] for x in items if x["failure_label"] != "NONE")
        top_fails = ", ".join(f"{k}:{v}" for k, v in fail_counts.most_common(3)) or "-"

        print(
            f"| {h} | {n} | {pass_rate:.1f}% | ${avg_cost:.4f} | {avg_cache:.1f}% | "
            f"{avg_retry:.2f} | {avg_llm_t:.1f}s / {avg_tool_t:.1f}s | {top_fails} |"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze Week 2 Inspect AI Harness Logs")
    parser.add_argument("--log-dir", type=Path, default=Path("./logs"))
    parser.add_argument("--out-dir", type=Path, default=Path("./analysis_week2"))
    args = parser.parse_args()
    analyze_logs(args.log_dir, args.out_dir)
