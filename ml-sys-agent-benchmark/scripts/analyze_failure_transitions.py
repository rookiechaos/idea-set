#!/usr/bin/env python3
"""Cross-week failure-mode rise/fall & 6x6 transition matrix analyzer."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

OUTCOME_STATES: list[str] = [
    "PASSED",
    "UNVERIFIED_SUBMIT",
    "REGRESSION_INTRODUCED",
    "WRONG_DIAGNOSIS",
    "ENV_TOOL_ERROR",
    "BUDGET_EXHAUSTED",
]

SHORT_STATE_LABELS: dict[str, str] = {
    "PASSED": "PASSED",
    "UNVERIFIED_SUBMIT": "UNVERIFIED\nSUBMIT",
    "REGRESSION_INTRODUCED": "REGRESSION\nINTRODUCED",
    "WRONG_DIAGNOSIS": "WRONG\nDIAGNOSIS",
    "ENV_TOOL_ERROR": "ENV / TOOL\nERROR",
    "BUDGET_EXHAUSTED": "BUDGET\nEXHAUSTED",
}

STATE_COLORS: dict[str, str] = {
    "PASSED": "#10b981",
    "UNVERIFIED_SUBMIT": "#f59e0b",
    "REGRESSION_INTRODUCED": "#f97316",
    "WRONG_DIAGNOSIS": "#ef4444",
    "ENV_TOOL_ERROR": "#8b5cf6",
    "BUDGET_EXHAUSTED": "#64748b",
}

FALLBACK_PRICING: dict[str, dict[str, float]] = {
    "claude-haiku-4-5": {"in": 1.00, "cache_write": 1.25, "cache_read": 0.10, "out": 5.00},
    "claude-sonnet-4-5": {"in": 3.00, "cache_write": 3.75, "cache_read": 0.30, "out": 15.00},
    "claude-opus-4-5": {"in": 15.00, "cache_write": 18.75, "cache_read": 1.50, "out": 75.00},
    "gpt-5": {"in": 1.25, "cache_write": 1.25, "cache_read": 0.125, "out": 10.00},
    "default": {"in": 2.50, "cache_write": 2.50, "cache_read": 0.25, "out": 10.00},
}


def _fallback_cost_usd(usage: Any, model_name: str) -> float:
    lowered = model_name.lower()
    prices = FALLBACK_PRICING["default"]
    for k, table in FALLBACK_PRICING.items():
        if k != "default" and k in lowered:
            prices = table
            break
    in_full = int(getattr(usage, "input_tokens", 0) or 0)
    cw = int(getattr(usage, "input_tokens_cache_write", 0) or 0)
    cr = int(getattr(usage, "input_tokens_cache_read", 0) or 0)
    out = int(getattr(usage, "output_tokens", 0) or 0)
    return (
        in_full * prices["in"] + cw * prices["cache_write"] + cr * prices["cache_read"] + out * prices["out"]
    ) / 1_000_000.0


def _is_score_passed(score_obj: Any) -> bool:
    if score_obj is None:
        return False
    val = score_obj.value
    if isinstance(val, (int, float)):
        return float(val) >= 1.0
    return str(val).upper() in {"C", "CORRECT", "1", "1.0", "TRUE"}


def _infer_config_id(
    model_name: str, task_name: str, solver_args: dict[str, Any], store_data: dict[str, Any]
) -> str:
    short_m = model_name.split("/")[-1]
    if "__" in task_name:
        return f"{short_m} | {task_name.split('__')[-1]}"

    cfg = store_data.get("harness_config") or solver_args
    if "budget_policy" in cfg:
        pol = str(cfg["budget_policy"])
        variant = "B2_dynamic_isocost" if pol == "dynamic" else "B1_fixed_isocost"
        return f"{short_m} | {variant}"

    plan_on = bool(cfg.get("enable_plan", False))
    verify_on = bool(cfg.get("enable_verify", False))
    if plan_on and verify_on:
        return f"{short_m} | H2_Full_PVR"
    if plan_on:
        return f"{short_m} | H1_Plan_Only"
    return f"{short_m} | H0_Baseline"


def _config_progression_rank(config_id: str) -> tuple[str, int, str]:
    parts = [p.strip() for p in config_id.split("|", 1)]
    model_part = parts[0] if len(parts) == 2 else ""
    variant_part = parts[1] if len(parts) == 2 else config_id
    lowered = variant_part.lower()

    stage_order = [
        ("h0", 0), ("baseline", 0),
        ("h1", 1), ("plan_only", 1),
        ("h2", 2), ("full_pvr", 2),
        ("b0", 3), ("fixed_token", 3),
        ("b1", 4), ("fixed_isocost", 4), ("fixed", 4),
        ("b2", 5), ("dynamic_isocost", 5), ("dynamic", 5),
    ]
    rank = 99
    for token, r in stage_order:
        if token in lowered:
            rank = r
            break
    return (model_part, rank, variant_part)


def classify_unified_outcome(
    sample: Any,
    passed: bool,
    score_meta: dict[str, Any],
    tool_total: int,
    tool_errors: int,
    trailing_tool_errors: int,
) -> str:
    if passed:
        return "PASSED"

    store_data: dict[str, Any] = sample.store or {}
    early_stop_reason = str(store_data.get("early_stop_reason") or "")
    is_circuit_broken = bool(early_stop_reason)

    if getattr(sample, "limit", None) is not None:
        return "BUDGET_EXHAUSTED"

    edit_count = int(store_data.get("edit_count", 0))
    err_ratio = (tool_errors / tool_total) if tool_total > 0 else 0.0
    if getattr(sample, "error", None) is not None:
        return "ENV_TOOL_ERROR"
    if "high tool error rate" in early_stop_reason.lower():
        return "ENV_TOOL_ERROR"
    if tool_total > 0 and (err_ratio >= 0.4 or trailing_tool_errors >= 3) and edit_count == 0:
        return "ENV_TOOL_ERROR"

    if store_data.get("exhausted_attempt_steps") and not is_circuit_broken:
        return "BUDGET_EXHAUSTED"
    if store_data.get("exhausted_attempt_steps") and is_circuit_broken and edit_count == 0:
        return "BUDGET_EXHAUSTED"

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


def _count_tool_errors(sample: Any) -> tuple[int, int, int]:
    total = 0
    errors = 0
    trailing = 0
    for ev in getattr(sample, "events", []) or []:
        if getattr(ev, "event", "") == "tool":
            total += 1
            if getattr(ev, "error", None) is not None:
                errors += 1
                trailing += 1
            else:
                trailing = 0
    return total, errors, trailing


def load_records_from_eval_dirs(log_dirs: list[Path]) -> list[dict[str, Any]]:
    if not log_dirs:
        return []
    from inspect_ai.log import list_eval_logs, read_eval_log, read_eval_log_samples

    try:
        from scripts.analyze_week2 import compute_usage_cost
    except ImportError:
        compute_usage_cost = None

    records: list[dict[str, Any]] = []
    for ldir in log_dirs:
        if not ldir.exists():
            continue
        for info in list_eval_logs(str(ldir)):
            header = read_eval_log(info.name, header_only=True)
            model_name = header.eval.model
            task_name = header.eval.task or ""
            solver_args = header.eval.solver_args or {}

            for sample in read_eval_log_samples(info.name):
                store_data = sample.store or {}
                meta = sample.metadata or {}
                cfg_id = _infer_config_id(model_name, task_name, solver_args, store_data)

                score_obj = next(iter((sample.scores or {}).values()), None)
                passed = _is_score_passed(score_obj)
                score_meta = (getattr(score_obj, "metadata", None) or {}) if score_obj else {}

                t_tot, t_err, t_trail = _count_tool_errors(sample)
                outcome = classify_unified_outcome(
                    sample=sample,
                    passed=passed,
                    score_meta=score_meta,
                    tool_total=t_tot,
                    tool_errors=t_err,
                    trailing_tool_errors=t_trail,
                )

                cost_usd = 0.0
                for m_name, usage in (sample.model_usage or {}).items():
                    if compute_usage_cost is not None:
                        cost_usd += float(compute_usage_cost(usage, m_name)["cost_usd"])
                    else:
                        cost_usd += _fallback_cost_usd(usage, m_name)

                budget_trace = store_data.get("budget_trace", [])
                escalated = any(s.get("action") == "ESCALATE_DEEP" for s in budget_trace)
                circuit_broken = store_data.get("early_stop_reason") is not None

                records.append({
                    "config_id": cfg_id,
                    "task_id": str(sample.id),
                    "epoch": int(sample.epoch or 1),
                    "tier": str(meta.get("difficulty_tier", "all")),
                    "outcome": outcome,
                    "passed": int(passed),
                    "cost_usd": float(cost_usd),
                    "retry_count": int(store_data.get("retry_count", 0)),
                    "circuit_broken": int(circuit_broken),
                    "escalated": int(escalated),
                })
    return records


def load_records_from_csvs(csv_paths: list[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for cpath in csv_paths:
        with cpath.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if "config_id" in row:
                    cfg = row["config_id"].strip()
                else:
                    m = row.get("model", "model").split("/")[-1].strip()
                    v = (row.get("policy") or row.get("harness") or "default").strip()
                    cfg = f"{m} | {v}"

                passed = int(float(row.get("passed", 0)) >= 1.0)
                raw_label = str(row.get("outcome") or row.get("failure_label") or "").strip().upper()
                if passed or raw_label in {"PASSED", "NONE"}:
                    outcome = "PASSED"
                elif raw_label in OUTCOME_STATES:
                    outcome = raw_label
                else:
                    outcome = "WRONG_DIAGNOSIS"

                records.append({
                    "config_id": cfg,
                    "task_id": str(row["task_id"]),
                    "epoch": int(row.get("epoch", 1)),
                    "tier": str(row.get("difficulty_tier") or row.get("tier") or "all"),
                    "outcome": outcome,
                    "passed": passed,
                    "cost_usd": float(row.get("total_cost_usd") or row.get("cost_usd") or 0.0),
                    "retry_count": int(row.get("retry_count", 0)),
                    "circuit_broken": int(row.get("early_stopped") or row.get("circuit_broken") or 0),
                    "escalated": int(row.get("escalated", 0)),
                })
    return records


def compute_rise_and_fall_summary(
    records: list[dict[str, Any]], ordered_configs: list[str], common_tasks: list[str]
) -> list[dict[str, Any]]:
    state_to_idx = {s: i for i, s in enumerate(OUTCOME_STATES)}
    by_cfg_task: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        if r["task_id"] in common_tasks:
            by_cfg_task[r["config_id"]][r["task_id"]].append(r)

    n_tasks = len(common_tasks)
    base_pass_rate: float | None = None
    summary_rows: list[dict[str, Any]] = []

    for cfg in ordered_configs:
        task_map = by_cfg_task[cfg]
        dist = np.zeros(len(OUTCOME_STATES), dtype=np.float64)
        task_costs: list[float] = []
        failed_run_costs: list[float] = []
        total_runs = 0
        cb_runs = 0

        for tid in common_tasks:
            runs = task_map[tid]
            total_runs += len(runs)
            p_vec = np.zeros(len(OUTCOME_STATES), dtype=np.float64)
            for run in runs:
                p_vec[state_to_idx[run["outcome"]]] += 1.0
                if not run["passed"]:
                    failed_run_costs.append(run["cost_usd"])
                cb_runs += int(run["circuit_broken"])
            dist += p_vec / len(runs)
            task_costs.append(float(np.mean([x["cost_usd"] for x in runs])))

        dist_pct = (dist / n_tasks) * 100.0
        pass_pct = float(dist_pct[0])
        if base_pass_rate is None:
            base_pass_rate = pass_pct

        mean_cost = float(np.mean(task_costs)) if task_costs else 0.0
        sunk_cost_per_fail = float(np.mean(failed_run_costs)) if failed_run_costs else 0.0
        cb_rate = (cb_runs / total_runs * 100.0) if total_runs > 0 else 0.0

        row: dict[str, Any] = {
            "config_id": cfg,
            "n_tasks": n_tasks,
            "total_runs": total_runs,
            "delta_pass_vs_first_pct": round(pass_pct - base_pass_rate, 2),
            "mean_cost_usd": round(mean_cost, 4),
            "sunk_cost_per_fail_usd": round(sunk_cost_per_fail, 4),
            "circuit_break_pct": round(cb_rate, 2),
        }
        for s_idx, s_name in enumerate(OUTCOME_STATES):
            row[f"pct_{s_name}"] = round(float(dist_pct[s_idx]), 2)
            row[f"tasks_{s_name}"] = round(float(dist[s_idx]), 2)
        summary_rows.append(row)

    return summary_rows


def compute_transition_matrix(
    records: list[dict[str, Any]],
    cfg_a: str,
    cfg_b: str,
    common_tasks: list[str],
    pairing_mode: str = "task_expected",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    state_to_idx = {s: i for i, s in enumerate(OUTCOME_STATES)}
    n_states = len(OUTCOME_STATES)
    counts = np.zeros((n_states, n_states), dtype=np.float64)

    map_a: dict[str, list[dict[str, Any]]] = defaultdict(list)
    map_b: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r["task_id"] not in common_tasks:
            continue
        if r["config_id"] == cfg_a:
            map_a[r["task_id"]].append(r)
        elif r["config_id"] == cfg_b:
            map_b[r["task_id"]].append(r)

    paired_units = 0
    cost_delta_on_persistent_fail: list[float] = []

    if pairing_mode == "epoch_exact":
        for tid in common_tasks:
            ep_a = {r["epoch"]: r for r in map_a[tid]}
            ep_b = {r["epoch"]: r for r in map_b[tid]}
            shared_eps = sorted(set(ep_a.keys()) & set(ep_b.keys()))
            if not shared_eps:
                continue
            weight = 1.0 / len(shared_eps)
            for ep in shared_eps:
                ia = state_to_idx[ep_a[ep]["outcome"]]
                ib = state_to_idx[ep_b[ep]["outcome"]]
                counts[ia, ib] += weight
                paired_units += 1
                if ia > 0 and ib > 0:
                    cost_delta_on_persistent_fail.append(ep_b[ep]["cost_usd"] - ep_a[ep]["cost_usd"])
    else:
        for tid in common_tasks:
            runs_a = map_a[tid]
            runs_b = map_b[tid]
            pa = np.zeros(n_states, dtype=np.float64)
            pb = np.zeros(n_states, dtype=np.float64)
            for r in runs_a:
                pa[state_to_idx[r["outcome"]]] += 1.0 / len(runs_a)
            for r in runs_b:
                pb[state_to_idx[r["outcome"]]] += 1.0 / len(runs_b)

            counts += np.outer(pa, pb)
            paired_units += 1
            if pa[1:].sum() > 0.5 and pb[1:].sum() > 0.5:
                ca = float(np.mean([r["cost_usd"] for r in runs_a]))
                cb = float(np.mean([r["cost_usd"] for r in runs_b]))
                cost_delta_on_persistent_fail.append(cb - ca)

    row_sums = counts.sum(axis=1, keepdims=True)
    probs = np.divide(counts, row_sums, out=np.zeros_like(counts), where=(row_sums > 1e-12))

    total_n = float(counts.sum())
    fail_mass_a = float(counts[1:, :].sum())
    pass_mass_a = float(counts[0, :].sum())
    cured_mass = float(counts[1:, 0].sum())
    relapsed_mass = float(counts[0, 1:].sum())
    persistent_same_fail = float(np.trace(counts[1:, 1:]))
    lateral_fail_shift = float(counts[1:, 1:].sum() - persistent_same_fail)

    off_diag_flows: list[tuple[float, str, str]] = []
    for i in range(n_states):
        for j in range(n_states):
            if i != j and counts[i, j] > 0.05:
                off_diag_flows.append((float(counts[i, j]), OUTCOME_STATES[i], OUTCOME_STATES[j]))
    off_diag_flows.sort(reverse=True)

    diagnostics = {
        "cfg_a": cfg_a,
        "cfg_b": cfg_b,
        "total_task_mass": round(total_n, 2),
        "paired_units": paired_units,
        "cured_tasks": round(cured_mass, 2),
        "cure_rate_of_a_fails_pct": round((cured_mass / fail_mass_a * 100.0) if fail_mass_a > 1e-9 else 0.0, 1),
        "relapsed_tasks": round(relapsed_mass, 2),
        "relapse_rate_of_a_passes_pct": round((relapsed_mass / pass_mass_a * 100.0) if pass_mass_a > 1e-9 else 0.0, 1),
        "lateral_fail_shift_tasks": round(lateral_fail_shift, 2),
        "persistent_fail_cost_delta_usd": round(
            float(np.mean(cost_delta_on_persistent_fail)) if cost_delta_on_persistent_fail else 0.0, 4
        ),
        "top_flows": [f"{src} -> {dst} ({val:.1f})" for val, src, dst in off_diag_flows[:3]],
    }
    return counts, probs, diagnostics


def resolve_transition_pairs(
    ordered_configs: list[str], custom_pairs: list[str] | None
) -> list[tuple[str, str]]:
    if custom_pairs:
        resolved: list[tuple[str, str]] = []
        for item in custom_pairs:
            lhs, rhs = [x.strip() for x in item.split("->", 1)]
            match_a = next((c for c in ordered_configs if lhs in c), None)
            match_b = next((c for c in ordered_configs if rhs in c), None)
            if not match_a or not match_b:
                raise ValueError(f"Cannot match custom pair '{item}' against configs: {ordered_configs}")
            resolved.append((match_a, match_b))
        return resolved

    by_model: dict[str, list[str]] = defaultdict(list)
    for c in ordered_configs:
        m_prefix = c.split("|")[0].strip() if "|" in c else "all"
        by_model[m_prefix].append(c)

    pairs: list[tuple[str, str]] = []
    for _, cfgs in by_model.items():
        if len(cfgs) >= 2:
            for idx in range(len(cfgs) - 1):
                pairs.append((cfgs[idx], cfgs[idx + 1]))
            if len(cfgs) >= 3:
                pairs.append((cfgs[0], cfgs[-1]))

    if not pairs and len(ordered_configs) >= 2:
        for idx in range(len(ordered_configs) - 1):
            pairs.append((ordered_configs[idx], ordered_configs[idx + 1]))
    return pairs


def render_overview_figure(
    summary_rows: list[dict[str, Any]],
    matrices: list[tuple[np.ndarray, np.ndarray, dict[str, Any]]],
    out_prefix: Path,
) -> None:
    n_mats = len(matrices)
    n_cols = min(2, max(1, n_mats))
    n_mat_rows = (n_mats + n_cols - 1) // n_cols if n_mats > 0 else 0

    fig_h = 4.6 + 5.1 * n_mat_rows
    fig = plt.figure(figsize=(14.2, fig_h), dpi=200)
    gs = fig.add_gridspec(
        nrows=1 + n_mat_rows,
        ncols=n_cols,
        height_ratios=[1.05] + [1.25] * n_mat_rows,
        hspace=0.42,
        wspace=0.28,
    )

    ax_bar = fig.add_subplot(gs[0, :])
    cfgs = [r["config_id"] for r in summary_rows]
    x_pos = np.arange(len(cfgs))
    bottom = np.zeros(len(cfgs), dtype=np.float64)

    for s_name in OUTCOME_STATES:
        vals = np.array([float(r[f"pct_{s_name}"]) for r in summary_rows], dtype=np.float64)
        bars = ax_bar.bar(
            x_pos,
            vals,
            bottom=bottom,
            width=0.56,
            color=STATE_COLORS[s_name],
            edgecolor="white",
            linewidth=0.8,
            label=s_name,
            zorder=3,
        )
        for b_idx, (rect, v) in enumerate(zip(bars, vals)):
            if v >= 6.0:
                ax_bar.text(
                    rect.get_x() + rect.get_width() / 2.0,
                    bottom[b_idx] + v / 2.0,
                    f"{v:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=8.2,
                    fontweight="bold",
                    color="white",
                    zorder=4,
                )
        bottom += vals

    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(cfgs, fontsize=8.8, rotation=10 if len(cfgs) > 4 else 0)
    ax_bar.set_ylabel("Task Outcome Share (%)", fontsize=9.5)
    ax_bar.set_ylim(0, 108)
    ax_bar.set_title(
        "Panel A: Outcome & Failure-Mode Rise-and-Fall Across Configurations (with Sunk Cost / Fail)",
        fontsize=11,
        pad=10,
    )
    ax_bar.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.4, zorder=0)

    ax_cost = ax_bar.twinx()
    sunk_costs = [float(r["sunk_cost_per_fail_usd"]) for r in summary_rows]
    ax_cost.plot(
        x_pos,
        sunk_costs,
        color="#111827",
        marker="o",
        linewidth=1.8,
        linestyle="-.",
        label="Avg Sunk Cost / Fail ($)",
        zorder=5,
    )
    for xi, sc in zip(x_pos, sunk_costs):
        ax_cost.annotate(
            f"${sc:.3f}",
            xy=(xi, sc),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            fontweight="bold",
            color="#111827",
        )
    max_sc = max(sunk_costs) if sunk_costs and max(sunk_costs) > 0 else 0.5
    ax_cost.set_ylim(0.0, max_sc * 1.35)
    ax_cost.set_ylabel("Mean Sunk Cost per Failed Run (USD)", fontsize=9.2, color="#111827")

    h1, l1 = ax_bar.get_legend_handles_labels()
    h2, l2 = ax_cost.get_legend_handles_labels()
    ax_bar.legend(
        h1 + h2,
        l1 + l2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17 if len(cfgs) > 4 else -0.13),
        ncol=min(7, len(h1) + 1),
        fontsize=7.8,
        framealpha=0.95,
    )

    short_ticks = [SHORT_STATE_LABELS[s] for s in OUTCOME_STATES]
    n_st = len(OUTCOME_STATES)

    for m_idx, (counts, probs, diag) in enumerate(matrices):
        r_grid = 1 + (m_idx // n_cols)
        c_grid = m_idx % n_cols
        ax = fig.add_subplot(gs[r_grid, c_grid])

        im = ax.imshow(probs * 100.0, cmap="Blues", vmin=0.0, vmax=100.0, aspect="auto")
        cbar = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.03)
        cbar.ax.set_ylabel("Row Cond. Prob (%)", fontsize=8)

        for i in range(n_st):
            row_mass = float(counts[i, :].sum())
            for j in range(n_st):
                cnt = float(counts[i, j])
                pct = float(probs[i, j] * 100.0)
                if row_mass < 1e-6:
                    txt = "-"
                    txt_color = "#9ca3af"
                else:
                    txt = f"{pct:.0f}%\n(n={cnt:.1f})"
                    txt_color = "white" if pct >= 52.0 else "#111827"
                ax.text(
                    j,
                    i,
                    txt,
                    ha="center",
                    va="center",
                    fontsize=7.4,
                    fontweight="bold" if (cnt >= 0.5 and i != j) else "normal",
                    color=txt_color,
                )

        ax.add_patch(
            Rectangle((-0.48, 0.52), 0.96, n_st - 1.04, fill=False, edgecolor="#059669", linewidth=2.0, linestyle="-")
        )
        ax.add_patch(
            Rectangle((0.52, -0.48), n_st - 1.04, 0.96, fill=False, edgecolor="#dc2626", linewidth=1.6, linestyle="--")
        )

        ax.set_xticks(np.arange(n_st))
        ax.set_yticks(np.arange(n_st))
        ax.set_xticklabels(short_ticks, fontsize=7.2, rotation=28, ha="right")
        ax.set_yticklabels(short_ticks, fontsize=7.2)
        ax.set_xlabel(f"Target State: {diag['cfg_b']}", fontsize=8.8, fontweight="bold")
        ax.set_ylabel(f"Source State: {diag['cfg_a']}", fontsize=8.8, fontweight="bold")
        ax.set_title(
            f"{diag['cfg_a']}  ->  {diag['cfg_b']}\n"
            f"[Cured: {diag['cured_tasks']:.1f} ({diag['cure_rate_of_a_fails_pct']:.0f}%) | "
            f"Relapsed: {diag['relapsed_tasks']:.1f} | Fail dCost: {diag['persistent_fail_cost_delta_usd']:+.3f}$]",
            fontsize=8.8,
            pad=8,
        )

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{out_prefix}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{out_prefix}.pdf", bbox_inches="tight")
    plt.close(fig)


def format_markdown_report(
    summary_rows: list[dict[str, Any]],
    matrices: list[tuple[np.ndarray, np.ndarray, dict[str, Any]]],
    pairing_mode: str,
) -> str:
    lines: list[str] = []
    lines.append("## 1. Cross-Configuration Failure Rise-and-Fall & Sunk-Cost Comparison\n")
    lines.append(
        "| Configuration | Tasks (Runs) | PASSED | dPass | UNVERIFIED | REGRESSION | "
        "WRONG_DIAG | ENV_TOOL | BUDGET_EXH | Sunk $/Fail | CircuitBreak |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for r in summary_rows:
        lines.append(
            f"| {r['config_id']} | {r['n_tasks']} ({r['total_runs']}) | "
            f"**{r['pct_PASSED']:.1f}%** | {r['delta_pass_vs_first_pct']:+.1f}% | "
            f"{r['pct_UNVERIFIED_SUBMIT']:.1f}% | {r['pct_REGRESSION_INTRODUCED']:.1f}% | "
            f"{r['pct_WRONG_DIAGNOSIS']:.1f}% | {r['pct_ENV_TOOL_ERROR']:.1f}% | "
            f"{r['pct_BUDGET_EXHAUSTED']:.1f}% | ${r['sunk_cost_per_fail_usd']:.3f} | "
            f"{r['circuit_break_pct']:.1f}% |"
        )

    lines.append(f"\n## 2. Pairwise Failure Migration Audit (Pairing Mode: `{pairing_mode}`)\n")
    lines.append(
        "| Transition (Source -> Target) | Cured Failures (-> PASSED) | Relapsed Passes (PASSED -> Fail) | "
        "Lateral Fail Shifts | Persistent-Fail dCost | Top Off-Diagonal Flows |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :--- |")

    for _, _, d in matrices:
        top_str = "; ".join(d["top_flows"]) if d["top_flows"] else "-"
        lines.append(
            f"| {d['cfg_a']} -> {d['cfg_b']} | "
            f"{d['cured_tasks']:.1f} ({d['cure_rate_of_a_fails_pct']:.1f}%) | "
            f"{d['relapsed_tasks']:.1f} ({d['relapse_rate_of_a_passes_pct']:.1f}%) | "
            f"{d['lateral_fail_shift_tasks']:.1f} | "
            f"{d['persistent_fail_cost_delta_usd']:+.4f}$ | {top_str} |"
        )

    return "\n".join(lines) + "\n"


def export_transition_csv(
    matrices: list[tuple[np.ndarray, np.ndarray, dict[str, Any]]], csv_path: Path
) -> None:
    rows: list[dict[str, Any]] = []
    for counts, probs, diag in matrices:
        for i, src in enumerate(OUTCOME_STATES):
            for j, dst in enumerate(OUTCOME_STATES):
                rows.append({
                    "source_config": diag["cfg_a"],
                    "target_config": diag["cfg_b"],
                    "source_state": src,
                    "target_state": dst,
                    "effective_task_count": round(float(counts[i, j]), 4),
                    "row_conditional_prob": round(float(probs[i, j]), 4),
                })
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze failure-mode rise/fall and transition matrices across Week 2-4 configurations"
    )
    parser.add_argument("--log-dirs", type=Path, nargs="*", default=[])
    parser.add_argument("--csvs", type=Path, nargs="*", default=[])
    parser.add_argument("--pairs", type=str, nargs="*", default=None)
    parser.add_argument("--pairing-mode", choices=["task_expected", "epoch_exact"], default="task_expected")
    parser.add_argument("--out-dir", type=Path, default=Path("./analysis_transitions"))
    args = parser.parse_args()

    if not args.log_dirs and not args.csvs:
        raise SystemExit("Provide at least one --log-dirs or --csvs input source.")

    records = load_records_from_eval_dirs(args.log_dirs) + load_records_from_csvs(args.csvs)
    if not records:
        raise SystemExit("No evaluation samples found in specified inputs.")

    all_configs = sorted({r["config_id"] for r in records}, key=_config_progression_rank)
    tasks_by_cfg = {c: {r["task_id"] for r in records if r["config_id"] == c} for c in all_configs}
    common_tasks = sorted(set.intersection(*tasks_by_cfg.values()))
    if not common_tasks:
        raise SystemExit(
            f"Zero overlapping task_ids across configurations {all_configs}. "
            "Filter to a shared task subset or pass matching logs."
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = compute_rise_and_fall_summary(records, all_configs, common_tasks)
    summary_csv = args.out_dir / "failure_distribution_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    pairs = resolve_transition_pairs(all_configs, args.pairs)
    matrices = [
        compute_transition_matrix(records, ca, cb, common_tasks, pairing_mode=args.pairing_mode)
        for ca, cb in pairs
    ]
    export_transition_csv(matrices, args.out_dir / "failure_transition_matrices.csv")

    md_report = format_markdown_report(summary_rows, matrices, args.pairing_mode)
    report_path = args.out_dir / "failure_migration_report.md"
    report_path.write_text(md_report, encoding="utf-8")
    print("\n" + md_report)

    fig_prefix = args.out_dir / "failure_transitions_overview"
    render_overview_figure(summary_rows, matrices, fig_prefix)
    print(f"Saved report & transition figures to {args.out_dir}/")


if __name__ == "__main__":
    main()
