#!/usr/bin/env python3
"""Zero-API-cost end-to-end self-test for Week 2-4 ML Systems Benchmark analysis & plotting pipeline."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import matplotlib.image as mpimg
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
MASTER_SEED = 2026

TASK_SPECS: list[tuple[str, str, float]] = [
    ("T01_gqa_causal_broadcast", "tier1", 0.20),
    ("T02_rope_cache_offset", "tier1", 0.25),
    ("T03_amp_fp16_overflow", "tier1", 0.30),
    ("T04_grad_accum_wd_leak", "tier1", 0.35),
    ("T05_decode_host_sync", "tier1", 0.25),
    ("T06_trace_dataloader_stall", "tier1", 0.15),
    ("T07_kv_cache_cat_alloc", "tier2", 0.50),
    ("T08_compile_graph_breaks", "tier2", 0.55),
    ("T09_varlen_pad_mask_leak", "tier2", 0.45),
    ("T10_bf16_rmsnorm_underflow", "tier2", 0.60),
    ("T11_trace_unaligned_gemm", "tier2", 0.50),
    ("T12_triton_rmsnorm_oob", "tier2", 0.65),
    ("T13_opt_int8_wo_vs_kv", "tier3", 0.72),
    ("T14_opt_speculative_draft", "tier3", 0.78),
    ("T15_repro_lora_rank_alloc", "tier3", 0.70),
    ("T16_repro_mup_lr_transfer", "tier3", 0.82),
]

CONFIG_PROFILES: list[dict[str, Any]] = [
    {
        "stage": "week2", "model": "anthropic/claude-sonnet-4-5", "task_name": "ml_sys_suite",
        "config_id": "claude-sonnet-4-5 | H0_Baseline",
        "solver_args": {"enable_plan": False, "enable_verify": False, "max_retries": 0},
        "skill_bonus": -0.18, "unverified_prob": 0.28, "regression_prob": 0.16,
        "env_err_prob": 0.06, "cost_scale": 0.85, "cache_hit": 0.55, "circuit_break_prob": 0.0,
    },
    {
        "stage": "week2", "model": "anthropic/claude-sonnet-4-5", "task_name": "ml_sys_suite",
        "config_id": "claude-sonnet-4-5 | H1_Plan_Only",
        "solver_args": {"enable_plan": True, "enable_verify": False, "max_retries": 0},
        "skill_bonus": -0.06, "unverified_prob": 0.22, "regression_prob": 0.14,
        "env_err_prob": 0.04, "cost_scale": 1.00, "cache_hit": 0.68, "circuit_break_prob": 0.0,
    },
    {
        "stage": "week2", "model": "anthropic/claude-sonnet-4-5", "task_name": "ml_sys_suite",
        "config_id": "claude-sonnet-4-5 | H2_Full_PVR",
        "solver_args": {"enable_plan": True, "enable_verify": True, "max_retries": 2},
        "skill_bonus": +0.10, "unverified_prob": 0.0, "regression_prob": 0.08,
        "env_err_prob": 0.03, "cost_scale": 1.25, "cache_hit": 0.78, "circuit_break_prob": 0.0,
    },
    {
        "stage": "week3", "model": "anthropic/claude-haiku-4-5", "task_name": "ml_sys__B1_fixed_isocost",
        "config_id": "claude-haiku-4-5 | B1_fixed_isocost",
        "solver_args": {"enable_plan": True, "enable_verify": True, "max_retries": 2, "budget_policy": "fixed"},
        "skill_bonus": -0.05, "unverified_prob": 0.0, "regression_prob": 0.10,
        "env_err_prob": 0.04, "cost_scale": 0.55, "cache_hit": 0.75, "circuit_break_prob": 0.0,
    },
    {
        "stage": "week3", "model": "anthropic/claude-haiku-4-5", "task_name": "ml_sys__B2_dynamic_isocost",
        "config_id": "claude-haiku-4-5 | B2_dynamic_isocost",
        "solver_args": {"enable_plan": True, "enable_verify": True, "max_retries": 2, "budget_policy": "dynamic"},
        "skill_bonus": +0.02, "unverified_prob": 0.0, "regression_prob": 0.07,
        "env_err_prob": 0.03, "cost_scale": 0.46, "cache_hit": 0.80, "circuit_break_prob": 0.35,
    },
    {
        "stage": "week3", "model": "anthropic/claude-sonnet-4-5", "task_name": "ml_sys__B1_fixed_isocost",
        "config_id": "claude-sonnet-4-5 | B1_fixed_isocost",
        "solver_args": {"enable_plan": True, "enable_verify": True, "max_retries": 2, "budget_policy": "fixed"},
        "skill_bonus": +0.10, "unverified_prob": 0.0, "regression_prob": 0.08,
        "env_err_prob": 0.03, "cost_scale": 1.22, "cache_hit": 0.77, "circuit_break_prob": 0.0,
    },
    {
        "stage": "week3", "model": "anthropic/claude-sonnet-4-5", "task_name": "ml_sys__B2_dynamic_isocost",
        "config_id": "claude-sonnet-4-5 | B2_dynamic_isocost",
        "solver_args": {"enable_plan": True, "enable_verify": True, "max_retries": 2, "budget_policy": "dynamic"},
        "skill_bonus": +0.14, "unverified_prob": 0.0, "regression_prob": 0.06,
        "env_err_prob": 0.02, "cost_scale": 1.05, "cache_hit": 0.82, "circuit_break_prob": 0.30,
    },
]


def _generate_synthetic_samples(
    rng: np.random.Generator, profile: dict[str, Any], epochs: int
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for t_idx, (task_id, tier, base_diff) in enumerate(TASK_SPECS):
        task_jitter = float(rng.uniform(-0.08, 0.08))
        for ep in range(1, epochs + 1):
            solve_prob = float(np.clip(1.0 - base_diff + profile["skill_bonus"] + task_jitter, 0.08, 0.96))
            passed = bool(rng.random() < solve_prob)

            is_dynamic = profile["solver_args"].get("budget_policy") == "dynamic"
            enable_verify = bool(profile["solver_args"].get("enable_verify", False))

            func_pass = passed
            perf_num_pass = passed
            diag_match = passed
            limit_hit: str | None = None
            sample_error: str | None = None
            tool_errors = 0
            trailing_tool_errors = 0
            edit_count = 1 if task_id != "T06_trace_dataloader_stall" else 0
            last_edit_seq = 3 if edit_count > 0 else 0
            last_test_seq = 5 if edit_count > 0 else 0
            exhausted_steps = False
            early_stop_reason: str | None = None
            budget_trace: list[dict[str, Any]] = []

            if not passed:
                roll = float(rng.random())
                if not enable_verify and roll < profile["unverified_prob"] and edit_count > 0:
                    last_test_seq = 1
                    func_pass = False
                elif roll < profile["unverified_prob"] + profile["regression_prob"] and edit_count > 0:
                    func_pass = True
                    diag_match = True
                    perf_num_pass = False
                elif roll < profile["unverified_prob"] + profile["regression_prob"] + profile["env_err_prob"]:
                    tool_errors = 5
                    trailing_tool_errors = 4
                    sample_error = "Simulated sandbox tool error"
                    func_pass = False
                else:
                    func_pass = False
                    diag_match = False
                    if is_dynamic and float(rng.random()) < profile["circuit_break_prob"]:
                        early_stop_reason = "Identical gate signature & diff repeated; circuit breaking."
                        budget_trace.append({"attempt": 1, "action": "INITIAL", "tokens_used_in_slice": 28_000, "slice_exceeded": False, "submitted": True})
                        budget_trace.append({"attempt": 2, "action": "CIRCUIT_BREAK", "tokens_used_in_slice": 0, "slice_exceeded": False, "submitted": False})
                    elif float(rng.random()) < 0.22:
                        limit_hit = "cost" if "isocost" in profile["config_id"] else "token"
                        exhausted_steps = True
            else:
                if is_dynamic and tier in {"tier2", "tier3"} and float(rng.random()) < 0.45:
                    budget_trace.append({"attempt": 1, "action": "INITIAL", "tokens_used_in_slice": 32_000, "slice_exceeded": False, "submitted": True})
                    budget_trace.append({"attempt": 2, "action": "ESCALATE_DEEP", "tokens_used_in_slice": 44_000, "slice_exceeded": False, "submitted": True})

            tier_mult = {"tier1": 0.75, "tier2": 1.05, "tier3": 1.45}[tier]
            outcome_mult = 0.85 if passed else (0.58 if early_stop_reason else 1.25)
            base_prompt = int(42_000 * tier_mult * outcome_mult * profile["cost_scale"] * float(rng.uniform(0.85, 1.15)))
            cache_r = int(base_prompt * profile["cache_hit"])
            cache_w = int((base_prompt - cache_r) * 0.25)
            in_full = max(500, base_prompt - cache_r - cache_w)
            out_tok = int(4_500 * tier_mult * outcome_mult * float(rng.uniform(0.8, 1.2)))
            reason_tok = int(out_tok * (0.65 if is_dynamic else 0.45))

            is_haiku = "haiku" in profile["model"]
            p_in = 1.00 if is_haiku else 3.00
            p_cw = 1.25 if is_haiku else 3.75
            p_cr = 0.10 if is_haiku else 0.30
            p_out = 5.00 if is_haiku else 15.00
            cost_usd = (in_full * p_in + cache_w * p_cw + cache_r * p_cr + out_tok * p_out) / 1_000_000.0

            rows.append({
                "stage": profile["stage"], "model": profile["model"],
                "task_name": profile["task_name"], "config_id": profile["config_id"],
                "solver_args": profile["solver_args"], "task_id": f"{t_idx + 1:02d}_{task_id}",
                "epoch": ep, "tier": tier, "passed": int(passed),
                "functional_pass": func_pass, "perf_or_numeric_pass": perf_num_pass,
                "diagnosis_match": diag_match, "limit_hit": limit_hit, "sample_error": sample_error,
                "tool_total": 8, "tool_errors": tool_errors, "trailing_tool_errors": trailing_tool_errors,
                "edit_count": edit_count, "last_edit_seq": last_edit_seq, "last_test_seq": last_test_seq,
                "test_run_count": 2 if last_test_seq >= last_edit_seq and edit_count > 0 else (1 if last_test_seq > 0 else 0),
                "retry_count": 1 if (enable_verify and not passed and not early_stop_reason) else 0,
                "verified_submit": bool(enable_verify and passed),
                "exhausted_attempt_steps": exhausted_steps, "early_stop_reason": early_stop_reason,
                "budget_trace": budget_trace, "input_tokens": in_full,
                "input_tokens_cache_write": cache_w, "input_tokens_cache_read": cache_r,
                "output_tokens": out_tok, "reasoning_tokens": reason_tok, "cost_usd": cost_usd,
                "llm_time_sec": round(float(rng.uniform(8.0, 28.0) * tier_mult), 2),
                "sandbox_time_sec": round(float(rng.uniform(5.0, 22.0) * tier_mult), 2),
            })
    return rows


def _write_inspect_eval_logs(all_rows: list[dict[str, Any]], log_root: Path) -> bool:
    try:
        from inspect_ai.log import (
            EvalConfig, EvalDataset, EvalLog, EvalResults, EvalSample, EvalSpec, write_eval_log,
        )
        from inspect_ai.model import ChatMessageAssistant, ChatMessageUser, ModelOutput, ModelUsage
        from inspect_ai.scorer import CORRECT, INCORRECT, Score
    except ImportError:
        return False

    by_group: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in all_rows:
        by_group.setdefault((r["stage"], r["model"], r["config_id"]), []).append(r)

    for (stage, model_name, cfg_id), grp_rows in by_group.items():
        task_name = grp_rows[0]["task_name"]
        target_dir = log_root / stage
        target_dir.mkdir(parents=True, exist_ok=True)
        samples: list[EvalSample] = []

        for r in grp_rows:
            usage = ModelUsage(
                input_tokens=r["input_tokens"],
                output_tokens=r["output_tokens"],
                total_tokens=r["input_tokens"] + r["output_tokens"],
                input_tokens_cache_write=r["input_tokens_cache_write"],
                input_tokens_cache_read=r["input_tokens_cache_read"],
                reasoning_tokens=r["reasoning_tokens"],
            )
            limit_obj = None
            if r["limit_hit"]:
                try:
                    from inspect_ai.util._limit import SampleLimitExceeded
                    limit_obj = SampleLimitExceeded(type=r["limit_hit"], value=1, limit=1, message="synthetic limit")
                except Exception:
                    limit_obj = {"type": r["limit_hit"]}

            err_obj = None
            if r["sample_error"]:
                try:
                    from inspect_ai.log._log import EvalError
                    err_obj = EvalError(message=r["sample_error"], traceback="")
                except Exception:
                    err_obj = {"message": r["sample_error"]}

            events: list[Any] = []
            try:
                from inspect_ai.event._model import ModelEvent
                from inspect_ai.event._span import SpanBeginEvent, SpanEndEvent
                from inspect_ai.event._tool import ToolEvent

                events.append(SpanBeginEvent(id="sp_act", name="phase_act_attempt_1", type="solver"))
                events.append(
                    ModelEvent(
                        model=model_name,
                        input=[ChatMessageUser(content="Fix synthetic ML task")],
                        tools=[], tool_choice="auto", config={},
                        output=ModelOutput.from_content(model=model_name, content="Synthetic step output"),
                        working_time=r["llm_time_sec"], span_id="sp_act",
                    )
                )
                for t_idx in range(r["tool_total"]):
                    is_err = t_idx >= (r["tool_total"] - r["trailing_tool_errors"])
                    events.append(
                        ToolEvent(
                            id=f"tc_{t_idx}", function="bash", arguments={"cmd": "pytest -q"},
                            result="OK" if not is_err else "",
                            error={"message": "tool error"} if is_err else None,
                            working_time=r["sandbox_time_sec"] / max(r["tool_total"], 1), span_id="sp_act",
                        )
                    )
                events.append(SpanEndEvent(id="sp_act"))
            except Exception:
                events = []

            score_obj = Score(
                value=CORRECT if r["passed"] else INCORRECT,
                answer="synthetic submission",
                explanation="synthetic evaluation",
                metadata={
                    "functional_pass": r["functional_pass"],
                    "perf_or_numeric_pass": r["perf_or_numeric_pass"],
                    "diagnosis_match": r["diagnosis_match"],
                },
            )

            samples.append(
                EvalSample(
                    id=r["task_id"], epoch=r["epoch"],
                    input="Synthetic ML Systems task prompt", target="PASS",
                    messages=[
                        ChatMessageUser(content="Synthetic ML Systems task prompt"),
                        ChatMessageAssistant(content="Synthetic fix applied"),
                    ],
                    output=ModelOutput.from_content(model=model_name, content="Synthetic fix applied"),
                    scores={"ml_sys_deterministic_scorer": score_obj},
                    model_usage={model_name: usage},
                    events=events,
                    store={
                        "harness_config": r["solver_args"], "edit_count": r["edit_count"],
                        "last_edit_seq": r["last_edit_seq"], "last_test_seq": r["last_test_seq"],
                        "test_run_count": r["test_run_count"], "retry_count": r["retry_count"],
                        "verified_submit": r["verified_submit"],
                        "exhausted_attempt_steps": r["exhausted_attempt_steps"],
                        "early_stop_reason": r["early_stop_reason"], "budget_trace": r["budget_trace"],
                    },
                    metadata={"difficulty_tier": r["tier"]},
                    limit=limit_obj, error=err_obj,
                )
            )

        safe_tag = cfg_id.replace(" | ", "__").replace("/", "_")
        log_file = target_dir / f"synthetic_{safe_tag}.eval"
        eval_log = EvalLog(
            version=2, status="success",
            eval=EvalSpec(
                run_id=f"run_{safe_tag}", created="2026-12-07T00:00:00+00:00",
                task=task_name, task_id=task_name, task_version=1,
                dataset=EvalDataset(name="synthetic_16_tasks", samples=len(TASK_SPECS)),
                model=model_name, model_args={}, solver="budgeted_pvr_harness",
                solver_args=grp_rows[0]["solver_args"],
                config=EvalConfig(epochs=max(x["epoch"] for x in grp_rows)),
            ),
            samples=samples,
            results=EvalResults(total_samples=len(samples), completed_samples=len(samples)),
        )
        write_eval_log(eval_log, location=str(log_file), format="eval")

    return True


def _write_fallback_csvs(all_rows: list[dict[str, Any]], work_dir: Path) -> Path:
    csv_path = work_dir / "synthetic_samples.csv"
    fieldnames = [
        "stage", "model", "task_name", "config_id", "task_id", "epoch", "difficulty_tier",
        "passed", "total_cost_usd", "retry_count", "verified_submit",
        "input_full_tokens", "cache_write_tokens", "cache_read_tokens",
        "output_tokens", "reasoning_tokens", "cache_hit_rate",
        "llm_time_sec", "sandbox_tool_time_sec", "early_stopped", "escalated", "failure_label",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_rows:
            if r["passed"]:
                flabel = "NONE"
            elif r["limit_hit"] or (r["exhausted_attempt_steps"] and not r["early_stop_reason"]):
                flabel = "BUDGET_EXHAUSTED"
            elif r["sample_error"] or (r["tool_errors"] >= 4 and r["edit_count"] == 0):
                flabel = "ENV_TOOL_ERROR"
            elif r["edit_count"] > 0 and r["last_test_seq"] < r["last_edit_seq"]:
                flabel = "UNVERIFIED_SUBMIT"
            elif r["functional_pass"] and r["diagnosis_match"] and not r["perf_or_numeric_pass"]:
                flabel = "REGRESSION_INTRODUCED"
            else:
                flabel = "WRONG_DIAGNOSIS"

            tot_p = r["input_tokens"] + r["input_tokens_cache_write"] + r["input_tokens_cache_read"]
            writer.writerow({
                "stage": r["stage"], "model": r["model"], "task_name": r["task_name"],
                "config_id": r["config_id"], "task_id": r["task_id"], "epoch": r["epoch"],
                "difficulty_tier": r["tier"], "passed": r["passed"],
                "total_cost_usd": round(r["cost_usd"], 6), "retry_count": r["retry_count"],
                "verified_submit": r["verified_submit"], "input_full_tokens": r["input_tokens"],
                "cache_write_tokens": r["input_tokens_cache_write"],
                "cache_read_tokens": r["input_tokens_cache_read"],
                "output_tokens": r["output_tokens"], "reasoning_tokens": r["reasoning_tokens"],
                "cache_hit_rate": round(r["input_tokens_cache_read"] / max(tot_p, 1), 4),
                "llm_time_sec": r["llm_time_sec"], "sandbox_tool_time_sec": r["sandbox_time_sec"],
                "early_stopped": int(r["early_stop_reason"] is not None),
                "escalated": int(any(s.get("action") == "ESCALATE_DEEP" for s in r["budget_trace"])),
                "failure_label": flabel,
            })
    return csv_path


def _run_script(cmd: list[str], env: dict[str, str], label: str) -> subprocess.CompletedProcess[str]:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=180)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise AssertionError(
            f"[{label}] failed (exit {proc.returncode}) in {dt:.2f}s.\n"
            f"CMD: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    print(f"[PASS] {label} ({dt:.2f}s)")
    return proc


def _assert_png_valid(png_path: Path, min_w: int = 600, min_h: int = 350) -> None:
    assert png_path.is_file(), f"Missing PNG chart: {png_path}"
    assert png_path.stat().st_size > 15_000, f"PNG chart looks unexpectedly small: {png_path}"
    arr = mpimg.imread(str(png_path))
    assert arr.ndim == 3 and arr.shape[0] >= min_h and arr.shape[1] >= min_w, (
        f"Unexpected image shape {arr.shape} for {png_path}"
    )
    rgb = arr[..., :3]
    non_white = np.mean(np.any(rgb < 0.98, axis=-1))
    assert non_white > 0.03, f"Image {png_path} appears nearly blank (non_white={non_white:.4f})"


def _assert_pdf_valid(pdf_path: Path) -> None:
    assert pdf_path.is_file(), f"Missing PDF chart: {pdf_path}"
    header = pdf_path.read_bytes()[:5]
    assert header == b"%PDF-", f"Invalid PDF header {header!r} in {pdf_path}"


def verify_pipeline_outputs(
    work_dir: Path, used_eval_logs: bool, epochs: int
) -> dict[str, Any]:
    if used_eval_logs:
        w2_csv = work_dir / "out_week2" / "sample_metrics.csv"
        w2_traj = work_dir / "out_week2" / "trajectories.jsonl"
        assert w2_csv.is_file() and w2_traj.is_file(), "Missing Week 2 outputs"
        with w2_csv.open("r", encoding="utf-8") as f:
            w2_rows = list(csv.DictReader(f))
        expected_w2_n = 3 * len(TASK_SPECS) * epochs
        assert len(w2_rows) == expected_w2_n, f"Week 2 row count {len(w2_rows)} != {expected_w2_n}"
        traj_lines = [ln for ln in w2_traj.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(traj_lines) == expected_w2_n, f"Trajectory line count {len(traj_lines)} != {expected_w2_n}"

    w4_dir = work_dir / "out_week4"
    sum_csv = w4_dir / "week4_config_summary.csv"
    pair_csv = w4_dir / "week4_paired_tests.csv"
    npz_file = w4_dir / "week4_bootstrap_draws.npz"
    assert sum_csv.is_file() and pair_csv.is_file() and npz_file.is_file(), "Missing Week 4 statistical files"

    with sum_csv.open("r", encoding="utf-8") as f:
        sum_rows = list(csv.DictReader(f))
    expected_cfgs = len(CONFIG_PROFILES)
    assert len(sum_rows) == expected_cfgs, f"Expected {expected_cfgs} config rows, got {len(sum_rows)}"

    pareto_prob_sum = 0.0
    for r in sum_rows:
        p_hat = float(r["pass_at_1"])
        p_lo = float(r["pass_ci_low"])
        p_hi = float(r["pass_ci_high"])
        assert 0.0 <= p_lo <= p_hat <= p_hi <= 1.0, f"Invalid Pass@1 CI ordering in row: {r}"

        c_hat = float(r["mean_cost_usd"])
        c_lo = float(r["cost_ci_low"])
        c_hi = float(r["cost_ci_high"])
        assert 0.0 <= c_lo <= c_hat <= c_hi, f"Invalid Cost CI ordering in row: {r}"

        var_sum = float(r["task_var_share"]) + float(r["seed_var_share"])
        assert abs(var_sum - 1.0) <= 1e-3, f"Variance shares do not sum to 1.0: {r}"
        pareto_prob_sum += float(r["pareto_prob"])

    assert pareto_prob_sum >= 0.99, f"Expected total Pareto probability >= 0.99, got {pareto_prob_sum}"

    with pair_csv.open("r", encoding="utf-8") as f:
        pair_rows = list(csv.DictReader(f))
    assert len(pair_rows) == expected_cfgs * (expected_cfgs - 1) // 2
    for pr in pair_rows:
        assert 0.0 <= float(pr["mcnemar_mid_p"]) <= 1.0
        assert 0.0 <= float(pr["perm_pass_p_holm"]) <= 1.0

    draws = np.load(npz_file, allow_pickle=True)
    assert draws["boot_pass"].shape[0] == expected_cfgs
    assert draws["boot_cost"].shape == draws["boot_pass"].shape

    pareto_prefix = w4_dir / "week4_pareto_and_paired"
    _assert_png_valid(Path(f"{pareto_prefix}.png"), min_w=900, min_h=500)
    _assert_pdf_valid(Path(f"{pareto_prefix}.pdf"))

    tr_dir = work_dir / "out_transitions"
    tr_sum_csv = tr_dir / "failure_distribution_summary.csv"
    tr_mat_csv = tr_dir / "failure_transition_matrices.csv"
    tr_md = tr_dir / "failure_migration_report.md"
    tr_fig_prefix = tr_dir / "failure_transitions_overview"

    assert tr_sum_csv.is_file() and tr_mat_csv.is_file() and tr_md.is_file(), "Missing transition outputs"
    with tr_sum_csv.open("r", encoding="utf-8") as f:
        tr_rows = list(csv.DictReader(f))
    assert len(tr_rows) == expected_cfgs
    for tr in tr_rows:
        pct_sum = (
            float(tr["pct_PASSED"])
            + float(tr["pct_UNVERIFIED_SUBMIT"])
            + float(tr["pct_REGRESSION_INTRODUCED"])
            + float(tr["pct_WRONG_DIAGNOSIS"])
            + float(tr["pct_ENV_TOOL_ERROR"])
            + float(tr["pct_BUDGET_EXHAUSTED"])
        )
        assert abs(pct_sum - 100.0) <= 0.25, f"Outcome percentages sum to {pct_sum}% != 100% for {tr['config_id']}"

    _assert_png_valid(Path(f"{tr_fig_prefix}.png"), min_w=900, min_h=600)
    _assert_pdf_valid(Path(f"{tr_fig_prefix}.pdf"))

    return {
        "configs_evaluated": expected_cfgs,
        "tasks_per_config": len(TASK_SPECS),
        "epochs_per_task": epochs,
        "used_eval_logs": used_eval_logs,
        "paired_comparisons_tested": len(pair_rows),
        "verified_artifacts": [
            str(sum_csv), str(pair_csv), f"{pareto_prefix}.png", f"{pareto_prefix}.pdf",
            str(tr_sum_csv), str(tr_mat_csv), str(tr_md), f"{tr_fig_prefix}.png", f"{tr_fig_prefix}.pdf",
        ],
    }


def run_self_test(work_dir: Path, epochs: int = 3, n_boot: int = 1000) -> dict[str, Any]:
    rng = np.random.default_rng(MASTER_SEED)
    all_rows: list[dict[str, Any]] = []
    for prof in CONFIG_PROFILES:
        all_rows.extend(_generate_synthetic_samples(rng, prof, epochs=epochs))

    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "MPLBACKEND": "Agg"}
    log_root = work_dir / "logs"
    used_eval_logs = _write_inspect_eval_logs(all_rows, log_root)

    if used_eval_logs:
        print(f"[INFO] Generated synthetic Inspect AI .eval logs under {log_root}")
        _run_script(
            [sys.executable, str(SCRIPTS_DIR / "analyze_week2.py"), "--log-dir", str(log_root / "week2"), "--out-dir", str(work_dir / "out_week2")],
            env=env, label="Week 2 Log & Cost Analyzer",
        )
        _run_script(
            [sys.executable, str(SCRIPTS_DIR / "analyze_week3_paired.py"), "--log-dir", str(log_root / "week3")],
            env=env, label="Week 3 Paired Efficiency Audit",
        )
        _run_script(
            [
                sys.executable, str(SCRIPTS_DIR / "analyze_week4_stats.py"),
                "--log-dir", str(log_root), "--out-dir", str(work_dir / "out_week4"),
                "--n-boot", str(n_boot), "--consistency-k", str(min(3, epochs)), "--bootstrap-stages", "2",
            ],
            env=env, label="Week 4 Stratified Bootstrap & Paired Tests",
        )
        _run_script(
            [
                sys.executable, str(SCRIPTS_DIR / "analyze_failure_transitions.py"),
                "--log-dirs", str(log_root / "week2"), str(log_root / "week3"),
                "--pairing-mode", "task_expected", "--out-dir", str(work_dir / "out_transitions"),
            ],
            env=env, label="Week 2-4 Failure Rise/Fall & Transition Matrix",
        )
    else:
        csv_path = _write_fallback_csvs(all_rows, work_dir)
        print(f"[INFO] inspect_ai not installed; generated CSV fallback at {csv_path}")
        _run_script(
            [
                sys.executable, str(SCRIPTS_DIR / "analyze_week4_stats.py"),
                "--csv", str(csv_path), "--out-dir", str(work_dir / "out_week4"),
                "--n-boot", str(n_boot), "--consistency-k", str(min(3, epochs)), "--bootstrap-stages", "2",
            ],
            env=env, label="Week 4 Stratified Bootstrap & Paired Tests (CSV)",
        )
        _run_script(
            [
                sys.executable, str(SCRIPTS_DIR / "analyze_failure_transitions.py"),
                "--csvs", str(csv_path), "--pairing-mode", "task_expected", "--out-dir", str(work_dir / "out_transitions"),
            ],
            env=env, label="Week 2-4 Failure Rise/Fall & Transition Matrix (CSV)",
        )

    _run_script(
        [
            sys.executable, str(SCRIPTS_DIR / "plot_week4_pareto.py"),
            "--in-dir", str(work_dir / "out_week4"),
            "--out-prefix", str(work_dir / "out_week4" / "week4_pareto_and_paired"),
        ],
        env=env, label="Week 4 Pareto Frontier & Paired Forest Plot",
    )

    summary = verify_pipeline_outputs(work_dir, used_eval_logs=used_eval_logs, epochs=epochs)
    print("\n### Pipeline Self-Test Summary\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Zero-API-cost end-to-end self-test for Week 2-4 ML Systems Benchmark analysis scripts"
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.out_dir is not None:
        if args.out_dir.exists():
            shutil.rmtree(args.out_dir)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        run_self_test(args.out_dir, epochs=args.epochs, n_boot=args.n_boot)
    else:
        with tempfile.TemporaryDirectory(prefix="ml_sys_pipe_selftest_") as tmp:
            run_self_test(Path(tmp), epochs=args.epochs, n_boot=args.n_boot)


if __name__ == "__main__":
    main()
