#!/usr/bin/env python3
"""Week 4 uncertainty engine: synchronized 2-stage stratified BCa bootstrap, variance decomposition, exact McNemar & sign-flip permutation."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np

STD_NORM = NormalDist(0.0, 1.0)

FALLBACK_PRICING: dict[str, dict[str, float]] = {
    "claude-haiku-4-5": {"in": 1.00, "cache_write": 1.25, "cache_read": 0.10, "out": 5.00},
    "claude-sonnet-4-5": {"in": 3.00, "cache_write": 3.75, "cache_read": 0.30, "out": 15.00},
    "claude-opus-4-5": {"in": 15.00, "cache_write": 18.75, "cache_read": 1.50, "out": 75.00},
    "gpt-5": {"in": 1.25, "cache_write": 1.25, "cache_read": 0.125, "out": 10.00},
    "default": {"in": 2.50, "cache_write": 2.50, "cache_read": 0.25, "out": 10.00},
}


@dataclass
class TaskClusterSummary:
    task_id: str
    stratum: str
    passes: np.ndarray
    costs: np.ndarray


def _fallback_usage_cost(usage: Any, model_name: str) -> float:
    lowered = model_name.lower()
    prices = FALLBACK_PRICING["default"]
    for key, table in FALLBACK_PRICING.items():
        if key != "default" and key in lowered:
            prices = table
            break
    in_full = int(getattr(usage, "input_tokens", 0) or 0)
    cache_w = int(getattr(usage, "input_tokens_cache_write", 0) or 0)
    cache_r = int(getattr(usage, "input_tokens_cache_read", 0) or 0)
    out_tok = int(getattr(usage, "output_tokens", 0) or 0)
    return (
        in_full * prices["in"]
        + cache_w * prices["cache_write"]
        + cache_r * prices["cache_read"]
        + out_tok * prices["out"]
    ) / 1_000_000.0


def _resolve_config_label(
    model_name: str, task_name: str, solver_args: dict[str, Any], store_data: dict[str, Any]
) -> str:
    short_model = model_name.split("/")[-1]
    if "__" in task_name:
        variant = task_name.split("__")[-1]
        return f"{short_model} | {variant}"

    cfg = store_data.get("harness_config") or solver_args
    if "budget_policy" in cfg:
        return f"{short_model} | {cfg['budget_policy']}"
    plan_on = bool(cfg.get("enable_plan", False))
    verify_on = bool(cfg.get("enable_verify", False))
    if plan_on and verify_on:
        return f"{short_model} | H2_Full_PVR"
    if plan_on:
        return f"{short_model} | H1_Plan_Only"
    return f"{short_model} | H0_Baseline"


def load_runs_from_eval_logs(log_dir: Path) -> list[dict[str, Any]]:
    from inspect_ai.log import list_eval_logs, read_eval_log, read_eval_log_samples

    try:
        from scripts.analyze_week2 import compute_usage_cost, is_sample_passed
    except ImportError:
        compute_usage_cost = None

        def is_sample_passed(score_obj: Any) -> bool:
            if score_obj is None:
                return False
            val = score_obj.value
            if isinstance(val, (int, float)):
                return float(val) >= 1.0
            return str(val).upper() in {"C", "CORRECT", "1", "1.0", "TRUE"}

    records: list[dict[str, Any]] = []
    for info in list_eval_logs(str(log_dir)):
        header = read_eval_log(info.name, header_only=True)
        model_name = header.eval.model
        task_name = header.eval.task or ""
        solver_args = header.eval.solver_args or {}

        for sample in read_eval_log_samples(info.name):
            store_data = sample.store or {}
            meta = sample.metadata or {}
            config_id = _resolve_config_label(model_name, task_name, solver_args, store_data)

            score_obj = next(iter((sample.scores or {}).values()), None)
            passed = int(is_sample_passed(score_obj))

            cost_usd = 0.0
            for m_name, usage in (sample.model_usage or {}).items():
                if compute_usage_cost is not None:
                    cost_usd += float(compute_usage_cost(usage, m_name)["cost_usd"])
                else:
                    cost_usd += _fallback_usage_cost(usage, m_name)

            records.append({
                "config_id": config_id,
                "task_id": str(sample.id),
                "epoch": int(sample.epoch or 1),
                "stratum": str(meta.get("difficulty_tier", "all")),
                "passed": float(passed),
                "cost_usd": float(cost_usd),
            })
    return records


def load_runs_from_csv(csv_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if "config_id" in row:
                cfg = row["config_id"]
            else:
                m = row.get("model", "model").split("/")[-1]
                v = row.get("policy") or row.get("harness") or "default"
                cfg = f"{m} | {v}"
            records.append({
                "config_id": cfg,
                "task_id": str(row["task_id"]),
                "epoch": int(row.get("epoch", 1)),
                "stratum": str(row.get("difficulty_tier") or row.get("stratum") or "all"),
                "passed": float(row["passed"]),
                "cost_usd": float(row.get("total_cost_usd") or row.get("cost_usd") or 0.0),
            })
    return records


def build_aligned_clusters(
    records: list[dict[str, Any]],
) -> tuple[list[str], list[str], dict[str, str], dict[str, list[TaskClusterSummary]]]:
    grouped: dict[str, dict[str, list[tuple[int, float, float, str]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    task_strata: dict[str, str] = {}

    for r in records:
        tid = r["task_id"]
        task_strata[tid] = r["stratum"]
        grouped[r["config_id"]][tid].append((r["epoch"], r["passed"], r["cost_usd"], r["stratum"]))

    configs = sorted(grouped.keys())
    if not configs:
        raise ValueError("No configuration records found.")

    common_tasks = set(grouped[configs[0]].keys())
    for c in configs[1:]:
        common_tasks &= set(grouped[c].keys())
    aligned_tasks = sorted(common_tasks)
    if not aligned_tasks:
        raise ValueError("Configurations have zero overlapping task_ids for paired analysis.")

    clusters: dict[str, list[TaskClusterSummary]] = {}
    for c in configs:
        c_list: list[TaskClusterSummary] = []
        for tid in aligned_tasks:
            runs = sorted(grouped[c][tid], key=lambda x: x[0])
            passes = np.array([x[1] for x in runs], dtype=np.float64)
            costs = np.array([x[2] for x in runs], dtype=np.float64)
            c_list.append(
                TaskClusterSummary(
                    task_id=tid,
                    stratum=task_strata[tid],
                    passes=passes,
                    costs=costs,
                )
            )
        clusters[c] = c_list

    return configs, aligned_tasks, task_strata, clusters


def unbiased_pass_power_k(passes: np.ndarray, k: int) -> float:
    n_runs = len(passes)
    s = int(round(float(passes.sum())))
    if n_runs >= k:
        return math.comb(s, k) / math.comb(n_runs, k) if s >= k else 0.0
    p_hat = float(passes.mean()) if n_runs > 0 else 0.0
    return p_hat**k


def decompose_variance_components(clusters: list[TaskClusterSummary]) -> dict[str, float]:
    n_tasks = len(clusters)
    task_means = np.array([c.passes.mean() for c in clusters], dtype=np.float64)
    total_mean_var = float(np.var(task_means, ddof=1) / n_tasks) if n_tasks > 1 else 0.0

    seed_mean_var_terms: list[float] = []
    for c in clusters:
        k_i = len(c.passes)
        p_i = float(c.passes.mean())
        if k_i > 1:
            seed_mean_var_terms.append(p_i * (1.0 - p_i) / (k_i - 1))
        else:
            seed_mean_var_terms.append(0.0)

    v_seed = float(np.sum(seed_mean_var_terms) / (n_tasks**2))
    v_total = max(total_mean_var, v_seed)
    seed_share = (v_seed / v_total) if v_total > 1e-15 else 0.0

    return {
        "se_analytical": math.sqrt(v_total),
        "task_var_share": 1.0 - seed_share,
        "seed_var_share": seed_share,
    }


def bca_ci(
    point_est: float,
    boot_draws: np.ndarray,
    jackknife_vals: np.ndarray,
    alpha: float = 0.05,
) -> tuple[float, float]:
    finite_boot = boot_draws[np.isfinite(boot_draws)]
    if len(finite_boot) == 0:
        return (float("inf"), float("inf"))

    low_pct = float(np.quantile(boot_draws, alpha / 2.0))
    high_pct = float(np.quantile(boot_draws, 1.0 - alpha / 2.0))

    if (
        not np.isfinite(point_est)
        or not np.all(np.isfinite(jackknife_vals))
        or np.std(finite_boot) < 1e-12
    ):
        return (low_pct, high_pct)

    prop_less = float(np.mean(boot_draws < point_est))
    prop_eq = float(np.mean(boot_draws == point_est))
    prop = prop_less + 0.5 * prop_eq
    if prop <= 1e-4 or prop >= 1.0 - 1e-4:
        return (low_pct, high_pct)

    z0 = STD_NORM.inv_cdf(prop)
    jk_mean = float(np.mean(jackknife_vals))
    diffs = jk_mean - jackknife_vals
    denom = float(np.sum(diffs**2) ** 1.5)
    acc = float(np.sum(diffs**3) / (6.0 * denom)) if denom > 1e-15 else 0.0

    def _adj_quantile(z_alpha: float) -> float:
        num = z0 + z_alpha
        den = 1.0 - acc * num
        if abs(den) < 1e-9:
            return 0.5
        q = STD_NORM.cdf(z0 + num / den)
        b_len = len(boot_draws)
        return min(max(q, 1.0 / (b_len + 1)), b_len / (b_len + 1))

    q_low = _adj_quantile(STD_NORM.inv_cdf(alpha / 2.0))
    q_high = _adj_quantile(STD_NORM.inv_cdf(1.0 - alpha / 2.0))
    if q_low > q_high:
        q_low, q_high = q_high, q_low
    return (float(np.quantile(boot_draws, q_low)), float(np.quantile(boot_draws, q_high)))


def synchronized_stratified_bootstrap(
    configs: list[str],
    aligned_tasks: list[str],
    task_strata: dict[str, str],
    clusters: dict[str, list[TaskClusterSummary]],
    n_boot: int = 10_000,
    consistency_k: int = 3,
    stages: int = 2,
    seed: int = 2026,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_cfg = len(configs)
    n_tasks = len(aligned_tasks)

    strata_to_indices: dict[str, list[int]] = defaultdict(list)
    for idx, tid in enumerate(aligned_tasks):
        strata_to_indices[task_strata[tid]].append(idx)

    sampled_blocks: list[np.ndarray] = []
    for s_name in sorted(strata_to_indices.keys()):
        s_idx = np.array(strata_to_indices[s_name], dtype=np.int64)
        block = rng.choice(s_idx, size=(n_boot, len(s_idx)), replace=True)
        sampled_blocks.append(block)
    sampled_tasks = np.concatenate(sampled_blocks, axis=1)

    boot_pass = np.zeros((n_cfg, n_boot), dtype=np.float64)
    boot_cost = np.zeros((n_cfg, n_boot), dtype=np.float64)
    boot_cps = np.zeros((n_cfg, n_boot), dtype=np.float64)
    boot_pass_k = np.zeros((n_cfg, n_boot), dtype=np.float64)

    for g_idx, cfg in enumerate(configs):
        cfg_clusters = clusters[cfg]
        task_mvue_pk = np.array(
            [unbiased_pass_power_k(c.passes, consistency_k) for c in cfg_clusters],
            dtype=np.float64,
        )
        boot_pass_k[g_idx] = task_mvue_pk[sampled_tasks].mean(axis=1)

        if stages == 1:
            t_pass = np.array([c.passes.mean() for c in cfg_clusters], dtype=np.float64)
            t_cost = np.array([c.costs.mean() for c in cfg_clusters], dtype=np.float64)
            boot_pass[g_idx] = t_pass[sampled_tasks].mean(axis=1)
            boot_cost[g_idx] = t_cost[sampled_tasks].mean(axis=1)
        else:
            stage2_p = np.empty((n_boot, n_tasks), dtype=np.float64)
            stage2_c = np.empty((n_boot, n_tasks), dtype=np.float64)
            for t_idx, cl in enumerate(cfg_clusters):
                mask = sampled_tasks == t_idx
                cnt = int(np.count_nonzero(mask))
                if cnt == 0:
                    continue
                k_i = len(cl.passes)
                draw_idx = rng.integers(0, k_i, size=(cnt, k_i))
                stage2_p[mask] = cl.passes[draw_idx].mean(axis=1)
                stage2_c[mask] = cl.costs[draw_idx].mean(axis=1)

            boot_pass[g_idx] = stage2_p.mean(axis=1)
            boot_cost[g_idx] = stage2_c.mean(axis=1)

        with np.errstate(divide="ignore", invalid="ignore"):
            boot_cps[g_idx] = np.where(
                boot_pass[g_idx] > 0.0, boot_cost[g_idx] / boot_pass[g_idx], np.inf
            )

    return {
        "sampled_tasks": sampled_tasks,
        "boot_pass": boot_pass,
        "boot_cost": boot_cost,
        "boot_cps": boot_cps,
        "boot_pass_k": boot_pass_k,
    }


def compute_pareto_membership(
    boot_pass: np.ndarray, boot_cost: np.ndarray
) -> np.ndarray:
    g_cnt = boot_pass.shape[0]
    c_le = boot_cost[:, None, :] <= (boot_cost[None, :, :] + 1e-12)
    p_ge = boot_pass[:, None, :] >= (boot_pass[None, :, :] - 1e-12)
    strict = (boot_cost[:, None, :] < (boot_cost[None, :, :] - 1e-12)) | (
        boot_pass[:, None, :] > (boot_pass[None, :, :] + 1e-12)
    )
    dom = c_le & p_ge & strict
    diag = np.arange(g_cnt)
    dom[diag, diag, :] = False
    is_pareto = ~np.any(dom, axis=0)
    return is_pareto.mean(axis=1)


def exact_and_midp_mcnemar(b_wins: int, c_wins: int) -> tuple[float, float]:
    n_disc = b_wins + c_wins
    if n_disc == 0:
        return (1.0, 1.0)
    m = min(b_wins, c_wins)
    denom = 2.0**n_disc
    prob_less = sum(math.comb(n_disc, j) for j in range(m)) / denom
    prob_eq = math.comb(n_disc, m) / denom

    p_exact = min(1.0, 2.0 * (prob_less + prob_eq))
    p_mid = min(1.0, 2.0 * (prob_less + 0.5 * prob_eq))
    return (p_exact, p_mid)


def exact_sign_flip_permutation_pvalue(
    diffs: np.ndarray, max_exact_n: int = 20, mc_draws: int = 50_000, seed: int = 2026
) -> float:
    nz = diffs[np.abs(diffs) > 1e-12]
    m = len(nz)
    if m == 0:
        return 1.0

    obs_abs_sum = abs(float(np.sum(nz)))
    if m <= max_exact_n:
        states = np.arange(1 << m, dtype=np.uint32)[:, None]
        bits = (states >> np.arange(m, dtype=np.uint32)) & 1
        signs = np.where(bits == 1, 1.0, -1.0)
        perm_sums = signs @ nz
        extreme = np.count_nonzero(np.abs(perm_sums) >= obs_abs_sum - 1e-12)
        return float(extreme / (1 << m))

    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(mc_draws, m))
    perm_sums = signs @ nz
    extreme = np.count_nonzero(np.abs(perm_sums) >= obs_abs_sum - 1e-12)
    return float((extreme + 1) / (mc_draws + 1))


def holm_bonferroni_adjust(p_values: list[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        scaled = (m - rank) * p_values[orig_idx]
        running_max = max(running_max, scaled)
        adjusted[orig_idx] = min(1.0, running_max)
    return adjusted


def run_week4_analysis(
    records: list[dict[str, Any]],
    out_dir: Path,
    n_boot: int = 10_000,
    consistency_k: int = 3,
    stages: int = 2,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    configs, aligned_tasks, task_strata, clusters = build_aligned_clusters(records)
    n_tasks = len(aligned_tasks)

    boot = synchronized_stratified_bootstrap(
        configs=configs,
        aligned_tasks=aligned_tasks,
        task_strata=task_strata,
        clusters=clusters,
        n_boot=n_boot,
        consistency_k=consistency_k,
        stages=stages,
    )
    pareto_probs = compute_pareto_membership(boot["boot_pass"], boot["boot_cost"])

    summary_rows: list[dict[str, Any]] = []
    obs_pass_vec = np.zeros(len(configs), dtype=np.float64)
    obs_cost_vec = np.zeros(len(configs), dtype=np.float64)

    for g_idx, cfg in enumerate(configs):
        c_list = clusters[cfg]
        t_pass = np.array([c.passes.mean() for c in c_list], dtype=np.float64)
        t_cost = np.array([c.costs.mean() for c in c_list], dtype=np.float64)
        t_pk = np.array(
            [unbiased_pass_power_k(c.passes, consistency_k) for c in c_list], dtype=np.float64
        )
        avg_seeds = float(np.mean([len(c.passes) for c in c_list]))

        p_hat = float(t_pass.mean())
        c_hat = float(t_cost.mean())
        pk_hat = float(t_pk.mean())
        cps_hat = (c_hat / p_hat) if p_hat > 0 else float("inf")
        obs_pass_vec[g_idx] = p_hat
        obs_cost_vec[g_idx] = c_hat

        jk_pass = np.array([(t_pass.sum() - t_pass[i]) / max(n_tasks - 1, 1) for i in range(n_tasks)])
        jk_cost = np.array([(t_cost.sum() - t_cost[i]) / max(n_tasks - 1, 1) for i in range(n_tasks)])
        jk_pk = np.array([(t_pk.sum() - t_pk[i]) / max(n_tasks - 1, 1) for i in range(n_tasks)])
        with np.errstate(divide="ignore", invalid="ignore"):
            jk_cps = np.where(jk_pass > 0, jk_cost / jk_pass, np.inf)

        p_lo, p_hi = bca_ci(p_hat, boot["boot_pass"][g_idx], jk_pass)
        c_lo, c_hi = bca_ci(c_hat, boot["boot_cost"][g_idx], jk_cost)
        pk_lo, pk_hi = bca_ci(pk_hat, boot["boot_pass_k"][g_idx], jk_pk)
        cps_lo, cps_hi = bca_ci(cps_hat, boot["boot_cps"][g_idx], jk_cps)
        var_comp = decompose_variance_components(c_list)

        summary_rows.append({
            "config_id": cfg,
            "n_tasks": n_tasks,
            "avg_seeds_per_task": round(avg_seeds, 2),
            "pass_at_1": round(p_hat, 4),
            "pass_ci_low": round(p_lo, 4),
            "pass_ci_high": round(p_hi, 4),
            f"pass_pow_{consistency_k}": round(pk_hat, 4),
            "pk_ci_low": round(pk_lo, 4),
            "pk_ci_high": round(pk_hi, 4),
            "mean_cost_usd": round(c_hat, 6),
            "cost_ci_low": round(c_lo, 6),
            "cost_ci_high": round(c_hi, 6),
            "cps_usd": round(cps_hat, 6) if np.isfinite(cps_hat) else "INF",
            "cps_ci_low": round(cps_lo, 6) if np.isfinite(cps_lo) else "INF",
            "cps_ci_high": round(cps_hi, 6) if np.isfinite(cps_hi) else "INF",
            "task_var_share": round(var_comp["task_var_share"], 4),
            "seed_var_share": round(var_comp["seed_var_share"], 4),
            "pareto_prob": round(float(pareto_probs[g_idx]), 4),
        })

    emp_pareto = compute_pareto_membership(obs_pass_vec[:, None], obs_cost_vec[:, None])
    for idx, row in enumerate(summary_rows):
        row["is_empirical_pareto"] = int(emp_pareto[idx] >= 0.5)

    paired_rows: list[dict[str, Any]] = []
    raw_perm_pvals: list[float] = []

    for i in range(len(configs)):
        for j in range(i + 1, len(configs)):
            cfg_a, cfg_b = configs[i], configs[j]
            pass_a = np.array([c.passes.mean() for c in clusters[cfg_a]], dtype=np.float64)
            pass_b = np.array([c.passes.mean() for c in clusters[cfg_b]], dtype=np.float64)
            cost_a = np.array([c.costs.mean() for c in clusters[cfg_a]], dtype=np.float64)
            cost_b = np.array([c.costs.mean() for c in clusters[cfg_b]], dtype=np.float64)

            maj_a = pass_a >= 0.5
            maj_b = pass_b >= 0.5
            b_only = int(np.sum((~maj_a) & maj_b))
            a_only = int(np.sum(maj_a & (~maj_b)))
            p_mcnemar_exact, p_mcnemar_midp = exact_and_midp_mcnemar(b_only, a_only)

            diff_pass = pass_b - pass_a
            diff_cost = cost_b - cost_a
            p_perm_pass = exact_sign_flip_permutation_pvalue(diff_pass)
            p_perm_cost = exact_sign_flip_permutation_pvalue(diff_cost)
            raw_perm_pvals.append(p_perm_pass)

            boot_dp = boot["boot_pass"][j] - boot["boot_pass"][i]
            boot_dc = boot["boot_cost"][j] - boot["boot_cost"][i]
            jk_dp = np.array([(diff_pass.sum() - diff_pass[t]) / max(n_tasks - 1, 1) for t in range(n_tasks)])
            jk_dc = np.array([(diff_cost.sum() - diff_cost[t]) / max(n_tasks - 1, 1) for t in range(n_tasks)])

            dp_hat = float(diff_pass.mean())
            dc_hat = float(diff_cost.mean())
            dp_lo, dp_hi = bca_ci(dp_hat, boot_dp, jk_dp)
            dc_lo, dc_hi = bca_ci(dc_hat, boot_dc, jk_dc)

            paired_rows.append({
                "config_a": cfg_a,
                "config_b": cfg_b,
                "delta_pass_b_minus_a": round(dp_hat, 4),
                "delta_pass_ci_low": round(dp_lo, 4),
                "delta_pass_ci_high": round(dp_hi, 4),
                "maj_b_wins": b_only,
                "maj_a_wins": a_only,
                "mcnemar_exact_p": round(p_mcnemar_exact, 4),
                "mcnemar_mid_p": round(p_mcnemar_midp, 4),
                "perm_pass_p_raw": round(p_perm_pass, 4),
                "delta_cost_usd": round(dc_hat, 6),
                "delta_cost_ci_low": round(dc_lo, 6),
                "delta_cost_ci_high": round(dc_hi, 6),
                "perm_cost_p_raw": round(p_perm_cost, 4),
            })

    holm_pvals = holm_bonferroni_adjust(raw_perm_pvals)
    for row, adj_p in zip(paired_rows, holm_pvals):
        row["perm_pass_p_holm"] = round(adj_p, 4)

    summary_csv = out_dir / "week4_config_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    paired_csv = out_dir / "week4_paired_tests.csv"
    if paired_rows:
        with paired_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(paired_rows[0].keys()))
            writer.writeheader()
            writer.writerows(paired_rows)

    np.savez_compressed(
        out_dir / "week4_bootstrap_draws.npz",
        configs=np.array(configs),
        boot_pass=boot["boot_pass"],
        boot_cost=boot["boot_cost"],
        pareto_probs=pareto_probs,
    )

    _print_markdown_tables(summary_rows, paired_rows, consistency_k)


def _print_markdown_tables(
    summary_rows: list[dict[str, Any]],
    paired_rows: list[dict[str, Any]],
    k: int,
) -> None:
    print("\n### 1. Week 4 Configuration Uncertainty & Variance Decomposition\n")
    print(
        f"| Config | Pass@1 (95% BCa CI) | Pass^{k} Reliability | Avg Cost $ (95% CI) | "
        "CPS ($/Solved) | Seed Var % | P(Pareto) |"
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in summary_rows:
        p_str = f"{r['pass_at_1']*100:.1f}% [{r['pass_ci_low']*100:.1f}, {r['pass_ci_high']*100:.1f}]"
        pk_val = r[f"pass_pow_{k}"]
        pk_str = f"{pk_val*100:.1f}% [{r['pk_ci_low']*100:.1f}, {r['pk_ci_high']*100:.1f}]"
        c_str = f"${r['mean_cost_usd']:.3f} [{r['cost_ci_low']:.3f}, {r['cost_ci_high']:.3f}]"
        cps_str = f"${r['cps_usd']:.3f}" if isinstance(r["cps_usd"], float) else "INF"
        mark = " *" if r["is_empirical_pareto"] else ""
        print(
            f"| {r['config_id']}{mark} | {p_str} | {pk_str} | {c_str} | "
            f"{cps_str} | {r['seed_var_share']*100:.1f}% | {r['pareto_prob']*100:.1f}% |"
        )

    if paired_rows:
        print("\n### 2. Task-Paired Hypothesis Tests (B minus A)\n")
        print(
            "| Comparison (B vs A) | dPass@1 (95% Paired CI) | Maj Wins (B+/A+) | "
            "McNemar Mid-p | Sign-Flip p (Holm) | dCost / Task |"
        )
        print("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for r in paired_rows:
            dp = (
                f"{r['delta_pass_b_minus_a']*100:+.1f}% "
                f"[{r['delta_pass_ci_low']*100:+.1f}, {r['delta_pass_ci_high']*100:+.1f}]"
            )
            dc = f"{r['delta_cost_usd']:+.4f}$"
            print(
                f"| {r['config_b']} vs {r['config_a']} | {dp} | "
                f"{r['maj_b_wins']} / {r['maj_a_wins']} | {r['mcnemar_mid_p']:.4f} | "
                f"{r['perm_pass_p_raw']:.4f} ({r['perm_pass_p_holm']:.4f}) | {dc} |"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Week 4 Uncertainty & Paired Hypothesis Testing")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--log-dir", type=Path)
    group.add_argument("--csv", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("./analysis_week4"))
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--consistency-k", type=int, default=3)
    parser.add_argument("--bootstrap-stages", type=int, choices=[1, 2], default=2)
    args = parser.parse_args()

    raw_records = (
        load_runs_from_eval_logs(args.log_dir) if args.log_dir else load_runs_from_csv(args.csv)
    )
    run_week4_analysis(
        records=raw_records,
        out_dir=args.out_dir,
        n_boot=args.n_boot,
        consistency_k=args.consistency_k,
        stages=args.bootstrap_stages,
    )
