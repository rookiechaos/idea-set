#!/usr/bin/env python3
"""Week 4 technical report renderer: populates TECH_REPORT_TEMPLATE.md from artifacts/ CSVs, cross-tier table, and repro_environment.json."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _read_json_obj(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _to_float(val: Any, default: float | None = None) -> float | None:
    if val is None or str(val).strip() in {"", "INF", "inf", "nan", "NaN", "None"}:
        return default
    try:
        return float(val)
    except (ValueError, TypeError):
        return default


def _to_int(val: Any, default: int = 0) -> int:
    fv = _to_float(val, None)
    return int(round(fv)) if fv is not None else default


def _replace_markdown_table_after_heading(
    md_text: str, heading_pattern: str, new_rows_md: list[str]
) -> tuple[str, bool]:
    if not new_rows_md:
        return md_text, False

    h_match = re.search(heading_pattern, md_text, flags=re.MULTILINE)
    if not h_match:
        return md_text, False

    search_start = h_match.end()
    lines = md_text[search_start:].splitlines(keepends=True)

    tbl_start_idx: int | None = None
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("|"):
            tbl_start_idx = idx
            break
        if re.match(r"^#{1,4}\s+", stripped):
            break

    if tbl_start_idx is None or tbl_start_idx + 1 >= len(lines):
        return md_text, False

    sep_line = lines[tbl_start_idx + 1].strip()
    if not (sep_line.startswith("|") and "---" in sep_line):
        return md_text, False

    data_start_idx = tbl_start_idx + 2
    data_end_idx = data_start_idx
    while data_end_idx < len(lines) and lines[data_end_idx].strip().startswith("|"):
        data_end_idx += 1

    replacement_block = "".join(
        row if row.endswith("\n") else f"{row}\n" for row in new_rows_md
    )
    updated_tail = "".join(lines[:data_start_idx]) + replacement_block + "".join(lines[data_end_idx:])
    return md_text[:search_start] + updated_tail, True


def _insert_cross_tier_section(md_text: str, rows_md: list[str]) -> tuple[str, bool]:
    if not rows_md:
        return md_text, False

    header_block = (
        "\n### 5.4 Cross-Tier Comparison (Tier-1 vs. Tier-2 vs. Tier-3)\n\n"
        "*Auto-populated from `artifacts/by_tier/cross_tier_comparison.{csv,md}`:*\n\n"
        "| Config | Tier (N) | Pass@1 | Total Fail | CPS ($/Solved) | Mean Cost ($) | "
        "UNVERIF | REGRESS | WRONG_DIAG | ENV_ERR | BUDGET_EXH | Top Failures |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |\n"
        + "".join(r if r.endswith("\n") else f"{r}\n" for r in rows_md)
        + "\n"
    )

    anchor = re.search(r"^###\s+5\.3\s+Failure-Mode Rise-and-Fall.*$", md_text, flags=re.MULTILINE)
    if anchor:
        rest = md_text[anchor.end() :]
        next_sec = re.search(r"^(?:###\s+5\.4|##\s+6\b|---)", rest, flags=re.MULTILINE)
        insert_pos = anchor.end() + (next_sec.start() if next_sec else len(rest))
        return md_text[:insert_pos] + header_block + md_text[insert_pos:], True

    sec6 = re.search(r"^##\s+6\b", md_text, flags=re.MULTILINE)
    if sec6:
        return md_text[: sec6.start()] + header_block + "\n" + md_text[sec6.start() :], True

    return md_text + "\n" + header_block, True


def _build_week2_rows(w2_rows: list[dict[str, str]]) -> list[str]:
    if not w2_rows:
        return []

    by_harness: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in w2_rows:
        h = (r.get("harness") or r.get("config_id") or "default").strip()
        by_harness[h].append(r)

    def _h_order(h_name: str) -> tuple[int, str]:
        low = h_name.lower()
        for idx, tok in enumerate(("h0", "baseline", "h1", "plan_only", "h2", "full_pvr")):
            if tok in low:
                return (idx // 2, h_name)
        return (9, h_name)

    out: list[str] = []
    for h in sorted(by_harness.keys(), key=_h_order):
        items = by_harness[h]
        n = len(items)
        pass_pct = sum(_to_float(x.get("passed"), 0.0) or 0.0 for x in items) / n * 100.0
        cache_pct = sum(_to_float(x.get("cache_hit_rate"), 0.0) or 0.0 for x in items) / n * 100.0
        mean_cost = sum(_to_float(x.get("total_cost_usd"), 0.0) or 0.0 for x in items) / n
        plan_c = sum(_to_float(x.get("plan_cost_usd"), 0.0) or 0.0 for x in items) / n
        act_c = sum(_to_float(x.get("act_cost_usd"), 0.0) or 0.0 for x in items) / n
        ver_c = sum(_to_float(x.get("verify_cost_usd"), 0.0) or 0.0 for x in items) / n
        mean_retry = sum(_to_float(x.get("retry_count"), 0.0) or 0.0 for x in items) / n
        llm_t = sum(_to_float(x.get("llm_time_sec"), 0.0) or 0.0 for x in items) / n
        tool_t = sum(_to_float(x.get("sandbox_tool_time_sec"), 0.0) or 0.0 for x in items) / n

        fail_counter: dict[str, int] = defaultdict(int)
        for x in items:
            fl = (x.get("failure_label") or "NONE").strip()
            if fl and fl != "NONE":
                fail_counter[fl] += 1
        top_fail = max(fail_counter.items(), key=lambda kv: kv[1])[0] if fail_counter else "NONE"

        out.append(
            f"| `{h}` | `{n}` | **{pass_pct:.1f}%** | {cache_pct:.1f}% | "
            f"${mean_cost:.4f} | `${plan_c:.4f} / ${act_c:.4f} / ${ver_c:.4f}` | "
            f"{mean_retry:.2f} | {llm_t:.1f}s / {tool_t:.1f}s | `{top_fail}` |"
        )
    return out


def _build_week4_summary_rows(w4_rows: list[dict[str, str]]) -> list[str]:
    if not w4_rows:
        return []

    out: list[str] = []
    for r in w4_rows:
        cfg = (r.get("config_id") or "config").strip()
        is_pareto = _to_int(r.get("is_empirical_pareto"), 0) == 1
        cfg_disp = f"`{cfg}` ★" if is_pareto else f"`{cfg}`"

        p_hat = (_to_float(r.get("pass_at_1"), 0.0) or 0.0) * 100.0
        p_lo = (_to_float(r.get("pass_ci_low"), 0.0) or 0.0) * 100.0
        p_hi = (_to_float(r.get("pass_ci_high"), 0.0) or 0.0) * 100.0

        pk_col = next((k for k in r.keys() if k.startswith("pass_pow_")), None)
        pk_hat = (_to_float(r.get(pk_col), 0.0) or 0.0) * 100.0 if pk_col else 0.0
        pk_lo = (_to_float(r.get("pk_ci_low"), 0.0) or 0.0) * 100.0
        pk_hi = (_to_float(r.get("pk_ci_high"), 0.0) or 0.0) * 100.0

        c_hat = _to_float(r.get("mean_cost_usd"), 0.0) or 0.0
        c_lo = _to_float(r.get("cost_ci_low"), 0.0) or 0.0
        c_hi = _to_float(r.get("cost_ci_high"), 0.0) or 0.0

        cps_val = _to_float(r.get("cps_usd"), None)
        cps_str = f"${cps_val:.3f}" if cps_val is not None else "INF"

        seed_var_pct = (_to_float(r.get("seed_var_share"), 0.0) or 0.0) * 100.0
        p_pareto_pct = (_to_float(r.get("pareto_prob"), 0.0) or 0.0) * 100.0

        out.append(
            f"| {cfg_disp} | {p_hat:.1f}% [{p_lo:.1f}, {p_hi:.1f}] | "
            f"{pk_hat:.1f}% [{pk_lo:.1f}, {pk_hi:.1f}] | "
            f"${c_hat:.4f} [${c_lo:.4f}, ${c_hi:.4f}] | "
            f"{cps_str} | {seed_var_pct:.1f}% | {p_pareto_pct:.1f}% |"
        )
    return out


def _build_paired_test_rows(
    pair_rows: list[dict[str, str]], max_rows: int | None = None
) -> list[str]:
    if not pair_rows:
        return []

    def _pair_priority(row: dict[str, str]) -> tuple[int, float]:
        a = row.get("config_a", "")
        b = row.get("config_b", "")
        same_model = 0 if (a.split("|")[0].strip() == b.split("|")[0].strip()) else 1
        mag = abs(_to_float(row.get("delta_pass_b_minus_a"), 0.0) or 0.0)
        return (same_model, -mag)

    ordered = sorted(pair_rows, key=_pair_priority)
    if max_rows is not None and max_rows > 0:
        ordered = ordered[:max_rows]

    out: list[str] = []
    for r in ordered:
        ca = (r.get("config_a") or "A").strip()
        cb = (r.get("config_b") or "B").strip()
        dp = (_to_float(r.get("delta_pass_b_minus_a"), 0.0) or 0.0) * 100.0
        dp_lo = (_to_float(r.get("delta_pass_ci_low"), 0.0) or 0.0) * 100.0
        dp_hi = (_to_float(r.get("delta_pass_ci_high"), 0.0) or 0.0) * 100.0

        b_wins = _to_int(r.get("maj_b_wins"), 0)
        a_wins = _to_int(r.get("maj_a_wins"), 0)
        mcn_p = _to_float(r.get("mcnemar_mid_p"), _to_float(r.get("mcnemar_exact_p"), 1.0)) or 1.0
        p_raw = _to_float(r.get("perm_pass_p_raw"), 1.0) or 1.0
        p_holm = _to_float(r.get("perm_pass_p_holm"), p_raw) or p_raw
        dc = _to_float(r.get("delta_cost_usd"), 0.0) or 0.0

        out.append(
            f"| `{cb}` vs. `{ca}` | {dp:+.1f}% [{dp_lo:+.1f}, {dp_hi:+.1f}] | "
            f"{b_wins} / {a_wins} | {mcn_p:.4f} | {p_raw:.4f} ({p_holm:.4f}) | {dc:+.4f}$ |"
        )
    return out


def _build_transition_rows(tr_rows: list[dict[str, str]]) -> list[str]:
    if not tr_rows:
        return []

    out: list[str] = []
    for r in tr_rows:
        cfg = (r.get("config_id") or "config").strip()
        p_pass = _to_float(r.get("pct_PASSED"), 0.0) or 0.0
        p_unv = _to_float(r.get("pct_UNVERIFIED_SUBMIT"), 0.0) or 0.0
        p_reg = _to_float(r.get("pct_REGRESSION_INTRODUCED"), 0.0) or 0.0
        p_wrn = _to_float(r.get("pct_WRONG_DIAGNOSIS"), 0.0) or 0.0
        p_env = _to_float(r.get("pct_ENV_TOOL_ERROR"), 0.0) or 0.0
        p_bud = _to_float(r.get("pct_BUDGET_EXHAUSTED"), 0.0) or 0.0
        sunk = _to_float(r.get("sunk_cost_per_fail_usd"), 0.0) or 0.0
        cb_pct = _to_float(r.get("circuit_break_pct"), 0.0) or 0.0

        out.append(
            f"| `{cfg}` | **{p_pass:.1f}%** | {p_unv:.1f}% | {p_reg:.1f}% | "
            f"{p_wrn:.1f}% | {p_env:.1f}% | {p_bud:.1f}% | ${sunk:.4f} | {cb_pct:.1f}% |"
        )
    return out


def _build_cross_tier_rows_from_csv(rows: list[dict[str, str]]) -> list[str]:
    if not rows:
        return []

    out: list[str] = []
    for r in rows:
        cfg = (r.get("config_id") or "config").strip().strip("`")
        tier = (r.get("tier") or "tier").strip().strip("`")
        n_tasks = _to_int(r.get("n_tasks"), 0)

        pass_pct = _to_float(r.get("pass_at_1_pct"), None)
        if pass_pct is None:
            p01 = _to_float(r.get("pass_at_1"), 0.0) or 0.0
            pass_pct = p01 * 100.0

        fail_pct = _to_float(r.get("total_fail_pct"), max(0.0, 100.0 - pass_pct)) or 0.0
        cps_val = _to_float(r.get("cps_usd"), None)
        cps_str = f"${cps_val:.3f}" if cps_val is not None else "INF"

        cost_val = _to_float(r.get("mean_cost_usd"), None)
        cost_str = f"${cost_val:.4f}" if cost_val is not None else "-"

        p_unv = _to_float(r.get("pct_unverified"), 0.0) or 0.0
        p_reg = _to_float(r.get("pct_regression"), 0.0) or 0.0
        p_wrn = _to_float(r.get("pct_wrong_diag"), 0.0) or 0.0
        p_env = _to_float(r.get("pct_env_tool"), 0.0) or 0.0
        p_bud = _to_float(r.get("pct_budget_exh"), 0.0) or 0.0
        top_f = (r.get("top_failures") or "-").strip()

        out.append(
            f"| `{cfg}` | `{tier}` ({n_tasks}) | **{pass_pct:.1f}%** | {fail_pct:.1f}% | "
            f"{cps_str} | {cost_str} | {p_unv:.1f}% | {p_reg:.1f}% | "
            f"{p_wrn:.1f}% | {p_env:.1f}% | {p_bud:.1f}% | {top_f} |"
        )
    return out


def _build_cross_tier_rows_from_md(md_path: Path) -> list[str]:
    if not md_path.is_file():
        return []
    rows_md: list[str] = []
    for line in md_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s.startswith("|"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if len(cells) < 2:
            continue
        if cells[0].lower() in {"config", "configuration"} or set("".join(cells)) <= {"-", ":", " "}:
            continue
        rows_md.append(s)
    return rows_md


def _load_cross_tier_rows(by_tier_dir: Path) -> list[str]:
    csv_rows = _read_csv_rows(by_tier_dir / "cross_tier_comparison.csv")
    if csv_rows:
        return _build_cross_tier_rows_from_csv(csv_rows)
    return _build_cross_tier_rows_from_md(by_tier_dir / "cross_tier_comparison.md")


def _find_matching_pair(
    pair_rows: list[dict[str, str]], lhs_substr: str, rhs_substr: str
) -> dict[str, str] | None:
    l_low = lhs_substr.lower()
    r_low = rhs_substr.lower()
    for r in pair_rows:
        ca = (r.get("config_a") or "").lower()
        cb = (r.get("config_b") or "").lower()
        if (l_low in cb and r_low in ca) or (r_low in cb and l_low in ca):
            return r
    return None


def _build_inline_replacements(
    env_doc: dict[str, Any],
    w4_rows: list[dict[str, str]],
    pair_rows: list[dict[str, str]],
    tr_rows: list[dict[str, str]],
) -> dict[str, str]:
    repl: dict[str, str] = {}

    git_sha = str(env_doc.get("git_commit") or "").strip()
    img_id = str(env_doc.get("docker_image_id") or "").strip()
    gpu_inv = str(env_doc.get("gpu_inventory") or "").strip()
    if git_sha and git_sha != "unversioned":
        repl["<git-sha>"] = git_sha[:12]
    if img_id:
        clean_digest = img_id.split("sha256:")[-1][:16]
        repl["ml-sys-bench-base@sha256:<digest>"] = f"ml-sys-bench-base@sha256:{clean_digest}..."
    if gpu_inv:
        first_gpu = gpu_inv.splitlines()[0]
        parts = [p.strip() for p in first_gpu.split(",")]
        if len(parts) >= 2:
            repl["<GPU SKU, e.g., NVIDIA A100-SXM4-80GB>"] = parts[0]
            repl["<version>"] = parts[1]

    if w4_rows:
        n_tasks = _to_int(w4_rows[0].get("n_tasks"), 0)
        avg_seeds = _to_float(w4_rows[0].get("avg_seeds_per_task"), None)
        if n_tasks > 0:
            repl["$N = 16$"] = f"$N = {n_tasks}$"
        if avg_seeds is not None and avg_seeds > 0:
            k_int = max(1, int(round(avg_seeds)))
            repl["$K = <3\\text{--}5>$"] = f"$K = {k_int}$"

    h0_row = next((r for r in w4_rows if "h0" in (r.get("config_id") or "").lower()), None)
    h2_row = next((r for r in w4_rows if "h2" in (r.get("config_id") or "").lower()), None)
    b1_rows = [r for r in w4_rows if "b1" in (r.get("config_id") or "").lower()]
    b2_rows = [r for r in w4_rows if "b2" in (r.get("config_id") or "").lower()]

    if h2_row and h0_row:
        p_h2 = (_to_float(h2_row.get("pass_at_1"), 0.0) or 0.0) * 100.0
        p_h0 = (_to_float(h0_row.get("pass_at_1"), 0.0) or 0.0) * 100.0
        repl["**<+XX.X>%**"] = f"**{p_h2 - p_h0:+.1f}%**"

    h2_vs_h0 = _find_matching_pair(pair_rows, "h2", "h0")
    if h2_vs_h0:
        d_lo = (_to_float(h2_vs_h0.get("delta_pass_ci_low"), 0.0) or 0.0) * 100.0
        d_hi = (_to_float(h2_vs_h0.get("delta_pass_ci_high"), 0.0) or 0.0) * 100.0
        p_holm = _to_float(h2_vs_h0.get("perm_pass_p_holm"), None)
        repl["`[<lo>, <hi>]%`"] = f"`[{d_lo:+.1f}, {d_hi:+.1f}]%`"
        if p_holm is not None:
            repl["$p_{\\text{Holm}} = <p>$"] = f"$p_{{\\text{{Holm}}}} = {p_holm:.4f}$"

    if b1_rows and b2_rows:
        valid_b1 = [x for x in (_to_float(r.get("cps_usd"), None) for r in b1_rows) if x is not None]
        valid_b2 = [x for x in (_to_float(r.get("cps_usd"), None) for r in b2_rows) if x is not None]
        if valid_b1 and valid_b2:
            avg_b1_cps = sum(valid_b1) / len(valid_b1)
            avg_b2_cps = sum(valid_b2) / len(valid_b2)
            repl["**$<X.XX>$** vs. **$<Y.YY>$**"] = f"**${avg_b2_cps:.3f}** vs. **${avg_b1_cps:.3f}**"

    tr_b1 = [r for r in tr_rows if "b1" in (r.get("config_id") or "").lower()]
    tr_b2 = [r for r in tr_rows if "b2" in (r.get("config_id") or "").lower()]
    if tr_b1 and tr_b2:
        s1 = sum(_to_float(r.get("sunk_cost_per_fail_usd"), 0.0) or 0.0 for r in tr_b1) / len(tr_b1)
        s2 = sum(_to_float(r.get("sunk_cost_per_fail_usd"), 0.0) or 0.0 for r in tr_b2) / len(tr_b2)
        if s1 > 1e-9:
            saved_pct = (s1 - s2) / s1 * 100.0
            repl["**<SUNK_SAVED>%**"] = f"**{saved_pct:+.1f}%**"
        cb2 = sum(_to_float(r.get("circuit_break_pct"), 0.0) or 0.0 for r in tr_b2) / len(tr_b2)
        repl["`<0>`"] = f"`{cb2:.1f}%`"

    if w4_rows:
        mean_seed_var = (
            sum(_to_float(r.get("seed_var_share"), 0.0) or 0.0 for r in w4_rows) / len(w4_rows) * 100.0
        )
        mean_task_var = 100.0 - mean_seed_var
        repl["**<TASK_VAR>%**"] = f"**{mean_task_var:.1f}%**"
        repl["**<SEED_VAR>%**"] = f"**{mean_seed_var:.1f}%**"
        advice = (
            "stabilizing high-variance agent trajectories and sampling seeds"
            if mean_seed_var >= 30.0
            else "expanding held-out task count N and distributed ML scenarios"
        )
        repl["<expanding held-out task count N / stabilizing high-variance agent trajectories>"] = advice

    return repl


def render_report(
    template_path: Path,
    artifacts_dir: Path,
    out_path: Path,
    strict: bool = True,
    require_cross_tier: bool = False,
    allow_case_study_placeholders: bool = True,
    max_paired_rows: int | None = None,
) -> dict[str, Any]:
    if not template_path.is_file():
        raise FileNotFoundError(f"Template not found: {template_path}")

    text = template_path.read_text(encoding="utf-8")

    env_doc = _read_json_obj(artifacts_dir / "repro_environment.json")
    w2_rows = _read_csv_rows(artifacts_dir / "week2" / "sample_metrics.csv")
    w4_rows = _read_csv_rows(artifacts_dir / "week4" / "week4_config_summary.csv")
    pair_rows = _read_csv_rows(artifacts_dir / "week4" / "week4_paired_tests.csv")
    tr_rows = _read_csv_rows(artifacts_dir / "transitions" / "failure_distribution_summary.csv")
    tier_rows_md = _load_cross_tier_rows(artifacts_dir / "by_tier")

    filled_tables: list[str] = []

    text, ok_w2 = _replace_markdown_table_after_heading(
        text, r"^###\s+5\.1\s+Week 2:.*$", _build_week2_rows(w2_rows)
    )
    if ok_w2:
        filled_tables.append("5.1_week2_ablation")

    text, ok_w4 = _replace_markdown_table_after_heading(
        text, r"^###\s+5\.2\s+Week 3–4:.*$", _build_week4_summary_rows(w4_rows)
    )
    if ok_w4:
        filled_tables.append("5.2_week4_uncertainty_pareto")

    text, ok_pair = _replace_markdown_table_after_heading(
        text, r"^####\s+Task-Paired Hypothesis Tests.*$", _build_paired_test_rows(pair_rows, max_paired_rows)
    )
    if ok_pair:
        filled_tables.append("5.2_paired_hypothesis_tests")

    text, ok_tr = _replace_markdown_table_after_heading(
        text, r"^###\s+5\.3\s+Failure-Mode Rise-and-Fall.*$", _build_transition_rows(tr_rows)
    )
    if ok_tr:
        filled_tables.append("5.3_failure_rise_and_fall")

    ok_tier = False
    if tier_rows_md:
        text, ok_tier = _replace_markdown_table_after_heading(
            text, r"^###\s+5\.4\s+Cross-Tier Comparison.*$", tier_rows_md
        )
        if not ok_tier:
            text, ok_tier = _insert_cross_tier_section(text, tier_rows_md)
        if ok_tier:
            filled_tables.append("5.4_cross_tier_comparison")

    inline_map = _build_inline_replacements(env_doc, w4_rows, pair_rows, tr_rows)
    applied_inline: list[str] = []
    for placeholder, val in inline_map.items():
        if placeholder in text:
            text = text.replace(placeholder, val)
            applied_inline.append(placeholder)

    leftover_tokens: list[str] = []
    for m in re.finditer(r"<[^>\n]{1,120}>", text):
        tok = m.group(0)
        if allow_case_study_placeholders and ("Describe" in tok or "e.g., T01" in tok or "e.g., T15" in tok):
            continue
        leftover_tokens.append(tok)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")

    missing_sources = [
        name
        for name, ok in [
            ("week2/sample_metrics.csv", ok_w2),
            ("week4/week4_config_summary.csv", ok_w4),
            ("week4/week4_paired_tests.csv", ok_pair),
            ("transitions/failure_distribution_summary.csv", ok_tr),
        ]
        if not ok
    ]
    if require_cross_tier and not ok_tier:
        missing_sources.append("by_tier/cross_tier_comparison.{csv,md}")

    status = {
        "output_report": str(out_path),
        "filled_tables": filled_tables,
        "cross_tier_included": ok_tier,
        "missing_table_sources": missing_sources,
        "applied_inline_placeholders": applied_inline,
        "leftover_placeholders": sorted(set(leftover_tokens)),
    }

    if strict and (status["missing_table_sources"] or status["leftover_placeholders"]):
        raise RuntimeError(
            "Strict report rendering check failed:\n"
            + json.dumps(status, indent=2, ensure_ascii=False)
            + "\nTip: pass --allow-partial to write a draft report with remaining placeholders."
        )

    return status


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render TECH_REPORT_TEMPLATE.md from artifacts/ CSVs, cross-tier table, and repro_environment.json"
    )
    parser.add_argument("--template", type=Path, default=Path("./reports/TECH_REPORT_TEMPLATE.md"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("./artifacts"))
    parser.add_argument("--out", type=Path, default=Path("./reports/TECH_REPORT.md"))
    parser.add_argument("--require-cross-tier", action="store_true")
    parser.add_argument("--max-paired-rows", type=int, default=None)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--keep-case-study-placeholders", action="store_true")
    args = parser.parse_args()

    res = render_report(
        template_path=args.template,
        artifacts_dir=args.artifacts_dir,
        out_path=args.out,
        strict=not args.allow_partial,
        require_cross_tier=args.require_cross_tier,
        allow_case_study_placeholders=args.keep_case_study_placeholders,
        max_paired_rows=args.max_paired_rows,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
