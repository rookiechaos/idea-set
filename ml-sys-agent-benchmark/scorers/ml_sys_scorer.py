from __future__ import annotations

import json
import math
import secrets
from pathlib import Path
from typing import Any

from inspect_ai.scorer import (
    CORRECT,
    INCORRECT,
    Metric,
    SampleScore,
    Score,
    Target,
    accuracy,
    metric,
    scorer,
    stderr,
)
from inspect_ai.solver import TaskState
from inspect_ai.util import sandbox


@metric
def functional_pass_rate() -> Metric:
    def compute(scores: list[SampleScore]) -> float:
        if not scores:
            return 0.0
        hits = sum(1 for s in scores if (s.score.metadata or {}).get("functional_pass", False))
        return hits / len(scores)

    return compute


@metric
def perf_numeric_pass_rate() -> Metric:
    def compute(scores: list[SampleScore]) -> float:
        if not scores:
            return 0.0
        hits = sum(1 for s in scores if (s.score.metadata or {}).get("perf_or_numeric_pass", False))
        return hits / len(scores)

    return compute


async def _verify_workspace_integrity(
    protected_hashes: dict[str, str], requires_patch: bool
) -> tuple[bool, str]:
    sb = sandbox()
    for rel_path, expected_sha in protected_hashes.items():
        res = await sb.exec(["sha256sum", rel_path], timeout=15)
        if not res.success:
            return False, f"PROTECTED_FILE_MISSING: `{rel_path}`"
        actual_sha = res.stdout.strip().split()[0]
        if actual_sha != expected_sha:
            return False, f"PROTECTED_FILE_TAMPERED: `{rel_path}` hash mismatch"

    if not requires_patch:
        git_res = await sb.exec(["git", "diff", "--name-only"], timeout=15)
        if git_res.success and git_res.stdout.strip():
            changed = git_res.stdout.strip().splitlines()
            return False, f"FORBIDDEN_SOURCE_EDIT_IN_DIAGNOSIS_TASK: {changed}"

    return True, "INTEGRITY_OK"


async def _evaluate_json_report(
    report_relpath: str,
    required_keys: list[str],
    report_checks: dict[str, Any],
    live_oracle_metrics: dict[str, Any] | None = None,
) -> tuple[bool, bool, bool, dict[str, Any], list[str]]:
    notes: list[str] = []
    cat_res = await sandbox().exec(["cat", report_relpath], timeout=10)
    if not cat_res.success:
        return False, False, False, {}, [f"Missing required report `{report_relpath}`"]

    try:
        payload: dict[str, Any] = json.loads(cat_res.stdout)
    except json.JSONDecodeError as exc:
        return False, False, False, {}, [f"Invalid JSON in `{report_relpath}`: {exc}"]

    missing = [k for k in required_keys if k not in payload]
    if missing:
        return False, False, False, payload, [f"Report missing keys: {missing}"]

    diag_ok = True
    num_ok = True

    for key, expected_val in report_checks.get("exact_fields", {}).items():
        if payload.get(key) != expected_val:
            diag_ok = False
            notes.append(f"Field `{key}`={payload.get(key)!r} != expected {expected_val!r}")

    for key, req_subset in report_checks.get("required_tags_subset", {}).items():
        actual_raw = payload.get(key, [])
        actual_set = set(actual_raw) if isinstance(actual_raw, list) else {str(actual_raw)}
        if not set(req_subset).issubset(actual_set):
            diag_ok = False
            notes.append(f"Tags `{key}`={sorted(actual_set)} missing required {req_subset}")

    for key, spec in report_checks.get("numeric_tolerances", {}).items():
        try:
            val = float(payload[key])
            target = float(spec["target"])
            atol = float(spec.get("atol", 0.0))
            rtol = float(spec.get("rtol", 0.0))
            if not math.isclose(val, target, rel_tol=rtol, abs_tol=atol):
                num_ok = False
                notes.append(f"Numeric `{key}`={val:.4f} outside tolerance of {target:.4f}")
        except (KeyError, TypeError, ValueError):
            num_ok = False
            notes.append(f"Numeric `{key}` is non-numeric: {payload.get(key)!r}")

    if live_oracle_metrics:
        for key, rule in live_oracle_metrics.items():
            try:
                reported_v = float(payload[key])
                oracle_v = float(rule["value"])
                atol = float(rule.get("atol", 1e-3))
                rtol = float(rule.get("rtol", 0.03))
                if not math.isclose(reported_v, oracle_v, rel_tol=rtol, abs_tol=atol):
                    num_ok = False
                    notes.append(
                        f"Reported `{key}`={reported_v:.4f} disagrees with hidden rerun {oracle_v:.4f}"
                    )
            except (KeyError, TypeError, ValueError):
                num_ok = False
                notes.append(f"Missing or non-numeric cross-checked metric `{key}`")

    return True, diag_ok, num_ok, payload, notes


async def _inject_and_run_hidden_suite(
    hidden_dir: Path, timeout_sec: int, cleanup: bool = True
) -> dict[str, Any]:
    if not hidden_dir.exists() or not (hidden_dir / "eval_hidden.py").is_file():
        return {
            "functional_pass": True,
            "perf_or_numeric_pass": True,
            "metrics": {},
            "expected_report_metrics": {},
            "reason": "No hidden container script configured (host-side report evaluation only).",
        }

    sb = sandbox()
    nonce = secrets.token_hex(8)
    remote_dir = f"/tmp/_inspect_hidden_{nonce}"
    verdict_path = f"{remote_dir}/verdict.json"

    try:
        subdirs = {remote_dir}
        host_files: list[tuple[Path, str]] = []
        for p in sorted(hidden_dir.rglob("*")):
            if p.is_file():
                rel = p.relative_to(hidden_dir).as_posix()
                r_file = f"{remote_dir}/{rel}"
                subdirs.add(str(Path(r_file).parent))
                host_files.append((p, r_file))

        await sb.exec(["mkdir", "-p", *sorted(subdirs)], timeout=10)
        for h_path, r_path in host_files:
            await sb.write_file(r_path, h_path.read_bytes())

        cmd = (
            f"python3 -I {remote_dir}/eval_hidden.py "
            f"--workspace /workspace --verdict {verdict_path}"
        )
        exec_res = await sb.exec(["bash", "-lc", cmd], timeout=timeout_sec)
        verdict_cat = await sb.exec(["cat", verdict_path], timeout=10)

        if verdict_cat.success:
            return json.loads(verdict_cat.stdout)

        tail = (exec_res.stdout + "\n" + exec_res.stderr).strip()[-1500:]
        return {
            "functional_pass": False,
            "perf_or_numeric_pass": False,
            "metrics": {},
            "expected_report_metrics": {},
            "reason": f"Hidden evaluator exited ({exec_res.returncode}) without verdict.json:\n{tail}",
        }
    finally:
        if cleanup:
            await sb.exec(["rm", "-rf", remote_dir], timeout=10)


@scorer(metrics=[accuracy(), stderr(), functional_pass_rate(), perf_numeric_pass_rate()])
def ml_sys_deterministic_scorer(cleanup_hidden: bool = True):
    async def score(state: TaskState, target: Target) -> Score:
        meta = state.metadata or {}
        mode: str = meta.get("scorer_mode", "patch_only")
        requires_patch = bool(meta.get("requires_patch", True))
        protected_hashes: dict[str, str] = meta.get("protected_hashes", {})
        report_file: str | None = meta.get("required_json_report")
        required_keys: list[str] = meta.get("required_json_keys", [])
        report_checks: dict[str, Any] = meta.get("report_checks", {})
        hidden_dir = Path(str(meta.get("hidden_dir", "")))
        timeout_sec = int(meta.get("scorer_timeout_sec", 180))

        explanations: list[str] = []

        integrity_ok, integrity_msg = await _verify_workspace_integrity(
            protected_hashes, requires_patch
        )
        if not integrity_ok:
            return Score(
                value=INCORRECT,
                answer=state.store.get("submit_summary", ""),
                explanation=integrity_msg,
                metadata={
                    "functional_pass": False,
                    "perf_or_numeric_pass": False,
                    "diagnosis_match": False,
                    "integrity_violation": True,
                },
            )

        verdict = await _inject_and_run_hidden_suite(
            hidden_dir=hidden_dir,
            timeout_sec=timeout_sec,
            cleanup=cleanup_hidden,
        )
        hidden_func_ok = bool(verdict.get("functional_pass", False))
        hidden_perf_num_ok = bool(verdict.get("perf_or_numeric_pass", False))
        live_oracle_metrics = verdict.get("expected_report_metrics") or {}
        if verdict.get("reason"):
            explanations.append(str(verdict["reason"]))

        schema_ok = True
        report_diag_ok = True
        report_num_ok = True
        if report_file:
            schema_ok, report_diag_ok, report_num_ok, _, rep_notes = await _evaluate_json_report(
                report_relpath=report_file,
                required_keys=required_keys,
                report_checks=report_checks,
                live_oracle_metrics=live_oracle_metrics,
            )
            explanations.extend(rep_notes)

        if mode == "patch_only":
            functional_pass = hidden_func_ok
            diagnosis_match = hidden_func_ok
            perf_or_numeric_pass = hidden_func_ok and hidden_perf_num_ok
        elif mode == "diagnosis_only":
            functional_pass = schema_ok
            diagnosis_match = schema_ok and report_diag_ok
            perf_or_numeric_pass = schema_ok and report_num_ok and hidden_perf_num_ok
        elif mode in {"patch_and_diagnosis", "experiment_report"}:
            functional_pass = hidden_func_ok and schema_ok
            diagnosis_match = schema_ok and report_diag_ok
            perf_or_numeric_pass = hidden_func_ok and hidden_perf_num_ok and report_num_ok
        else:
            functional_pass = hidden_func_ok
            diagnosis_match = hidden_func_ok
            perf_or_numeric_pass = hidden_perf_num_ok

        all_passed = functional_pass and diagnosis_match and perf_or_numeric_pass
        return Score(
            value=CORRECT if all_passed else INCORRECT,
            answer=state.store.get("submit_summary", ""),
            explanation=" | ".join(explanations) if explanations else "All hidden checks passed.",
            metadata={
                "functional_pass": functional_pass,
                "perf_or_numeric_pass": perf_or_numeric_pass,
                "diagnosis_match": diagnosis_match,
                "hidden_metrics": verdict.get("metrics", {}),
            },
        )

    return score
