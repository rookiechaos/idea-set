#!/usr/bin/env python3
"""Full suite integrity verifier: checks T01-T16 dirs, workspace/hidden isolation, manifest SHA-256, and ml_sys_suite loader."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

EXPECTED_TASKS: list[tuple[str, str, str]] = [
    ("T01_gqa_causal_broadcast", "tier1", "shape_bug"),
    ("T02_rope_cache_offset", "tier1", "shape_bug"),
    ("T03_amp_fp16_overflow", "tier1", "loss_anomaly"),
    ("T04_grad_accum_wd_leak", "tier1", "loss_anomaly"),
    ("T05_decode_host_sync", "tier1", "perf_regression"),
    ("T06_trace_dataloader_stall", "tier1", "gpu_profiling"),
    ("T07_kv_cache_cat_alloc", "tier2", "perf_regression"),
    ("T08_compile_graph_breaks", "tier2", "perf_regression"),
    ("T09_varlen_pad_mask_leak", "tier2", "shape_bug"),
    ("T10_bf16_rmsnorm_underflow", "tier2", "loss_anomaly"),
    ("T11_trace_unaligned_gemm", "tier2", "gpu_profiling"),
    ("T12_triton_rmsnorm_oob", "tier2", "gpu_profiling"),
    ("T13_opt_int8_wo_vs_kv", "tier3", "opt_comparison"),
    ("T14_opt_speculative_draft", "tier3", "opt_comparison"),
    ("T15_repro_lora_rank_alloc", "tier3", "paper_repro"),
    ("T16_repro_mup_lr_transfer", "tier3", "paper_repro"),
]

REQUIRED_METADATA_KEYS: tuple[str, ...] = (
    "category",
    "difficulty_tier",
    "scorer_mode",
    "requires_patch",
    "public_smoke_cmd",
    "protected_hashes",
    "hidden_dir",
)

FORBIDDEN_WORKSPACE_NAMES: set[str] = {"eval_hidden.py", "verdict.json"}
FORBIDDEN_WORKSPACE_PREFIXES: tuple[str, ...] = ("reference_", "oracle_", "hidden_")


@dataclass
class VerificationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checked_tasks: int = 0
    verified_hashes: int = 0
    loaded_samples: int = 0
    tier_counts: dict[str, int] = field(default_factory=dict)

    def err(self, msg: str) -> None:
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_relative_to(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def check_directories_and_isolation(
    assets_root: Path, report: VerificationReport
) -> None:
    tier_counter: Counter[str] = Counter()

    for task_id, expected_tier, _expected_cat in EXPECTED_TASKS:
        tier_counter[expected_tier] += 1
        task_dir = assets_root / task_id
        ws_dir = task_dir / "workspace"
        hd_dir = task_dir / "hidden"

        if not task_dir.is_dir():
            report.err(f"[{task_id}] Missing task directory: {task_dir}")
            continue
        report.checked_tasks += 1

        if not ws_dir.is_dir():
            report.err(f"[{task_id}] Missing workspace/ directory: {ws_dir}")
        else:
            ws_files = [p for p in ws_dir.rglob("*") if p.is_file()]
            if not ws_files:
                report.err(f"[{task_id}] Empty workspace/ directory: {ws_dir}")

            for fpath in ws_files:
                rel_parts = fpath.relative_to(ws_dir).parts
                if "__pycache__" in rel_parts or fpath.suffix == ".pyc":
                    report.warn(f"[{task_id}] Build/cache artifact inside workspace/: {fpath.relative_to(ws_dir)}")
                if fpath.name in FORBIDDEN_WORKSPACE_NAMES or any(
                    fpath.name.startswith(pref) for pref in FORBIDDEN_WORKSPACE_PREFIXES
                ):
                    report.err(
                        f"[{task_id}] Hidden/reference file leaked into workspace/: {fpath.relative_to(ws_dir)}"
                    )

        if not hd_dir.is_dir():
            report.err(f"[{task_id}] Missing hidden/ directory: {hd_dir}")
        else:
            eval_script = hd_dir / "eval_hidden.py"
            if not eval_script.is_file():
                report.err(f"[{task_id}] Missing hidden/eval_hidden.py: {eval_script}")
            else:
                try:
                    ast.parse(eval_script.read_text(encoding="utf-8"), filename=str(eval_script))
                except SyntaxError as exc:
                    report.err(f"[{task_id}] SyntaxError in hidden/eval_hidden.py: {exc}")

    if assets_root.is_dir():
        expected_names = {t[0] for t in EXPECTED_TASKS}
        for child in sorted(assets_root.iterdir()):
            if child.is_dir() and child.name not in expected_names:
                report.warn(f"Unexpected subdirectory in {assets_root}: {child.name}")

    report.tier_counts = dict(tier_counter)
    if dict(tier_counter) != {"tier1": 6, "tier2": 6, "tier3": 4}:
        report.err(f"Expected 6:6:4 tier distribution, got {dict(tier_counter)}")


def check_manifest_hashes(
    assets_root: Path, report: VerificationReport
) -> dict[str, dict[str, str]]:
    manifest_path = assets_root / "manifest.json"
    manifest_hashes_by_task: dict[str, dict[str, str]] = {}

    if not manifest_path.is_file():
        report.err(f"Missing manifest.json at {manifest_path}")
        return manifest_hashes_by_task

    try:
        manifest_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        report.err(f"Invalid JSON in manifest.json: {exc}")
        return manifest_hashes_by_task

    tasks_block = manifest_obj.get("tasks")
    if not isinstance(tasks_block, dict):
        report.err("manifest.json missing top-level 'tasks' object")
        return manifest_hashes_by_task

    for task_id, _tier, _cat in EXPECTED_TASKS:
        entry = tasks_block.get(task_id)
        if not isinstance(entry, dict):
            report.err(f"[{task_id}] Missing entry in manifest.json")
            continue

        prot = entry.get("protected_hashes")
        if not isinstance(prot, dict):
            report.err(f"[{task_id}] manifest.json entry missing 'protected_hashes' dict")
            continue

        task_hmap: dict[str, str] = {}
        ws_dir = assets_root / task_id / "workspace"
        for rel_path, expected_sha in prot.items():
            target_file = ws_dir / rel_path
            if not target_file.is_file():
                report.err(f"[{task_id}] Protected file listed in manifest not found: workspace/{rel_path}")
                continue
            actual_sha = _sha256_file(target_file)
            if actual_sha != str(expected_sha).lower():
                report.err(
                    f"[{task_id}] SHA-256 mismatch for workspace/{rel_path}: "
                    f"manifest={str(expected_sha)[:12]}... actual={actual_sha[:12]}..."
                )
            else:
                report.verified_hashes += 1
                task_hmap[rel_path] = actual_sha

        manifest_hashes_by_task[task_id] = task_hmap

    return manifest_hashes_by_task


def check_suite_loader(
    assets_root: Path,
    manifest_hashes_by_task: dict[str, dict[str, str]],
    report: VerificationReport,
) -> None:
    suite_path = REPO_ROOT / "tasks" / "ml_sys_suite.py"
    if not suite_path.is_file():
        report.err(f"Missing suite loader at {suite_path}")
        return

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    try:
        from tasks.ml_sys_suite import load_ml_sys_dataset, ml_sys_benchmark_v1
    except Exception as exc:
        report.err(f"Failed importing tasks/ml_sys_suite.py: {exc}")
        return

    try:
        dataset = load_ml_sys_dataset(assets_root=assets_root)
    except Exception as exc:
        report.err(f"load_ml_sys_dataset() raised an exception: {exc}")
        return

    samples = list(dataset)
    report.loaded_samples = len(samples)

    expected_map = {tid: (tier, cat) for tid, tier, cat in EXPECTED_TASKS}
    seen_ids: set[str] = set()

    for sample in samples:
        sid = str(sample.id)
        if sid in seen_ids:
            report.err(f"Duplicate Sample.id in dataset: {sid}")
            continue
        seen_ids.add(sid)

        if sid not in expected_map:
            report.warn(f"Sample.id '{sid}' not in standard T01-T16 registry")
            continue

        exp_tier, exp_cat = expected_map[sid]
        meta: dict[str, Any] = sample.metadata or {}

        for mkey in REQUIRED_METADATA_KEYS:
            if mkey not in meta:
                report.err(f"[{sid}] Sample.metadata missing required key '{mkey}'")

        if meta.get("difficulty_tier") != exp_tier:
            report.err(
                f"[{sid}] Tier mismatch: got {meta.get('difficulty_tier')!r}, expected {exp_tier!r}"
            )
        if meta.get("category") != exp_cat:
            report.err(
                f"[{sid}] Category mismatch: got {meta.get('category')!r}, expected {exp_cat!r}"
            )

        ws_dir = assets_root / sid / "workspace"
        hd_dir = assets_root / sid / "hidden"
        for _dst_rel, host_src in (sample.files or {}).items():
            src_p = Path(str(host_src))
            if not src_p.is_file():
                report.err(f"[{sid}] Sample.files points to missing host file: {src_p}")
            elif not _is_relative_to(src_p, ws_dir):
                report.err(f"[{sid}] Sample.files escapes workspace/ boundary: {src_p}")

        hidden_meta_str = str(meta.get("hidden_dir", ""))
        if hidden_meta_str:
            h_meta_p = Path(hidden_meta_str)
            if h_meta_p.resolve() != hd_dir.resolve():
                report.warn(f"[{sid}] hidden_dir ({h_meta_p}) != expected ({hd_dir})")
            if _is_relative_to(h_meta_p, ws_dir):
                report.err(f"[{sid}] hidden_dir is nested inside workspace/: {h_meta_p}")

        s_hashes = meta.get("protected_hashes") or {}
        m_hashes = manifest_hashes_by_task.get(sid)
        if m_hashes is not None and dict(s_hashes) != m_hashes:
            report.err(f"[{sid}] Sample protected_hashes differs from manifest.json")

    missing_sids = sorted(set(expected_map.keys()) - seen_ids)
    if missing_sids:
        report.err(f"Dataset missing {len(missing_sids)} expected tasks: {missing_sids}")
    if len(samples) != len(EXPECTED_TASKS):
        report.err(f"Expected {len(EXPECTED_TASKS)} loaded Samples, got {len(samples)}")

    try:
        _ = ml_sys_benchmark_v1()
    except Exception as exc:
        report.err(f"ml_sys_benchmark_v1() Task construction failed: {exc}")


def run_verification(assets_root: Path) -> VerificationReport:
    report = VerificationReport()
    check_directories_and_isolation(assets_root, report)
    manifest_hashes = check_manifest_hashes(assets_root, report)
    check_suite_loader(assets_root, manifest_hashes, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify T01-T16 directory completeness, workspace/hidden isolation, manifest hashes, and suite loader"
    )
    parser.add_argument("--assets-root", type=Path, default=REPO_ROOT / "benchmark_assets")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    report = run_verification(args.assets_root)
    summary = {
        "status": "PASS" if report.ok else "FAIL",
        "checked_tasks": report.checked_tasks,
        "expected_tasks": len(EXPECTED_TASKS),
        "tier_counts": report.tier_counts,
        "verified_hashes": report.verified_hashes,
        "loaded_samples": report.loaded_samples,
        "errors": report.errors,
        "warnings": report.warnings,
    }

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n### Full Benchmark Suite Integrity Report\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if not report.ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
