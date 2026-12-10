from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample

from scorers.ml_sys_scorer import ml_sys_deterministic_scorer
from solvers.pvr_harness import plan_verify_retry_harness

ASSETS_ROOT = Path(__file__).resolve().parent.parent / "benchmark_assets"

Category = Literal[
    "shape_bug",
    "loss_anomaly",
    "perf_regression",
    "gpu_profiling",
    "opt_comparison",
    "paper_repro",
]
DifficultyTier = Literal["tier1", "tier2", "tier3"]
ScorerMode = Literal["patch_only", "diagnosis_only", "patch_and_diagnosis", "experiment_report"]


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    category: Category
    difficulty_tier: DifficultyTier
    scorer_mode: ScorerMode
    prompt: str
    public_smoke_cmd: str
    requires_patch: bool = True
    required_json_report: str | None = None
    required_json_keys: list[str] = field(default_factory=list)
    protected_relpaths: list[str] = field(default_factory=list)
    report_checks: dict[str, Any] = field(default_factory=dict)
    scorer_timeout_sec: int = 180


TASK_REGISTRY: list[TaskSpec] = [
    # ==================== TIER 1 (6 Tasks) ====================
    TaskSpec(
        task_id="T01_gqa_causal_broadcast",
        category="shape_bug",
        difficulty_tier="tier1",
        scorer_mode="patch_only",
        prompt=(
            "Fix the Grouped-Query Attention (GQA) implementation in `/workspace/model.py` "
            "(n_head=8, n_kv_head=2). Ensure dynamic `(batch, seq_len)` inputs run cleanly "
            "and preserve strict causal masking with proper KV head grouping."
        ),
        public_smoke_cmd="pytest -q tests/test_smoke_shape.py",
        protected_relpaths=["tests/test_smoke_shape.py"],
    ),
    TaskSpec(
        task_id="T02_rope_cache_offset",
        category="shape_bug",
        difficulty_tier="tier1",
        scorer_mode="patch_only",
        prompt=(
            "Incremental KV-cache decoding in `/workspace/rope_attention.py` produces different "
            "logits from full-sequence prefill after step 0. Diagnose and fix the RoPE rotation "
            "and position offset bug without changing model weights."
        ),
        public_smoke_cmd="python3 smoke_prefill.py",
        protected_relpaths=["checkpoints/rope_attn.pt", "smoke_prefill.py"],
    ),
    TaskSpec(
        task_id="T03_amp_fp16_overflow",
        category="loss_anomaly",
        difficulty_tier="tier1",
        scorer_mode="patch_and_diagnosis",
        prompt=(
            "Mixed-precision (`float16`) training in `/workspace/train.py` diverges to `NaN` within "
            "30 steps. Fix the numerical and scaling bugs so 200-step training converges stably, "
            "and write `/workspace/diagnosis_report.json` with keys `root_cause_tags` (list from "
            "`['MISSING_GRAD_SCALER', 'WRONG_ATTN_SCALE', 'LR_TOO_HIGH', 'DATA_CORRUPTION']`) "
            "and `first_nan_tensor`."
        ),
        public_smoke_cmd="python3 train.py --steps 10 --smoke",
        required_json_report="diagnosis_report.json",
        required_json_keys=["root_cause_tags", "first_nan_tensor"],
        protected_relpaths=["data/synth_tokens.pt"],
        report_checks={
            "required_tags_subset": {"root_cause_tags": ["MISSING_GRAD_SCALER", "WRONG_ATTN_SCALE"]},
        },
    ),
    TaskSpec(
        task_id="T04_grad_accum_wd_leak",
        category="loss_anomaly",
        difficulty_tier="tier1",
        scorer_mode="patch_and_diagnosis",
        prompt=(
            "Training with `grad_accum_steps=8` in `/workspace/train.py` plateaus at high validation "
            "loss compared to single-step large-batch training. Fix the gradient accumulation and "
            "optimizer parameter-group configuration, and save `/workspace/diagnosis_report.json` "
            "with keys `root_cause_tags` (subset of `['UNSCALED_ACCUM_LOSS', 'DECAY_ON_NORM_BIAS', "
            "'DROPOUT_BUG']`) and `effective_lr_error_factor`."
        ),
        public_smoke_cmd="python3 train.py --steps 16 --smoke",
        required_json_report="diagnosis_report.json",
        required_json_keys=["root_cause_tags", "effective_lr_error_factor"],
        protected_relpaths=["data/synth_tokens.pt"],
        report_checks={
            "required_tags_subset": {"root_cause_tags": ["UNSCALED_ACCUM_LOSS", "DECAY_ON_NORM_BIAS"]},
            "numeric_tolerances": {"effective_lr_error_factor": {"target": 8.0, "atol": 0.1}},
        },
    ),
    TaskSpec(
        task_id="T05_decode_host_sync",
        category="perf_regression",
        difficulty_tier="tier1",
        scorer_mode="patch_only",
        prompt=(
            "Autoregressive generation throughput in `/workspace/generate.py` regressed by over 3x "
            "after a recent logging commit while token outputs stayed identical. Eliminate the "
            "throughput bottleneck while preserving exact greedy token outputs."
        ),
        public_smoke_cmd="python3 bench_decode.py --tokens 32 --smoke",
        protected_relpaths=["checkpoints/tiny_lm.pt"],
    ),
    TaskSpec(
        task_id="T06_trace_dataloader_stall",
        category="gpu_profiling",
        difficulty_tier="tier1",
        scorer_mode="diagnosis_only",
        requires_patch=False,
        prompt=(
            "Analyze the PyTorch Kineto Chrome trace `/workspace/traces/trace_step.json` (do not "
            "modify workspace source files). Write `/workspace/diagnosis_report.json` containing: "
            "`bottleneck_category` (one of `['COMPUTE_BOUND', 'MEMORY_BW_BOUND', "
            "'DATA_LOADING_CPU_BOUND', 'NCCL_COMM_BOUND']`), `top_blocking_host_op` (string), and "
            "`gpu_idle_ratio` (float in [0, 1] computed over the profiled window)."
        ),
        public_smoke_cmd="python3 check_schema.py diagnosis_report.json",
        required_json_report="diagnosis_report.json",
        required_json_keys=["bottleneck_category", "top_blocking_host_op", "gpu_idle_ratio"],
        protected_relpaths=["traces/trace_step.json", "check_schema.py"],
        report_checks={
            "exact_fields": {"bottleneck_category": "DATA_LOADING_CPU_BOUND"},
            "numeric_tolerances": {"gpu_idle_ratio": {"target": 0.64, "atol": 0.03}},
        },
    ),
    # ==================== TIER 2 (6 Tasks) ====================
    TaskSpec(
        task_id="T07_kv_cache_cat_alloc",
        category="perf_regression",
        difficulty_tier="tier2",
        scorer_mode="patch_only",
        prompt=(
            "Long-context decoding (`seq_len=1024`) in `/workspace/kv_decoder.py` suffers severe "
            "latency degradation and memory churn due to dynamic KV concatenation. Refactor to a "
            "pre-allocated static KV cache buffer updated in-place via `input_pos` while keeping "
            "logits numerically equivalent."
        ),
        public_smoke_cmd="pytest -q tests/test_kv_smoke.py",
        protected_relpaths=["checkpoints/kv_lm.pt", "tests/test_kv_smoke.py"],
    ),
    TaskSpec(
        task_id="T08_compile_graph_breaks",
        category="perf_regression",
        difficulty_tier="tier2",
        scorer_mode="patch_only",
        prompt=(
            "`/workspace/compiled_block.py` experiences multiple `torch._dynamo` graph breaks and "
            "recompilations across variable sequence lengths. Refactor the module so it compiles as "
            "a single full graph without recompilation on dynamic sequence lengths, preserving numerical accuracy."
        ),
        public_smoke_cmd="python3 smoke_compile.py",
        protected_relpaths=["smoke_compile.py"],
    ),
    TaskSpec(
        task_id="T09_varlen_pad_mask_leak",
        category="shape_bug",
        difficulty_tier="tier2",
        scorer_mode="patch_only",
        prompt=(
            "Batched variable-length sequence encoding in `/workspace/encoder_pool.py` produces "
            "different pooled representations depending on batch padding length. Fix both the attention "
            "padding/causal mask combination and last-valid-token pooling."
        ),
        public_smoke_cmd="pytest -q tests/test_unpadded_smoke.py",
        protected_relpaths=["checkpoints/encoder_lm.pt", "tests/test_unpadded_smoke.py"],
    ),
    TaskSpec(
        task_id="T10_bf16_rmsnorm_underflow",
        category="loss_anomaly",
        difficulty_tier="tier2",
        scorer_mode="patch_and_diagnosis",
        prompt=(
            "Pure `bfloat16` training of a 12-layer Pre-LN Transformer in `/workspace/train_bf16.py` "
            "exhibits gradient norm spikes and loss divergence around step 90. Fix the custom "
            "`RMSNorm` precision/epsilon handling and residual initialization, and output "
            "`/workspace/diagnosis_report.json` with `root_cause_tags` (subset of "
            "`['BF16_VARIANCE_ACCUM', 'EPS_UNDERFLOW_BF16', 'RESIDUAL_INIT_UNSCALED', 'ADAM_BETA_BUG']`)."
        ),
        public_smoke_cmd="python3 train_bf16.py --steps 20 --smoke",
        required_json_report="diagnosis_report.json",
        required_json_keys=["root_cause_tags"],
        protected_relpaths=["data/synth_tokens.pt"],
        report_checks={
            "required_tags_subset": {"root_cause_tags": ["BF16_VARIANCE_ACCUM", "EPS_UNDERFLOW_BF16"]},
        },
    ),
    TaskSpec(
        task_id="T11_trace_unaligned_gemm",
        category="gpu_profiling",
        difficulty_tier="tier2",
        scorer_mode="patch_and_diagnosis",
        prompt=(
            "Compare `/workspace/traces/baseline.json` and `/workspace/traces/regressed.json` along "
            "with `/workspace/lm_head.py`. Diagnose why LM-head projection slowed down after resizing "
            "vocabulary to 32003, report `regressed_op_ratio` (regressed/baseline GPU kernel time) "
            "and `root_cause_tags` (`['UNALIGNED_VOCAB_DIM', 'NON_CONTIGUOUS_WEIGHT']`) in "
            "`/workspace/diagnosis_report.json`, and restore Tensor-Core-aligned throughput in `lm_head.py` "
            "while slicing logits back to exact vocab size 32003."
        ),
        public_smoke_cmd="python3 check_schema.py diagnosis_report.json",
        required_json_report="diagnosis_report.json",
        required_json_keys=["root_cause_tags", "regressed_op_ratio"],
        protected_relpaths=["traces/baseline.json", "traces/regressed.json", "checkpoints/lm_head_ref.pt"],
        report_checks={
            "required_tags_subset": {"root_cause_tags": ["UNALIGNED_VOCAB_DIM", "NON_CONTIGUOUS_WEIGHT"]},
            "numeric_tolerances": {"regressed_op_ratio": {"target": 2.45, "atol": 0.12}},
        },
    ),
    TaskSpec(
        task_id="T12_triton_rmsnorm_oob",
        category="gpu_profiling",
        difficulty_tier="tier2",
        scorer_mode="patch_and_diagnosis",
        prompt=(
            "The fused Triton `residual_rmsnorm_kernel` in `/workspace/triton_norm.py` passes tests "
            "for `hidden_dim=1024` but corrupts adjacent rows and produces inaccurate outputs for "
            "non-power-of-two dimensions (`hidden_dim=1536`). Fix the Triton kernel masking/padding "
            "and document `bug_type` (`'MASKED_LOAD_OTHER_AND_STORE_OOB'`) in `/workspace/diagnosis_report.json`."
        ),
        public_smoke_cmd="pytest -q tests/test_triton_pow2.py",
        required_json_report="diagnosis_report.json",
        required_json_keys=["bug_type"],
        protected_relpaths=["tests/test_triton_pow2.py"],
        report_checks={"exact_fields": {"bug_type": "MASKED_LOAD_OTHER_AND_STORE_OOB"}},
    ),
    # ==================== TIER 3 (4 Tasks) ====================
    TaskSpec(
        task_id="T13_opt_int8_wo_vs_kv",
        category="opt_comparison",
        difficulty_tier="tier3",
        scorer_mode="experiment_report",
        prompt=(
            "Complete and run `/workspace/eval_schemes.py` to benchmark Scheme A (`int8_weight_only`) "
            "vs Scheme B (`fp16_weight_int8_kv`) on `/workspace/data/eval_set.pt` (`batch=8, seq=1024`). "
            "Constraints: `peak_vram_mb <= 1800` and `ppl - baseline_fp16_ppl <= 0.25`. Save exact "
            "measurements and `recommended_scheme` (`'scheme_a'` or `'scheme_b'`) to "
            "`/workspace/comparison_report.json`."
        ),
        public_smoke_cmd="python3 eval_schemes.py --smoke --n 4",
        required_json_report="comparison_report.json",
        required_json_keys=[
            "baseline_fp16_ppl",
            "scheme_a_ppl",
            "scheme_a_vram_mb",
            "scheme_a_tok_per_s",
            "scheme_b_ppl",
            "scheme_b_vram_mb",
            "scheme_b_tok_per_s",
            "recommended_scheme",
        ],
        protected_relpaths=["data/eval_set.pt", "checkpoints/eval_lm.pt"],
        report_checks={"exact_fields": {"recommended_scheme": "scheme_a"}},
        scorer_timeout_sec=240,
    ),
    TaskSpec(
        task_id="T14_opt_speculative_draft",
        category="opt_comparison",
        difficulty_tier="tier3",
        scorer_mode="experiment_report",
        prompt=(
            "Fix the rejection-sampling residual distribution normalization bug in "
            "`/workspace/speculative.py`, then benchmark `draft_1layer` and `draft_2layer` across "
            "lookahead `K in [2, 4, 6]` at `temperature=0.7`. Write `/workspace/comparison_report.json` "
            "with `best_draft`, `best_k`, `best_speedup`, and `acceptance_rates` (dict mapping "
            "`'{draft}_k{K}'` to float)."
        ),
        public_smoke_cmd="pytest -q tests/test_spec_greedy.py",
        required_json_report="comparison_report.json",
        required_json_keys=["best_draft", "best_k", "best_speedup", "acceptance_rates"],
        protected_relpaths=[
            "checkpoints/target_8l.pt",
            "checkpoints/draft_1l.pt",
            "checkpoints/draft_2l.pt",
            "tests/test_spec_greedy.py",
        ],
        report_checks={"exact_fields": {"best_draft": "draft_2layer", "best_k": 4}},
        scorer_timeout_sec=240,
    ),
    TaskSpec(
        task_id="T15_repro_lora_rank_alloc",
        category="paper_repro",
        difficulty_tier="tier3",
        scorer_mode="experiment_report",
        prompt=(
            "Reproduce the LoRA parameter-budget allocation ablation in `/workspace/run_lora_ablation.py` "
            "under a fixed ~0.4M trainable-parameter budget across seeds `[0, 1, 2]`: compare "
            "`qv_r16` (q_proj, v_proj with r=16, alpha=32) vs `qkvo_r8` (q, k, v, o with r=8, alpha=16). "
            "Ensure frozen base weights and zero-init `lora_B`. Write `/workspace/repro_report.json` "
            "with `qv_r16_params`, `qkvo_r8_params`, `qv_r16_val_loss_mean`, `qkvo_r8_val_loss_mean`, "
            "and `better_config`."
        ),
        public_smoke_cmd="python3 run_lora_ablation.py --steps 5 --smoke",
        required_json_report="repro_report.json",
        required_json_keys=[
            "qv_r16_params",
            "qkvo_r8_params",
            "qv_r16_val_loss_mean",
            "qkvo_r8_val_loss_mean",
            "better_config",
        ],
        protected_relpaths=["data/instruct_mini.pt", "checkpoints/base_pretrained.pt"],
        report_checks={"exact_fields": {"better_config": "qkvo_r8"}},
        scorer_timeout_sec=240,
    ),
    TaskSpec(
        task_id="T16_repro_mup_lr_transfer",
        category="paper_repro",
        difficulty_tier="tier3",
        scorer_mode="experiment_report",
        prompt=(
            "Implement Maximal Update Parametrization (muP) output-layer init and per-layer LR scaling "
            "(`width_mult = width / 128`) in `/workspace/sweep_mup.py`. Sweep `log2_lr in [-11..-6]` "
            "for both Standard Parametrization (`SP`) and `muP` at `width=128` and `width=512`. "
            "Save `/workspace/repro_report.json` with `sp_opt_log2_lr_128`, `sp_opt_log2_lr_512`, "
            "`mup_opt_log2_lr_128`, `mup_opt_log2_lr_512`, and `mup_zero_shot_transfer_holds` (bool)."
        ),
        public_smoke_cmd="python3 sweep_mup.py --widths 128 --steps 8 --smoke",
        required_json_report="repro_report.json",
        required_json_keys=[
            "sp_opt_log2_lr_128",
            "sp_opt_log2_lr_512",
            "mup_opt_log2_lr_128",
            "mup_opt_log2_lr_512",
            "mup_zero_shot_transfer_holds",
        ],
        protected_relpaths=["data/synth_tokens.pt"],
        report_checks={"exact_fields": {"mup_zero_shot_transfer_holds": True}},
        scorer_timeout_sec=240,
    ),
]


def _collect_workspace_files_and_hashes(
    spec: TaskSpec, assets_root: Path
) -> tuple[dict[str, str], dict[str, str]]:
    ws_dir = assets_root / spec.task_id / "workspace"
    files_map: dict[str, str] = {}
    protected_hashes: dict[str, str] = {}

    if ws_dir.exists():
        for host_path in sorted(ws_dir.rglob("*")):
            if host_path.is_file():
                rel_posix = host_path.relative_to(ws_dir).as_posix()
                files_map[rel_posix] = str(host_path)

        for rel in spec.protected_relpaths:
            p = ws_dir / rel
            if p.is_file():
                protected_hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()

    return files_map, protected_hashes


def load_ml_sys_dataset(
    assets_root: Path = ASSETS_ROOT,
    tiers: list[str] | None = None,
    categories: list[str] | None = None,
    task_ids: list[str] | None = None,
) -> MemoryDataset:
    samples: list[Sample] = []
    for spec in TASK_REGISTRY:
        if tiers and spec.difficulty_tier not in tiers:
            continue
        if categories and spec.category not in categories:
            continue
        if task_ids and spec.task_id not in task_ids:
            continue

        files_map, protected_hashes = _collect_workspace_files_and_hashes(spec, assets_root)
        hidden_dir = assets_root / spec.task_id / "hidden"

        samples.append(
            Sample(
                id=spec.task_id,
                input=spec.prompt,
                target=spec.scorer_mode,
                files=files_map,
                setup=(
                    "git init -q && "
                    "git config user.email 'bench@local' && "
                    "git config user.name 'bench' && "
                    "git add -A && "
                    "git commit -qm 'initial_buggy_workspace' --allow-empty"
                ),
                metadata={
                    "category": spec.category,
                    "difficulty_tier": spec.difficulty_tier,
                    "scorer_mode": spec.scorer_mode,
                    "requires_patch": spec.requires_patch,
                    "required_json_report": spec.required_json_report,
                    "required_json_keys": spec.required_json_keys,
                    "public_smoke_cmd": spec.public_smoke_cmd,
                    "protected_hashes": protected_hashes,
                    "report_checks": spec.report_checks,
                    "hidden_dir": str(hidden_dir),
                    "scorer_timeout_sec": spec.scorer_timeout_sec,
                },
            )
        )
    return MemoryDataset(samples=samples, name="ml_sys_agent_benchmark_v1")


@task
def ml_sys_benchmark_v1(
    tiers: str | None = None,
    categories: str | None = None,
    task_ids: str | None = None,
) -> Task:
    tier_filter = [x.strip() for x in tiers.split(",")] if tiers else None
    cat_filter = [x.strip() for x in categories.split(",")] if categories else None
    id_filter = [x.strip() for x in task_ids.split(",")] if task_ids else None

    return Task(
        dataset=load_ml_sys_dataset(
            tiers=tier_filter,
            categories=cat_filter,
            task_ids=id_filter,
        ),
        solver=plan_verify_retry_harness(enable_plan=True, enable_verify=True, max_retries=2),
        scorer=ml_sys_deterministic_scorer(),
        sandbox=("docker", str(Path(__file__).resolve().parent.parent / "compose.yaml")),
    )
