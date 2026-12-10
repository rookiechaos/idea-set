# Technical Report: ML Systems Agent Benchmark (Phase 1 Exploratory Loop)

- **Repository Commit / Image Digest:** `<git-sha>` / `ml-sys-bench-base@sha256:<digest>` (auto-extracted from `artifacts/repro_environment.json`)
- **Hardware Testbed:** 1x `<GPU SKU, e.g., NVIDIA A100-SXM4-80GB>`, Driver `<version>`, Locked Graphics Clock `<MHz>`, `max_sandboxes=1`
- **Task Suite Scope:** $N = 16$ deterministic ML Systems tasks (`Tier-1 : Tier-2 : Tier-3 = 6 : 6 : 4`), $K = <3\text{--}5>$ repeated seeds per configuration
- **Epistemic Scope & Non-Claim Statement:** Phase 1 establishes an isolated, zero-leakage evaluation and attribution loop for ML engineering and micro-research workflows. Given $N = 16$ controlled tasks, findings diagnose **harness mechanism efficacy and quality–cost trade-offs** on single-GPU workloads and **must not** be extrapolated as universal model capability rankings.

---

## 1. Executive Summary

- **Harness Ablation (RQ1):** Relative to `H0_Baseline`, adding sandbox self-verification and bounded retries (`H2_Full_PVR`) changed paired `Pass@1` by **`<+XX.X>%`** (95% Paired BCa CI: `[<lo>, <hi>]%`, Sign-Flip $p_{\text{Holm}} = <p>$), reducing `UNVERIFIED_SUBMIT` from `<X.X>%` to `<0.0>%`.
- **Dynamic Budget Allocation (RQ2):** Under an iso-cost ceiling of `$0.35 / task`, `B2_dynamic_isocost` achieved a Cost-per-Solved-Task (CPS) of **`$<X.XX>$`** vs. **`$<Y.YY>$`** under `B1_fixed_isocost`, cutting mean sunk spend on failed runs by **`<SUNK_SAVED>%`** via stagnation circuit-breaking (`<0>` circuit-break rate).
- **Model × Harness Trade-off (RQ3):** On Tier-1/2 engineering bugs, `<Model_Fast> + B2_dynamic` reached `<XX.X>%` `Pass@1` at `$<X.XX>` CPS; however, on Tier-3 multi-constraint optimization and paper reproduction tasks, `<Model_Frontier> + B2_dynamic` maintained a paired advantage of `<+XX.X>%` (`P(Pareto) = <XX>%`).
- **Variance Attribution:** Two-stage variance decomposition shows **`<TASK_VAR>%`** of estimator variance originates from cross-task heterogeneity and **`<SEED_VAR>%`** from intra-task seed stochasticity, indicating that Phase 2 should prioritize `<expanding held-out task count N / stabilizing high-variance agent trajectories>`.

---

## 2. Research Questions & Falsifiable Hypotheses

| ID | Research Question | Falsifiable Hypothesis | Primary Test & Rejection Criterion |
| :--- | :--- | :--- | :--- |
| **RQ1** | Does structured Planning + Sandbox Self-Verification (`PVR`) improve reliability without hidden-scorer leakage? | **H1a:** Upfront zero-edit planning reduces `WRONG_DIAGNOSIS`.<br>**H1b:** Two-layer sandbox verification eliminates `UNVERIFIED_SUBMIT` and rescues `REGRESSION_INTRODUCED`. | Same-model paired comparison (`H0` vs. `H1` vs. `H2`); rejected if paired $\Delta \text{Pass@1}$ 95% CI spans $\le 0$ or `Relapsed Passes > 0`. |
| **RQ2** | Can observable runtime probes and gate-state transitions allocate compute more efficiently than uniform budgets? | **H2:** `B2_dynamic_isocost` lowers `Sunk $/Fail` and `CPS` relative to `B1_fixed_isocost` without reducing `Pass@1`. | Paired audit on `(task_id, epoch)`; rejected if `Regressed (Dyn- / Fix+) > 0` or `Persistent-Fail ΔCost >= 0`. |
| **RQ3** | To what extent can harness retries + dynamic budgeting compensate for base model capability gaps under equal USD limits? | **H3:** `<Model_Fast>` matches `<Model_Frontier>` under `$0.35` iso-cost on single-module faults (Tier-1) but diverges on coupled/research tasks (Tier-2/3). | Stratified head-to-head discordant pairs & Exact/Mid-$p$ McNemar test across Tier-1 vs. Tier-2/3. |

---

## 3. Benchmark Architecture & Anti-Hacking Controls

### 3.1 Task Suite Stratification (6 Categories × 6:6:4 Difficulty Split)

| Category | Tier-1 (Single-Point / Direct Evidence) | Tier-2 (Coupled / Compiler / Kernel OOB) | Tier-3 (Multi-Constraint Opt / Paper Repro) | Primary Verification Signal |
| :--- | :--- | :--- | :--- | :--- |
| **Tensor Shape & Masking** | `T01` GQA broadcast & causal leak<br>`T02` RoPE KV-cache offset | `T09` Varlen right-pad pooling & mask leak | — | Autograd future/pad zero-gradient + reference `assert_close` |
| **Training Loss Anomaly** | `T03` FP16 AMP scale overflow<br>`T04` Grad accum & WD leak | `T10` Pure BF16 RMSNorm variance underflow | — | Root-cause enum JSON + fixed-seed convergence |
| **Inference / Compile Perf** | `T05` Per-token Host-Device sync | `T07` Static in-place KV buffer<br>`T08` `torch.compile` 0 graph breaks | — | Token equivalence + CUDA sync/alloc count + interleaved median speedup |
| **GPU Profiling & Kernels** | `T06` Kineto DataLoader CPU stall | `T11` Unaligned vocab GEMM trace<br>`T12` Triton RMSNorm non-pow2 OOB | — | Read-only trace idle ratio / 2D & 1D canary sentinel buffer check |
| **Optimization Comparison** | — | — | `T13` INT8 WO vs. INT8 KV<br>`T14` Speculative decoding $(Draft, K)$ | Live hidden rerun metric cross-check + constrained selection |
| **Paper Micro-Reproduction** | — | — | `T15` LoRA rank budget (`qv` vs `qkvo`)<br>`T16` $\mu$P zero-shot LR transfer | Frozen-backbone/step-0 structural audit + 3-seed ablation alignment |

### 3.2 Four Isolation & Integrity Invariants

1. **Zero Oracle Leakage in Retry Loops:** `pvr_harness` and `budgeted_pvr_harness` rely strictly on `public_smoke_cmd`, `git status` telemetry, JSON schema checks, and agent-authored tests. `ml_sys_deterministic_scorer` runs **once** post-termination.
2. **Physical Host/Container Split & Tamper Hashing:** `hidden/` never mounts during `Solver` execution. Protected traces, weights, and datasets are verified via host-side SHA-256 digests (`manifest.json`) prior to scoring; `diagnosis_only` tasks (`T06`) additionally enforce zero `git diff`.
3. **Hermetic Offline GPU Container:** Executed under `network_mode: none` and `PIP_NO_INDEX=1`, validated prior to runs by `tasks/sandbox_check.py` (`P01`–`P06`).
4. **Dual-Oracle Pre-Verification:** Every task passes automated offline invariant checks (`Buggy Workspace -> FAIL`, `Gold Reference Patch -> PASS`) before entering LLM evaluation.

---

## 4. Experimental Protocol & Cost Accounting

- **Cache-Aware USD Cost Formula:** Using Inspect AI `ModelUsage` (where `input_tokens` already excludes cached tokens), sample cost is computed as:
  $$\text{Cost}_{\text{USD}} = \frac{N_{\text{in\_full}} P_{\text{in}} + N_{\text{cache\_w}} P_{\text{cw}} + N_{\text{cache\_r}} P_{\text{cr}} + N_{\text{out}} P_{\text{out}}}{10^6}$$
- **Wall-Clock Separation:** `ModelEvent.working_time` (LLM inference latency) and `ToolEvent.working_time` (GPU sandbox execution latency) are aggregated separately.

---

## 5. Empirical Results

### 5.1 Week 2: Same-Model Harness Ablation (`<Model_Frontier>`)

*Populate from `artifacts/week2/sample_metrics.csv`:*

| Harness Variant | Tasks ($N \times K$) | Pass@1 | Cache Hit % | Mean Cost ($) | Phase Cost Split (`Plan / Act / Verify`) | Mean Retries | LLM / Sandbox Time (s) | Top Failure Mode |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `H0_Baseline` | `<16>` | `<XX.X>%` | `<XX.X>%` | `$<0.XXXX>` | `$0.000 / $<X> / $0.000` | `0.00` | `<XX>s / <YY>s` | `<UNVERIFIED_SUBMIT>` |
| `H1_Plan_Only` | `<16>` | `<XX.X>%` | `<XX.X>%` | `$<0.XXXX>` | `$<X> / $<Y> / $0.000` | `0.00` | `<XX>s / <YY>s` | `<WRONG_DIAGNOSIS>` |
| `H2_Full_PVR` | `<16>` | `<XX.X>%` | `<XX.X>%` | `$<0.XXXX>` | `$<X> / $<Y> / $<Z>` | `<X.XX>` | `<XX>s / <YY>s` | `<WRONG_DIAGNOSIS>` |

### 5.2 Week 3–4: Model × Budget Uncertainty & Quality–Cost Pareto Frontier

*Populate from `artifacts/week4/week4_config_summary.csv` and `week4_paired_tests.csv`:*

| Configuration (`★` = Empirical Pareto) | Pass@1 (95% Stratified BCa CI) | $\text{Pass}^3$ Consistency (95% CI) | Mean Cost $ (95% CI) | CPS ($ / Solved) | Seed Var % | $P(\text{Pareto})$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `<haiku-4-5 \| B1_fixed_isocost>` | `<XX.X>% [<lo>, <hi>]` | `<XX.X>% [<lo>, <hi>]` | `$<0.XXX> [<lo>, <hi>]` | `$<0.XXX>` | `<XX.X>%` | `<XX.X>%` |
| `<sonnet-4-5 \| B2_dynamic_isocost> ★` | `<XX.X>% [<lo>, <hi>]` | `<XX.X>% [<lo>, <hi>]` | `$<0.XXX> [<lo>, <hi>]` | `$<0.XXX>` | `<XX.X>%` | `<XX.X>%` |

#### Task-Paired Hypothesis Tests (Controlling Cross-Task Difficulty Variance)

| Paired Comparison ($B$ vs. $A$) | Paired $\Delta \text{Pass@1}$ (95% BCa CI) | Majority Wins ($B+ / A+$) | Exact / Mid-$p$ McNemar | Exact Sign-Flip $p$ ($p_{\text{Holm}}$) | Paired $\Delta \text{Cost}$ / Task |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `<sonnet H2>` vs. `<sonnet H0>` | `<+XX.X>% [<lo>, <hi>]` | `<b / a>` | `<0.XXXX>` | `<0.XXXX> (<0.XXXX>)` | `<+0.XXXX>$` |

![Quality-Cost Pareto Frontier and Task-Paired Forest Plot](figures/week4_pareto_and_paired.png)

### 5.3 Failure-Mode Rise-and-Fall & Transition Matrix Analysis

*Populate from `artifacts/transitions/failure_distribution_summary.csv`:*

| Configuration | PASSED | `UNVERIFIED_SUBMIT` | `REGRESSION_INTRODUCED` | `WRONG_DIAGNOSIS` | `ENV_TOOL_ERROR` | `BUDGET_EXHAUSTED` | Sunk $ / Fail | Circuit-Break % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `<H0_Baseline>` | `<XX.X>%` | `<XX.X>%` | `<XX.X>%` | `<XX.X>%` | `<XX.X>%` | `<XX.X>%` | `$<0.XXX>` | `0.0%` |

![Failure-Mode Rise-and-Fall and 6x6 Transition Heatmaps](figures/failure_transitions_overview.png)

#### Qualitative Trajectory Case Studies
- **Case Study 1 — Rescued Quiet Regression (`<e.g., T01 or T12>`):** `<Describe how H0 submitted after passing the shape/pow2 smoke test, whereas H2/B2 caught the causal leak or non-pow2 OOB write on Attempt 2.>`
- **Case Study 2 — Persistent Failure & Circuit-Break Savings (`<e.g., T15 or T16>`):** `<Describe a Tier-3 failure where identical gate error fingerprints and unchanged git diff hashes triggered CIRCUIT_BREAK after Attempt 2, saving $0.XX without harming pass rate.>`

---

## 6. Threats to Validity

### 6.1 Construct Validity
1. **Controlled Fault Injection vs. Organic Codebase Entropy:** Phase 1 tasks inject 1–3 mechanistic root causes into compact modules (300–800 LoC) for unambiguous attribution; real ML incidents span broader repositories.
2. **Deterministic Proxy Metrics vs. Production SLA:** Structural counters (`cudaStreamSynchronize`, `graph_break_count == 0`, alloc growth) suppress hardware noise but do not capture multi-tenant tail latency (P99).
3. **Cache-Dependent USD Cost Accounting:** Costs depend heavily on prompt-cache hit rates (`70%–90%`); long training pauses exceeding cache TTL can raise USD spend $2\times\text{--}4\times$.

### 6.2 Internal Validity
1. **GPU Thermal / Boost-Clock Drift:** Mitigated via `max_sandboxes=1`, `P06_gpu_clock_stability` (`CV < 0.10`), locked GPU clocks, and interleaved same-session reference measurement.
2. **Context Compaction Side Effects:** `CompactionEdit(keep_tool_uses=6)` caps token growth from profiler traces but may occasionally fold earlier diagnostic context.
3. **Verification Gate Asymmetry:** Executable code tasks receive concrete runtime smoke feedback at the gate, whereas `diagnosis_only` tasks (`T06`) only check JSON schema.

### 6.3 Statistical Conclusion Validity
1. **Limited Power at $N = 16$ Tasks:** Marginal 95% CIs are wide ($\pm 15\%\text{--}20\%$); paired tests have power primarily for large effects ($\ge 4\text{--}5$ net discordant tasks).
2. **Pseudoreplication Avoidance:** All CIs use task-clustered 2-stage stratified bootstrap; McNemar uses task-level majority vote; transition matrices normalize each task cluster to weight $1/N$.
3. **Multiple Hypothesis Testing:** Raw permutation $p$-values are reported alongside Holm-Bonferroni adjusted $p_{\text{Holm}}$.

### 6.4 External Validity
1. **Single-GPU Scope:** Distributed failure modes (`NCCL` deadlocks, FSDP/ZeRO sharding bugs, straggler ranks) are deferred to Phase 2.
2. **Hermetic Container:** Excludes CUDA/wheel environment debugging by design to isolate algorithmic/systems reasoning.
3. **Ecosystem Bias:** Co-designed around PyTorch/Triton idioms rather than C++/CUDA/XLA stacks.

---

## 7. Phase-2 Expansion Criteria & Reproduction Checklist

- **If `Seed Var % < 20%`:** Freeze `epochs = 3` and expand $N$ from `16` to `48–60` held-out tasks (including multi-GPU `NCCL` workloads).
- **If `Seed Var % >= 30%` or `Pass^3 << Pass@1`:** Stabilize harness prompting and tool output handling on the 16-task dev loop first.

### Reviewer Reproduction Checklist
- [ ] `artifacts/repro_environment.json` committed with `git_dirty == false` and locked Docker `@sha256` digest.
- [ ] `make pipeline-ci` passes all 6 `sandbox_check` probes (`P01`–`P06`) and dual-oracle invariant checks (`Buggy -> FAIL`, `Gold -> PASS`).
- [ ] All performance-sensitive runs executed with `MAX_SANDBOXES=1` on a quiet GPU with locked application clocks.
- [ ] Raw `.eval` logs archived alongside `artifacts/week4/*.csv` and `reports/figures/*.pdf`.
