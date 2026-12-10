SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c

export PYTHONPATH := $(CURDIR)

PYTHON        ?= python3
INSPECT       ?= inspect
IMAGE_TAG     ?= ml-sys-bench-base:cuda12.4-py311
MAX_SANDBOXES ?= 1

MODEL_FAST     ?= anthropic/claude-haiku-4-5
MODEL_FRONTIER ?= anthropic/claude-sonnet-4-5
TOKEN_LIMIT    ?= 150000
TIME_LIMIT     ?= 900
EPOCHS_W2      ?= 1
EPOCHS_W4      ?= 5
N_BOOT         ?= 10000
CONSISTENCY_K  ?= 3

# Leave empty to run full 16-task suite; override e.g. ACTIVE_TASKS=T01_gqa_causal_broadcast,T03_amp_fp16_overflow
ACTIVE_TASKS ?=
TASK_FILTER  := $(if $(ACTIVE_TASKS),-T task_ids=$(ACTIVE_TASKS),)

.PHONY: help doctor snapshot-env docker-build preflight assets verify-suite \
        test-pipeline pipeline-ci eval-week1-baseline eval-week2-ablation \
        eval-week3-paired eval-week4-repeats analyze-week2 \
        analyze-week3 analyze-week4 analyze-transitions \
        analyze-all report full-benchmark clean-pyc clean-artifacts

help:
	@echo "ML Systems Agent Benchmark - Reproducible Workflow Targets:"
	@echo "  make pipeline-ci          Zero-LLM offline gate: doctor + docker-build + preflight + assets + verify-suite + test-pipeline"
	@echo "  make eval-week1-baseline  Week 1 H0_Baseline run"
	@echo "  make eval-week2-ablation  Week 2 same-model H0 vs H1 vs H2 Harness ablation"
	@echo "  make eval-week3-paired    Week 3 dual-model x 3 budget policies (B0/B1/B2) paired eval_set"
	@echo "  make eval-week4-repeats   Week 4 multi-seed (EPOCHS_W4=$(EPOCHS_W4)) repeats for uncertainty CI"
	@echo "  make analyze-all          Run all stats, Pareto frontier, forest plot & failure heatmaps"
	@echo "  make report               Render reports/TECH_REPORT.md from artifacts/"
	@echo "  make full-benchmark       End-to-end execution from offline build to report"

doctor:
	@command -v docker >/dev/null || (echo "ERROR: docker not installed" && exit 1)
	@command -v nvidia-smi >/dev/null || (echo "ERROR: nvidia-smi not available on host" && exit 1)
	@command -v $(INSPECT) >/dev/null || (echo "ERROR: inspect-ai CLI not found; run pip install -e ." && exit 1)
	@$(PYTHON) -c "import torch, numpy, matplotlib, inspect_ai; print('Host Python deps OK')"
	@nvidia-smi --query-gpu=index,name,driver_version,persistence_mode,clocks.current.graphics --format=csv

snapshot-env:
	@mkdir -p artifacts
	@$(PYTHON) -c 'import json, platform, subprocess, datetime, inspect_ai, torch; \
	sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip(); \
	doc = { \
	  "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), \
	  "git_commit": sh("git rev-parse HEAD || echo unversioned"), \
	  "git_dirty": bool(sh("git status --porcelain")), \
	  "docker_image_tag": "$(IMAGE_TAG)", \
	  "docker_image_id": sh("docker image inspect $(IMAGE_TAG) --format \"{{.Id}}\""), \
	  "gpu_inventory": sh("nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.gr --format=csv,noheader"), \
	  "host_python": platform.python_version(), \
	  "inspect_ai_version": inspect_ai.__version__, \
	  "host_torch_version": torch.__version__, \
	  "max_sandboxes": $(MAX_SANDBOXES) \
	}; \
	open("artifacts/repro_environment.json", "w").write(json.dumps(doc, indent=2)); \
	print("Saved environment fingerprint -> artifacts/repro_environment.json")'

docker-build:
	docker build -t $(IMAGE_TAG) .
	@IMG_ID=$$(docker image inspect $(IMAGE_TAG) --format '{{.Id}}'); \
	printf "BENCH_IMAGE=%s\n# Locked local image digest: %s\n" "$(IMAGE_TAG)" "$$IMG_ID" > .env; \
	echo "Locked $(IMAGE_TAG) ($$IMG_ID) in .env"

preflight:
	mkdir -p logs/preflight
	$(INSPECT) eval tasks/sandbox_check.py \
		--max-sandboxes 1 \
		--log-dir ./logs/preflight

assets:
	$(PYTHON) scripts/build_benchmark_assets.py --assets-root ./benchmark_assets --force --verify-oracles
	$(PYTHON) scripts/tier12_remaining_builders.py --assets-root ./benchmark_assets --force --verify-oracles
	$(PYTHON) scripts/tier23_builders.py --assets-root ./benchmark_assets --force --verify-oracles
	$(PYTHON) scripts/tier23_final4_builders.py --assets-root ./benchmark_assets --force --verify-oracles

verify-suite:
	$(PYTHON) scripts/verify_full_suite.py --assets-root ./benchmark_assets

test-pipeline:
	$(PYTHON) scripts/test_analysis_pipeline.py

pipeline-ci: doctor docker-build preflight assets verify-suite test-pipeline snapshot-env
	@echo "Offline zero-LLM verification gate PASSED."

eval-week1-baseline: snapshot-env
	mkdir -p logs/week1_baseline
	$(INSPECT) eval tasks/ml_sys_suite.py $(TASK_FILTER) \
		--model $(MODEL_FRONTIER) \
		-S enable_plan=false -S enable_verify=false \
		--max-sandboxes $(MAX_SANDBOXES) \
		--token-limit $(TOKEN_LIMIT) --time-limit $(TIME_LIMIT) \
		--log-dir ./logs/week1_baseline

eval-week2-ablation: snapshot-env
	mkdir -p logs/week2_ablation
	$(INSPECT) eval tasks/ml_sys_suite.py $(TASK_FILTER) \
		--model $(MODEL_FRONTIER) --epochs $(EPOCHS_W2) \
		-S enable_plan=false -S enable_verify=false \
		--max-sandboxes $(MAX_SANDBOXES) \
		--token-limit $(TOKEN_LIMIT) --time-limit $(TIME_LIMIT) \
		--log-dir ./logs/week2_ablation
	$(INSPECT) eval tasks/ml_sys_suite.py $(TASK_FILTER) \
		--model $(MODEL_FRONTIER) --epochs $(EPOCHS_W2) \
		-S enable_plan=true -S enable_verify=false \
		--max-sandboxes $(MAX_SANDBOXES) \
		--token-limit $(TOKEN_LIMIT) --time-limit $(TIME_LIMIT) \
		--log-dir ./logs/week2_ablation
	$(INSPECT) eval tasks/ml_sys_suite.py $(TASK_FILTER) \
		--model $(MODEL_FRONTIER) --epochs $(EPOCHS_W2) \
		-S enable_plan=true -S enable_verify=true -S max_retries=2 \
		--max-sandboxes $(MAX_SANDBOXES) \
		--token-limit $(TOKEN_LIMIT) --time-limit $(TIME_LIMIT) \
		--log-dir ./logs/week2_ablation

eval-week3-paired: snapshot-env
	$(PYTHON) scripts/run_week3_paired.py

eval-week4-repeats: snapshot-env
	mkdir -p logs/week4_repeats
	$(INSPECT) eval tasks/ml_sys_suite.py $(TASK_FILTER) \
		--model $(MODEL_FRONTIER) --epochs $(EPOCHS_W4) \
		-S enable_plan=false -S enable_verify=false \
		--max-sandboxes $(MAX_SANDBOXES) \
		--token-limit $(TOKEN_LIMIT) --time-limit $(TIME_LIMIT) \
		--log-dir ./logs/week4_repeats
	$(INSPECT) eval tasks/ml_sys_suite.py $(TASK_FILTER) \
		--model $(MODEL_FRONTIER) --epochs $(EPOCHS_W4) \
		-S enable_plan=true -S enable_verify=true -S max_retries=2 \
		--max-sandboxes $(MAX_SANDBOXES) \
		--token-limit $(TOKEN_LIMIT) --time-limit $(TIME_LIMIT) \
		--log-dir ./logs/week4_repeats

analyze-week2:
	$(PYTHON) scripts/analyze_week2.py --log-dir ./logs/week2_ablation --out-dir ./artifacts/week2

analyze-week3:
	$(PYTHON) scripts/analyze_week3_paired.py --log-dir ./logs_week3

STAT_LOG_DIR ?= ./logs_week3

analyze-week4:
	$(PYTHON) scripts/analyze_week4_stats.py \
		--log-dir $(STAT_LOG_DIR) \
		--out-dir ./artifacts/week4 \
		--n-boot $(N_BOOT) \
		--consistency-k $(CONSISTENCY_K) \
		--bootstrap-stages 2
	$(PYTHON) scripts/plot_week4_pareto.py \
		--in-dir ./artifacts/week4 \
		--out-prefix ./artifacts/week4/week4_pareto_and_paired

analyze-transitions:
	$(PYTHON) scripts/analyze_failure_transitions.py \
		--log-dirs ./logs/week2_ablation ./logs_week3 \
		--pairing-mode task_expected \
		--out-dir ./artifacts/transitions

analyze-all: analyze-week2 analyze-week3 analyze-week4 analyze-transitions
	mkdir -p reports/figures
	cp -f artifacts/week4/week4_pareto_and_paired.* reports/figures/
	cp -f artifacts/transitions/failure_transitions_overview.* reports/figures/
	@echo "Synced publication figures -> reports/figures/"

report: analyze-all
	$(PYTHON) scripts/render_tech_report.py \
		--template ./reports/TECH_REPORT_TEMPLATE.md \
		--artifacts-dir ./artifacts \
		--out ./reports/TECH_REPORT.md \
		--allow-partial

full-benchmark: pipeline-ci eval-week2-ablation eval-week3-paired report

clean-pyc:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +

clean-artifacts: clean-pyc
	rm -rf artifacts/* reports/figures/*
