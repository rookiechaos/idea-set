#!/usr/bin/env python3
"""Week 3 paired runner: dual models x 3 budget policies (B0/B1/B2) with exact cache pricing."""

from __future__ import annotations

from pathlib import Path

from inspect_ai import Task, eval_set, task_with
from inspect_ai.model import ModelCost, set_model_cost

from solvers.budgeted_pvr_harness import budgeted_pvr_harness
from tasks.ml_sys_suite import ml_sys_benchmark_v1

MODELS = [
    "anthropic/claude-haiku-4-5",
    "anthropic/claude-sonnet-4-5",
]

MODEL_COSTS: dict[str, ModelCost] = {
    "anthropic/claude-haiku-4-5": ModelCost(
        input=1.00,
        output=5.00,
        input_cache_write=1.25,
        input_cache_read=0.10,
    ),
    "anthropic/claude-sonnet-4-5": ModelCost(
        input=3.00,
        output=15.00,
        input_cache_write=3.75,
        input_cache_read=0.30,
    ),
}


def register_pricing() -> None:
    for model_name, cost in MODEL_COSTS.items():
        set_model_cost(model_name, cost)


def build_budget_variants(base_task: Task, iso_cost_usd: float = 0.35) -> list[Task]:
    return [
        task_with(
            base_task,
            name="ml_sys__B0_fixed_token",
            solver=budgeted_pvr_harness(
                budget_policy="fixed",
                base_token_budget=120_000,
                max_retries=2,
            ),
            token_limit=140_000,
            cost_limit=None,
            time_limit=900,
        ),
        task_with(
            base_task,
            name="ml_sys__B1_fixed_isocost",
            solver=budgeted_pvr_harness(
                budget_policy="fixed",
                base_token_budget=180_000,
                max_retries=2,
            ),
            token_limit=None,
            cost_limit=iso_cost_usd,
            time_limit=900,
        ),
        task_with(
            base_task,
            name="ml_sys__B2_dynamic_isocost",
            solver=budgeted_pvr_harness(
                budget_policy="dynamic",
                base_token_budget=180_000,
                max_retries=2,
            ),
            token_limit=None,
            cost_limit=iso_cost_usd,
            time_limit=900,
        ),
    ]


def main() -> None:
    register_pricing()
    base_task = ml_sys_benchmark_v1()
    variants = build_budget_variants(base_task, iso_cost_usd=0.35)

    success, _logs = eval_set(
        tasks=variants,
        model=MODELS,
        epochs=2,
        log_dir=str(Path("./logs_week3")),
        max_sandboxes=1,
        max_tasks=1,
        fail_on_error=False,
    )
    if not success:
        raise SystemExit("Some evaluation tasks did not complete cleanly; re-run to resume via eval_set.")


if __name__ == "__main__":
    main()
