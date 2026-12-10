from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Literal

from inspect_ai.model import (
    ChatMessageSystem,
    ChatMessageUser,
    CompactionEdit,
    compaction,
    execute_tools,
)
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import bash, text_editor
from inspect_ai.util import LimitExceededError, sandbox, span, token_limit

from solvers.pvr_harness import (
    PLAN_PROMPT,
    RETRY_FEEDBACK_TEMPLATE,
    _capture_workspace_snapshot,
    _run_verification_gate,
    _update_tool_telemetry,
    submit_solution,
)

ReasoningEffort = Literal["low", "medium", "high"]
TransitionAction = Literal["INITIAL", "LIGHT_NUDGE", "ESCALATE_DEEP", "CIRCUIT_BREAK", "FIXED_STEP"]


@dataclass
class AttemptSlice:
    attempt: int
    action: TransitionAction
    token_quota: int
    max_steps: int
    reasoning_effort: ReasoningEffort
    reasoning_tokens: int
    rationale: str


async def _probe_observable_complexity() -> dict[str, int | bool]:
    """Zero-leakage complexity probe using only observable workspace metrics."""
    probe_cmd = (
        "py_cnt=$(find . -maxdepth 4 \( -name '*.py' -o -name '*.cu' -o -name '*.cpp' \) | wc -l); "
        "trace_cnt=$(find . -maxdepth 4 \( -name '*trace*.json*' -o -name '*.nsys*' -o -name '*.pt.trace*' \) | wc -l); "
        "loc=$(find . -maxdepth 4 -name '*.py' -exec cat {} + 2>/dev/null | wc -l); "
        "cuda_ext=$(grep -rnE 'triton\.jit|load_inline|torch\.cuda\.Stream|nccl' . 2>/dev/null | head -n 20 | wc -l); "
        "echo \"${py_cnt},${trace_cnt},${loc},${cuda_ext}\""
    )
    res = await sandbox().exec(["bash", "-lc", probe_cmd], timeout=10)
    if not res.success:
        return {"file_count": 1, "trace_count": 0, "loc": 300, "low_level_hits": 0, "is_complex": False}

    parts = [p.strip() for p in res.stdout.strip().split(",")]
    nums = [int(x) if x.isdigit() else 0 for x in (parts + ["0", "0", "0", "0"])[:4]]
    is_complex = (nums[1] > 0) or (nums[2] > 800) or (nums[3] > 0) or (nums[0] > 8)
    return {
        "file_count": nums[0],
        "trace_count": nums[1],
        "loc": nums[2],
        "low_level_hits": nums[3],
        "is_complex": is_complex,
    }


async def _workspace_diff_fingerprint() -> str:
    res = await sandbox().exec(["bash", "-lc", "git diff --no-ext-diff | head -c 8000"], timeout=10)
    raw = res.stdout if res.success else ""
    return hashlib.sha256(raw.encode("utf-8", errors="ignore")).hexdigest()[:12]


class AdaptiveBudgetController:
    """Fixed vs Dynamic budget state machine."""

    PROCEDURAL_REASONS = {"UNVERIFIED_EDIT", "INVALID_SCHEMA", "INVALID_JSON", "MISSING_REPORT"}

    def __init__(
        self,
        policy: Literal["fixed", "dynamic"],
        base_token_budget: int = 120_000,
        max_retries: int = 2,
    ) -> None:
        self.policy = policy
        self.base_token_budget = base_token_budget
        self.max_retries = max_retries
        self.seen_failure_keys: list[str] = []

    def initial_slice(self, probe: dict[str, int | bool]) -> AttemptSlice:
        max_attempts = self.max_retries + 1
        if self.policy == "fixed":
            per_attempt = max(25_000, self.base_token_budget // max_attempts)
            return AttemptSlice(
                attempt=1,
                action="FIXED_STEP",
                token_quota=per_attempt,
                max_steps=16,
                reasoning_effort="medium",
                reasoning_tokens=4096,
                rationale="Uniform fixed allocation across attempts.",
            )

        if probe.get("is_complex", False):
            return AttemptSlice(
                attempt=1,
                action="INITIAL",
                token_quota=int(self.base_token_budget * 0.45),
                max_steps=16,
                reasoning_effort="medium",
                reasoning_tokens=4096,
                rationale="Complex workspace/trace detected -> medium initial slice.",
            )
        return AttemptSlice(
            attempt=1,
            action="INITIAL",
            token_quota=int(self.base_token_budget * 0.30),
            max_steps=12,
            reasoning_effort="low",
            reasoning_tokens=2048,
            rationale="Compact single-module workspace -> fast low-effort initial probe.",
        )

    def next_slice_after_gate(
        self,
        next_attempt: int,
        gate_reason: str,
        gate_details: str,
        diff_hash: str,
        attempt_tool_errors: int,
        total_edits: int,
    ) -> AttemptSlice:
        max_attempts = self.max_retries + 1
        tail_sig = hashlib.md5(gate_details[-400:].encode("utf-8", errors="ignore")).hexdigest()[:8]
        failure_key = f"{gate_reason}:{tail_sig}:{diff_hash}"
        repeated_stagnation = failure_key in self.seen_failure_keys
        self.seen_failure_keys.append(failure_key)

        if self.policy == "fixed":
            per_attempt = max(25_000, self.base_token_budget // max_attempts)
            return AttemptSlice(
                attempt=next_attempt,
                action="FIXED_STEP",
                token_quota=per_attempt,
                max_steps=16,
                reasoning_effort="medium",
                reasoning_tokens=4096,
                rationale="Fixed retry policy without early stop or escalation.",
            )

        if repeated_stagnation:
            return AttemptSlice(
                attempt=next_attempt,
                action="CIRCUIT_BREAK",
                token_quota=0,
                max_steps=0,
                reasoning_effort="low",
                reasoning_tokens=0,
                rationale=f"Identical gate signature & diff repeated ({failure_key}); circuit breaking.",
            )
        if attempt_tool_errors >= 4 and total_edits == 0:
            return AttemptSlice(
                attempt=next_attempt,
                action="CIRCUIT_BREAK",
                token_quota=0,
                max_steps=0,
                reasoning_effort="low",
                reasoning_tokens=0,
                rationale="High tool error rate with zero workspace edits; circuit breaking.",
            )

        if gate_reason in self.PROCEDURAL_REASONS:
            return AttemptSlice(
                attempt=next_attempt,
                action="LIGHT_NUDGE",
                token_quota=max(16_000, int(self.base_token_budget * 0.15)),
                max_steps=6,
                reasoning_effort="low",
                reasoning_tokens=1024,
                rationale=f"Procedural gate failure ({gate_reason}) -> lightweight nudge.",
            )

        return AttemptSlice(
            attempt=next_attempt,
            action="ESCALATE_DEEP",
            token_quota=max(45_000, int(self.base_token_budget * 0.50)),
            max_steps=18,
            reasoning_effort="high",
            reasoning_tokens=12_288,
            rationale=f"Technical failure ({gate_reason}) with state change -> escalate to high reasoning.",
        )


@solver
def budgeted_pvr_harness(
    budget_policy: Literal["fixed", "dynamic"] = "dynamic",
    base_token_budget: int = 120_000,
    max_retries: int = 2,
    enable_plan: bool = True,
    enable_verify: bool = True,
    cmd_timeout: int = 120,
    keep_recent_tool_uses: int = 6,
) -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        s = state.store
        s.set("harness_config", {
            "enable_plan": enable_plan,
            "enable_verify": enable_verify,
            "max_retries": max_retries,
            "budget_policy": budget_policy,
            "base_token_budget": base_token_budget,
        })
        s.set("verify_history", [])
        s.set("budget_trace", [])
        s.set("retry_count", 0)
        s.set("verified_submit", False)
        s.set("early_stop_reason", None)

        probe = await _probe_observable_complexity()
        s.set("complexity_probe", probe)

        controller = AdaptiveBudgetController(
            policy=budget_policy,
            base_token_budget=base_token_budget,
            max_retries=max_retries,
        )
        current_slice = controller.initial_slice(probe)

        active_tools = [bash(timeout=cmd_timeout), text_editor(), submit_solution()]
        compact = compaction(CompactionEdit(keep_tool_uses=keep_recent_tool_uses))

        state.messages.insert(
            0,
            ChatMessageSystem(
                content=(
                    "You are an ML Systems Engineer operating inside an offline GPU container. "
                    "Diagnose root causes empirically, keep edits surgical, verify numerically "
                    "and performance-wise in bash, then call `submit_solution`."
                )
            ),
        )

        if enable_plan:
            plan_effort: ReasoningEffort = (
                "medium" if (budget_policy == "fixed" or probe["is_complex"]) else "low"
            )
            try:
                with token_limit(16_000):
                    async with span("phase_plan", type="solver"):
                        snapshot = await _capture_workspace_snapshot()
                        state.messages.append(
                            ChatMessageUser(content=PLAN_PROMPT.format(workspace_snapshot=snapshot))
                        )
                        state.tools = []
                        state = await generate(state, reasoning_effort=plan_effort)
                        s.set("initial_plan", state.output.completion)
                        state.messages.append(
                            ChatMessageUser(
                                content="Execute your plan now using the tools. Call `submit_solution` when verified."
                            )
                        )
            except LimitExceededError:
                s.set("plan_truncated_by_slice", True)

        state.tools = active_tools
        max_attempts = (max_retries + 1) if enable_verify else 1

        for attempt in range(1, max_attempts + 1):
            s.set("pending_submit", False)
            slice_exceeded = False
            tokens_used_in_slice = 0
            err_before = int(s.get("attempt_tool_err_counter", 0))

            try:
                with token_limit(current_slice.token_quota) as slice_lim:
                    async with span(f"phase_act_attempt_{attempt}", type="solver"):
                        for _ in range(current_slice.max_steps):
                            state.messages = await compact(state.messages)
                            state = await generate(
                                state,
                                reasoning_effort=current_slice.reasoning_effort,
                                reasoning_tokens=current_slice.reasoning_tokens,
                            )

                            if not state.output.message.tool_calls:
                                state.messages.append(
                                    ChatMessageUser(
                                        content="Use tools to verify or call `submit_solution` now."
                                    )
                                )
                                continue

                            _update_tool_telemetry(state)
                            tool_result = await execute_tools(state.messages, state.tools)
                            for tm in tool_result.messages:
                                if getattr(tm, "error", None) is not None:
                                    s.set("attempt_tool_err_counter", int(s.get("attempt_tool_err_counter", 0)) + 1)
                            state.messages.extend(tool_result.messages)

                            if s.get("pending_submit", False):
                                break
                    tokens_used_in_slice = slice_lim.usage
            except LimitExceededError:
                slice_exceeded = True
                tokens_used_in_slice = current_slice.token_quota

            attempt_errs = int(s.get("attempt_tool_err_counter", 0)) - err_before
            trace_log = s.get("budget_trace", [])
            trace_log.append({
                **asdict(current_slice),
                "tokens_used_in_slice": tokens_used_in_slice,
                "slice_exceeded": slice_exceeded,
                "submitted": bool(s.get("pending_submit", False)),
            })
            s.set("budget_trace", trace_log)

            if not s.get("pending_submit", False):
                if budget_policy == "dynamic" and attempt < max_attempts:
                    diff_hash = await _workspace_diff_fingerprint()
                    next_s = controller.next_slice_after_gate(
                        next_attempt=attempt + 1,
                        gate_reason="SLICE_EXHAUSTED_NO_SUBMIT",
                        gate_details="Attempt consumed slice quota without calling submit_solution.",
                        diff_hash=diff_hash,
                        attempt_tool_errors=attempt_errs,
                        total_edits=int(s.get("edit_count", 0)),
                    )
                    if next_s.action != "CIRCUIT_BREAK":
                        s.set("retry_count", attempt)
                        current_slice = next_s
                        state.messages.append(
                            ChatMessageUser(
                                content=(
                                    "[HARNESS BUDGET CONTROLLER] Previous attempt exhausted its step/token slice "
                                    "before submission. Consolidate your findings, apply minimal fix, verify, "
                                    "and call `submit_solution`."
                                )
                            )
                        )
                        continue
                    s.set("early_stop_reason", next_s.rationale)
                s.set("exhausted_attempt_steps", True)
                break

            if not enable_verify:
                break

            async with span(f"phase_verify_attempt_{attempt}", type="solver"):
                passed, reason, details = await _run_verification_gate(state, cmd_timeout)
                history = s.get("verify_history", [])
                history.append({"attempt": attempt, "passed": passed, "reason": reason})
                s.set("verify_history", history)

                if passed:
                    s.set("verified_submit", True)
                    break

                if attempt >= max_attempts:
                    break

                diff_hash = await _workspace_diff_fingerprint()
                next_s = controller.next_slice_after_gate(
                    next_attempt=attempt + 1,
                    gate_reason=reason,
                    gate_details=details,
                    diff_hash=diff_hash,
                    attempt_tool_errors=attempt_errs,
                    total_edits=int(s.get("edit_count", 0)),
                )

                if next_s.action == "CIRCUIT_BREAK":
                    s.set("early_stop_reason", next_s.rationale)
                    break

                s.set("retry_count", attempt)
                current_slice = next_s
                state.messages.append(
                    ChatMessageUser(
                        content=RETRY_FEEDBACK_TEMPLATE.format(
                            attempt=attempt,
                            max_attempts=max_attempts,
                            gate_reason=f"{reason} (Next Budget Action: {next_s.action})",
                            details=details,
                        )
                    )
                )

        return state

    return solve
