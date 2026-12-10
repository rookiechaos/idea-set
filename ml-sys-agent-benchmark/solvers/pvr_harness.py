from __future__ import annotations

import json
from typing import Any

from inspect_ai.model import (
    ChatMessageSystem,
    ChatMessageUser,
    CompactionEdit,
    compaction,
    execute_tools,
)
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import Tool, bash, text_editor, tool
from inspect_ai.util import sandbox, span, store

PLAN_PROMPT = """Before modifying any files, analyze the task and workspace layout below.
Produce a concise engineering plan with three sections:
1. Root-Cause Hypotheses (ranked top 1-2 hypotheses and expected evidence)
2. Diagnostic & Modification Plan (exact files/functions to inspect or edit)
3. Verification Plan (exact command and metric/assertion to verify the fix without hidden tests)

Workspace snapshot:
{workspace_snapshot}
"""

RETRY_FEEDBACK_TEMPLATE = """[HARNESS VERIFICATION GATE FAILED - Attempt {attempt}/{max_attempts}]
Your submission was rejected by sandbox self-verification for the following reason:
- Gate Failure Type: {gate_reason}
- Details / Command Output:
```text
{details}
```
Analyze the failure above, update your fix or diagnostic report, re-run verification in bash, and call `submit_solution` again."""


@tool
def submit_solution() -> Tool:
    async def execute(summary: str, verify_cmd: str = "") -> str:
        """Submit your final fix or diagnostic report once verified in the sandbox.

        Args:
            summary: Concise explanation of root cause and changes made.
            verify_cmd: Exact bash command you ran in /workspace to verify correctness/performance.
        """
        s = store()
        s.set("pending_submit", True)
        s.set("submit_summary", summary)
        s.set("submit_verify_cmd", verify_cmd.strip())
        return "Submission received. Routing to Harness Verification Gate..."

    return execute


async def _capture_workspace_snapshot() -> str:
    res = await sandbox().exec(
        ["bash", "-lc", "find . -maxdepth 3 -not -path '*/.*' | sort | head -n 80"],
        timeout=15,
    )
    return res.stdout.strip() if res.success else "(workspace listing unavailable)"


async def _run_verification_gate(
    state: TaskState, cmd_timeout: int
) -> tuple[bool, str, str]:
    """Sandbox two-layer self-verification gate (never invokes external hidden Scorer)."""
    s = state.store
    edit_count: int = s.get("edit_count", 0)
    last_edit_seq: int = s.get("last_edit_seq", 0)
    last_test_seq: int = s.get("last_test_seq", 0)
    requires_patch: bool = bool(state.metadata.get("requires_patch", True))
    required_json: str | None = state.metadata.get("required_json_report")
    public_smoke_cmd: str | None = state.metadata.get("public_smoke_cmd")
    agent_verify_cmd: str = s.get("submit_verify_cmd", "")

    if requires_patch:
        diff_res = await sandbox().exec(["git", "status", "--porcelain"], timeout=15)
        if diff_res.returncode == 0 and not diff_res.stdout.strip() and edit_count == 0:
            return False, "EMPTY_PATCH", "No modified files detected in /workspace."

    if edit_count > 0 and last_test_seq < last_edit_seq:
        return (
            False,
            "UNVERIFIED_EDIT",
            "Files were edited after your last bash test run. Execute your test command before submitting.",
        )

    if required_json:
        cat_res = await sandbox().exec(["cat", required_json], timeout=10)
        if not cat_res.success:
            return False, "MISSING_REPORT", f"Required report file `{required_json}` not found."
        try:
            payload = json.loads(cat_res.stdout)
            required_keys = state.metadata.get("required_json_keys", [])
            missing = [k for k in required_keys if k not in payload]
            if missing:
                return False, "INVALID_SCHEMA", f"JSON missing required keys: {missing}"
        except json.JSONDecodeError as exc:
            return False, "INVALID_JSON", f"Failed to parse `{required_json}`: {exc}"

    check_cmd = public_smoke_cmd or agent_verify_cmd
    if check_cmd:
        exec_res = await sandbox().exec(["bash", "-lc", check_cmd], timeout=cmd_timeout)
        combined_out = (exec_res.stdout + "\n" + exec_res.stderr).strip()[-3000:]
        if not exec_res.success:
            return (
                False,
                f"SMOKE_CMD_EXIT_{exec_res.returncode}",
                f"Command `{check_cmd}` failed:\n{combined_out}",
            )
        if "nan" in combined_out.lower().split():
            return (
                False,
                "NUMERIC_NAN_DETECTED",
                f"Output of `{check_cmd}` contains NaN:\n{combined_out}",
            )

    return True, "PASSED", "All sandbox self-verification checks passed."


def _update_tool_telemetry(state: TaskState) -> None:
    """Track edit and test execution order for UNVERIFIED_SUBMIT detection."""
    s = state.store
    tool_calls = state.output.message.tool_calls or []
    seq: int = s.get("step_seq", 0)
    write_cmds = {"create", "str_replace", "insert", "undo_edit"}
    test_keywords = ("pytest", "python ", "python3 ", "torchrun ", "bash test")

    for tc in tool_calls:
        seq += 1
        args: dict[str, Any] = tc.arguments if isinstance(tc.arguments, dict) else {}
        if tc.function == "text_editor" and args.get("command") in write_cmds:
            s.set("edit_count", s.get("edit_count", 0) + 1)
            s.set("last_edit_seq", seq)
        elif tc.function == "bash":
            cmd_str = str(args.get("cmd", "")).strip()
            if any(kw in cmd_str for kw in test_keywords):
                s.set("test_run_count", s.get("test_run_count", 0) + 1)
                s.set("last_test_seq", seq)
            if any(op in cmd_str for op in ("sed -i", "cat <<", "patch ", "tee ")):
                s.set("edit_count", s.get("edit_count", 0) + 1)
                s.set("last_edit_seq", seq)
    s.set("step_seq", seq)


@solver
def plan_verify_retry_harness(
    enable_plan: bool = True,
    enable_verify: bool = True,
    max_retries: int = 2,
    max_steps_per_attempt: int = 20,
    cmd_timeout: int = 120,
    keep_recent_tool_uses: int = 6,
) -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        s = state.store
        s.set("harness_config", {
            "enable_plan": enable_plan,
            "enable_verify": enable_verify,
            "max_retries": max_retries,
        })
        s.set("verify_history", [])
        s.set("retry_count", 0)
        s.set("verified_submit", False)

        active_tools = [
            bash(timeout=cmd_timeout),
            text_editor(),
            submit_solution(),
        ]
        compact = compaction(CompactionEdit(keep_tool_uses=keep_recent_tool_uses))

        state.messages.insert(
            0,
            ChatMessageSystem(
                content=(
                    "You are an ML Systems Engineer operating inside an offline GPU container. "
                    "Diagnose root causes empirically, keep changes minimal, verify numerically "
                    "and performance-wise in bash, then call `submit_solution`."
                )
            ),
        )

        if enable_plan:
            async with span("phase_plan", type="solver"):
                snapshot = await _capture_workspace_snapshot()
                state.messages.append(
                    ChatMessageUser(content=PLAN_PROMPT.format(workspace_snapshot=snapshot))
                )
                state.tools = []
                state = await generate(state)
                s.set("initial_plan", state.output.completion)
                state.messages.append(
                    ChatMessageUser(
                        content="Execute your plan now using the tools. Call `submit_solution` when verified."
                    )
                )

        state.tools = active_tools
        max_attempts = (max_retries + 1) if enable_verify else 1

        for attempt in range(1, max_attempts + 1):
            s.set("pending_submit", False)

            async with span(f"phase_act_attempt_{attempt}", type="solver"):
                for _ in range(max_steps_per_attempt):
                    state.messages = await compact(state.messages)
                    state = await generate(state)

                    if not state.output.message.tool_calls:
                        state.messages.append(
                            ChatMessageUser(
                                content="Continue investigating with tools, or call `submit_solution` if finished."
                            )
                        )
                        continue

                    _update_tool_telemetry(state)
                    tool_result = await execute_tools(state.messages, state.tools)
                    state.messages.extend(tool_result.messages)

                    if s.get("pending_submit", False):
                        break

            if not s.get("pending_submit", False):
                s.set("exhausted_attempt_steps", True)
                break

            if not enable_verify:
                s.set("verified_submit", False)
                break

            async with span(f"phase_verify_attempt_{attempt}", type="solver"):
                passed, reason, details = await _run_verification_gate(state, cmd_timeout)
                history = s.get("verify_history", [])
                history.append({"attempt": attempt, "passed": passed, "reason": reason})
                s.set("verify_history", history)

                if passed:
                    s.set("verified_submit", True)
                    break

                if attempt < max_attempts:
                    s.set("retry_count", attempt)
                    state.messages.append(
                        ChatMessageUser(
                            content=RETRY_FEEDBACK_TEMPLATE.format(
                                attempt=attempt,
                                max_attempts=max_attempts,
                                gate_reason=reason,
                                details=details,
                            )
                        )
                    )

        return state

    return solve
