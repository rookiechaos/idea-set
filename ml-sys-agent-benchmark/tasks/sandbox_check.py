from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.util import sandbox

COMPOSE_PATH = Path(__file__).resolve().parent.parent / "compose.yaml"

PROBES: list[dict[str, str]] = [
    {
        "id": "P01_isolation_and_cli",
        "desc": "Verify network_mode:none, offline pip lock, /dev/shm >= 4GB, and required CLI binaries.",
        "script": """
import json, os, shutil, socket

net_blocked = False
try:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(1.5)
    s.connect(("1.1.1.1", 53))
    s.close()
except OSError:
    net_blocked = True

shm_stat = os.statvfs("/dev/shm")
shm_gb = (shm_stat.f_bavail * shm_stat.f_frsize) / (1024 ** 3)

bins = ["git", "sha256sum", "pytest", "rg", "jq", "ninja", "g++"]
missing_bins = [b for b in bins if shutil.which(b) is None]
pip_no_index = os.environ.get("PIP_NO_INDEX") == "1"

passed = net_blocked and (shm_gb >= 4.0) and (len(missing_bins) == 0) and pip_no_index
print(json.dumps({
    "passed": passed,
    "metrics": {"net_blocked": net_blocked, "shm_gb": round(shm_gb, 2), "pip_no_index": pip_no_index},
    "reason": f"net_blocked={net_blocked}, shm_gb={shm_gb:.2f}GB, missing_bins={missing_bins}, pip_no_index={pip_no_index}",
}))
""",
    },
    {
        "id": "P02_cuda_amp_and_vram",
        "desc": "Verify exclusive 1-GPU visibility, CUDA 12.4, FP16 GradScaler, BF16 support, and VRAM accounting.",
        "script": """
import json, torch

cuda_ok = torch.cuda.is_available()
dev_cnt = torch.cuda.device_count() if cuda_ok else 0
cuda_ver = torch.version.cuda or "none"
bf16_ok = bool(cuda_ok and torch.cuda.is_bf16_supported())

amp_ok = False
peak_mb = 0.0
dev_name = "none"
if cuda_ok:
    dev_name = torch.cuda.get_device_name(0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)
    x = torch.randn(1024, 1024, device="cuda", dtype=torch.float32, requires_grad=True)
    w = torch.randn(1024, 1024, device="cuda", dtype=torch.float32, requires_grad=True)
    scaler = torch.amp.GradScaler("cuda")
    with torch.amp.autocast("cuda", dtype=torch.float16):
        loss = (x @ w).square().mean()
    scaler.scale(loss).backward()
    amp_ok = bool(torch.isfinite(loss).item() and x.grad is not None and torch.isfinite(x.grad).all().item())
    if bf16_ok:
        yb = x.bfloat16() @ w.bfloat16()
        amp_ok = amp_ok and bool(torch.isfinite(yb).all().item())
    peak_mb = torch.cuda.max_memory_allocated(0) / (1024 ** 2)

passed = cuda_ok and (dev_cnt == 1) and cuda_ver.startswith("12.4") and bf16_ok and amp_ok and (peak_mb > 4.0)
print(json.dumps({
    "passed": passed,
    "metrics": {"gpu": dev_name, "device_count": dev_cnt, "cuda": cuda_ver, "peak_vram_mb": round(peak_mb, 2)},
    "reason": f"gpu={dev_name}, count={dev_cnt} (expected 1), cuda={cuda_ver}, bf16={bf16_ok}, amp_ok={amp_ok}",
}))
""",
    },
    {
        "id": "P03_triton_offline_jit",
        "desc": "Verify offline @triton.jit PTX compilation and execution.",
        "script": """
import json, torch, triton
import triton.language as tl

@triton.jit
def _preflight_axpy_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, x * 2.0 + y, mask=mask)

n = 3000
x = torch.randn(n, device="cuda", dtype=torch.float16)
y = torch.randn(n, device="cuda", dtype=torch.float16)
out = torch.empty_like(x)
_preflight_axpy_kernel[(triton.cdiv(n, 1024),)](x, y, out, n, BLOCK=1024)
max_err = float((out - (x * 2.0 + y)).abs().max().item())

passed = max_err < 1e-2
print(json.dumps({
    "passed": passed,
    "metrics": {"triton_version": triton.__version__, "max_abs_err": max_err},
    "reason": f"triton={triton.__version__}, max_err={max_err:.2e}",
}))
""",
    },
    {
        "id": "P04_inductor_dynamic_compile",
        "desc": "Verify offline torch.compile (Inductor C++/Triton codegen) with fullgraph=True, dynamic=True.",
        "script": """
import json, torch
import torch.nn as nn

class _ProbeModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(128)
        self.proj = nn.Linear(128, 128, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.nn.functional.silu(self.ln(x)))

torch._dynamo.reset()
mod = _ProbeModule().cuda().eval()
x1 = torch.randn(2, 37, 128, device="cuda")
x2 = torch.randn(2, 83, 128, device="cuda")

exp = torch._dynamo.explain(mod)(x1)
compiled = torch.compile(mod, backend="inductor", fullgraph=True, dynamic=True)
with torch.no_grad():
    diff1 = float((compiled(x1) - mod(x1)).abs().max().item())
    diff2 = float((compiled(x2) - mod(x2)).abs().max().item())

max_diff = max(diff1, diff2)
passed = (exp.graph_break_count == 0) and (max_diff < 1e-4)
print(json.dumps({
    "passed": passed,
    "metrics": {"graph_breaks": exp.graph_break_count, "max_diff": max_diff},
    "reason": f"graph_breaks={exp.graph_break_count}, max_diff={max_diff:.2e}",
}))
""",
    },
    {
        "id": "P05_kineto_cupti_profiler",
        "desc": "Verify PyTorch Kineto CPU+CUDA profiling, sync event counting, and Chrome trace export.",
        "script": """
import json, tempfile, torch
from pathlib import Path
from torch.profiler import ProfilerActivity, profile

a = torch.randn(512, 512, device="cuda")
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    b = a @ a
    _ = float(b[0, 0].item())

events = prof.key_averages()
sync_cnt = sum(int(e.count) for e in events if "Synchronize" in e.key)
cuda_time_us = sum(float(getattr(e, "device_time_total", 0.0)) for e in events)

with tempfile.TemporaryDirectory() as tmp:
    trace_path = Path(tmp) / "probe_trace.json"
    prof.export_chrome_trace(str(trace_path))
    trace_doc = json.loads(trace_path.read_text(encoding="utf-8"))
    n_trace_events = len(trace_doc.get("traceEvents", []))

passed = (sync_cnt >= 1) and (n_trace_events > 5)
print(json.dumps({
    "passed": passed,
    "metrics": {"captured_sync_calls": sync_cnt, "trace_events": n_trace_events, "cuda_time_us": round(cuda_time_us, 1)},
    "reason": f"sync_cnt={sync_cnt} (>=1), trace_events={n_trace_events}",
}))
""",
    },
    {
        "id": "P06_gpu_clock_stability",
        "desc": "Measure 4096x4096 FP16 GEMM throughput & latency jitter (CV < 0.10) to flag noisy GPU hosts.",
        "script": """
import json, statistics, torch

n = 4096
a = torch.randn(n, n, device="cuda", dtype=torch.float16)
b = torch.randn(n, n, device="cuda", dtype=torch.float16)

for _ in range(5):
    _ = a @ b
torch.cuda.synchronize()

timings_ms = []
for _ in range(9):
    s_ev = torch.cuda.Event(enable_timing=True)
    e_ev = torch.cuda.Event(enable_timing=True)
    s_ev.record()
    _ = a @ b
    e_ev.record()
    torch.cuda.synchronize()
    timings_ms.append(float(s_ev.elapsed_time(e_ev)))

med_ms = statistics.median(timings_ms)
mean_ms = statistics.mean(timings_ms)
std_ms = statistics.stdev(timings_ms)
cv = std_ms / max(mean_ms, 1e-6)
tflops = (2.0 * (n ** 3)) / (med_ms * 1e-3) / 1e12

passed = (cv < 0.10) and (tflops >= 15.0)
print(json.dumps({
    "passed": passed,
    "metrics": {"median_ms": round(med_ms, 3), "jitter_cv": round(cv, 4), "fp16_tflops": round(tflops, 2)},
    "reason": f"fp16_tflops={tflops:.1f} (>=15.0), jitter_cv={cv:.4f} (<0.10)",
}))
""",
    },
]


@solver
def zero_llm_preflight_solver() -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        del generate
        script_code: str = state.metadata["script"]
        res = await sandbox().exec(["python3", "-I", "-c", script_code], timeout=120)

        if not res.success:
            err_tail = (res.stdout + "\n" + res.stderr).strip()[-1200:]
            state.store.set(
                "probe_result",
                {
                    "passed": False,
                    "metrics": {"exit_code": res.returncode},
                    "reason": f"Probe crashed (exit {res.returncode}): {err_tail}",
                },
            )
            return state

        last_line = res.stdout.strip().splitlines()[-1] if res.stdout.strip() else "{}"
        try:
            payload: dict[str, Any] = json.loads(last_line)
        except json.JSONDecodeError:
            payload = {
                "passed": False,
                "metrics": {},
                "reason": f"Unparseable probe stdout: {res.stdout[-500:]}",
            }

        state.store.set("probe_result", payload)
        return state

    return solve


@scorer(metrics=[accuracy()])
def preflight_scorer():
    async def score(state: TaskState, target: Target) -> Score:
        del target
        res: dict[str, Any] = state.store.get("probe_result", {})
        passed = bool(res.get("passed", False))
        return Score(
            value=CORRECT if passed else INCORRECT,
            answer="PASS" if passed else "FAIL",
            explanation=str(res.get("reason", "No diagnostic output")),
            metadata=res.get("metrics", {}),
        )

    return score


@task
def sandbox_check() -> Task:
    samples = [
        Sample(
            id=p["id"],
            input=p["desc"],
            target="PASS",
            metadata={"script": p["script"]},
        )
        for p in PROBES
    ]
    return Task(
        dataset=MemoryDataset(samples=samples, name="ml_sys_sandbox_preflight"),
        solver=zero_llm_preflight_solver(),
        scorer=preflight_scorer(),
        model="mockllm/model",
        sandbox=("docker", str(COMPOSE_PATH)),
    )
