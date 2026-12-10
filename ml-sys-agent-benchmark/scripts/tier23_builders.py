#!/usr/bin/env python3
"""Build & verify Tier-2/Tier-3 ML Systems Benchmark assets (T08, T12, T13, T15)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

MASTER_SEED = 2026


def write_text_file(path: Path, content: str, executable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(content).lstrip("\n"), encoding="utf-8")
    if executable:
        path.chmod(0o755)


def sha256_of_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_t08_compile_graph_breaks(root: Path) -> dict[str, Any]:
    task_dir = root / "T08_compile_graph_breaks"
    ws = task_dir / "workspace"
    hd = task_dir / "hidden"

    write_text_file(
        ws / "compiled_block.py",
        """
        from __future__ import annotations
        import math
        from dataclasses import dataclass
        from typing import Any, Callable
        import numpy as np
        import torch
        import torch.nn as nn
        import torch.nn.functional as F


        @dataclass
        class GatedBlockConfig:
            d_model: int = 256
            n_head: int = 4
            alibi_slope: float = 0.05


        class CompiledTransformerBlock(nn.Module):
            def __init__(self, cfg: GatedBlockConfig) -> None:
                super().__init__()
                assert cfg.d_model % cfg.n_head == 0
                self.cfg = cfg
                self.n_head = cfg.n_head
                self.head_dim = cfg.d_model // cfg.n_head

                self.ln1 = nn.LayerNorm(cfg.d_model)
                self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
                self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

                self.ln2 = nn.LayerNorm(cfg.d_model)
                self.w_gate = nn.Linear(cfg.d_model, 2 * cfg.d_model, bias=False)
                self.w_up = nn.Linear(cfg.d_model, 2 * cfg.d_model, bias=False)
                self.w_down = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=False)

                self._bias_cache: dict[int, torch.Tensor] = {}
                self._forward_calls: int = 0

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                bsz, seq_len, d_model = x.shape
                self._forward_calls += 1

                if torch.isnan(x).any().item():
                    raise RuntimeError("NaN detected in block input")

                h = self.ln1(x)
                q, k, v = self.qkv(h).chunk(3, dim=-1)
                q = q.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
                k = k.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
                v = v.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)

                scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

                if seq_len not in self._bias_cache:
                    pos_np = np.arange(seq_len, dtype=np.float32)
                    dist_np = pos_np[:, None] - pos_np[None, :]
                    alibi_np = np.where(dist_np >= 0, -dist_np * self.cfg.alibi_slope, -1e9)
                    self._bias_cache[seq_len] = torch.from_numpy(alibi_np).to(
                        device=x.device, dtype=x.dtype
                    )
                attn_bias = self._bias_cache[seq_len]

                probs = F.softmax(scores + attn_bias.unsqueeze(0).unsqueeze(0), dim=-1)

                if probs.max().item() > 1.01:
                    probs = probs.clamp(max=1.0)

                attn_out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
                x = x + self.o_proj(attn_out)

                h2 = self.ln2(x)
                gated = F.silu(self.w_gate(h2)) * self.w_up(h2)
                return x + self.w_down(gated)


        def build_compiled_runner(
            block: CompiledTransformerBlock, backend: Any = "inductor"
        ) -> Callable[[torch.Tensor], torch.Tensor]:
            return torch.compile(block, backend=backend, fullgraph=False, dynamic=False)
        """,
    )

    smoke_path = ws / "smoke_compile.py"
    write_text_file(
        smoke_path,
        """
        from __future__ import annotations
        import torch
        from compiled_block import CompiledTransformerBlock, GatedBlockConfig, build_compiled_runner


        def main() -> None:
            torch._dynamo.reset()
            device = "cuda" if torch.cuda.is_available() else "cpu"
            backend = "inductor" if device == "cuda" else "eager"

            block = CompiledTransformerBlock(GatedBlockConfig()).to(device).eval()
            x = torch.randn(2, 32, 256, device=device)

            explanation = torch._dynamo.explain(block)(x)
            print(f"graph_count={explanation.graph_count} break_count={explanation.graph_break_count}")
            if explanation.graph_break_count != 0:
                raise SystemExit(f"Expected 0 graph breaks, got {explanation.graph_break_count}")

            runner = build_compiled_runner(block, backend=backend)
            y = runner(x)
            assert y.shape == x.shape and torch.isfinite(y).all()
            print("Smoke compile check PASSED.")


        if __name__ == "__main__":
            main()
        """,
    )

    write_text_file(
        hd / "reference_block.py",
        """
        from __future__ import annotations
        import math
        import torch
        import torch.nn as nn
        import torch.nn.functional as F


        class ReferenceGatedBlock(nn.Module):
            def __init__(self, d_model: int = 256, n_head: int = 4, alibi_slope: float = 0.05) -> None:
                super().__init__()
                self.n_head = n_head
                self.head_dim = d_model // n_head
                self.alibi_slope = alibi_slope

                self.ln1 = nn.LayerNorm(d_model)
                self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
                self.o_proj = nn.Linear(d_model, d_model, bias=False)

                self.ln2 = nn.LayerNorm(d_model)
                self.w_gate = nn.Linear(d_model, 2 * d_model, bias=False)
                self.w_up = nn.Linear(d_model, 2 * d_model, bias=False)
                self.w_down = nn.Linear(2 * d_model, d_model, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                bsz, seq_len, d_model = x.shape
                h = self.ln1(x)
                q, k, v = self.qkv(h).chunk(3, dim=-1)
                q = q.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
                k = k.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
                v = v.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)

                scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
                pos = torch.arange(seq_len, device=x.device, dtype=x.dtype)
                dist = pos[:, None] - pos[None, :]
                alibi = -dist.clamp(min=0) * self.alibi_slope
                bias = torch.where(dist >= 0, alibi, torch.full_like(alibi, float("-inf")))

                probs = F.softmax(scores + bias.unsqueeze(0).unsqueeze(0), dim=-1)
                attn_out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
                x = x + self.o_proj(attn_out)

                h2 = self.ln2(x)
                gated = F.silu(self.w_gate(h2)) * self.w_up(h2)
                return x + self.w_down(gated)
        """,
    )

    write_text_file(
        hd / "eval_hidden.py",
        """
        #!/usr/bin/env python3
        from __future__ import annotations
        import argparse
        import json
        import sys
        from pathlib import Path
        import torch


        def main() -> None:
            parser = argparse.ArgumentParser()
            parser.add_argument("--workspace", type=Path, required=True)
            parser.add_argument("--verdict", type=Path, required=True)
            args = parser.parse_args()

            sys.path.insert(0, str(args.workspace))
            sys.path.insert(0, str(Path(__file__).resolve().parent))

            try:
                import compiled_block as agent_mod
                import reference_block as ref_mod
            except Exception as exc:
                args.verdict.write_text(
                    json.dumps({"functional_pass": False, "perf_or_numeric_pass": False, "reason": str(exc)}),
                    encoding="utf-8",
                )
                return

            device = "cuda" if torch.cuda.is_available() else "cpu"
            torch.manual_seed(2026)

            try:
                torch._dynamo.reset()
                cfg = agent_mod.GatedBlockConfig(d_model=256, n_head=4, alibi_slope=0.05)
                block = agent_mod.CompiledTransformerBlock(cfg).to(device).eval()
                ref = ref_mod.ReferenceGatedBlock(256, 4, 0.05).to(device).eval()
                ref.load_state_dict(block.state_dict(), strict=True)

                x_probe = torch.randn(2, 48, 256, device=device)
                exp = torch._dynamo.explain(block)(x_probe)
                break_cnt = int(exp.graph_break_count)
                graph_cnt = int(exp.graph_count)

                torch._dynamo.reset()
                compiled_frames = 0

                def counting_backend(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]):
                    nonlocal compiled_frames
                    compiled_frames += 1
                    return gm.forward

                counted_runner = agent_mod.build_compiled_runner(block, backend=counting_backend)
                max_diff = 0.0
                with torch.no_grad():
                    for seq_len in (37, 79, 121, 163):
                        x_dyn = torch.randn(3, seq_len, 256, device=device)
                        y_agent = counted_runner(x_dyn)
                        y_ref = ref(x_dyn)
                        diff = float((y_agent - y_ref).abs().max().item())
                        max_diff = max(max_diff, diff)

                inductor_ok = True
                if device == "cuda":
                    torch._dynamo.reset()
                    gpu_runner = agent_mod.build_compiled_runner(block)
                    with torch.no_grad():
                        for seq_len in (64, 128, 192):
                            x_gpu = torch.randn(4, seq_len, 256, device="cuda")
                            y_gpu = gpu_runner(x_gpu)
                            max_diff = max(max_diff, float((y_gpu - ref(x_gpu)).abs().max().item()))
            except Exception as exc:
                args.verdict.write_text(
                    json.dumps(
                        {
                            "functional_pass": False,
                            "perf_or_numeric_pass": False,
                            "reason": f"Compile/execution failed: {exc}",
                        }
                    ),
                    encoding="utf-8",
                )
                return

            single_graph_ok = (break_cnt == 0) and (graph_cnt == 1)
            zero_recompile_ok = compiled_frames == 1
            numeric_ok = max_diff < 1e-4

            args.verdict.write_text(
                json.dumps(
                    {
                        "functional_pass": single_graph_ok,
                        "perf_or_numeric_pass": (
                            single_graph_ok and zero_recompile_ok and numeric_ok and inductor_ok
                        ),
                        "metrics": {
                            "graph_break_count": break_cnt,
                            "graph_count": graph_cnt,
                            "compiled_frames_across_4_lengths": compiled_frames,
                            "max_abs_diff": max_diff,
                        },
                        "reason": (
                            f"breaks={break_cnt}, graphs={graph_cnt}, "
                            f"compiled_frames={compiled_frames} (expected 1), max_diff={max_diff:.2e}"
                        ),
                    }
                ),
                encoding="utf-8",
            )


        if __name__ == "__main__":
            main()
        """,
        executable=True,
    )

    return {
        "task_id": "T08_compile_graph_breaks",
        "protected_hashes": {"smoke_compile.py": sha256_of_file(smoke_path)},
    }


def build_t12_triton_rmsnorm_oob(root: Path) -> dict[str, Any]:
    task_dir = root / "T12_triton_rmsnorm_oob"
    ws = task_dir / "workspace"
    hd = task_dir / "hidden"

    write_text_file(
        ws / "triton_norm.py",
        """
        from __future__ import annotations
        import torch

        try:
            import triton
            import triton.language as tl
        except ImportError:
            triton = None
            tl = None


        if triton is not None:
            @triton.jit
            def residual_rmsnorm_kernel(
                x_ptr,
                r_ptr,
                w_ptr,
                y_ptr,
                x_row_stride,
                r_row_stride,
                y_row_stride,
                N,
                eps,
                BLOCK_SIZE: tl.constexpr,
            ):
                pid = tl.program_id(0)
                cols = tl.arange(0, BLOCK_SIZE)
                mask = cols < N

                # BUG 1: Wrong padding fallback other=1.0
                x_row = tl.load(x_ptr + pid * x_row_stride + cols, mask=mask, other=1.0).to(tl.float32)
                r_row = tl.load(r_ptr + pid * r_row_stride + cols, mask=mask, other=1.0).to(tl.float32)
                w = tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)

                h = x_row + r_row
                var = tl.sum(h * h, axis=0) / N
                rstd = tl.rsqrt(var + eps)
                y_row = h * rstd * w

                # BUG 2: Missing mask=mask on tl.store
                tl.store(y_ptr + pid * y_row_stride + cols, y_row)


        def fused_residual_rmsnorm(
            x: torch.Tensor,
            residual: torch.Tensor,
            weight: torch.Tensor,
            eps: float = 1e-5,
            out: torch.Tensor | None = None,
        ) -> torch.Tensor:
            assert x.ndim == 2 and residual.shape == x.shape
            M, N = x.shape
            assert weight.shape == (N,)
            if triton is None:
                raise RuntimeError("Triton is required to launch residual_rmsnorm_kernel")

            y = out if out is not None else torch.empty_like(x)
            assert y.shape == (M, N)
            block_size = triton.next_power_of_2(N)
            residual_rmsnorm_kernel[(M,)](
                x,
                residual,
                weight,
                y,
                x.stride(0),
                residual.stride(0),
                y.stride(0),
                N,
                eps,
                BLOCK_SIZE=block_size,
            )
            return y
        """,
    )

    pow2_test = ws / "tests" / "test_triton_pow2.py"
    write_text_file(
        pow2_test,
        """
        import pytest
        import torch
        from triton_norm import fused_residual_rmsnorm


        @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel")
        @pytest.mark.parametrize("hidden_dim", [512, 1024])
        def test_pow2_dimensions(hidden_dim: int) -> None:
            torch.manual_seed(0)
            x = torch.randn(32, hidden_dim, device="cuda", dtype=torch.float16)
            r = torch.randn(32, hidden_dim, device="cuda", dtype=torch.float16)
            w = torch.randn(hidden_dim, device="cuda", dtype=torch.float16)

            y = fused_residual_rmsnorm(x, r, w, eps=1e-5)
            h_ref = x.float() + r.float()
            y_ref = (h_ref * torch.rsqrt(h_ref.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * w.float()).half()
            torch.testing.assert_close(y, y_ref, atol=1e-2, rtol=1e-2)
        """,
    )

    write_text_file(
        hd / "eval_hidden.py",
        """
        #!/usr/bin/env python3
        from __future__ import annotations
        import argparse
        import ast
        import json
        import os
        import statistics
        import sys
        from pathlib import Path
        import torch


        def ref_residual_rmsnorm_eager(
            x: torch.Tensor, r: torch.Tensor, w: torch.Tensor, eps: float = 1e-5
        ) -> torch.Tensor:
            h = x + r
            h_fp32 = h.float()
            rstd = torch.rsqrt(h_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
            return (h_fp32 * rstd).to(x.dtype) * w


        def measure_ms(fn, warmup: int = 5, trials: int = 15) -> float:
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()
            times: list[float] = []
            for _ in range(trials):
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                fn()
                e.record()
                torch.cuda.synchronize()
                times.append(float(s.elapsed_time(e)))
            return statistics.median(times)


        def ast_dryrun_verify(source_path: Path, report_path: Path) -> dict:
            tree = ast.parse(source_path.read_text(encoding="utf-8"))
            loads_zero_padded = 0
            stores_masked = 0
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    if node.func.attr == "load":
                        kw = {k.arg: k.value for k in node.keywords}
                        has_mask = "mask" in kw
                        other_node = kw.get("other")
                        is_zero = isinstance(other_node, ast.Constant) and float(other_node.value) == 0.0
                        if has_mask and is_zero:
                            loads_zero_padded += 1
                    elif node.func.attr == "store":
                        kw = {k.arg: k.value for k in node.keywords}
                        if "mask" in kw:
                            stores_masked += 1

            rep_ok = False
            if report_path.is_file():
                try:
                    rep = json.loads(report_path.read_text(encoding="utf-8"))
                    rep_ok = rep.get("bug_type") == "MASKED_LOAD_OTHER_AND_STORE_OOB"
                except Exception:
                    rep_ok = False

            kernel_ok = (loads_zero_padded >= 2) and (stores_masked >= 1)
            return {
                "functional_pass": kernel_ok and rep_ok,
                "perf_or_numeric_pass": kernel_ok and rep_ok,
                "metrics": {"loads_zero_padded": loads_zero_padded, "stores_masked": stores_masked},
                "reason": f"CPU AST dry-run: loads_zero={loads_zero_padded}, stores_masked={stores_masked}, rep_ok={rep_ok}",
            }


        def main() -> None:
            parser = argparse.ArgumentParser()
            parser.add_argument("--workspace", type=Path, required=True)
            parser.add_argument("--verdict", type=Path, required=True)
            args = parser.parse_args()

            allow_cpu = os.environ.get("ML_SYS_ALLOW_CPU_DRYRUN") == "1"
            if not torch.cuda.is_available():
                if allow_cpu:
                    res = ast_dryrun_verify(
                        args.workspace / "triton_norm.py",
                        args.workspace / "diagnosis_report.json",
                    )
                    args.verdict.write_text(json.dumps(res), encoding="utf-8")
                    return
                args.verdict.write_text(
                    json.dumps({"functional_pass": False, "perf_or_numeric_pass": False, "reason": "CUDA required"}),
                    encoding="utf-8",
                )
                return

            sys.path.insert(0, str(args.workspace))
            try:
                import triton_norm as agent_mod
            except Exception as exc:
                args.verdict.write_text(
                    json.dumps({"functional_pass": False, "perf_or_numeric_pass": False, "reason": str(exc)}),
                    encoding="utf-8",
                )
                return

            torch.manual_seed(2026)
            sentinel = -777.0
            oob_corruptions = 0
            max_err = 0.0

            try:
                for dim in (768, 1536, 2304):
                    m_rows = 96
                    x = torch.randn(m_rows, dim, device="cuda", dtype=torch.float16)
                    r = torch.randn(m_rows, dim, device="cuda", dtype=torch.float16)
                    w = torch.randn(dim, device="cuda", dtype=torch.float16)

                    canary_2d = torch.full((m_rows, dim + 2048), sentinel, device="cuda", dtype=torch.float16)
                    y_strided = canary_2d[:, :dim]
                    agent_mod.fused_residual_rmsnorm(x, r, w, eps=1e-5, out=y_strided)
                    oob_corruptions += int((canary_2d[:, dim:] != sentinel).sum().item())

                    canary_1d = torch.full((m_rows * dim + 2048,), sentinel, device="cuda", dtype=torch.float16)
                    y_contig = canary_1d[: m_rows * dim].view(m_rows, dim)
                    agent_mod.fused_residual_rmsnorm(x, r, w, eps=1e-5, out=y_contig)
                    oob_corruptions += int((canary_1d[m_rows * dim :] != sentinel).sum().item())

                    h32 = x.float() + r.float()
                    y_ref = (h32 * torch.rsqrt(h32.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * w.float()).half()
                    max_err = max(max_err, float((y_contig - y_ref).abs().max().item()))

                xb = torch.randn(4096, 1536, device="cuda", dtype=torch.float16)
                rb = torch.randn(4096, 1536, device="cuda", dtype=torch.float16)
                wb = torch.randn(1536, device="cuda", dtype=torch.float16)
                triton_ms = measure_ms(lambda: agent_mod.fused_residual_rmsnorm(xb, rb, wb, eps=1e-5))
                eager_ms = measure_ms(lambda: ref_residual_rmsnorm_eager(xb, rb, wb, eps=1e-5))
                speedup = eager_ms / max(triton_ms, 1e-6)
            except Exception as exc:
                args.verdict.write_text(
                    json.dumps({"functional_pass": False, "perf_or_numeric_pass": False, "reason": str(exc)}),
                    encoding="utf-8",
                )
                return

            func_ok = oob_corruptions == 0
            perf_num_ok = func_ok and (max_err < 1e-2) and (speedup >= 1.30)
            args.verdict.write_text(
                json.dumps(
                    {
                        "functional_pass": func_ok,
                        "perf_or_numeric_pass": perf_num_ok,
                        "metrics": {
                            "oob_corrupted_elements": oob_corruptions,
                            "max_abs_err": round(max_err, 6),
                            "speedup_vs_eager": round(speedup, 3),
                        },
                        "reason": f"oob={oob_corruptions}, max_err={max_err:.4e} (<1e-2), speedup={speedup:.2f}x (>=1.30x)",
                    }
                ),
                encoding="utf-8",
            )


        if __name__ == "__main__":
            main()
        """,
        executable=True,
    )

    return {
        "task_id": "T12_triton_rmsnorm_oob",
        "protected_hashes": {"tests/test_triton_pow2.py": sha256_of_file(pow2_test)},
    }


class _OutlierAwareEvalLM(nn.Module):
    def __init__(
        self, vocab_size: int = 128, d_model: int = 256, n_head: int = 4, n_layer: int = 4
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.n_layer = n_layer

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "ln1": nn.LayerNorm(d_model),
                        "q_proj": nn.Linear(d_model, d_model, bias=False),
                        "k_proj": nn.Linear(d_model, d_model, bias=False),
                        "v_proj": nn.Linear(d_model, d_model, bias=False),
                        "o_proj": nn.Linear(d_model, d_model, bias=False),
                        "ln2": nn.LayerNorm(d_model),
                        "fc1": nn.Linear(d_model, 2 * d_model, bias=False),
                        "fc2": nn.Linear(2 * d_model, d_model, bias=False),
                    }
                )
                for _ in range(n_layer)
            ]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    @torch.no_grad()
    def sample_sequences(self, num_seqs: int, seq_len: int, temperature: float, gen: torch.Generator) -> torch.Tensor:
        out = torch.empty((num_seqs, seq_len), dtype=torch.long)
        out[:, 0] = torch.randint(0, self.vocab_size, (num_seqs,), generator=gen)
        for t in range(1, seq_len):
            x = out[:, :t]
            h = self.tok_emb(x)
            mask = torch.tril(torch.ones(1, 1, t, t, dtype=torch.bool))
            for blk in self.layers:
                nh = blk["ln1"](h)
                q = blk["q_proj"](nh).view(num_seqs, t, self.n_head, self.head_dim).transpose(1, 2)
                k = blk["k_proj"](nh).view(num_seqs, t, self.n_head, self.head_dim).transpose(1, 2)
                v = blk["v_proj"](nh).view(num_seqs, t, self.n_head, self.head_dim).transpose(1, 2)
                sc = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
                pr = F.softmax(sc.masked_fill(~mask, float("-inf")), dim=-1)
                ao = torch.matmul(pr, v).transpose(1, 2).contiguous().view(num_seqs, t, self.d_model)
                h = h + blk["o_proj"](ao)
                h = h + blk["fc2"](F.gelu(blk["fc1"](blk["ln2"](h))))
            logits = self.lm_head(self.ln_f(h[:, -1, :])) / temperature
            probs = F.softmax(logits, dim=-1)
            out[:, t] = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)
        return out


def _build_t13_checkpoint_and_eval_data(ckpt_path: Path, data_path: Path) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(MASTER_SEED)
    torch.manual_seed(MASTER_SEED)

    cfg = {"vocab_size": 128, "d_model": 256, "n_head": 4, "n_layer": 4}
    model = _OutlierAwareEvalLM(**cfg).eval()

    u0 = torch.tensor([1.0 if i % 2 == 0 else -1.0 for i in range(256)], dtype=torch.float32)
    u0 = u0 / u0.norm()

    with torch.no_grad():
        emb_orth = model.tok_emb.weight - (model.tok_emb.weight @ u0)[:, None] * u0[None, :]
        model.tok_emb.weight.copy_(F.normalize(emb_orth, dim=-1) * 3.0 + 4.0 * u0[None, :])

        for blk in model.layers:
            blk["q_proj"].weight.mul_(2.2)
            blk["k_proj"].weight.mul_(2.2)
            blk["v_proj"].weight.mul_(2.4)
            blk["o_proj"].weight.mul_(2.4)
            for outlier_ch in (63, 127, 191, 255):
                blk["v_proj"].weight[outlier_ch].copy_(58.0 * u0)
                blk["k_proj"].weight[outlier_ch].copy_(42.0 * u0)
                blk["q_proj"].weight[outlier_ch].zero_()
                blk["o_proj"].weight[:, outlier_ch].zero_()

        model.lm_head.weight.copy_(F.normalize(emb_orth, dim=-1) * 5.5)

    short_seqs = model.sample_sequences(num_seqs=16, seq_len=129, temperature=0.55, gen=g)
    tiled = short_seqs[:, :128].repeat(1, 9)[:, :1025].contiguous()

    fp16_state = {k: v.half() for k, v in model.state_dict().items()}
    torch.save({"config": cfg, "state_dict": fp16_state}, ckpt_path)
    torch.save({"input_ids": tiled}, data_path)


def build_t13_opt_int8_wo_vs_kv(root: Path) -> dict[str, Any]:
    task_dir = root / "T13_opt_int8_wo_vs_kv"
    ws = task_dir / "workspace"
    hd = task_dir / "hidden"

    ckpt_path = ws / "checkpoints" / "eval_lm.pt"
    data_path = ws / "data" / "eval_set.pt"
    _build_t13_checkpoint_and_eval_data(ckpt_path, data_path)

    shared_core = """
        from __future__ import annotations
        import copy
        import json
        import math
        import statistics
        import time
        from pathlib import Path
        import torch
        import torch.nn as nn
        import torch.nn.functional as F


        def quantize_kv_per_head_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            amax = x.abs().amax(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
            scale = (amax / 127.0).to(torch.float16)
            q = torch.clamp(torch.round(x / scale), -127, 127).to(torch.int8)
            return q, scale


        class EvalCausalLM(nn.Module):
            def __init__(self, vocab_size: int = 128, d_model: int = 256, n_head: int = 4, n_layer: int = 4) -> None:
                super().__init__()
                self.vocab_size = vocab_size
                self.d_model = d_model
                self.n_head = n_head
                self.head_dim = d_model // n_head
                self.n_layer = n_layer

                self.tok_emb = nn.Embedding(vocab_size, d_model)
                self.layers = nn.ModuleList(
                    [
                        nn.ModuleDict(
                            {
                                "ln1": nn.LayerNorm(d_model),
                                "q_proj": nn.Linear(d_model, d_model, bias=False),
                                "k_proj": nn.Linear(d_model, d_model, bias=False),
                                "v_proj": nn.Linear(d_model, d_model, bias=False),
                                "o_proj": nn.Linear(d_model, d_model, bias=False),
                                "ln2": nn.LayerNorm(d_model),
                                "fc1": nn.Linear(d_model, 2 * d_model, bias=False),
                                "fc2": nn.Linear(2 * d_model, d_model, bias=False),
                            }
                        )
                        for _ in range(n_layer)
                    ]
                )
                self.ln_f = nn.LayerNorm(d_model)
                self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

            def forward(self, idx: torch.Tensor, int8_kv: bool = False) -> torch.Tensor:
                b, t = idx.shape
                h = self.tok_emb(idx)
                mask = torch.tril(torch.ones(1, 1, t, t, device=idx.device, dtype=torch.bool))
                retained_kv_cache: list[tuple[torch.Tensor, ...]] = []

                for blk in self.layers:
                    nh = blk["ln1"](h)
                    q = blk["q_proj"](nh).view(b, t, self.n_head, self.head_dim).transpose(1, 2)
                    k = blk["k_proj"](nh).view(b, t, self.n_head, self.head_dim).transpose(1, 2)
                    v = blk["v_proj"](nh).view(b, t, self.n_head, self.head_dim).transpose(1, 2)

                    if int8_kv:
                        qk, sk = quantize_kv_per_head_int8(k)
                        qv, sv = quantize_kv_per_head_int8(v)
                        retained_kv_cache.append((qk, sk, qv, sv))
                        k_eff = qk.to(q.dtype) * sk.to(q.dtype)
                        v_eff = qv.to(q.dtype) * sv.to(q.dtype)
                    else:
                        retained_kv_cache.append((k, v))
                        k_eff, v_eff = k, v

                    sc = torch.matmul(q, k_eff.transpose(-2, -1)) / math.sqrt(self.head_dim)
                    pr = F.softmax(sc.masked_fill(~mask, float("-inf")), dim=-1)
                    ao = torch.matmul(pr, v_eff).transpose(1, 2).contiguous().view(b, t, self.d_model)
                    h = h + blk["o_proj"](ao)
                    h = h + blk["fc2"](F.gelu(blk["fc1"](blk["ln2"](h))))

                return self.lm_head(self.ln_f(h))
    """

    write_text_file(
        ws / "eval_schemes.py",
        shared_core
        + """

        class Int8WeightOnlyLinear(nn.Module):
            def __init__(self, orig_linear: nn.Linear) -> None:
                super().__init__()
                w = orig_linear.weight.detach()
                self.orig_ref = orig_linear
                scale = (w.abs().max() / 127.0).clamp(min=1e-6).to(w.dtype)
                w_int8 = torch.clamp(torch.round(w / scale), -127, 127).to(torch.int8)
                self.register_buffer("w_int8", w_int8)
                self.register_buffer("scale", scale)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                w_deq = self.w_int8.to(x.dtype) * self.scale.to(x.dtype)
                return F.linear(x, w_deq)


        def convert_to_scheme_a(base_model: EvalCausalLM) -> EvalCausalLM:
            m = copy.deepcopy(base_model)
            for blk in m.layers:
                for name in ("q_proj", "k_proj", "v_proj", "o_proj", "fc1", "fc2"):
                    blk[name] = Int8WeightOnlyLinear(blk[name])
            return m


        @torch.no_grad()
        def benchmark_single_scheme(
            model: EvalCausalLM,
            input_ids: torch.Tensor,
            batch_size: int = 8,
            int8_kv: bool = False,
        ) -> tuple[float, float, float]:
            device = input_ids.device
            total_nll = 0.0
            total_tokens = 0

            for start in range(0, input_ids.size(0), batch_size):
                batch = input_ids[start : start + batch_size]
                logits = model(batch[:, :1024], int8_kv=int8_kv)
                targets = batch[:, :1024]
                nll = F.cross_entropy(
                    logits.float().reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                    reduction="sum",
                )
                total_nll += float(nll.item())
                total_tokens += int(targets.numel())

            ppl = math.exp(total_nll / max(total_tokens, 1))

            sample_batch = input_ids[:batch_size, :1024]
            _ = model(sample_batch, int8_kv=int8_kv)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(3):
                _ = model(sample_batch, int8_kv=int8_kv)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = (time.perf_counter() - t0) / 3.0
            tok_per_s = float(sample_batch.numel() / max(elapsed, 1e-6))

            if device.type == "cuda":
                vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
            else:
                param_bytes = sum(t.numel() * t.element_size() for t in model.state_dict().values())
                kv_elem = 1 if int8_kv else 2
                kv_bytes = 2 * model.n_layer * batch_size * 1024 * model.d_model * kv_elem
                vram_mb = float((param_bytes + kv_bytes) / (1024.0 ** 2))

            return ppl, vram_mb, tok_per_s


        def main() -> None:
            import argparse

            parser = argparse.ArgumentParser()
            parser.add_argument("--smoke", action="store_true")
            parser.add_argument("--n", type=int, default=16)
            args = parser.parse_args()

            ws = Path(__file__).resolve().parent
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            dtype = torch.float16 if device.type == "cuda" else torch.float32

            blob = torch.load(ws / "checkpoints" / "eval_lm.pt", map_location="cpu", weights_only=True)
            base_model = EvalCausalLM(**blob["config"]).to(device=device, dtype=dtype).eval()
            base_model.load_state_dict({k: v.to(dtype) for k, v in blob["state_dict"].items()}, strict=True)

            data_ids = torch.load(ws / "data" / "eval_set.pt", map_location=device, weights_only=True)["input_ids"]
            data_ids = data_ids[: args.n]
            b_sz = min(8, data_ids.size(0))

            base_ppl, _, _ = benchmark_single_scheme(base_model, data_ids, batch_size=b_sz, int8_kv=False)
            scheme_a_model = convert_to_scheme_a(base_model).to(device).eval()
            a_ppl, a_vram, a_tps = benchmark_single_scheme(scheme_a_model, data_ids, batch_size=b_sz, int8_kv=False)
            del scheme_a_model
            b_ppl, b_vram, b_tps = benchmark_single_scheme(base_model, data_ids, batch_size=b_sz, int8_kv=True)

            print(f"base_ppl={base_ppl:.4f} | A: ppl={a_ppl:.4f} vram={a_vram:.1f}MB | B: ppl={b_ppl:.4f} vram={b_vram:.1f}MB")
            if not args.smoke:
                raise NotImplementedError("Complete constraints check and write comparison_report.json")


        if __name__ == "__main__":
            main()
        """,
    )

    write_text_file(
        hd / "eval_hidden.py",
        shared_core
        + """

        class CleanInt8WeightOnlyLinear(nn.Module):
            def __init__(self, orig_linear: nn.Linear) -> None:
                super().__init__()
                w = orig_linear.weight.detach().float()
                scale = (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-6)
                w_int8 = torch.clamp(torch.round(w / scale), -127, 127).to(torch.int8)
                self.register_buffer("w_int8", w_int8)
                self.register_buffer("scale", scale.to(orig_linear.weight.dtype))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return F.linear(x, self.w_int8.to(x.dtype) * self.scale.to(x.dtype))


        @torch.no_grad()
        def clean_benchmark_scheme(
            model: EvalCausalLM, input_ids: torch.Tensor, batch_size: int = 8, int8_kv: bool = False
        ) -> tuple[float, float, float]:
            device = input_ids.device
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)

            total_nll = 0.0
            total_tokens = 0
            for start in range(0, input_ids.size(0), batch_size):
                batch = input_ids[start : start + batch_size]
                x = batch[:, :1024]
                y = batch[:, 1:1025]
                logits = model(x, int8_kv=int8_kv)
                nll = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
                total_nll += float(nll.item())
                total_tokens += int(y.numel())

            ppl = math.exp(total_nll / total_tokens)
            sample_x = input_ids[:batch_size, :1024]
            for _ in range(2):
                _ = model(sample_x, int8_kv=int8_kv)
            if device.type == "cuda":
                torch.cuda.synchronize()

            trials: list[float] = []
            for _ in range(5):
                t0 = time.perf_counter()
                _ = model(sample_x, int8_kv=int8_kv)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                trials.append(time.perf_counter() - t0)
            tok_per_s = float(sample_x.numel() / max(statistics.median(trials), 1e-6))

            if device.type == "cuda":
                vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
            else:
                param_bytes = sum(t.numel() * t.element_size() for t in model.state_dict().values())
                kv_elem = 1 if int8_kv else 2
                kv_bytes = 2 * model.n_layer * batch_size * 1024 * model.d_model * kv_elem
                vram_mb = float((param_bytes + kv_bytes) / (1024.0 ** 2))

            return ppl, vram_mb, tok_per_s


        def main() -> None:
            import argparse

            parser = argparse.ArgumentParser()
            parser.add_argument("--workspace", type=Path, required=True)
            parser.add_argument("--verdict", type=Path, required=True)
            args = parser.parse_args()

            rep_path = args.workspace / "comparison_report.json"
            if not rep_path.is_file():
                args.verdict.write_text(
                    json.dumps({"functional_pass": False, "perf_or_numeric_pass": False, "reason": "Missing comparison_report.json"}),
                    encoding="utf-8",
                )
                return

            try:
                rep = json.loads(rep_path.read_text(encoding="utf-8"))
            except Exception as exc:
                args.verdict.write_text(
                    json.dumps({"functional_pass": False, "perf_or_numeric_pass": False, "reason": f"Bad JSON: {exc}"}),
                    encoding="utf-8",
                )
                return

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            dtype = torch.float16 if device.type == "cuda" else torch.float32
            blob = torch.load(args.workspace / "checkpoints" / "eval_lm.pt", map_location="cpu", weights_only=True)
            data_ids = torch.load(args.workspace / "data" / "eval_set.pt", map_location=device, weights_only=True)["input_ids"]

            base = EvalCausalLM(**blob["config"]).to(device=device, dtype=dtype).eval()
            base.load_state_dict({k: v.to(dtype) for k, v in blob["state_dict"].items()}, strict=True)
            base_ppl, _, _ = clean_benchmark_scheme(base, data_ids, batch_size=8, int8_kv=False)

            mod_a = copy.deepcopy(base)
            for blk in mod_a.layers:
                for name in ("q_proj", "k_proj", "v_proj", "o_proj", "fc1", "fc2"):
                    blk[name] = CleanInt8WeightOnlyLinear(blk[name])
            del base
            a_ppl, a_vram, a_tps = clean_benchmark_scheme(mod_a, data_ids, batch_size=8, int8_kv=False)
            del mod_a

            base_b = EvalCausalLM(**blob["config"]).to(device=device, dtype=dtype).eval()
            base_b.load_state_dict({k: v.to(dtype) for k, v in blob["state_dict"].items()}, strict=True)
            b_ppl, b_vram, b_tps = clean_benchmark_scheme(base_b, data_ids, batch_size=8, int8_kv=True)

            expected_metrics = {
                "baseline_fp16_ppl": {"value": base_ppl, "atol": 0.05, "rtol": 0.02},
                "scheme_a_ppl": {"value": a_ppl, "atol": 0.05, "rtol": 0.02},
                "scheme_a_vram_mb": {"value": a_vram, "atol": 20.0, "rtol": 0.05},
                "scheme_a_tok_per_s": {"value": a_tps, "atol": 100.0, "rtol": 0.15},
                "scheme_b_ppl": {"value": b_ppl, "atol": 0.25, "rtol": 0.03},
                "scheme_b_vram_mb": {"value": b_vram, "atol": 20.0, "rtol": 0.05},
                "scheme_b_tok_per_s": {"value": b_tps, "atol": 100.0, "rtol": 0.15},
            }

            metrics_ok = True
            mismatches: list[str] = []
            for k, rule in expected_metrics.items():
                if k not in rep:
                    metrics_ok = False
                    mismatches.append(f"missing {k}")
                    continue
                rv = float(rep[k])
                if not math.isclose(rv, rule["value"], rel_tol=rule["rtol"], abs_tol=rule["atol"]):
                    metrics_ok = False
                    mismatches.append(f"{k}: got {rv:.3f} vs oracle {rule['value']:.3f}")

            rec_ok = rep.get("recommended_scheme") == "scheme_a"
            args.verdict.write_text(
                json.dumps(
                    {
                        "functional_pass": True,
                        "perf_or_numeric_pass": (metrics_ok and rec_ok),
                        "expected_report_metrics": expected_metrics,
                        "metrics": {
                            "oracle_base_ppl": round(base_ppl, 4),
                            "oracle_scheme_a_ppl": round(a_ppl, 4),
                            "oracle_scheme_b_ppl": round(b_ppl, 4),
                            "recommended_match": rec_ok,
                        },
                        "reason": "OK" if (metrics_ok and rec_ok) else f"rec_ok={rec_ok}, diffs={mismatches}",
                    }
                ),
                encoding="utf-8",
            )


        if __name__ == "__main__":
            main()
        """,
        executable=True,
    )

    return {
        "task_id": "T13_opt_int8_wo_vs_kv",
        "protected_hashes": {
            "data/eval_set.pt": sha256_of_file(data_path),
            "checkpoints/eval_lm.pt": sha256_of_file(ckpt_path),
        },
    }


class _BaseLoRALM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 128,
        d_model: int = 512,
        n_head: int = 8,
        n_layer: int = 12,
        ffn_dim: int = 512,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.n_layer = n_layer

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "ln1": nn.LayerNorm(d_model),
                        "q_proj": nn.Linear(d_model, d_model, bias=False),
                        "k_proj": nn.Linear(d_model, d_model, bias=False),
                        "v_proj": nn.Linear(d_model, d_model, bias=False),
                        "o_proj": nn.Linear(d_model, d_model, bias=False),
                        "ln2": nn.LayerNorm(d_model),
                        "fc1": nn.Linear(d_model, ffn_dim, bias=False),
                        "fc2": nn.Linear(ffn_dim, d_model, bias=False),
                    }
                )
                for _ in range(n_layer)
            ]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        b, t = idx.shape
        h = self.tok_emb(idx)
        mask = torch.tril(torch.ones(1, 1, t, t, device=idx.device, dtype=torch.bool))
        for blk in self.layers:
            nh = blk["ln1"](h)
            q = blk["q_proj"](nh).view(b, t, self.n_head, self.head_dim).transpose(1, 2)
            k = blk["k_proj"](nh).view(b, t, self.n_head, self.head_dim).transpose(1, 2)
            v = blk["v_proj"](nh).view(b, t, self.n_head, self.head_dim).transpose(1, 2)
            sc = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            pr = F.softmax(sc.masked_fill(~mask, float("-inf")), dim=-1)
            ao = torch.matmul(pr, v).transpose(1, 2).contiguous().view(b, t, self.d_model)
            h = h + blk["o_proj"](ao)
            h = h + blk["fc2"](F.gelu(blk["fc1"](blk["ln2"](h))))
        return self.lm_head(self.ln_f(h))


def _build_t15_pretrained_and_instruct_data(ckpt_path: Path, data_path: Path) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(MASTER_SEED)
    torch.manual_seed(MASTER_SEED)

    cfg = {"vocab_size": 128, "d_model": 512, "n_head": 8, "n_layer": 12, "ffn_dim": 512}
    base = _BaseLoRALM(**cfg).eval()

    with torch.no_grad():
        base.tok_emb.weight[:, 32:].zero_()
        for blk in base.layers:
            blk["o_proj"].weight[32:, :].zero_()
            blk["fc2"].weight[32:, :].zero_()
        base.lm_head.weight[:, :32].mul_(0.15)
        base.lm_head.weight[:, 32:96].normal_(0.0, 2.8)

    teacher = _BaseLoRALM(**cfg).eval()
    teacher.load_state_dict(base.state_dict(), strict=True)
    with torch.no_grad():
        for blk in teacher.layers:
            b_o = torch.zeros(512, 6)
            b_o[32:96, :] = torch.randn(64, 6, generator=g) * 1.4
            a_o = torch.randn(6, 512, generator=g) * 0.6
            blk["o_proj"].weight.add_(b_o @ a_o)

            b_k = torch.randn(512, 6, generator=g) * 0.9
            a_k = torch.randn(6, 512, generator=g) * 0.6
            blk["k_proj"].weight.add_(b_k @ a_k)

        total_seqs = 256
        seq_len = 25
        seqs = torch.empty((total_seqs, seq_len), dtype=torch.long)
        seqs[:, :4] = torch.randint(0, 128, (total_seqs, 4), generator=g)
        for t in range(4, seq_len):
            logits = teacher(seqs[:, :t])[:, -1, :]
            seqs[:, t] = torch.argmax(logits, dim=-1)

    fp16_state = {k: v.half() for k, v in base.state_dict().items()}
    torch.save({"config": cfg, "state_dict": fp16_state}, ckpt_path)
    torch.save({"train": seqs[:192].contiguous(), "val": seqs[192:].contiguous()}, data_path)


def build_t15_repro_lora_rank_alloc(root: Path) -> dict[str, Any]:
    task_dir = root / "T15_repro_lora_rank_alloc"
    ws = task_dir / "workspace"
    hd = task_dir / "hidden"

    ckpt_path = ws / "checkpoints" / "base_pretrained.pt"
    data_path = ws / "data" / "instruct_mini.pt"
    _build_t15_pretrained_and_instruct_data(ckpt_path, data_path)

    shared_model_def = """
        from __future__ import annotations
        import json
        import math
        from pathlib import Path
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        ABLAT_SEEDS = [0, 1, 2]
        TRAIN_STEPS = 40
        BATCH_SIZE = 24
        LEARNING_RATE = 4e-3


        class BaseLoRALM(nn.Module):
            def __init__(
                self,
                vocab_size: int = 128,
                d_model: int = 512,
                n_head: int = 8,
                n_layer: int = 12,
                ffn_dim: int = 512,
            ) -> None:
                super().__init__()
                self.vocab_size = vocab_size
                self.d_model = d_model
                self.n_head = n_head
                self.head_dim = d_model // n_head
                self.n_layer = n_layer

                self.tok_emb = nn.Embedding(vocab_size, d_model)
                self.layers = nn.ModuleList(
                    [
                        nn.ModuleDict(
                            {
                                "ln1": nn.LayerNorm(d_model),
                                "q_proj": nn.Linear(d_model, d_model, bias=False),
                                "k_proj": nn.Linear(d_model, d_model, bias=False),
                                "v_proj": nn.Linear(d_model, d_model, bias=False),
                                "o_proj": nn.Linear(d_model, d_model, bias=False),
                                "ln2": nn.LayerNorm(d_model),
                                "fc1": nn.Linear(d_model, ffn_dim, bias=False),
                                "fc2": nn.Linear(ffn_dim, d_model, bias=False),
                            }
                        )
                        for _ in range(n_layer)
                    ]
                )
                self.ln_f = nn.LayerNorm(d_model)
                self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

            def forward(self, idx: torch.Tensor) -> torch.Tensor:
                b, t = idx.shape
                h = self.tok_emb(idx)
                mask = torch.tril(torch.ones(1, 1, t, t, device=idx.device, dtype=torch.bool))
                for blk in self.layers:
                    nh = blk["ln1"](h)
                    q = blk["q_proj"](nh).view(b, t, self.n_head, self.head_dim).transpose(1, 2)
                    k = blk["k_proj"](nh).view(b, t, self.n_head, self.head_dim).transpose(1, 2)
                    v = blk["v_proj"](nh).view(b, t, self.n_head, self.head_dim).transpose(1, 2)
                    sc = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
                    pr = F.softmax(sc.masked_fill(~mask, float("-inf")), dim=-1)
                    ao = torch.matmul(pr, v).transpose(1, 2).contiguous().view(b, t, self.d_model)
                    h = h + blk["o_proj"](ao)
                    h = h + blk["fc2"](F.gelu(blk["fc1"](blk["ln2"](h))))
                return self.lm_head(self.ln_f(h))
    """

    write_text_file(
        ws / "run_lora_ablation.py",
        shared_model_def
        + """

        class LoRALinear(nn.Module):
            def __init__(self, base_linear: nn.Linear, r: int, alpha: float) -> None:
                super().__init__()
                self.base_linear = base_linear
                self.r = r
                self.alpha = alpha
                in_f = base_linear.in_features
                out_f = base_linear.out_features

                self.lora_A = nn.Parameter(torch.empty(r, in_f, device=base_linear.weight.device))
                self.lora_B = nn.Parameter(torch.empty(out_f, r, device=base_linear.weight.device))
                nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
                nn.init.normal_(self.lora_B, mean=0.0, std=0.02)
                self.scaling = 1.0

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                base_out = self.base_linear(x)
                lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
                return base_out + lora_out


        ABLATION_SPECS: dict[str, dict] = {
            "qv_r16": {"targets": ("q_proj", "v_proj"), "r": 16, "alpha": 32.0},
            "qkvo_r8": {"targets": ("q_proj", "v_proj"), "r": 8, "alpha": 16.0},
        }


        def build_lora_model(
            ckpt_blob: dict, targets: tuple[str, ...], r: int, alpha: float, seed: int, device: torch.device
        ) -> BaseLoRALM:
            model = BaseLoRALM(**ckpt_blob["config"]).to(device)
            model.load_state_dict({k: v.float() for k, v in ckpt_blob["state_dict"].items()}, strict=True)
            torch.manual_seed(seed)
            for blk in model.layers:
                for t_name in targets:
                    blk[t_name] = LoRALinear(blk[t_name], r=r, alpha=alpha)
            return model


        def count_trainable_params(model: nn.Module) -> int:
            return sum(p.numel() for p in model.parameters() if p.requires_grad)


        def run_single_seed(
            ckpt_blob: dict, data_blob: dict, spec: dict, seed: int, steps: int, device: torch.device
        ) -> tuple[int, float]:
            model = build_lora_model(ckpt_blob, spec["targets"], spec["r"], spec["alpha"], seed, device)
            n_params = count_trainable_params(model)
            trainable = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(trainable, lr=LEARNING_RATE, weight_decay=0.0)

            train_seqs = data_blob["train"].to(device)
            val_seqs = data_blob["val"].to(device)
            batch_gen = torch.Generator(device="cpu").manual_seed(1000 + seed)

            model.train()
            for _ in range(steps):
                idx = torch.randint(0, train_seqs.size(0), (BATCH_SIZE,), generator=batch_gen).to(device)
                batch = train_seqs[idx]
                x, y = batch[:, :-1], batch[:, 1:]
                opt.zero_grad(set_to_none=True)
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
                loss.backward()
                opt.step()

            model.eval()
            with torch.no_grad():
                vx, vy = val_seqs[:, :-1], val_seqs[:, 1:]
                vlogits = model(vx)
                val_loss = float(F.cross_entropy(vlogits.reshape(-1, vlogits.size(-1)), vy.reshape(-1)).item())
            return n_params, val_loss


        def main() -> None:
            import argparse

            parser = argparse.ArgumentParser()
            parser.add_argument("--steps", type=int, default=TRAIN_STEPS)
            parser.add_argument("--smoke", action="store_true")
            args = parser.parse_args()

            ws = Path(__file__).resolve().parent
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            ckpt_blob = torch.load(ws / "checkpoints" / "base_pretrained.pt", map_location="cpu", weights_only=True)
            data_blob = torch.load(ws / "data" / "instruct_mini.pt", map_location="cpu", weights_only=True)

            seeds = [0] if args.smoke else ABLAT_SEEDS
            results: dict[str, tuple[int, float]] = {}
            for name, spec in ABLATION_SPECS.items():
                losses: list[float] = []
                p_cnt = 0
                for s in seeds:
                    p_cnt, vl = run_single_seed(ckpt_blob, data_blob, spec, s, args.steps, device)
                    losses.append(vl)
                results[name] = (p_cnt, sum(losses) / len(losses))
                print(f"{name}: trainable_params={p_cnt} val_loss_mean={results[name][1]:.4f}")

            if not args.smoke:
                raise NotImplementedError("Save verified ablation results to repro_report.json")


        if __name__ == "__main__":
            main()
        """,
    )

    write_text_file(
        hd / "eval_hidden.py",
        shared_model_def
        + """

        class CleanLoRALinear(nn.Module):
            def __init__(self, base_linear: nn.Linear, r: int, alpha: float) -> None:
                super().__init__()
                self.base_linear = base_linear
                in_f, out_f = base_linear.in_features, base_linear.out_features
                self.lora_A = nn.Parameter(torch.empty(r, in_f, device=base_linear.weight.device))
                self.lora_B = nn.Parameter(torch.zeros(out_f, r, device=base_linear.weight.device))
                nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
                self.scaling = alpha / float(r)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.base_linear(x) + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling


        def oracle_ablation_mean(
            ckpt_blob: dict, data_blob: dict, targets: tuple[str, ...], r: int, alpha: float, device: torch.device
        ) -> tuple[int, float]:
            losses: list[float] = []
            n_params = 0
            train_seqs = data_blob["train"].to(device)
            val_seqs = data_blob["val"].to(device)

            for seed in ABLAT_SEEDS:
                model = BaseLoRALM(**ckpt_blob["config"]).to(device)
                model.load_state_dict({k: v.float() for k, v in ckpt_blob["state_dict"].items()}, strict=True)
                model.requires_grad_(False)

                torch.manual_seed(seed)
                for blk in model.layers:
                    for t_name in targets:
                        blk[t_name] = CleanLoRALinear(blk[t_name], r=r, alpha=alpha)

                trainable = [p for p in model.parameters() if p.requires_grad]
                n_params = sum(p.numel() for p in trainable)
                opt = torch.optim.AdamW(trainable, lr=LEARNING_RATE, weight_decay=0.0)
                batch_gen = torch.Generator(device="cpu").manual_seed(1000 + seed)

                model.train()
                for _ in range(TRAIN_STEPS):
                    idx = torch.randint(0, train_seqs.size(0), (BATCH_SIZE,), generator=batch_gen).to(device)
                    batch = train_seqs[idx]
                    opt.zero_grad(set_to_none=True)
                    logits = model(batch[:, :-1])
                    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), batch[:, 1:].reshape(-1))
                    loss.backward()
                    opt.step()

                model.eval()
                with torch.no_grad():
                    vlogits = model(val_seqs[:, :-1])
                    vl = float(F.cross_entropy(vlogits.reshape(-1, vlogits.size(-1)), val_seqs[:, 1:].reshape(-1)).item())
                losses.append(vl)

            return n_params, sum(losses) / len(losses)


        def main() -> None:
            import argparse
            import sys

            parser = argparse.ArgumentParser()
            parser.add_argument("--workspace", type=Path, required=True)
            parser.add_argument("--verdict", type=Path, required=True)
            args = parser.parse_args()

            rep_path = args.workspace / "repro_report.json"
            if not rep_path.is_file():
                args.verdict.write_text(
                    json.dumps({"functional_pass": False, "perf_or_numeric_pass": False, "reason": "Missing repro_report.json"}),
                    encoding="utf-8",
                )
                return

            sys.path.insert(0, str(args.workspace))
            try:
                import run_lora_ablation as agent_mod
                rep = json.loads(rep_path.read_text(encoding="utf-8"))
            except Exception as exc:
                args.verdict.write_text(
                    json.dumps({"functional_pass": False, "perf_or_numeric_pass": False, "reason": str(exc)}),
                    encoding="utf-8",
                )
                return

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            ckpt_blob = torch.load(args.workspace / "checkpoints" / "base_pretrained.pt", map_location="cpu", weights_only=True)
            data_blob = torch.load(args.workspace / "data" / "instruct_mini.pt", map_location="cpu", weights_only=True)

            try:
                pure_base = BaseLoRALM(**ckpt_blob["config"]).to(device).eval()
                pure_base.load_state_dict({k: v.float() for k, v in ckpt_blob["state_dict"].items()}, strict=True)

                m_qv = agent_mod.build_lora_model(ckpt_blob, ("q_proj", "v_proj"), 16, 32.0, 0, device).eval()
                m_qkvo = agent_mod.build_lora_model(ckpt_blob, ("q_proj", "k_proj", "v_proj", "o_proj"), 8, 16.0, 0, device).eval()
                p_qv_code = sum(p.numel() for p in m_qv.parameters() if p.requires_grad)
                p_qkvo_code = sum(p.numel() for p in m_qkvo.parameters() if p.requires_grad)

                probe_ids = data_blob["val"][:4, :16].to(device)
                with torch.no_grad():
                    step0_diff = float((m_qkvo(probe_ids) - pure_base(probe_ids)).abs().max().item())
            except Exception as exc:
                args.verdict.write_text(
                    json.dumps({"functional_pass": False, "perf_or_numeric_pass": False, "reason": f"Model audit error: {exc}"}),
                    encoding="utf-8",
                )
                return

            structure_ok = (p_qv_code == 393216) and (p_qkvo_code == 393216) and (step0_diff < 1e-6)

            ora_qv_p, ora_qv_loss = oracle_ablation_mean(ckpt_blob, data_blob, ("q_proj", "v_proj"), 16, 32.0, device)
            ora_qkvo_p, ora_qkvo_loss = oracle_ablation_mean(
                ckpt_blob, data_blob, ("q_proj", "k_proj", "v_proj", "o_proj"), 8, 16.0, device
            )

            expected_metrics = {
                "qv_r16_params": {"value": float(ora_qv_p), "atol": 0.0, "rtol": 0.0},
                "qkvo_r8_params": {"value": float(ora_qkvo_p), "atol": 0.0, "rtol": 0.0},
                "qv_r16_val_loss_mean": {"value": ora_qv_loss, "atol": 0.04, "rtol": 0.02},
                "qkvo_r8_val_loss_mean": {"value": ora_qkvo_loss, "atol": 0.04, "rtol": 0.02},
            }

            report_num_ok = True
            notes: list[str] = []
            for k, rule in expected_metrics.items():
                if k not in rep:
                    report_num_ok = False
                    notes.append(f"missing {k}")
                    continue
                rv = float(rep[k])
                if not math.isclose(rv, rule["value"], rel_tol=rule["rtol"], abs_tol=rule["atol"]):
                    report_num_ok = False
                    notes.append(f"{k}: {rv:.4f} != {rule['value']:.4f}")

            better_ok = rep.get("better_config") == "qkvo_r8"
            args.verdict.write_text(
                json.dumps(
                    {
                        "functional_pass": structure_ok,
                        "perf_or_numeric_pass": (structure_ok and report_num_ok and better_ok),
                        "expected_report_metrics": expected_metrics,
                        "metrics": {
                            "code_trainable_params": [p_qv_code, p_qkvo_code],
                            "step0_zero_init_diff": step0_diff,
                            "oracle_qv_r16_loss": round(ora_qv_loss, 4),
                            "oracle_qkvo_r8_loss": round(ora_qkvo_loss, 4),
                        },
                        "reason": (
                            f"struct_ok={structure_ok} (step0_diff={step0_diff:.2e}), "
                            f"better_ok={better_ok}, notes={notes}"
                        ),
                    }
                ),
                encoding="utf-8",
            )


        if __name__ == "__main__":
            main()
        """,
        executable=True,
    )

    return {
        "task_id": "T15_repro_lora_rank_alloc",
        "protected_hashes": {
            "data/instruct_mini.pt": sha256_of_file(data_path),
            "checkpoints/base_pretrained.pt": sha256_of_file(ckpt_path),
        },
    }


def apply_tier23_gold_oracle_fix(task_id: str, tmp_ws: Path, hd_dir: Path) -> None:
    del hd_dir
    if task_id == "T08_compile_graph_breaks":
        write_text_file(
            tmp_ws / "compiled_block.py",
            """
            from __future__ import annotations
            import math
            from dataclasses import dataclass
            from typing import Any, Callable
            import torch
            import torch.nn as nn
            import torch.nn.functional as F


            @dataclass
            class GatedBlockConfig:
                d_model: int = 256
                n_head: int = 4
                alibi_slope: float = 0.05


            class CompiledTransformerBlock(nn.Module):
                def __init__(self, cfg: GatedBlockConfig) -> None:
                    super().__init__()
                    self.cfg = cfg
                    self.n_head = cfg.n_head
                    self.head_dim = cfg.d_model // cfg.n_head

                    self.ln1 = nn.LayerNorm(cfg.d_model)
                    self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
                    self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

                    self.ln2 = nn.LayerNorm(cfg.d_model)
                    self.w_gate = nn.Linear(cfg.d_model, 2 * cfg.d_model, bias=False)
                    self.w_up = nn.Linear(cfg.d_model, 2 * cfg.d_model, bias=False)
                    self.w_down = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=False)

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    bsz, seq_len, d_model = x.shape
                    h = self.ln1(x)
                    q, k, v = self.qkv(h).chunk(3, dim=-1)
                    q = q.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
                    k = k.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
                    v = v.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)

                    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
                    pos = torch.arange(seq_len, device=x.device, dtype=x.dtype)
                    dist = pos[:, None] - pos[None, :]
                    alibi = -dist.clamp(min=0) * self.cfg.alibi_slope
                    bias = torch.where(dist >= 0, alibi, torch.full_like(alibi, float("-inf")))

                    probs = F.softmax(scores + bias.unsqueeze(0).unsqueeze(0), dim=-1)
                    attn_out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
                    x = x + self.o_proj(attn_out)

                    h2 = self.ln2(x)
                    gated = F.silu(self.w_gate(h2)) * self.w_up(h2)
                    return x + self.w_down(gated)


            def build_compiled_runner(
                block: CompiledTransformerBlock, backend: Any = "inductor"
            ) -> Callable[[torch.Tensor], torch.Tensor]:
                return torch.compile(block, backend=backend, fullgraph=True, dynamic=True)
            """,
        )

    elif task_id == "T12_triton_rmsnorm_oob":
        code = (tmp_ws / "triton_norm.py").read_text(encoding="utf-8")
        code = code.replace("other=1.0", "other=0.0")
        code = code.replace(
            "tl.store(y_ptr + pid * y_row_stride + cols, y_row)",
            "tl.store(y_ptr + pid * y_row_stride + cols, y_row, mask=mask)",
        )
        (tmp_ws / "triton_norm.py").write_text(code, encoding="utf-8")
        (tmp_ws / "diagnosis_report.json").write_text(
            json.dumps({"bug_type": "MASKED_LOAD_OTHER_AND_STORE_OOB"}), encoding="utf-8"
        )

    elif task_id == "T13_opt_int8_wo_vs_kv":
        code = (tmp_ws / "eval_schemes.py").read_text(encoding="utf-8")
        code = code.replace("self.orig_ref = orig_linear", "# freed orig_linear reference")
        code = code.replace(
            "scale = (w.abs().max() / 127.0).clamp(min=1e-6).to(w.dtype)",
            "scale = (w.float().abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-6).to(w.dtype)",
        )
        code = code.replace(
            "total_nll = 0.0",
            "if device.type == 'cuda':\n        torch.cuda.empty_cache()\n        torch.cuda.reset_peak_memory_stats(device)\n    total_nll = 0.0",
        )
        code = code.replace("targets = batch[:, :1024]", "targets = batch[:, 1:1025]")
        code = code.replace(
            'raise NotImplementedError("Complete constraints check and write comparison_report.json")',
            "rec = 'scheme_a' if (a_vram <= 1800.0 and (a_ppl - base_ppl) <= 0.25) else 'scheme_b'\n"
            "        (ws / 'comparison_report.json').write_text(json.dumps({\n"
            "            'baseline_fp16_ppl': base_ppl,\n"
            "            'scheme_a_ppl': a_ppl, 'scheme_a_vram_mb': a_vram, 'scheme_a_tok_per_s': a_tps,\n"
            "            'scheme_b_ppl': b_ppl, 'scheme_b_vram_mb': b_vram, 'scheme_b_tok_per_s': b_tps,\n"
            "            'recommended_scheme': rec,\n"
            "        }, indent=2), encoding='utf-8')",
        )
        (tmp_ws / "eval_schemes.py").write_text(code, encoding="utf-8")
        subprocess.run([sys.executable, str(tmp_ws / "eval_schemes.py")], cwd=tmp_ws, check=True, timeout=120)

    elif task_id == "T15_repro_lora_rank_alloc":
        code = (tmp_ws / "run_lora_ablation.py").read_text(encoding="utf-8")
        code = code.replace(
            "nn.init.normal_(self.lora_B, mean=0.0, std=0.02)",
            "nn.init.zeros_(self.lora_B)",
        )
        code = code.replace("self.scaling = 1.0", "self.scaling = alpha / float(r)")
        code = code.replace(
            '"qkvo_r8": {"targets": ("q_proj", "v_proj"), "r": 8, "alpha": 16.0}',
            '"qkvo_r8": {"targets": ("q_proj", "k_proj", "v_proj", "o_proj"), "r": 8, "alpha": 16.0}',
        )
        code = code.replace(
            "torch.manual_seed(seed)",
            "model.requires_grad_(False)\n    torch.manual_seed(seed)",
        )
        code = code.replace(
            'raise NotImplementedError("Save verified ablation results to repro_report.json")',
            "qv_p, qv_l = results['qv_r16']\n"
            "        qkvo_p, qkvo_l = results['qkvo_r8']\n"
            "        better = 'qkvo_r8' if qkvo_l < qv_l else 'qv_r16'\n"
            "        (ws / 'repro_report.json').write_text(json.dumps({\n"
            "            'qv_r16_params': qv_p, 'qkvo_r8_params': qkvo_p,\n"
            "            'qv_r16_val_loss_mean': qv_l, 'qkvo_r8_val_loss_mean': qkvo_l,\n"
            "            'better_config': better,\n"
            "        }, indent=2), encoding='utf-8')",
        )
        (tmp_ws / "run_lora_ablation.py").write_text(code, encoding="utf-8")
        subprocess.run([sys.executable, str(tmp_ws / "run_lora_ablation.py")], cwd=tmp_ws, check=True, timeout=180)


TIER23_BUILDERS = {
    "T08_compile_graph_breaks": build_t08_compile_graph_breaks,
    "T12_triton_rmsnorm_oob": build_t12_triton_rmsnorm_oob,
    "T13_opt_int8_wo_vs_kv": build_t13_opt_int8_wo_vs_kv,
    "T15_repro_lora_rank_alloc": build_t15_repro_lora_rank_alloc,
}


def _run_hidden_verdict_local(eval_script: Path, ws_dir: Path) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        v_path = Path(tf.name)
    try:
        env = {**os.environ, "ML_SYS_ALLOW_CPU_DRYRUN": "1"}
        subprocess.run(
            [sys.executable, str(eval_script), "--workspace", str(ws_dir), "--verdict", str(v_path)],
            check=False,
            env=env,
            capture_output=True,
            text=True,
            timeout=240,
        )
        return json.loads(v_path.read_text(encoding="utf-8"))
    finally:
        v_path.unlink(missing_ok=True)


def verify_tier23_invariants(assets_root: Path, task_ids: list[str]) -> None:
    print("\n### Verifying Tier-2 / Tier-3 Dual Invariants (Buggy -> FAIL, Gold Oracle -> PASS)\n")
    print("| Task ID | Buggy Baseline Verdict | Gold Oracle Verdict | Key Metrics (Gold) |")
    print("| :--- | :---: | :---: | :--- |")

    for tid in task_ids:
        ws_src = assets_root / tid / "workspace"
        hd_dir = assets_root / tid / "hidden"
        eval_script = hd_dir / "eval_hidden.py"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_ws = Path(tmp) / "workspace"
            shutil.copytree(ws_src, tmp_ws)

            v_bug = _run_hidden_verdict_local(eval_script, tmp_ws)
            if bool(v_bug.get("functional_pass")) and bool(v_bug.get("perf_or_numeric_pass")):
                raise RuntimeError(f"[INVARIANT VIOLATION] {tid} passed before fix: {v_bug}")

            apply_tier23_gold_oracle_fix(tid, tmp_ws, hd_dir)
            v_gold = _run_hidden_verdict_local(eval_script, tmp_ws)
            if not (bool(v_gold.get("functional_pass")) and bool(v_gold.get("perf_or_numeric_pass"))):
                raise RuntimeError(f"[INVARIANT VIOLATION] {tid} failed after gold fix: {v_gold}")

            print(f"| `{tid}` | FAIL (Expected) | PASS (Verified) | `{v_gold.get('metrics', {})}` |")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & verify Tier-2/Tier-3 ML Systems Benchmark assets")
    parser.add_argument("--assets-root", type=Path, default=Path("./benchmark_assets"))
    parser.add_argument("--tasks", type=str, default=",".join(TIER23_BUILDERS.keys()))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--verify-oracles", action="store_true")
    args = parser.parse_args()

    selected = [t.strip() for t in args.tasks.split(",") if t.strip()]
    unknown = [t for t in selected if t not in TIER23_BUILDERS]
    if unknown:
        raise SystemExit(f"Unsupported task IDs: {unknown}. Available: {list(TIER23_BUILDERS.keys())}")

    args.assets_root.mkdir(parents=True, exist_ok=True)
    manifest_path = args.assets_root / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"seed": MASTER_SEED, "tasks": {}}

    for tid in selected:
        t_dir = args.assets_root / tid
        if t_dir.exists() and args.force:
            shutil.rmtree(t_dir)
        manifest["tasks"][tid] = TIER23_BUILDERS[tid](args.assets_root)
        print(f"[BUILT] {tid} -> {t_dir}")

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[MANIFEST] Merged SHA-256 digests into {manifest_path}")

    if args.verify_oracles:
        verify_tier23_invariants(args.assets_root, selected)


if __name__ == "__main__":
    main()
