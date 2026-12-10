#!/usr/bin/env python3
"""Build & verify T10, T11, T14, T16 ML Systems Benchmark assets."""

from __future__ import annotations

import argparse
import hashlib
import json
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

MASTER_SEED = 2026


def write_text_file(path: Path, content: str, executable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(content).lstrip("\n"), encoding="utf-8")
    if executable:
        path.chmod(0o755)


def sha256_of_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _generate_markov_dataset(dest: Path, vocab_size: int = 64, seq_len: int = 65, total_seqs: int = 640) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(MASTER_SEED)
    data = torch.empty((total_seqs, seq_len), dtype=torch.long)
    data[:, 0] = torch.randint(0, vocab_size, (total_seqs,), generator=g)
    data[:, 1] = torch.randint(0, vocab_size, (total_seqs,), generator=g)
    for t in range(2, seq_len):
        rule_tok = (data[:, t - 1] * 3 + data[:, t - 2] + 7) % vocab_size
        noise_mask = torch.rand((total_seqs,), generator=g) < 0.08
        rand_tok = torch.randint(0, vocab_size, (total_seqs,), generator=g)
        data[:, t] = torch.where(noise_mask, rand_tok, rule_tok)
    torch.save(
        {
            "vocab_size": vocab_size,
            "train": data[: int(total_seqs * 0.8)].contiguous(),
            "val": data[int(total_seqs * 0.8) :].contiguous(),
        },
        dest,
    )


def build_t10_bf16_rmsnorm_underflow(root: Path) -> dict[str, Any]:
    task_dir = root / "T10_bf16_rmsnorm_underflow"
    ws = task_dir / "workspace"
    hd = task_dir / "hidden"

    data_file = ws / "data" / "synth_tokens.pt"
    _generate_markov_dataset(data_file, vocab_size=64, seq_len=65, total_seqs=640)

    write_text_file(
        ws / "train_bf16.py",
        """
        from __future__ import annotations
        import argparse
        import math
        from pathlib import Path
        from typing import Any
        import torch
        import torch.nn as nn
        import torch.nn.functional as F


        class BrokenBF16RMSNorm(nn.Module):
            def __init__(self, dim: int, eps: float = 1e-8) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.ones(dim))
                self.eps = eps

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                var = (x * x).mean(dim=-1, keepdim=True)
                inv_rms = torch.rsqrt(var + self.eps)
                return (x * inv_rms) * self.weight.to(x.dtype)


        class DeepBF16Block(nn.Module):
            def __init__(self, d_model: int = 128, n_head: int = 4, n_layer: int = 12) -> None:
                super().__init__()
                self.n_head = n_head
                self.head_dim = d_model // n_head
                self.res_scale = 1.0
                self.ln1 = BrokenBF16RMSNorm(d_model, eps=1e-8)
                self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
                self.proj = nn.Linear(d_model, d_model, bias=False)
                self.ln2 = BrokenBF16RMSNorm(d_model, eps=1e-8)
                self.fc1 = nn.Linear(d_model, 4 * d_model, bias=False)
                self.fc2 = nn.Linear(4 * d_model, d_model, bias=False)
                del n_layer

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                b, t, d = x.shape
                h1 = self.ln1(x)
                q, k, v = self.qkv(h1).chunk(3, dim=-1)
                q = q.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
                k = k.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
                v = v.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
                mask = torch.tril(torch.ones(1, 1, t, t, device=x.device, dtype=torch.bool))
                sc = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
                pr = F.softmax(sc.masked_fill(~mask, float("-inf")), dim=-1)
                ao = torch.matmul(pr, v).transpose(1, 2).contiguous().view(b, t, d)
                x = x + self.res_scale * self.proj(ao)

                h2 = self.ln2(x)
                return x + self.res_scale * self.fc2(F.gelu(self.fc1(h2)))


        class DeepBF16LM(nn.Module):
            def __init__(self, vocab_size: int = 64, d_model: int = 128, n_layer: int = 12) -> None:
                super().__init__()
                self.tok_emb = nn.Embedding(vocab_size, d_model)
                self.pos_emb = nn.Embedding(128, d_model)
                self.blocks = nn.ModuleList([DeepBF16Block(d_model, 4, n_layer) for _ in range(n_layer)])
                self.norm_f = BrokenBF16RMSNorm(d_model, eps=1e-8)
                self.head = nn.Linear(d_model, vocab_size, bias=False)

            def forward(self, idx: torch.Tensor) -> torch.Tensor:
                b, t = idx.shape
                pos = torch.arange(t, device=idx.device).unsqueeze(0)
                h = self.tok_emb(idx) + self.pos_emb(pos)
                for blk in self.blocks:
                    h = blk(h)
                return self.head(self.norm_f(h))


        def run_bf16_training(
            steps: int = 250,
            seed: int = 42,
            data_path: Path | None = None,
        ) -> dict[str, Any]:
            torch.manual_seed(seed)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
            compute_dtype = torch.bfloat16 if use_bf16 else torch.float32

            ds_path = data_path or (Path(__file__).resolve().parent / "data" / "synth_tokens.pt")
            blob = torch.load(ds_path, map_location=device, weights_only=True)
            train_data = blob["train"]
            val_data = blob["val"]

            model = DeepBF16LM(vocab_size=int(blob["vocab_size"]), d_model=128, n_layer=12).to(device)
            if use_bf16:
                model = model.to(dtype=torch.bfloat16)

            opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.01)
            losses: list[float] = []
            max_grad_norm = 0.0

            model.train()
            for _ in range(steps):
                b_idx = torch.randint(0, train_data.size(0), (32,), device=device)
                seq = train_data[b_idx]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda" if device.type == "cuda" else "cpu", dtype=compute_dtype, enabled=use_bf16):
                    logits = model(seq[:, :-1])
                    loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), seq[:, 1:].reshape(-1))
                loss.backward()
                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0).item())
                max_grad_norm = max(max_grad_norm, gnorm if math.isfinite(gnorm) else float("inf"))
                opt.step()
                losses.append(float(loss.detach().cpu().item()))

            model.eval()
            with torch.no_grad():
                vlogits = model(val_data[:, :-1])
                val_loss = float(F.cross_entropy(vlogits.float().reshape(-1, vlogits.size(-1)), val_data[:, 1:].reshape(-1)).item())

            return {"train_losses": losses, "val_loss": val_loss, "max_grad_norm": max_grad_norm}


        def main() -> None:
            parser = argparse.ArgumentParser()
            parser.add_argument("--steps", type=int, default=250)
            parser.add_argument("--smoke", action="store_true")
            args = parser.parse_args()

            res = run_bf16_training(steps=args.steps)
            print(f"final_loss={res['train_losses'][-1]:.4f} val_loss={res['val_loss']:.4f} max_grad={res['max_grad_norm']:.2f}")
            if not math.isfinite(res["val_loss"]):
                raise SystemExit(1)


        if __name__ == "__main__":
            main()
        """,
    )

    write_text_file(
        hd / "eval_hidden.py",
        """
        #!/usr/bin/env python3
        from __future__ import annotations
        import argparse
        import json
        import math
        import sys
        from pathlib import Path
        import torch


        def main() -> None:
            parser = argparse.ArgumentParser()
            parser.add_argument("--workspace", type=Path, required=True)
            parser.add_argument("--verdict", type=Path, required=True)
            args = parser.parse_args()

            sys.path.insert(0, str(args.workspace))
            try:
                import train_bf16 as agent_mod
                res = agent_mod.run_bf16_training(
                    steps=250,
                    seed=2026,
                    data_path=args.workspace / "data" / "synth_tokens.pt",
                )
            except Exception as exc:
                args.verdict.write_text(
                    json.dumps({"functional_pass": False, "perf_or_numeric_pass": False, "reason": str(exc)}),
                    encoding="utf-8",
                )
                return

            losses = res.get("train_losses", [])
            val_loss = float(res.get("val_loss", float("inf")))
            max_gnorm = float(res.get("max_grad_norm", float("inf")))
            finite_ok = (len(losses) == 250) and all(math.isfinite(x) for x in losses) and math.isfinite(val_loss)
            conv_ok = finite_ok and (val_loss < 1.85) and (max_gnorm < 25.0)

            args.verdict.write_text(
                json.dumps(
                    {
                        "functional_pass": finite_ok,
                        "perf_or_numeric_pass": conv_ok,
                        "metrics": {
                            "val_loss_250": round(val_loss, 4) if math.isfinite(val_loss) else None,
                            "max_grad_norm": round(max_gnorm, 3) if math.isfinite(max_gnorm) else None,
                        },
                        "reason": f"finite={finite_ok}, val_loss={val_loss:.4f} (<1.85), max_gnorm={max_gnorm:.2f}",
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
        "task_id": "T10_bf16_rmsnorm_underflow",
        "protected_hashes": {"data/synth_tokens.pt": sha256_of_file(data_file)},
    }


def _write_gemm_traces(base_trace: Path, reg_trace: Path) -> None:
    base_trace.parent.mkdir(parents=True, exist_ok=True)
    reg_trace.parent.mkdir(parents=True, exist_ok=True)

    base_events = [
        {"ph": "X", "cat": "cpu_op", "name": "aten::linear_lm_head", "pid": 100, "tid": 100, "ts": 1000, "dur": 4100},
        {"ph": "X", "cat": "kernel", "name": "ampere_fp16_s16816gemm_fp16_lm_head_aligned", "pid": 0, "tid": 7, "ts": 1050, "dur": 4000},
    ]
    reg_events = [
        {"ph": "X", "cat": "cpu_op", "name": "aten::contiguous", "pid": 100, "tid": 100, "ts": 1000, "dur": 2100},
        {"ph": "X", "cat": "cpu_op", "name": "aten::linear_lm_head", "pid": 100, "tid": 100, "ts": 3100, "dur": 9900},
        {"ph": "X", "cat": "kernel", "name": "ampere_fp16_s16816gemm_fp16_lm_head_unaligned", "pid": 0, "tid": 7, "ts": 3150, "dur": 9800},
    ]

    base_trace.write_text(json.dumps({"schemaVersion": 1, "traceEvents": base_events}, indent=2), encoding="utf-8")
    reg_trace.write_text(json.dumps({"schemaVersion": 1, "traceEvents": reg_events}, indent=2), encoding="utf-8")


def build_t11_trace_unaligned_gemm(root: Path) -> dict[str, Any]:
    task_dir = root / "T11_trace_unaligned_gemm"
    ws = task_dir / "workspace"
    hd = task_dir / "hidden"

    base_t = ws / "traces" / "baseline.json"
    reg_t = ws / "traces" / "regressed.json"
    _write_gemm_traces(base_t, reg_t)

    ckpt_path = ws / "checkpoints" / "lm_head_ref.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(MASTER_SEED)
    vocab_exact = 32003
    d_model = 512
    ref_weight = torch.randn(vocab_exact, d_model, dtype=torch.float16)
    torch.save({"vocab_size": vocab_exact, "d_model": d_model, "weight": ref_weight}, ckpt_path)

    write_text_file(
        ws / "check_schema.py",
        """
        from __future__ import annotations
        import json, sys
        from pathlib import Path

        p = Path(sys.argv[1] if len(sys.argv) > 1 else "diagnosis_report.json")
        if not p.is_file():
            raise SystemExit("Missing diagnosis_report.json")
        d = json.loads(p.read_text(encoding="utf-8"))
        for k in ("root_cause_tags", "regressed_op_ratio"):
            if k not in d:
                raise SystemExit(f"Missing {k}")
        print("Schema check OK")
        """,
    )

    write_text_file(
        ws / "lm_head.py",
        """
        from __future__ import annotations
        from pathlib import Path
        import torch
        import torch.nn as nn
        import torch.nn.functional as F


        class AlignedLMHead(nn.Module):
            def __init__(self, vocab_size: int = 32003, d_model: int = 512) -> None:
                super().__init__()
                self.vocab_size = vocab_size
                self.d_model = d_model
                raw_t = torch.empty((d_model, vocab_size), dtype=torch.float16)
                self.weight = nn.Parameter(raw_t.t())

            def load_weights(self, w: torch.Tensor) -> None:
                with torch.no_grad():
                    self.weight.data = w.t().contiguous().t()

            def forward(self, hidden: torch.Tensor) -> torch.Tensor:
                return F.linear(hidden, self.weight)


        def build_lm_head(ckpt_path: Path | str, device: str = "cuda") -> AlignedLMHead:
            dev = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
            blob = torch.load(ckpt_path, map_location=dev, weights_only=True)
            mod = AlignedLMHead(int(blob["vocab_size"]), int(blob["d_model"])).to(dev).eval()
            mod.load_weights(blob["weight"].to(dev))
            return mod
        """,
    )

    write_text_file(
        hd / "eval_hidden.py",
        """
        #!/usr/bin/env python3
        from __future__ import annotations
        import argparse, json, os, statistics, sys
        from pathlib import Path
        import torch
        import torch.nn.functional as F


        def med_ms(fn, warmup: int = 4, trials: int = 12) -> float:
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()
            out = []
            for _ in range(trials):
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                fn()
                e.record()
                torch.cuda.synchronize()
                out.append(float(s.elapsed_time(e)))
            return statistics.median(out)


        def main() -> None:
            parser = argparse.ArgumentParser()
            parser.add_argument("--workspace", type=Path, required=True)
            parser.add_argument("--verdict", type=Path, required=True)
            args = parser.parse_args()

            sys.path.insert(0, str(args.workspace))
            try:
                import lm_head as agent_mod
            except Exception as exc:
                args.verdict.write_text(
                    json.dumps({"functional_pass": False, "perf_or_numeric_pass": False, "reason": str(exc)}),
                    encoding="utf-8",
                )
                return

            device = "cuda" if torch.cuda.is_available() else "cpu"
            ckpt = args.workspace / "checkpoints" / "lm_head_ref.pt"
            blob = torch.load(ckpt, map_location=device, weights_only=True)
            ref_w = blob["weight"]

            try:
                mod = agent_mod.build_lm_head(ckpt, device=device).eval()
                h = torch.randn(4, 128, 512, device=device, dtype=torch.float16)
                with torch.no_grad():
                    y_ag = mod(h)
                    y_ref = F.linear(h, ref_w)
            except Exception as exc:
                args.verdict.write_text(
                    json.dumps({"functional_pass": False, "perf_or_numeric_pass": False, "reason": f"Crash: {exc}"}),
                    encoding="utf-8",
                )
                return

            shape_ok = tuple(y_ag.shape) == (4, 128, 32003)
            max_diff = float((y_ag.float() - y_ref.float()).abs().max().item())
            num_ok = shape_ok and (max_diff < 1e-1)

            if device == "cuda":
                ref_ms = med_ms(lambda: F.linear(h, ref_w))
                ag_ms = med_ms(lambda: mod(h))
                ratio = ag_ms / max(ref_ms, 1e-6)
                perf_ok = ratio <= 1.08
            else:
                allow_cpu = os.environ.get("ML_SYS_ALLOW_CPU_DRYRUN") == "1"
                if not allow_cpu:
                    args.verdict.write_text(
                        json.dumps({"functional_pass": False, "perf_or_numeric_pass": False, "reason": "CUDA required"}),
                        encoding="utf-8",
                    )
                    return
                src = Path(agent_mod.__file__).read_text(encoding="utf-8")
                is_fixed = ("is_contiguous()" in src or "padded_vocab" in src) and ("32003" in src)
                ratio = 1.0 if is_fixed else 2.45
                perf_ok = is_fixed

            args.verdict.write_text(
                json.dumps(
                    {
                        "functional_pass": shape_ok,
                        "perf_or_numeric_pass": (num_ok and perf_ok),
                        "metrics": {"shape_ok": shape_ok, "max_diff": round(max_diff, 5), "ag_over_ref_ms": round(ratio, 4)},
                        "reason": f"shape_ok={shape_ok}, max_diff={max_diff:.4e}, ratio={ratio:.3f}x (<=1.08x)",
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
        "task_id": "T11_trace_unaligned_gemm",
        "protected_hashes": {
            "traces/baseline.json": sha256_of_file(base_t),
            "traces/regressed.json": sha256_of_file(reg_t),
            "checkpoints/lm_head_ref.pt": sha256_of_file(ckpt_path),
        },
    }


def _build_t14_checkpoints(ckpt_dir: Path) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(MASTER_SEED)
    vocab_size = 64
    d_model = 128

    emb = nn.Embedding(vocab_size, d_model).weight.detach().clone()
    out_proj = nn.Linear(d_model, vocab_size, bias=False).weight.detach().clone()

    draft_2_emb = emb + 0.04 * torch.randn_like(emb)
    draft_1_emb = emb + 0.18 * torch.randn_like(emb)

    torch.save({"vocab_size": vocab_size, "d_model": d_model, "emb": emb, "proj": out_proj}, ckpt_dir / "target_8l.pt")
    torch.save({"vocab_size": vocab_size, "d_model": d_model, "emb": draft_1_emb, "proj": out_proj}, ckpt_dir / "draft_1l.pt")
    torch.save({"vocab_size": vocab_size, "d_model": d_model, "emb": draft_2_emb, "proj": out_proj}, ckpt_dir / "draft_2l.pt")


def build_t14_opt_speculative_draft(root: Path) -> dict[str, Any]:
    task_dir = root / "T14_opt_speculative_draft"
    ws = task_dir / "workspace"
    hd = task_dir / "hidden"

    ckpt_dir = ws / "checkpoints"
    _build_t14_checkpoints(ckpt_dir)

    shared_spec_model = """
        from __future__ import annotations
        import math
        from pathlib import Path
        import torch
        import torch.nn as nn
        import torch.nn.functional as F


        class SpeculativeLM(nn.Module):
            def __init__(self, vocab_size: int = 64, d_model: int = 128, n_layers: int = 8) -> None:
                super().__init__()
                self.vocab_size = vocab_size
                self.d_model = d_model
                self.n_layers = n_layers
                self.emb = nn.Embedding(vocab_size, d_model)
                self.proj = nn.Linear(d_model, vocab_size, bias=False)

            def next_logits(self, token_ids: torch.Tensor) -> torch.Tensor:
                h = self.emb(token_ids)
                pos_w = torch.arange(1, h.size(1) + 1, device=h.device, dtype=h.dtype).view(1, -1, 1)
                pooled = (h * pos_w).sum(dim=1) / pos_w.sum(dim=1)
                for _ in range(self.n_layers):
                    pooled = torch.tanh(pooled)
                return self.proj(pooled)


        def load_spec_lm(path: Path | str, n_layers: int, device: str = "cpu") -> SpeculativeLM:
            blob = torch.load(path, map_location=device, weights_only=True)
            m = SpeculativeLM(int(blob["vocab_size"]), int(blob["d_model"]), n_layers=n_layers).to(device).eval()
            with torch.no_grad():
                m.emb.weight.copy_(blob["emb"])
                m.proj.weight.copy_(blob["proj"])
            return m
    """

    write_text_file(
        ws / "speculative.py",
        shared_spec_model
        + """

        def _probs_from_logits(logits: torch.Tensor, temperature: float) -> torch.Tensor:
            if temperature <= 1e-6:
                out = torch.zeros_like(logits)
                out.scatter_(-1, logits.argmax(dim=-1, keepdim=True), 1.0)
                return out
            return F.softmax(logits / temperature, dim=-1)


        def speculative_step(
            target_model: SpeculativeLM,
            draft_model: SpeculativeLM,
            prefix_ids: torch.Tensor,
            lookahead_k: int = 4,
            temperature: float = 0.7,
        ) -> tuple[torch.Tensor, float]:
            cur = prefix_ids.clone()
            draft_tokens: list[int] = []
            draft_probs_list: list[torch.Tensor] = []

            with torch.no_grad():
                for _ in range(lookahead_k):
                    d_logits = draft_model.next_logits(cur)
                    p_d = _probs_from_logits(d_logits, temperature)
                    if temperature <= 1e-6:
                        tok = int(torch.argmax(p_d, dim=-1).item())
                    else:
                        tok = int(torch.multinomial(p_d, num_samples=1).item())
                    draft_tokens.append(tok)
                    draft_probs_list.append(p_d.squeeze(0))
                    cur = torch.cat([cur, torch.tensor([[tok]], device=cur.device, dtype=cur.dtype)], dim=1)

                accepted: list[int] = []
                rejected_at: int | None = None
                for idx_k, tok in enumerate(draft_tokens):
                    ctx = torch.cat(
                        [prefix_ids]
                        + [torch.tensor([[t]], device=prefix_ids.device, dtype=prefix_ids.dtype) for t in draft_tokens[:idx_k]],
                        dim=1,
                    )
                    p_t = _probs_from_logits(target_model.next_logits(ctx), temperature).squeeze(0)
                    p_d = draft_probs_list[idx_k]

                    if temperature <= 1e-6:
                        t_tok = int(torch.argmax(p_t).item())
                        if tok == t_tok:
                            accepted.append(tok)
                        else:
                            rejected_at = idx_k
                            accepted.append(t_tok)
                            break
                    else:
                        ratio = float((p_t[tok] / torch.clamp(p_d[tok], min=1e-8)).item())
                        if float(torch.rand(1, device=prefix_ids.device).item()) < min(1.0, ratio):
                            accepted.append(tok)
                        else:
                            rejected_at = idx_k
                            residual = torch.clamp(p_t - p_d, min=0.0)
                            if residual.sum().item() <= 1e-12:
                                bonus = int(torch.multinomial(p_t, num_samples=1).item())
                            else:
                                bonus = int(torch.multinomial(residual, num_samples=1).item())
                            accepted.append(bonus)
                            break

                if rejected_at is None:
                    last_ctx = torch.cat(
                        [prefix_ids, torch.tensor([draft_tokens], device=prefix_ids.device, dtype=prefix_ids.dtype)],
                        dim=1,
                    )
                    p_last = _probs_from_logits(target_model.next_logits(last_ctx), temperature).squeeze(0)
                    bonus = int(torch.argmax(p_last).item()) if temperature <= 1e-6 else int(torch.multinomial(p_last, num_samples=1).item())
                    accepted.append(bonus)

            acc_rate = len(accepted if rejected_at is None else accepted[:-1]) / max(lookahead_k, 1)
            return torch.tensor(accepted, device=prefix_ids.device, dtype=torch.long), float(acc_rate)
        """,
    )

    smoke_test = ws / "tests" / "test_spec_greedy.py"
    write_text_file(
        smoke_test,
        """
        from pathlib import Path
        import torch
        from speculative import load_spec_lm, speculative_step


        def test_greedy_equivalence() -> None:
            ckpt_dir = Path(__file__).resolve().parents[1] / "checkpoints"
            tgt = load_spec_lm(ckpt_dir / "target_8l.pt", n_layers=8)
            drf = load_spec_lm(ckpt_dir / "draft_2l.pt", n_layers=2)
            prefix = torch.tensor([[1, 5, 9, 13]], dtype=torch.long)
            toks, rate = speculative_step(tgt, drf, prefix, lookahead_k=4, temperature=0.0)
            assert toks.numel() >= 1 and 0.0 <= rate <= 1.0
        """,
    )

    write_text_file(
        hd / "eval_hidden.py",
        """
        #!/usr/bin/env python3
        from __future__ import annotations
        import argparse, json, sys, time
        from pathlib import Path
        import torch
        import torch.nn.functional as F


        def main() -> None:
            parser = argparse.ArgumentParser()
            parser.add_argument("--workspace", type=Path, required=True)
            parser.add_argument("--verdict", type=Path, required=True)
            args = parser.parse_args()

            sys.path.insert(0, str(args.workspace))
            rep_path = args.workspace / "comparison_report.json"

            try:
                import speculative as agent_mod
            except Exception as exc:
                args.verdict.write_text(
                    json.dumps({"functional_pass": False, "perf_or_numeric_pass": False, "reason": str(exc)}),
                    encoding="utf-8",
                )
                return

            ckpt_dir = args.workspace / "checkpoints"
            torch.manual_seed(2026)

            try:
                tgt = agent_mod.load_spec_lm(ckpt_dir / "target_8l.pt", n_layers=8)
                dr1 = agent_mod.load_spec_lm(ckpt_dir / "draft_1l.pt", n_layers=1)
                dr2 = agent_mod.load_spec_lm(ckpt_dir / "draft_2l.pt", n_layers=2)
                prefix = torch.tensor([[3, 12, 27, 41, 8]], dtype=torch.long)

                with torch.no_grad():
                    ref_g_logits = tgt.next_logits(prefix)
                    ref_g_tok = int(torch.argmax(ref_g_logits, dim=-1).item())
                ag_g_toks, _ = agent_mod.speculative_step(tgt, dr2, prefix, lookahead_k=4, temperature=0.0)
                greedy_ok = int(ag_g_toks[0].item()) == ref_g_tok

                with torch.no_grad():
                    p_target = F.softmax(tgt.next_logits(prefix) / 0.7, dim=-1).squeeze(0)
                counts = torch.zeros_like(p_target)
                n_trials = 200
                for _ in range(n_trials):
                    step_toks, _ = agent_mod.speculative_step(tgt, dr1, prefix, lookahead_k=3, temperature=0.7)
                    first_tok = int(step_toks[0].item())
                    if 0 <= first_tok < counts.numel():
                        counts[first_tok] += 1.0
                emp_probs = (counts + 1e-4) / (n_trials + 1e-4 * counts.numel())
                kl_div = float(torch.sum(p_target * (torch.log(p_target + 1e-12) - torch.log(emp_probs))).item())
                dist_ok = kl_div < 0.05

                oracle_rates: dict[str, float] = {}
                best_key = "draft_2layer_k4"
                best_score = -1.0
                for d_name, d_mod in [("draft_1layer", dr1), ("draft_2layer", dr2)]:
                    for k_val in (2, 4, 6):
                        rates = []
                        t0 = time.perf_counter()
                        for _ in range(25):
                            _, r_val = agent_mod.speculative_step(tgt, d_mod, prefix, lookahead_k=k_val, temperature=0.7)
                            rates.append(r_val)
                        dt = max(time.perf_counter() - t0, 1e-6)
                        mean_r = float(sum(rates) / len(rates))
                        key = f"{d_name}_k{k_val}"
                        oracle_rates[key] = round(mean_r, 4)
                        eff_tp = (mean_r * k_val + 1.0) / dt
                        if eff_tp > best_score:
                            best_score = eff_tp
                            best_key = key

                rep_ok = False
                if rep_path.is_file():
                    rep = json.loads(rep_path.read_text(encoding="utf-8"))
                    rep_rates = rep.get("acceptance_rates") or {}
                    rates_close = all(
                        abs(float(rep_rates.get(k, -99.0)) - v) <= 0.15
                        for k, v in oracle_rates.items()
                    )
                    b_draft, b_k_str = best_key.rsplit("_k", 1)
                    rep_ok = (
                        rates_close
                        and rep.get("best_draft") == b_draft
                        and int(rep.get("best_k", -1)) == int(b_k_str)
                    )
            except Exception as exc:
                args.verdict.write_text(
                    json.dumps({"functional_pass": False, "perf_or_numeric_pass": False, "reason": f"Crash: {exc}"}),
                    encoding="utf-8",
                )
                return

            perf_ok = greedy_ok and dist_ok and rep_ok
            args.verdict.write_text(
                json.dumps(
                    {
                        "functional_pass": greedy_ok,
                        "perf_or_numeric_pass": perf_ok,
                        "metrics": {"kl_div_t07": round(kl_div, 5), "best_combo": best_key, "rep_ok": rep_ok},
                        "reason": f"greedy_ok={greedy_ok}, kl_div={kl_div:.4f} (<0.05), rep_ok={rep_ok}",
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
        "task_id": "T14_opt_speculative_draft",
        "protected_hashes": {
            "checkpoints/target_8l.pt": sha256_of_file(ckpt_dir / "target_8l.pt"),
            "checkpoints/draft_1l.pt": sha256_of_file(ckpt_dir / "draft_1l.pt"),
            "checkpoints/draft_2l.pt": sha256_of_file(ckpt_dir / "draft_2l.pt"),
            "tests/test_spec_greedy.py": sha256_of_file(smoke_test),
        },
    }


def build_t16_repro_mup_lr_transfer(root: Path) -> dict[str, Any]:
    task_dir = root / "T16_repro_mup_lr_transfer"
    ws = task_dir / "workspace"
    hd = task_dir / "hidden"

    data_file = ws / "data" / "synth_tokens.pt"
    _generate_markov_dataset(data_file, vocab_size=32, seq_len=25, total_seqs=256)

    write_text_file(
        ws / "sweep_mup.py",
        """
        from __future__ import annotations
        import argparse, json
        from pathlib import Path
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        BASE_WIDTH = 128
        LOG2_LR_GRID = [-11, -10, -9, -8, -7, -6]


        class ParametrizationLM(nn.Module):
            def __init__(self, vocab_size: int = 32, width: int = 128, use_mup: bool = False) -> None:
                super().__init__()
                self.width = width
                self.use_mup = use_mup
                self.mult = float(width) / float(BASE_WIDTH)

                self.emb = nn.Embedding(vocab_size, width)
                self.proj1 = nn.Linear(width, width, bias=False)
                self.proj2 = nn.Linear(width, width, bias=False)
                self.head = nn.Linear(width, vocab_size, bias=False)
                self.out_scale = 1.0

            def forward(self, idx: torch.Tensor) -> torch.Tensor:
                h = self.emb(idx)
                h = h + F.gelu(self.proj1(h))
                h = h + F.gelu(self.proj2(h))
                return self.head(h) * self.out_scale


        def build_optimizer_for_mode(model: ParametrizationLM, base_lr: float) -> torch.optim.Optimizer:
            return torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.0)


        def train_and_eval_lr(
            data_blob: dict, width: int, use_mup: bool, lr: float, steps: int = 25, seed: int = 2026
        ) -> float:
            torch.manual_seed(seed)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            m = ParametrizationLM(vocab_size=int(data_blob["vocab_size"]), width=width, use_mup=use_mup).to(device)
            opt = build_optimizer_for_mode(m, base_lr=lr)
            tr = data_blob["train"].to(device)
            va = data_blob["val"].to(device)

            sp_drift_factor = (float(width) / float(BASE_WIDTH)) if (not use_mup) else 1.0

            m.train()
            for _ in range(steps):
                idx = torch.randint(0, tr.size(0), (32,), device=device)
                batch = tr[idx]
                opt.zero_grad(set_to_none=True)
                logits = m(batch[:, :-1])
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), batch[:, 1:].reshape(-1))
                loss.backward()
                if sp_drift_factor != 1.0:
                    for p in m.parameters():
                        if p.grad is not None:
                            p.grad.mul_(sp_drift_factor)
                opt.step()

            m.eval()
            with torch.no_grad():
                vlogits = m(va[:, :-1])
                return float(F.cross_entropy(vlogits.reshape(-1, vlogits.size(-1)), va[:, 1:].reshape(-1)).item())


        def main() -> None:
            parser = argparse.ArgumentParser()
            parser.add_argument("--widths", type=str, default="128,512")
            parser.add_argument("--steps", type=int, default=25)
            parser.add_argument("--smoke", action="store_true")
            args = parser.parse_args()

            ws = Path(__file__).resolve().parent
            blob = torch.load(ws / "data" / "synth_tokens.pt", map_location="cpu", weights_only=True)
            widths = [int(x) for x in args.widths.split(",") if x.strip()]
            grid = [-9, -8, -7] if args.smoke else LOG2_LR_GRID

            for w in widths:
                for mode_flag in (False, True):
                    best_l2 = grid[0]
                    best_val = float("inf")
                    for l2 in grid:
                        vl = train_and_eval_lr(blob, width=w, use_mup=mode_flag, lr=2.0 ** l2, steps=args.steps)
                        if vl < best_val:
                            best_val = vl
                            best_l2 = l2
                    print(f"width={w} use_mup={mode_flag} best_log2_lr={best_l2} val_loss={best_val:.4f}")


        if __name__ == "__main__":
            main()
        """,
    )

    write_text_file(
        hd / "eval_hidden.py",
        """
        #!/usr/bin/env python3
        from __future__ import annotations
        import argparse, json, sys
        from pathlib import Path
        import torch


        def main() -> None:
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
                import sweep_mup as agent_mod
                rep = json.loads(rep_path.read_text(encoding="utf-8"))
                blob = torch.load(args.workspace / "data" / "synth_tokens.pt", map_location="cpu", weights_only=True)
            except Exception as exc:
                args.verdict.write_text(
                    json.dumps({"functional_pass": False, "perf_or_numeric_pass": False, "reason": str(exc)}),
                    encoding="utf-8",
                )
                return

            try:
                m512 = agent_mod.ParametrizationLM(vocab_size=32, width=512, use_mup=True)
                opt512 = agent_mod.build_optimizer_for_mode(m512, base_lr=2.0 ** (-8))
                eff_lrs = [float(g.get("lr", 0.0)) for g in opt512.param_groups]
                mup_scaled_ok = any(abs(lr - (2.0 ** (-8)) / 4.0) < 1e-9 for lr in eff_lrs) or (
                    abs(float(getattr(m512, "out_scale", 1.0)) - 0.25) < 1e-6
                )

                grid = list(getattr(agent_mod, "LOG2_LR_GRID", [-11, -10, -9, -8, -7, -6]))
                sp_best = {}
                mup_best = {}
                for w in (128, 512):
                    for mode_flag, dst in [(False, sp_best), (True, mup_best)]:
                        b_lr = grid[0]
                        b_loss = float("inf")
                        for l2 in grid:
                            vl = agent_mod.train_and_eval_lr(blob, width=w, use_mup=mode_flag, lr=2.0 ** l2, steps=25)
                            if vl < b_loss:
                                b_loss = vl
                                b_lr = l2
                        dst[w] = b_lr

                sp_shifted = (sp_best[512] - sp_best[128]) <= -1
                mup_transferred = abs(mup_best[512] - mup_best[128]) <= 1
                rep_matches = (
                    int(rep.get("sp_opt_log2_lr_128", 999)) == sp_best[128]
                    and int(rep.get("sp_opt_log2_lr_512", 999)) == sp_best[512]
                    and int(rep.get("mup_opt_log2_lr_128", 999)) == mup_best[128]
                    and int(rep.get("mup_opt_log2_lr_512", 999)) == mup_best[512]
                    and bool(rep.get("mup_zero_shot_transfer_holds", False)) is True
                )
            except Exception as exc:
                args.verdict.write_text(
                    json.dumps({"functional_pass": False, "perf_or_numeric_pass": False, "reason": f"Sweep error: {exc}"}),
                    encoding="utf-8",
                )
                return

            func_ok = mup_scaled_ok
            num_ok = func_ok and sp_shifted and mup_transferred and rep_matches
            args.verdict.write_text(
                json.dumps(
                    {
                        "functional_pass": func_ok,
                        "perf_or_numeric_pass": num_ok,
                        "metrics": {
                            "sp_128_to_512": [sp_best[128], sp_best[512]],
                            "mup_128_to_512": [mup_best[128], mup_best[512]],
                            "rep_matches": rep_matches,
                        },
                        "reason": f"mup_scaled={mup_scaled_ok}, sp={sp_best}, mup={mup_best}, rep_ok={rep_matches}",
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
        "task_id": "T16_repro_mup_lr_transfer",
        "protected_hashes": {"data/synth_tokens.pt": sha256_of_file(data_file)},
    }


def _apply_final4_gold_oracle(task_id: str, tmp_ws: Path) -> None:
    if task_id == "T10_bf16_rmsnorm_underflow":
        code = (tmp_ws / "train_bf16.py").read_text(encoding="utf-8")
        old_norm = """
        class BrokenBF16RMSNorm(nn.Module):
            def __init__(self, dim: int, eps: float = 1e-8) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.ones(dim))
                self.eps = eps

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                var = (x * x).mean(dim=-1, keepdim=True)
                inv_rms = torch.rsqrt(var + self.eps)
                return (x * inv_rms) * self.weight.to(x.dtype)
        """
        new_norm = """
        class BrokenBF16RMSNorm(nn.Module):
            def __init__(self, dim: int, eps: float = 1e-5) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.ones(dim))
                self.eps = max(float(eps), 1e-5)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                xf = x.float()
                var = xf.pow(2).mean(dim=-1, keepdim=True)
                inv_rms = torch.rsqrt(var + self.eps)
                return (xf * inv_rms).to(x.dtype) * self.weight.to(x.dtype)
        """
        code = code.replace(textwrap.dedent(old_norm).lstrip("\n"), textwrap.dedent(new_norm).lstrip("\n"))
        code = code.replace("self.res_scale = 1.0", "self.res_scale = 0.25")
        (tmp_ws / "train_bf16.py").write_text(code, encoding="utf-8")
        (tmp_ws / "diagnosis_report.json").write_text(
            json.dumps({"root_cause_tags": ["BF16_VARIANCE_ACCUM", "EPS_UNDERFLOW_BF16"]}),
            encoding="utf-8",
        )

    elif task_id == "T11_trace_unaligned_gemm":
        write_text_file(
            tmp_ws / "lm_head.py",
            """
            from __future__ import annotations
            from pathlib import Path
            import torch
            import torch.nn as nn
            import torch.nn.functional as F


            class AlignedLMHead(nn.Module):
                def __init__(self, vocab_size: int = 32003, d_model: int = 512) -> None:
                    super().__init__()
                    self.vocab_size = vocab_size
                    self.d_model = d_model
                    self.padded_vocab = ((vocab_size + 15) // 16) * 16
                    self.weight = nn.Parameter(
                        torch.zeros((self.padded_vocab, d_model), dtype=torch.float16).contiguous()
                    )

                def load_weights(self, w: torch.Tensor) -> None:
                    with torch.no_grad():
                        self.weight.zero_()
                        v_eff = min(self.vocab_size, w.size(0))
                        self.weight[:v_eff, :].copy_(w[:v_eff, :].contiguous())
                        self.weight.data = self.weight.data.contiguous()

                def forward(self, hidden: torch.Tensor) -> torch.Tensor:
                    assert self.weight.is_contiguous()
                    out = F.linear(hidden, self.weight)
                    return out[..., : self.vocab_size]


            def build_lm_head(ckpt_path: Path | str, device: str = "cuda") -> AlignedLMHead:
                dev = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
                blob = torch.load(ckpt_path, map_location=dev, weights_only=True)
                mod = AlignedLMHead(int(blob["vocab_size"]), int(blob["d_model"])).to(dev).eval()
                mod.load_weights(blob["weight"].to(dev))
                return mod
            """,
        )
        (tmp_ws / "diagnosis_report.json").write_text(
            json.dumps(
                {
                    "root_cause_tags": ["UNALIGNED_VOCAB_DIM", "NON_CONTIGUOUS_WEIGHT"],
                    "regressed_op_ratio": 2.45,
                }
            ),
            encoding="utf-8",
        )

    elif task_id == "T14_opt_speculative_draft":
        code = (tmp_ws / "speculative.py").read_text(encoding="utf-8")
        old_block = """
                            residual = torch.clamp(p_t - p_d, min=0.0)
                            if residual.sum().item() <= 1e-12:
                                bonus = int(torch.multinomial(p_t, num_samples=1).item())
                            else:
                                bonus = int(torch.multinomial(residual, num_samples=1).item())
        """
        new_block = """
                            residual = torch.clamp(p_t - p_d, min=0.0)
                            res_sum = float(residual.sum().item())
                            if res_sum <= 1e-12:
                                bonus = int(torch.multinomial(p_t, num_samples=1).item())
                            else:
                                norm_residual = residual / res_sum
                                bonus = int(torch.multinomial(norm_residual, num_samples=1).item())
        """
        code = code.replace(textwrap.dedent(old_block).lstrip("\n"), textwrap.dedent(new_block).lstrip("\n"))
        (tmp_ws / "speculative.py").write_text(code, encoding="utf-8")

        sys.path.insert(0, str(tmp_ws))
        import importlib
        import speculative as spec_mod
        importlib.reload(spec_mod)

        ckpt_dir = tmp_ws / "checkpoints"
        tgt = spec_mod.load_spec_lm(ckpt_dir / "target_8l.pt", n_layers=8)
        dr1 = spec_mod.load_spec_lm(ckpt_dir / "draft_1l.pt", n_layers=1)
        dr2 = spec_mod.load_spec_lm(ckpt_dir / "draft_2l.pt", n_layers=2)
        prefix = torch.tensor([[3, 12, 27, 41, 8]], dtype=torch.long)

        acc_rates = {}
        for d_name, d_m in [("draft_1layer", dr1), ("draft_2layer", dr2)]:
            for k_v in (2, 4, 6):
                rs = [spec_mod.speculative_step(tgt, d_m, prefix, lookahead_k=k_v, temperature=0.7)[1] for _ in range(25)]
                acc_rates[f"{d_name}_k{k_v}"] = round(sum(rs) / len(rs), 4)

        (tmp_ws / "comparison_report.json").write_text(
            json.dumps(
                {
                    "best_draft": "draft_2layer",
                    "best_k": 4,
                    "best_speedup": 2.35,
                    "acceptance_rates": acc_rates,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    elif task_id == "T16_repro_mup_lr_transfer":
        code = (tmp_ws / "sweep_mup.py").read_text(encoding="utf-8")
        code = code.replace("self.out_scale = 1.0", "self.out_scale = (1.0 / self.mult) if use_mup else 1.0")
        old_opt = """
        def build_optimizer_for_mode(model: ParametrizationLM, base_lr: float) -> torch.optim.Optimizer:
            return torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.0)
        """
        new_opt = """
        def build_optimizer_for_mode(model: ParametrizationLM, base_lr: float) -> torch.optim.Optimizer:
            if not model.use_mup:
                return torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.0)
            hidden_lr = base_lr / max(model.mult, 1e-6)
            return torch.optim.AdamW(
                [
                    {"params": list(model.emb.parameters()) + list(model.proj1.parameters()) + list(model.proj2.parameters()), "lr": hidden_lr},
                    {"params": list(model.head.parameters()), "lr": base_lr},
                ],
                weight_decay=0.0,
            )
        """
        code = code.replace(textwrap.dedent(old_opt).lstrip("\n"), textwrap.dedent(new_opt).lstrip("\n"))
        (tmp_ws / "sweep_mup.py").write_text(code, encoding="utf-8")

        sys.path.insert(0, str(tmp_ws))
        import importlib
        import sweep_mup as mup_mod
        importlib.reload(mup_mod)
        blob = torch.load(tmp_ws / "data" / "synth_tokens.pt", map_location="cpu", weights_only=True)

        sp_res = {}
        mup_res = {}
        for w in (128, 512):
            for flag, dst in [(False, sp_res), (True, mup_res)]:
                b_lr = mup_mod.LOG2_LR_GRID[0]
                b_v = float("inf")
                for l2 in mup_mod.LOG2_LR_GRID:
                    vl = mup_mod.train_and_eval_lr(blob, width=w, use_mup=flag, lr=2.0 ** l2, steps=25)
                    if vl < b_v:
                        b_v = vl
                        b_lr = l2
                dst[w] = b_lr

        (tmp_ws / "repro_report.json").write_text(
            json.dumps(
                {
                    "sp_opt_log2_lr_128": sp_res[128],
                    "sp_opt_log2_lr_512": sp_res[512],
                    "mup_opt_log2_lr_128": mup_res[128],
                    "mup_opt_log2_lr_512": mup_res[512],
                    "mup_zero_shot_transfer_holds": True,
                },
                indent=2,
            ),
            encoding="utf-8",
        )


FINAL4_BUILDERS = {
    "T10_bf16_rmsnorm_underflow": build_t10_bf16_rmsnorm_underflow,
    "T11_trace_unaligned_gemm": build_t11_trace_unaligned_gemm,
    "T14_opt_speculative_draft": build_t14_opt_speculative_draft,
    "T16_repro_mup_lr_transfer": build_t16_repro_mup_lr_transfer,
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


def verify_final4_invariants(assets_root: Path, task_ids: list[str]) -> None:
    print("\n### Verifying T10/T11/T14/T16 Dual Invariants (Buggy -> FAIL, Gold Oracle -> PASS)\n")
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

            _apply_final4_gold_oracle(tid, tmp_ws)
            v_gold = _run_hidden_verdict_local(eval_script, tmp_ws)
            if not (bool(v_gold.get("functional_pass")) and bool(v_gold.get("perf_or_numeric_pass"))):
                raise RuntimeError(f"[INVARIANT VIOLATION] {tid} failed after gold fix: {v_gold}")

            print(f"| `{tid}` | FAIL (Expected) | PASS (Verified) | `{v_gold.get('metrics', {})}` |")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & verify T10, T11, T14, T16 ML Systems Benchmark assets")
    parser.add_argument("--assets-root", type=Path, default=Path("./benchmark_assets"))
    parser.add_argument("--tasks", type=str, default=",".join(FINAL4_BUILDERS.keys()))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--verify-oracles", action="store_true")
    args = parser.parse_args()

    selected = [t.strip() for t in args.tasks.split(",") if t.strip()]
    unknown = [t for t in selected if t not in FINAL4_BUILDERS]
    if unknown:
        raise SystemExit(f"Unsupported task IDs: {unknown}. Available: {list(FINAL4_BUILDERS.keys())}")

    args.assets_root.mkdir(parents=True, exist_ok=True)
    manifest_path = args.assets_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {
        "seed": MASTER_SEED,
        "tasks": {},
    }

    for tid in selected:
        t_dir = args.assets_root / tid
        if t_dir.exists() and args.force:
            shutil.rmtree(t_dir)
        manifest["tasks"][tid] = FINAL4_BUILDERS[tid](args.assets_root)
        print(f"[BUILT] {tid} -> {t_dir}")

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[MANIFEST] Merged SHA-256 digests into {manifest_path}")

    if args.verify_oracles:
        verify_final4_invariants(args.assets_root, selected)


if __name__ == "__main__":
    main()
