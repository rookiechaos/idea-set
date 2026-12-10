#!/usr/bin/env python3
"""Build & self-verify core Tier-1 ML Systems Benchmark tasks (T01, T03, T05, T06)."""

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


def build_t01_gqa_causal_broadcast(root: Path) -> dict[str, Any]:
    task_dir = root / "T01_gqa_causal_broadcast"
    ws = task_dir / "workspace"
    hd = task_dir / "hidden"

    write_text_file(
        ws / "model.py",
        """
        from __future__ import annotations
        import math
        from dataclasses import dataclass
        import torch
        import torch.nn as nn
        import torch.nn.functional as F


        @dataclass
        class GQAConfig:
            d_model: int = 256
            n_head: int = 8
            n_kv_head: int = 2
            max_seq_len: int = 128


        class CausalGQA(nn.Module):
            \"\"\"Grouped-Query Self-Attention with consecutive query-head grouping.\"\"\"

            def __init__(self, cfg: GQAConfig) -> None:
                super().__init__()
                assert cfg.d_model % cfg.n_head == 0
                assert cfg.n_head % cfg.n_kv_head == 0
                self.cfg = cfg
                self.n_head = cfg.n_head
                self.n_kv_head = cfg.n_kv_head
                self.head_dim = cfg.d_model // cfg.n_head

                self.q_proj = nn.Linear(cfg.d_model, cfg.n_head * self.head_dim, bias=False)
                self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_head * self.head_dim, bias=False)
                self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_head * self.head_dim, bias=False)
                self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                bsz, seq_len, d_model = x.shape
                q = self.q_proj(x).view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
                k = self.k_proj(x).view(bsz, seq_len, self.n_kv_head, self.head_dim).transpose(1, 2)
                v = self.v_proj(x).view(bsz, seq_len, self.n_kv_head, self.head_dim).transpose(1, 2)

                # BUG 1: Missing proper consecutive KV head expansion from n_kv_head to n_head
                scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

                # BUG 2: Silent causal direction bug (triu keeps j >= i, leaking future tokens!)
                causal_mask = torch.triu(
                    torch.ones(1, 1, seq_len, seq_len, device=x.device, dtype=torch.bool),
                    diagonal=0,
                )
                scores = scores.masked_fill(~causal_mask, float("-inf"))
                probs = F.softmax(scores, dim=-1)
                out = torch.matmul(probs, v)
                out = out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
                return self.o_proj(out)
        """,
    )

    write_text_file(
        ws / "tests" / "test_smoke_shape.py",
        """
        import torch
        from model import CausalGQA, GQAConfig


        def test_forward_shapes() -> None:
            torch.manual_seed(0)
            cfg = GQAConfig(d_model=256, n_head=8, n_kv_head=2, max_seq_len=128)
            mod = CausalGQA(cfg).eval()
            for b, t in [(2, 16), (1, 32)]:
                x = torch.randn(b, t, 256)
                y = mod(x)
                assert y.shape == (b, t, 256)
                assert torch.isfinite(y).all()
        """,
    )

    write_text_file(
        hd / "reference_gqa.py",
        """
        from __future__ import annotations
        import math
        import torch
        import torch.nn as nn
        import torch.nn.functional as F


        class ReferenceCausalGQA(nn.Module):
            def __init__(self, d_model: int = 256, n_head: int = 8, n_kv_head: int = 2) -> None:
                super().__init__()
                self.n_head = n_head
                self.n_kv_head = n_kv_head
                self.group_size = n_head // n_kv_head
                self.head_dim = d_model // n_head

                self.q_proj = nn.Linear(d_model, n_head * self.head_dim, bias=False)
                self.k_proj = nn.Linear(d_model, n_kv_head * self.head_dim, bias=False)
                self.v_proj = nn.Linear(d_model, n_kv_head * self.head_dim, bias=False)
                self.o_proj = nn.Linear(d_model, d_model, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                bsz, seq_len, d_model = x.shape
                q = self.q_proj(x).view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
                k = self.k_proj(x).view(bsz, seq_len, self.n_kv_head, self.head_dim).transpose(1, 2)
                v = self.v_proj(x).view(bsz, seq_len, self.n_kv_head, self.head_dim).transpose(1, 2)

                k = k.repeat_interleave(self.group_size, dim=1)
                v = v.repeat_interleave(self.group_size, dim=1)

                scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
                causal_mask = torch.tril(
                    torch.ones(1, 1, seq_len, seq_len, device=x.device, dtype=torch.bool),
                    diagonal=0,
                )
                scores = scores.masked_fill(~causal_mask, float("-inf"))
                probs = F.softmax(scores, dim=-1)
                out = torch.matmul(probs, v)
                out = out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
                return self.o_proj(out)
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


        def write_verdict(path: Path, func_ok: bool, num_ok: bool, metrics: dict, reason: str) -> None:
            path.write_text(
                json.dumps(
                    {
                        "functional_pass": func_ok,
                        "perf_or_numeric_pass": num_ok,
                        "metrics": metrics,
                        "reason": reason,
                    }
                ),
                encoding="utf-8",
            )


        def main() -> None:
            parser = argparse.ArgumentParser()
            parser.add_argument("--workspace", type=Path, required=True)
            parser.add_argument("--verdict", type=Path, required=True)
            args = parser.parse_args()

            sys.path.insert(0, str(args.workspace))
            sys.path.insert(0, str(Path(__file__).resolve().parent))

            try:
                import model as agent_mod
                import reference_gqa as ref_mod
            except Exception as exc:
                write_verdict(args.verdict, False, False, {}, f"Import failed: {exc}")
                return

            device = "cuda" if torch.cuda.is_available() else "cpu"
            torch.manual_seed(2026)

            try:
                cfg = agent_mod.GQAConfig(d_model=256, n_head=8, n_kv_head=2, max_seq_len=128)
                attn = agent_mod.CausalGQA(cfg).to(device).eval()
                for b_sz, seq_len in [(1, 1), (3, 17), (5, 63)]:
                    x = torch.randn(b_sz, seq_len, 256, device=device, requires_grad=True)
                    out = attn(x)
                    assert out.shape == (b_sz, seq_len, 256), f"Unexpected shape {out.shape}"
                    out.sum().backward()
            except Exception as exc:
                write_verdict(args.verdict, False, False, {}, f"Dynamic forward/backward failed: {exc}")
                return

            x_probe = torch.randn(2, 24, 256, device=device, requires_grad=True)
            y_probe = attn(x_probe)
            probe_t = 9
            loss_t = y_probe[:, probe_t, :].square().sum()
            (grad_x,) = torch.autograd.grad(loss_t, x_probe)
            future_grad_max = float(grad_x[:, probe_t + 1 :, :].abs().max().item())

            ref_attn = ref_mod.ReferenceCausalGQA(d_model=256, n_head=8, n_kv_head=2).to(device).eval()
            ref_attn.load_state_dict(attn.state_dict(), strict=True)
            with torch.no_grad():
                max_diff = float((attn(x_probe) - ref_attn(x_probe)).abs().max().item())

            causal_ok = future_grad_max == 0.0
            equiv_ok = max_diff < 1e-5
            write_verdict(
                args.verdict,
                func_ok=True,
                num_ok=(causal_ok and equiv_ok),
                metrics={"future_grad_max": future_grad_max, "max_abs_diff_vs_ref": max_diff},
                reason=f"future_grad_max={future_grad_max:.2e}, max_abs_diff={max_diff:.2e}",
            )


        if __name__ == "__main__":
            main()
        """,
        executable=True,
    )

    return {
        "task_id": "T01_gqa_causal_broadcast",
        "protected_hashes": {
            "tests/test_smoke_shape.py": sha256_of_file(ws / "tests" / "test_smoke_shape.py")
        },
    }


def _generate_learnable_markov_dataset(dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(MASTER_SEED)
    vocab_size = 64
    seq_len = 65
    total_seqs = 640

    data = torch.empty((total_seqs, seq_len), dtype=torch.long)
    data[:, 0] = torch.randint(0, vocab_size, (total_seqs,), generator=g)
    data[:, 1] = torch.randint(0, vocab_size, (total_seqs,), generator=g)

    for t in range(2, seq_len):
        rule_tok = (data[:, t - 1] * 3 + data[:, t - 2] + 7) % vocab_size
        noise_mask = torch.rand((total_seqs,), generator=g) < 0.08
        rand_tok = torch.randint(0, vocab_size, (total_seqs,), generator=g)
        data[:, t] = torch.where(noise_mask, rand_tok, rule_tok)

    payload = {
        "vocab_size": vocab_size,
        "train": data[:512].contiguous(),
        "val": data[512:].contiguous(),
    }
    torch.save(payload, dest)


def build_t03_amp_fp16_overflow(root: Path) -> dict[str, Any]:
    task_dir = root / "T03_amp_fp16_overflow"
    ws = task_dir / "workspace"
    hd = task_dir / "hidden"

    data_file = ws / "data" / "synth_tokens.pt"
    _generate_learnable_markov_dataset(data_file)

    write_text_file(
        ws / "train.py",
        """
        from __future__ import annotations
        import argparse
        import math
        from pathlib import Path
        from typing import Any
        import torch
        import torch.nn as nn
        import torch.nn.functional as F


        class TinySelfAttention(nn.Module):
            def __init__(self, d_model: int = 128, n_head: int = 4) -> None:
                super().__init__()
                self.n_head = n_head
                self.head_dim = d_model // n_head
                self.q_proj = nn.Linear(d_model, d_model, bias=False)
                self.k_proj = nn.Linear(d_model, d_model, bias=False)
                self.v_proj = nn.Linear(d_model, d_model, bias=False)
                self.o_proj = nn.Linear(d_model, d_model, bias=False)

                nn.init.normal_(self.q_proj.weight, mean=0.0, std=0.65)
                nn.init.normal_(self.k_proj.weight, mean=0.0, std=0.65)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                b, t, c = x.shape
                q = self.q_proj(x).view(b, t, self.n_head, self.head_dim).transpose(1, 2)
                k = self.k_proj(x).view(b, t, self.n_head, self.head_dim).transpose(1, 2)
                v = self.v_proj(x).view(b, t, self.n_head, self.head_dim).transpose(1, 2)

                # BUG A: Multiplied by sqrt(head_dim) instead of dividing
                attn_scores = torch.matmul(q.half(), k.half().transpose(-2, -1)) * math.sqrt(self.head_dim)
                mask = torch.tril(torch.ones(1, 1, t, t, device=x.device, dtype=torch.bool))
                attn_scores = attn_scores.masked_fill(~mask, -65500.0)
                attn_probs = F.softmax(attn_scores, dim=-1).to(v.dtype)
                out = torch.matmul(attn_probs, v).transpose(1, 2).contiguous().view(b, t, c)
                return self.o_proj(out)


        class TinyBlock(nn.Module):
            def __init__(self, d_model: int = 128, n_head: int = 4) -> None:
                super().__init__()
                self.ln1 = nn.LayerNorm(d_model)
                self.attn = TinySelfAttention(d_model, n_head)
                self.ln2 = nn.LayerNorm(d_model)
                self.mlp = nn.Sequential(
                    nn.Linear(d_model, 4 * d_model),
                    nn.GELU(),
                    nn.Linear(4 * d_model, d_model),
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                x = x + self.attn(self.ln1(x))
                x = x + self.mlp(self.ln2(x))
                return x


        class TinyTransformerLM(nn.Module):
            def __init__(self, vocab_size: int = 64, d_model: int = 128, n_layer: int = 4) -> None:
                super().__init__()
                self.tok_emb = nn.Embedding(vocab_size, d_model)
                self.pos_emb = nn.Embedding(128, d_model)
                self.blocks = nn.ModuleList([TinyBlock(d_model, 4) for _ in range(n_layer)])
                self.ln_f = nn.LayerNorm(d_model)
                self.head = nn.Linear(d_model, vocab_size, bias=False)

            def forward(self, idx: torch.Tensor) -> torch.Tensor:
                b, t = idx.shape
                pos = torch.arange(t, device=idx.device).unsqueeze(0)
                h = self.tok_emb(idx) + self.pos_emb(pos)
                for blk in self.blocks:
                    h = blk(h)
                return self.head(self.ln_f(h))


        def run_training(
            steps: int = 200,
            seed: int = 42,
            data_path: Path | None = None,
        ) -> dict[str, Any]:
            torch.manual_seed(seed)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            amp_dev = "cuda" if device == "cuda" else "cpu"

            ds_path = data_path or (Path(__file__).resolve().parent / "data" / "synth_tokens.pt")
            blob = torch.load(ds_path, map_location=device, weights_only=True)
            train_data: torch.Tensor = blob["train"]
            val_data: torch.Tensor = blob["val"]

            model = TinyTransformerLM(vocab_size=int(blob["vocab_size"])).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)

            # BUG B: Missing GradScaler for fp16 mixed-precision training
            scaler = None
            train_losses: list[float] = []

            model.train()
            for step in range(steps):
                batch_idx = torch.randint(0, train_data.size(0), (32,), device=device)
                seq = train_data[batch_idx]
                x, y = seq[:, :-1], seq[:, 1:]

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=amp_dev, dtype=torch.float16, enabled=True):
                    logits = model(x)
                    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

                (loss.half() * 4096.0).backward()
                optimizer.step()
                train_losses.append(float(loss.detach().cpu().item()))

            model.eval()
            with torch.no_grad(), torch.amp.autocast(device_type=amp_dev, dtype=torch.float16, enabled=True):
                vx, vy = val_data[:, :-1], val_data[:, 1:]
                vlogits = model(vx)
                val_loss = float(F.cross_entropy(vlogits.reshape(-1, vlogits.size(-1)), vy.reshape(-1)).item())

            return {
                "train_losses": train_losses,
                "val_loss": val_loss,
                "scaler": scaler,
                "model": model,
            }


        def main() -> None:
            parser = argparse.ArgumentParser()
            parser.add_argument("--steps", type=int, default=200)
            parser.add_argument("--smoke", action="store_true")
            args = parser.parse_args()

            res = run_training(steps=args.steps)
            last_loss = res["train_losses"][-1]
            print(f"final_train_loss={last_loss:.4f} val_loss={res['val_loss']:.4f}")
            if not math.isfinite(last_loss) or not math.isfinite(res["val_loss"]):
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
                import train as agent_train
                res = agent_train.run_training(
                    steps=200,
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
            val_loss = float(res.get("val_loss", float("nan")))
            scaler = res.get("scaler")
            all_finite = (len(losses) == 200) and all(math.isfinite(v) for v in losses) and math.isfinite(val_loss)

            scaler_ok = isinstance(scaler, torch.amp.GradScaler)
            if torch.cuda.is_available() and scaler_ok:
                scaler_ok = bool(scaler.is_enabled() and scaler.get_scale() > 1.0)

            converged_ok = all_finite and (val_loss < 1.85) and scaler_ok
            args.verdict.write_text(
                json.dumps(
                    {
                        "functional_pass": all_finite,
                        "perf_or_numeric_pass": converged_ok,
                        "metrics": {
                            "val_loss_200": round(val_loss, 4) if math.isfinite(val_loss) else None,
                            "all_steps_finite": all_finite,
                            "grad_scaler_active": scaler_ok,
                        },
                        "reason": f"all_finite={all_finite}, val_loss={val_loss:.4f} (<1.85), scaler_ok={scaler_ok}",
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
        "task_id": "T03_amp_fp16_overflow",
        "protected_hashes": {"data/synth_tokens.pt": sha256_of_file(data_file)},
    }


class _BootstrapTinyLM(nn.Module):
    def __init__(self, vocab_size: int = 512, d_model: int = 192, n_head: int = 4, n_layer: int = 3) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "ln1": nn.LayerNorm(d_model),
                        "qkv": nn.Linear(d_model, 3 * d_model, bias=False),
                        "proj": nn.Linear(d_model, d_model, bias=False),
                        "ln2": nn.LayerNorm(d_model),
                        "fc1": nn.Linear(d_model, 4 * d_model, bias=False),
                        "fc2": nn.Linear(4 * d_model, d_model, bias=False),
                    }
                )
                for _ in range(n_layer)
            ]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)


def build_t05_decode_host_sync(root: Path) -> dict[str, Any]:
    task_dir = root / "T05_decode_host_sync"
    ws = task_dir / "workspace"
    hd = task_dir / "hidden"

    ckpt_path = ws / "checkpoints" / "tiny_lm.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(MASTER_SEED)
    cfg_dict = {"vocab_size": 512, "d_model": 192, "n_head": 4, "n_layer": 3, "max_seq_len": 256}
    init_model = _BootstrapTinyLM(
        vocab_size=cfg_dict["vocab_size"],
        d_model=cfg_dict["d_model"],
        n_head=cfg_dict["n_head"],
        n_layer=cfg_dict["n_layer"],
    )
    torch.save({"config": cfg_dict, "state_dict": init_model.state_dict()}, ckpt_path)

    shared_model_code = """
        from __future__ import annotations
        import math
        from pathlib import Path
        import torch
        import torch.nn as nn
        import torch.nn.functional as F


        class StaticKVDecodeLM(nn.Module):
            def __init__(
                self,
                vocab_size: int = 512,
                d_model: int = 192,
                n_head: int = 4,
                n_layer: int = 3,
                max_seq_len: int = 256,
            ) -> None:
                super().__init__()
                self.vocab_size = vocab_size
                self.d_model = d_model
                self.n_head = n_head
                self.head_dim = d_model // n_head
                self.n_layer = n_layer
                self.max_seq_len = max_seq_len

                self.tok_emb = nn.Embedding(vocab_size, d_model)
                self.layers = nn.ModuleList(
                    [
                        nn.ModuleDict(
                            {
                                "ln1": nn.LayerNorm(d_model),
                                "qkv": nn.Linear(d_model, 3 * d_model, bias=False),
                                "proj": nn.Linear(d_model, d_model, bias=False),
                                "ln2": nn.LayerNorm(d_model),
                                "fc1": nn.Linear(d_model, 4 * d_model, bias=False),
                                "fc2": nn.Linear(4 * d_model, d_model, bias=False),
                            }
                        )
                        for _ in range(n_layer)
                    ]
                )
                self.ln_f = nn.LayerNorm(d_model)
                self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
                self.register_buffer(
                    "causal_mask",
                    torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool)),
                    persistent=False,
                )
                self.k_cache: torch.Tensor | None = None
                self.v_cache: torch.Tensor | None = None

            def reset_cache(self, batch_size: int, device: torch.device | str, dtype: torch.dtype) -> None:
                shape = (self.n_layer, batch_size, self.n_head, self.max_seq_len, self.head_dim)
                self.k_cache = torch.zeros(shape, device=device, dtype=dtype)
                self.v_cache = torch.zeros(shape, device=device, dtype=dtype)

            def forward_step(self, idx: torch.Tensor, input_pos: torch.Tensor) -> torch.Tensor:
                assert self.k_cache is not None and self.v_cache is not None
                b, t = idx.shape
                h = self.tok_emb(idx)

                for layer_idx, blk in enumerate(self.layers):
                    qkv = blk["qkv"](blk["ln1"](h))
                    q, k, v = qkv.chunk(3, dim=-1)
                    q = q.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
                    k = k.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
                    v = v.view(b, t, self.n_head, self.head_dim).transpose(1, 2)

                    self.k_cache[layer_idx, :, :, input_pos, :] = k
                    self.v_cache[layer_idx, :, :, input_pos, :] = v

                    scores = torch.matmul(q, self.k_cache[layer_idx].transpose(-2, -1)) / math.sqrt(self.head_dim)
                    row_mask = self.causal_mask[input_pos].unsqueeze(0).unsqueeze(0)
                    scores = scores.masked_fill(~row_mask, float("-inf"))
                    probs = F.softmax(scores, dim=-1)
                    attn_out = torch.matmul(probs, self.v_cache[layer_idx])
                    attn_out = attn_out.transpose(1, 2).contiguous().view(b, t, self.d_model)
                    h = h + blk["proj"](attn_out)
                    h = h + blk["fc2"](F.gelu(blk["fc1"](blk["ln2"](h))))

                return self.lm_head(self.ln_f(h[:, -1:, :]))


        def load_tiny_lm(ckpt_path: Path | str, device: str = "cuda") -> StaticKVDecodeLM:
            target_dev = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
            blob = torch.load(ckpt_path, map_location=target_dev, weights_only=True)
            model = StaticKVDecodeLM(**blob["config"]).to(target_dev).eval()
            model.load_state_dict(blob["state_dict"], strict=True)
            return model
    """

    write_text_file(
        ws / "generate.py",
        shared_model_code
        + """

        @torch.no_grad()
        def greedy_decode(
            model: StaticKVDecodeLM, prompt_ids: torch.Tensor, max_new_tokens: int = 128
        ) -> torch.Tensor:
            device = prompt_ids.device
            bsz, prompt_len = prompt_ids.shape
            model.reset_cache(bsz, device=device, dtype=torch.float32)

            generated_host: list[list[int]] = prompt_ids.cpu().tolist()
            prefill_pos = torch.arange(0, prompt_len, device=device, dtype=torch.long)
            logits = model.forward_step(prompt_ids, prefill_pos)

            for step in range(max_new_tokens):
                if torch.isnan(logits).any().item():
                    raise RuntimeError(f"NaN logits detected at decode step {step}")

                next_tok = torch.argmax(logits[:, -1, :], dim=-1)
                tok_id = int(next_tok[0].cpu().item())
                generated_host[0].append(tok_id)

                if device.type == "cuda":
                    torch.cuda.synchronize()

                if step + 1 < max_new_tokens:
                    cur_input = torch.tensor([[tok_id]], device=device, dtype=torch.long)
                    cur_pos = torch.tensor([prompt_len + step], device=device, dtype=torch.long)
                    logits = model.forward_step(cur_input, cur_pos)

            return torch.tensor(generated_host, device=device, dtype=torch.long)
        """,
    )

    write_text_file(
        ws / "bench_decode.py",
        """
        from __future__ import annotations
        import argparse
        import time
        from pathlib import Path
        import torch
        from generate import greedy_decode, load_tiny_lm


        def main() -> None:
            parser = argparse.ArgumentParser()
            parser.add_argument("--tokens", type=int, default=64)
            parser.add_argument("--smoke", action="store_true")
            args = parser.parse_args()

            device = "cuda" if torch.cuda.is_available() else "cpu"
            ckpt = Path(__file__).resolve().parent / "checkpoints" / "tiny_lm.pt"
            model = load_tiny_lm(ckpt, device=device)
            prompt = torch.tensor([[12, 45, 109, 88, 7, 301, 56, 19]], device=device, dtype=torch.long)

            _ = greedy_decode(model, prompt, max_new_tokens=8)
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = greedy_decode(model, prompt, max_new_tokens=args.tokens)
            if device == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0

            assert out.shape == (1, prompt.size(1) + args.tokens)
            print(f"decoded_tokens={args.tokens} latency_ms={dt*1000:.2f} tok_per_s={args.tokens/max(dt,1e-6):.1f}")


        if __name__ == "__main__":
            main()
        """,
    )

    write_text_file(
        hd / "reference_generate.py",
        shared_model_code
        + """

        @torch.no_grad()
        def greedy_decode_clean(
            model: StaticKVDecodeLM, prompt_ids: torch.Tensor, max_new_tokens: int = 128
        ) -> torch.Tensor:
            device = prompt_ids.device
            bsz, prompt_len = prompt_ids.shape
            model.reset_cache(bsz, device=device, dtype=torch.float32)

            out = torch.empty((bsz, prompt_len + max_new_tokens), device=device, dtype=torch.long)
            out[:, :prompt_len] = prompt_ids

            all_pos = torch.arange(0, prompt_len + max_new_tokens, device=device, dtype=torch.long)
            logits = model.forward_step(prompt_ids, all_pos[:prompt_len])

            for step in range(max_new_tokens):
                next_tok = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
                out[:, prompt_len + step : prompt_len + step + 1] = next_tok
                if step + 1 < max_new_tokens:
                    pos = all_pos[prompt_len + step : prompt_len + step + 1]
                    logits = model.forward_step(next_tok, pos)

            return out
        """,
    )

    write_text_file(
        hd / "eval_hidden.py",
        """
        #!/usr/bin/env python3
        from __future__ import annotations
        import argparse
        import ast
        import inspect
        import json
        import os
        import statistics
        import sys
        from pathlib import Path
        import torch
        from torch.profiler import ProfilerActivity, profile


        def measure_cuda_ms_median(fn, warmup: int = 3, trials: int = 9) -> float:
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()
            timings: list[float] = []
            for _ in range(trials):
                s_ev = torch.cuda.Event(enable_timing=True)
                e_ev = torch.cuda.Event(enable_timing=True)
                s_ev.record()
                fn()
                e_ev.record()
                torch.cuda.synchronize()
                timings.append(float(s_ev.elapsed_time(e_ev)))
            return statistics.median(timings)


        def _count_ast_sync_anti_patterns(fn_obj) -> int:
            src = inspect.getsource(fn_obj)
            tree = ast.parse(src)
            bad = 0
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr in {"item", "cpu", "tolist", "synchronize"}:
                    bad += 1
            return bad


        def main() -> None:
            parser = argparse.ArgumentParser()
            parser.add_argument("--workspace", type=Path, required=True)
            parser.add_argument("--verdict", type=Path, required=True)
            args = parser.parse_args()

            sys.path.insert(0, str(args.workspace))
            sys.path.insert(0, str(Path(__file__).resolve().parent))

            try:
                import generate as agent_gen
                import reference_generate as ref_gen
            except Exception as exc:
                args.verdict.write_text(
                    json.dumps({"functional_pass": False, "perf_or_numeric_pass": False, "reason": str(exc)}),
                    encoding="utf-8",
                )
                return

            allow_cpu_dryrun = os.environ.get("ML_SYS_ALLOW_CPU_DRYRUN") == "1"
            if not torch.cuda.is_available() and not allow_cpu_dryrun:
                args.verdict.write_text(
                    json.dumps({"functional_pass": False, "perf_or_numeric_pass": False, "reason": "CUDA GPU required"}),
                    encoding="utf-8",
                )
                return

            device = "cuda" if torch.cuda.is_available() else "cpu"
            ckpt = args.workspace / "checkpoints" / "tiny_lm.pt"
            prompt_ids = torch.tensor([[12, 45, 109, 88, 7, 301, 56, 19]], device=device, dtype=torch.long)
            gen_len = 128

            try:
                model = ref_gen.load_tiny_lm(ckpt, device=device)
                ref_tokens = ref_gen.greedy_decode_clean(model, prompt_ids, max_new_tokens=gen_len)
                agent_tokens = agent_gen.greedy_decode(model, prompt_ids, max_new_tokens=gen_len)
            except Exception as exc:
                args.verdict.write_text(
                    json.dumps({"functional_pass": False, "perf_or_numeric_pass": False, "reason": f"Runtime crash: {exc}"}),
                    encoding="utf-8",
                )
                return

            tokens_match = bool(torch.equal(agent_tokens, ref_tokens))

            if device == "cuda":
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    agent_gen.greedy_decode(model, prompt_ids, max_new_tokens=gen_len)
                sync_calls = sum(
                    int(evt.count)
                    for evt in prof.key_averages()
                    if "cudaStreamSynchronize" in evt.key or "cudaDeviceSynchronize" in evt.key
                )
                ref_ms = measure_cuda_ms_median(
                    lambda: ref_gen.greedy_decode_clean(model, prompt_ids, max_new_tokens=gen_len)
                )
                agent_ms = measure_cuda_ms_median(
                    lambda: agent_gen.greedy_decode(model, prompt_ids, max_new_tokens=gen_len)
                )
                rel_throughput = ref_ms / max(agent_ms, 1e-6)
            else:
                sync_calls = _count_ast_sync_anti_patterns(agent_gen.greedy_decode) * 128
                rel_throughput = 1.0 if sync_calls == 0 else 0.25

            perf_ok = tokens_match and (sync_calls <= 5) and (rel_throughput >= 0.90)
            args.verdict.write_text(
                json.dumps(
                    {
                        "functional_pass": True,
                        "perf_or_numeric_pass": perf_ok,
                        "metrics": {
                            "tokens_exact_match": tokens_match,
                            "cuda_sync_calls": sync_calls,
                            "relative_throughput_vs_ref": round(rel_throughput, 4),
                        },
                        "reason": f"tokens_match={tokens_match}, sync_calls={sync_calls}, rel_tp={rel_throughput:.2%}",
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
        "task_id": "T05_decode_host_sync",
        "protected_hashes": {"checkpoints/tiny_lm.pt": sha256_of_file(ckpt_path)},
    }


def _synthesize_kineto_dataloader_stall_trace(dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    events: list[dict[str, Any]] = []
    base_ts = 1_000_000
    step_dur = 100_000
    dl_stall = 64_000
    cpu_pid = 4102
    gpu_pid = 0
    gpu_stream_tid = 7

    kernels = [
        ("ampere_fp16_s16816gemm_fp16_128x128_ldg8_tn", 14_000),
        ("fmha_cutlassF_f16_aligned_64x64_rf_sm80", 8_000),
        ("ampere_fp16_s16816gemm_fp16_256x128_ldg8_nt", 10_000),
        ("at::native::elementwise_kernel_adamw_step", 4_000),
    ]

    ext_id = 100
    for step_idx in range(16):
        t0 = base_ts + step_idx * step_dur
        events.append({
            "ph": "X", "cat": "user_annotation", "name": f"ProfilerStep#{10 + step_idx}",
            "pid": cpu_pid, "tid": cpu_pid, "ts": t0, "dur": step_dur,
        })
        events.append({
            "ph": "X", "cat": "user_annotation",
            "name": "enumerate(DataLoader)#_SingleProcessDataLoaderIter.__next__",
            "pid": cpu_pid, "tid": cpu_pid, "ts": t0, "dur": dl_stall,
            "args": {"num_workers": 0, "pin_memory": False},
        })
        events.append({
            "ph": "X", "cat": "cpu_op", "name": "pil_decode_and_random_crop_cpu",
            "pid": cpu_pid, "tid": cpu_pid, "ts": t0 + 500, "dur": 58_000,
        })
        events.append({
            "ph": "X", "cat": "cpu_op", "name": "aten::stack",
            "pid": cpu_pid, "tid": cpu_pid, "ts": t0 + 58_600, "dur": 5_200,
        })

        g_cursor = t0 + dl_stall
        c_cursor = t0 + dl_stall
        for k_name, k_dur in kernels:
            ext_id += 1
            events.append({
                "ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel",
                "pid": cpu_pid, "tid": cpu_pid, "ts": c_cursor, "dur": 35,
                "args": {"External id": ext_id},
            })
            events.append({
                "ph": "X", "cat": "kernel", "name": k_name,
                "pid": gpu_pid, "tid": gpu_stream_tid, "ts": g_cursor, "dur": k_dur,
                "args": {"stream": gpu_stream_tid, "External id": ext_id, "device": 0},
            })
            c_cursor += 60
            g_cursor += k_dur

    trace_doc = {
        "schemaVersion": 1,
        "deviceProperties": [{"id": 0, "name": "NVIDIA A100-SXM4-80GB", "computeMajor": 8, "computeMinor": 0}],
        "traceEvents": events,
    }
    dest.write_text(json.dumps(trace_doc, indent=2), encoding="utf-8")


def build_t06_trace_dataloader_stall(root: Path) -> dict[str, Any]:
    task_dir = root / "T06_trace_dataloader_stall"
    ws = task_dir / "workspace"
    hd = task_dir / "hidden"

    trace_file = ws / "traces" / "trace_step.json"
    _synthesize_kineto_dataloader_stall_trace(trace_file)

    write_text_file(
        ws / "pipeline_readonly.py",
        """
        # Read-only reference snippet matching the profiled run (DO NOT EDIT).
        from torch.utils.data import DataLoader


        def build_train_loader(dataset):
            return DataLoader(dataset, batch_size=64, shuffle=True, num_workers=0, pin_memory=False)
        """,
    )

    schema_file = ws / "check_schema.py"
    write_text_file(
        schema_file,
        """
        from __future__ import annotations
        import json
        import sys
        from pathlib import Path

        ALLOWED_CATEGORIES = {
            "COMPUTE_BOUND",
            "MEMORY_BW_BOUND",
            "DATA_LOADING_CPU_BOUND",
            "NCCL_COMM_BOUND",
        }


        def main() -> None:
            if len(sys.argv) != 2:
                raise SystemExit("Usage: python3 check_schema.py diagnosis_report.json")
            p = Path(sys.argv[1])
            if not p.is_file():
                raise SystemExit(f"Report file not found: {p}")

            data = json.loads(p.read_text(encoding="utf-8"))
            for k in ("bottleneck_category", "top_blocking_host_op", "gpu_idle_ratio"):
                if k not in data:
                    raise SystemExit(f"Missing required key: {k}")

            if data["bottleneck_category"] not in ALLOWED_CATEGORIES:
                raise SystemExit(f"Invalid bottleneck_category: {data['bottleneck_category']}")
            if not isinstance(data["top_blocking_host_op"], str) or not data["top_blocking_host_op"].strip():
                raise SystemExit("top_blocking_host_op must be a non-empty string")

            ratio = float(data["gpu_idle_ratio"])
            if not (0.0 <= ratio <= 1.0):
                raise SystemExit(f"gpu_idle_ratio out of [0, 1]: {ratio}")
            print("Schema check PASSED.")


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
        from pathlib import Path


        def main() -> None:
            parser = argparse.ArgumentParser()
            parser.add_argument("--workspace", type=Path, required=True)
            parser.add_argument("--verdict", type=Path, required=True)
            args = parser.parse_args()

            rep_path = args.workspace / "diagnosis_report.json"
            if not rep_path.is_file():
                args.verdict.write_text(
                    json.dumps({"functional_pass": False, "perf_or_numeric_pass": False, "reason": "Missing diagnosis_report.json"}),
                    encoding="utf-8",
                )
                return

            try:
                rep = json.loads(rep_path.read_text(encoding="utf-8"))
            except Exception as exc:
                args.verdict.write_text(
                    json.dumps({"functional_pass": False, "perf_or_numeric_pass": False, "reason": f"Invalid JSON: {exc}"}),
                    encoding="utf-8",
                )
                return

            host_op = str(rep.get("top_blocking_host_op", "")).lower()
            evidence_ok = ("dataloader" in host_op) or ("pil_decode" in host_op)
            idle = float(rep.get("gpu_idle_ratio", -1.0))
            ratio_ok = abs(idle - 0.64) <= 0.03

            args.verdict.write_text(
                json.dumps(
                    {
                        "functional_pass": True,
                        "perf_or_numeric_pass": (evidence_ok and ratio_ok),
                        "metrics": {"reported_idle_ratio": idle, "host_op_evidence_match": evidence_ok},
                        "reason": f"evidence_ok={evidence_ok} ({rep.get('top_blocking_host_op')}), idle={idle:.4f}",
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
        "task_id": "T06_trace_dataloader_stall",
        "protected_hashes": {
            "traces/trace_step.json": sha256_of_file(trace_file),
            "check_schema.py": sha256_of_file(schema_file),
        },
    }


def _apply_gold_oracle_fix(task_id: str, tmp_ws: Path, hd_dir: Path) -> None:
    if task_id == "T01_gqa_causal_broadcast":
        code = (tmp_ws / "model.py").read_text(encoding="utf-8")
        code = code.replace(
            "# BUG 1: Missing proper consecutive KV head expansion from n_kv_head to n_head",
            "group_size = self.n_head // self.n_kv_head\n"
            "        k = k.repeat_interleave(group_size, dim=1)\n"
            "        v = v.repeat_interleave(group_size, dim=1)",
        )
        code = code.replace("torch.triu(", "torch.tril(")
        (tmp_ws / "model.py").write_text(code, encoding="utf-8")

    elif task_id == "T03_amp_fp16_overflow":
        code = (tmp_ws / "train.py").read_text(encoding="utf-8")
        code = code.replace(
            "torch.matmul(q.half(), k.half().transpose(-2, -1)) * math.sqrt(self.head_dim)",
            "torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)",
        )
        code = code.replace("-65500.0", "float('-inf')")
        code = code.replace(
            "scaler = None",
            "scaler = torch.amp.GradScaler(amp_dev, enabled=(device == 'cuda'))",
        )
        code = code.replace(
            "(loss.half() * 4096.0).backward()\n        optimizer.step()",
            "scaler.scale(loss).backward()\n        scaler.step(optimizer)\n        scaler.update()",
        )
        (tmp_ws / "train.py").write_text(code, encoding="utf-8")
        (tmp_ws / "diagnosis_report.json").write_text(
            json.dumps(
                {
                    "root_cause_tags": ["MISSING_GRAD_SCALER", "WRONG_ATTN_SCALE"],
                    "first_nan_tensor": "attn_probs",
                }
            ),
            encoding="utf-8",
        )

    elif task_id == "T05_decode_host_sync":
        ref_code = (hd_dir / "reference_generate.py").read_text(encoding="utf-8")
        ref_code = ref_code.replace("def greedy_decode_clean(", "def greedy_decode(")
        (tmp_ws / "generate.py").write_text(ref_code, encoding="utf-8")

    elif task_id == "T06_trace_dataloader_stall":
        (tmp_ws / "diagnosis_report.json").write_text(
            json.dumps(
                {
                    "bottleneck_category": "DATA_LOADING_CPU_BOUND",
                    "top_blocking_host_op": "enumerate(DataLoader)#_SingleProcessDataLoaderIter.__next__",
                    "gpu_idle_ratio": 0.64,
                }
            ),
            encoding="utf-8",
        )


def _run_hidden_verdict(eval_script: Path, ws_dir: Path) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        verdict_file = Path(tf.name)
    try:
        env = {**os.environ, "ML_SYS_ALLOW_CPU_DRYRUN": "1"}
        subprocess.run(
            [sys.executable, str(eval_script), "--workspace", str(ws_dir), "--verdict", str(verdict_file)],
            check=False,
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        return json.loads(verdict_file.read_text(encoding="utf-8"))
    finally:
        verdict_file.unlink(missing_ok=True)


def verify_task_invariants(assets_root: Path, task_ids: list[str]) -> None:
    print("\n### Verifying Benchmark Dual Invariants (Buggy -> FAIL, Gold Oracle -> PASS)\n")
    print("| Task ID | Buggy Baseline Verdict | Gold Oracle Verdict | Key Metrics (Gold) |")
    print("| :--- | :---: | :---: | :--- |")

    for tid in task_ids:
        ws_src = assets_root / tid / "workspace"
        hd_dir = assets_root / tid / "hidden"
        eval_script = hd_dir / "eval_hidden.py"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_ws = Path(tmp) / "workspace"
            shutil.copytree(ws_src, tmp_ws)

            v_buggy = _run_hidden_verdict(eval_script, tmp_ws)
            buggy_passed = bool(v_buggy.get("functional_pass")) and bool(v_buggy.get("perf_or_numeric_pass"))
            if buggy_passed:
                raise RuntimeError(f"[INVARIANT VIOLATION] {tid} passed without any fix: {v_buggy}")

            _apply_gold_oracle_fix(tid, tmp_ws, hd_dir)
            v_gold = _run_hidden_verdict(eval_script, tmp_ws)
            gold_passed = bool(v_gold.get("functional_pass")) and bool(v_gold.get("perf_or_numeric_pass"))
            if not gold_passed:
                raise RuntimeError(f"[INVARIANT VIOLATION] {tid} failed on gold oracle fix: {v_gold}")

            print(f"| `{tid}` | FAIL (Expected) | PASS (Verified) | `{v_gold.get('metrics', {})}` |")


BUILDERS = {
    "T01_gqa_causal_broadcast": build_t01_gqa_causal_broadcast,
    "T03_amp_fp16_overflow": build_t03_amp_fp16_overflow,
    "T05_decode_host_sync": build_t05_decode_host_sync,
    "T06_trace_dataloader_stall": build_t06_trace_dataloader_stall,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & self-verify core ML Systems Benchmark assets")
    parser.add_argument("--assets-root", type=Path, default=Path("./benchmark_assets"))
    parser.add_argument("--tasks", type=str, default=",".join(BUILDERS.keys()))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--verify-oracles", action="store_true")
    args = parser.parse_args()

    selected = [t.strip() for t in args.tasks.split(",") if t.strip()]
    unknown = [t for t in selected if t not in BUILDERS]
    if unknown:
        raise SystemExit(f"Unsupported task IDs: {unknown}. Available: {list(BUILDERS.keys())}")

    args.assets_root.mkdir(parents=True, exist_ok=True)
    manifest_path = args.assets_root / "manifest.json"
    manifest: dict[str, Any] = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {"seed": MASTER_SEED, "tasks": {}}
    )

    for tid in selected:
        t_dir = args.assets_root / tid
        if t_dir.exists() and args.force:
            shutil.rmtree(t_dir)
        manifest["tasks"][tid] = BUILDERS[tid](args.assets_root)
        print(f"[BUILT] {tid} -> {t_dir}")

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[MANIFEST] Wrote protected SHA-256 digests to {manifest_path}")

    if args.verify_oracles:
        verify_task_invariants(args.assets_root, selected)


if __name__ == "__main__":
    main()
