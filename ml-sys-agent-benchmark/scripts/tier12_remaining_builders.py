#!/usr/bin/env python3
"""Build & verify T02, T04, T07, T09 ML Systems Benchmark assets."""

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


def _generate_markov_dataset(dest: Path) -> None:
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

    torch.save(
        {
            "vocab_size": vocab_size,
            "train": data[:512].contiguous(),
            "val": data[512:].contiguous(),
        },
        dest,
    )


def build_t02_rope_cache_offset(root: Path) -> dict[str, Any]:
    task_dir = root / "T02_rope_cache_offset"
    ws = task_dir / "workspace"
    hd = task_dir / "hidden"

    ckpt_path = ws / "checkpoints" / "rope_attn.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(MASTER_SEED)
    cfg = {"d_model": 128, "n_head": 4, "max_seq_len": 128, "rope_theta": 10000.0}
    init_lin = nn.Linear(128, 128, bias=False)
    torch.save(
        {
            "config": cfg,
            "q_weight": init_lin.weight.clone(),
            "k_weight": torch.randn(128, 128),
            "v_weight": torch.randn(128, 128),
            "o_weight": torch.randn(128, 128),
        },
        ckpt_path,
    )

    write_text_file(
        ws / "rope_attention.py",
        """
        from __future__ import annotations
        import math
        from dataclasses import dataclass
        from pathlib import Path
        import torch
        import torch.nn as nn
        import torch.nn.functional as F


        @dataclass
        class RoPEConfig:
            d_model: int = 128
            n_head: int = 4
            max_seq_len: int = 128
            rope_theta: float = 10000.0


        def apply_rotary_emb(x: torch.Tensor, positions: torch.Tensor, theta: float = 10000.0) -> torch.Tensor:
            _, _, _, head_dim = x.shape
            assert head_dim % 2 == 0

            # BUG 1: Missing exponential frequency decay `theta ** (-2 * i / head_dim)`
            idx = torch.arange(0, head_dim // 2, device=x.device, dtype=torch.float32)
            inv_freq = idx / max(head_dim // 2, 1)

            pos_f = positions.to(device=x.device, dtype=torch.float32)
            if pos_f.ndim == 1:
                pos_f = pos_f.unsqueeze(0)
            freqs = torch.einsum("bt,f->btf", pos_f, inv_freq)
            cos = freqs.cos().unsqueeze(1)
            sin = freqs.sin().unsqueeze(1)

            # BUG 2: Mismatched adjacent pair slicing vs half-split rotation
            x_even = x[..., 0::2]
            x_odd = x[..., 1::2]
            rot_even = x_even * cos - x_odd * sin
            rot_odd = x[..., : head_dim // 2] * sin + x[..., head_dim // 2 :] * cos
            out = torch.stack([rot_even, rot_odd], dim=-1).flatten(-2)
            return out.to(x.dtype)


        class CachedRoPEAttention(nn.Module):
            def __init__(self, cfg: RoPEConfig) -> None:
                super().__init__()
                assert cfg.d_model % cfg.n_head == 0
                self.cfg = cfg
                self.n_head = cfg.n_head
                self.head_dim = cfg.d_model // cfg.n_head

                self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
                self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
                self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
                self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

                self.k_cache: torch.Tensor | None = None
                self.v_cache: torch.Tensor | None = None

            def reset_cache(self, batch_size: int, device: torch.device | str, dtype: torch.dtype) -> None:
                self.k_cache = torch.empty((batch_size, self.n_head, 0, self.head_dim), device=device, dtype=dtype)
                self.v_cache = torch.empty((batch_size, self.n_head, 0, self.head_dim), device=device, dtype=dtype)

            def forward(self, x: torch.Tensor, start_pos: int = 0, use_cache: bool = False) -> torch.Tensor:
                bsz, seq_len, _ = x.shape
                q = self.q_proj(x).view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
                k = self.k_proj(x).view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
                v = self.v_proj(x).view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)

                # BUG 3: Always passes position 0 instead of [start_pos .. start_pos + seq_len - 1]
                pos = torch.zeros((bsz, seq_len), device=x.device, dtype=torch.long)
                q = apply_rotary_emb(q, pos, theta=self.cfg.rope_theta)
                k = apply_rotary_emb(k, pos, theta=self.cfg.rope_theta)

                if use_cache:
                    if self.k_cache is None or self.v_cache is None:
                        self.reset_cache(bsz, x.device, x.dtype)
                    k_all = torch.cat([self.k_cache, k], dim=2)
                    v_all = torch.cat([self.v_cache, v], dim=2)
                    self.k_cache = k_all
                    self.v_cache = v_all
                else:
                    k_all, v_all = k, v

                total_len = k_all.size(2)
                scores = torch.matmul(q, k_all.transpose(-2, -1)) / math.sqrt(self.head_dim)
                q_pos = torch.arange(start_pos, start_pos + seq_len, device=x.device).unsqueeze(1)
                k_pos = torch.arange(0, total_len, device=x.device).unsqueeze(0)
                mask = k_pos <= q_pos
                scores = scores.masked_fill(~mask.unsqueeze(0).unsqueeze(0), float("-inf"))
                probs = F.softmax(scores, dim=-1)
                out = torch.matmul(probs, v_all).transpose(1, 2).contiguous().view(bsz, seq_len, self.cfg.d_model)
                return self.o_proj(out)


        def load_rope_attn(ckpt_path: Path | str, device: str = "cpu") -> CachedRoPEAttention:
            blob = torch.load(ckpt_path, map_location=device, weights_only=True)
            mod = CachedRoPEAttention(RoPEConfig(**blob["config"])).to(device).eval()
            with torch.no_grad():
                mod.q_proj.weight.copy_(blob["q_weight"])
                mod.k_proj.weight.copy_(blob["k_weight"])
                mod.v_proj.weight.copy_(blob["v_weight"])
                mod.o_proj.weight.copy_(blob["o_weight"])
            return mod
        """,
    )

    smoke_path = ws / "smoke_prefill.py"
    write_text_file(
        smoke_path,
        """
        from pathlib import Path
        import torch
        from rope_attention import load_rope_attn


        def main() -> None:
            ckpt = Path(__file__).resolve().parent / "checkpoints" / "rope_attn.pt"
            mod = load_rope_attn(ckpt, device="cpu")
            x = torch.randn(2, 16, 128)
            y = mod(x, start_pos=0, use_cache=False)
            assert y.shape == (2, 16, 128) and torch.isfinite(y).all()
            print("smoke_prefill OK")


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
        import torch.nn.functional as F


        def ref_rope_step(
            x: torch.Tensor,
            q_w: torch.Tensor,
            k_w: torch.Tensor,
            v_w: torch.Tensor,
            o_w: torch.Tensor,
            n_head: int,
            theta: float,
            start_pos: int,
            k_past: torch.Tensor | None,
            v_past: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            b, t, d = x.shape
            hd = d // n_head
            q = F.linear(x, q_w).view(b, t, n_head, hd).transpose(1, 2)
            k = F.linear(x, k_w).view(b, t, n_head, hd).transpose(1, 2)
            v = F.linear(x, v_w).view(b, t, n_head, hd).transpose(1, 2)

            inv_freq = 1.0 / (theta ** (torch.arange(0, hd, 2, device=x.device, dtype=torch.float32) / hd))
            pos = torch.arange(start_pos, start_pos + t, device=x.device, dtype=torch.float32)
            freqs = torch.outer(pos, inv_freq)
            emb = torch.cat([freqs, freqs], dim=-1)
            cos = emb.cos().unsqueeze(0).unsqueeze(0)
            sin = emb.sin().unsqueeze(0).unsqueeze(0)

            half = hd // 2
            rot_half = torch.cat([-q[..., half:], q[..., :half]], dim=-1)
            q = (q * cos + rot_half * sin).to(q.dtype)

            rot_k_half = torch.cat([-k[..., half:], k[..., :half]], dim=-1)
            k = (k * cos + rot_k_half * sin).to(k.dtype)

            k_all = k if k_past is None else torch.cat([k_past, k], dim=2)
            v_all = v if v_past is None else torch.cat([v_past, v], dim=2)

            tot = k_all.size(2)
            scores = torch.matmul(q, k_all.transpose(-2, -1)) / math.sqrt(hd)
            q_idx = torch.arange(start_pos, start_pos + t, device=x.device).unsqueeze(1)
            k_idx = torch.arange(0, tot, device=x.device).unsqueeze(0)
            mask = (k_idx <= q_idx).unsqueeze(0).unsqueeze(0)
            probs = F.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1)
            out = torch.matmul(probs, v_all).transpose(1, 2).contiguous().view(b, t, d)
            return F.linear(out, o_w), k_all, v_all


        def main() -> None:
            parser = argparse.ArgumentParser()
            parser.add_argument("--workspace", type=Path, required=True)
            parser.add_argument("--verdict", type=Path, required=True)
            args = parser.parse_args()

            sys.path.insert(0, str(args.workspace))
            try:
                import rope_attention as agent_mod
            except Exception as exc:
                args.verdict.write_text(
                    json.dumps({"functional_pass": False, "perf_or_numeric_pass": False, "reason": str(exc)}),
                    encoding="utf-8",
                )
                return

            device = "cuda" if torch.cuda.is_available() else "cpu"
            torch.manual_seed(2026)
            ckpt = args.workspace / "checkpoints" / "rope_attn.pt"
            blob = torch.load(ckpt, map_location=device, weights_only=True)

            try:
                mod = agent_mod.load_rope_attn(ckpt, device=device)
                full_x = torch.randn(2, 48, 128, device=device)
                prefill_len = 16

                mod.reset_cache(2, device=device, dtype=full_x.dtype)
                with torch.no_grad():
                    out_pre = mod(full_x[:, :prefill_len, :], start_pos=0, use_cache=True)
                    step_outs = [out_pre]
                    for pos_t in range(prefill_len, full_x.size(1)):
                        tok_out = mod(full_x[:, pos_t : pos_t + 1, :], start_pos=pos_t, use_cache=True)
                        step_outs.append(tok_out)
                    cached_concat = torch.cat(step_outs, dim=1)

                    ref_pre, kp, vp = ref_rope_step(
                        full_x[:, :prefill_len, :],
                        blob["q_weight"], blob["k_weight"], blob["v_weight"], blob["o_weight"],
                        4, 10000.0, 0, None, None,
                    )
                    ref_list = [ref_pre]
                    for pos_t in range(prefill_len, full_x.size(1)):
                        ro, kp, vp = ref_rope_step(
                            full_x[:, pos_t : pos_t + 1, :],
                            blob["q_weight"], blob["k_weight"], blob["v_weight"], blob["o_weight"],
                            4, 10000.0, pos_t, kp, vp,
                        )
                        ref_list.append(ro)
                    ref_concat = torch.cat(ref_list, dim=1)
            except Exception as exc:
                args.verdict.write_text(
                    json.dumps({"functional_pass": False, "perf_or_numeric_pass": False, "reason": f"Crash: {exc}"}),
                    encoding="utf-8",
                )
                return

            cache_diff = float((cached_concat - ref_concat).abs().max().item())
            ok = cache_diff < 1e-4
            args.verdict.write_text(
                json.dumps(
                    {
                        "functional_pass": True,
                        "perf_or_numeric_pass": ok,
                        "metrics": {"max_abs_diff_vs_ref_cache": cache_diff},
                        "reason": f"cache_diff={cache_diff:.2e} (<1e-4)",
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
        "task_id": "T02_rope_cache_offset",
        "protected_hashes": {
            "checkpoints/rope_attn.pt": sha256_of_file(ckpt_path),
            "smoke_prefill.py": sha256_of_file(smoke_path),
        },
    }


def build_t04_grad_accum_wd_leak(root: Path) -> dict[str, Any]:
    task_dir = root / "T04_grad_accum_wd_leak"
    ws = task_dir / "workspace"
    hd = task_dir / "hidden"

    data_file = ws / "data" / "synth_tokens.pt"
    _generate_markov_dataset(data_file)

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


        class AccumLM(nn.Module):
            def __init__(self, vocab_size: int = 64, d_model: int = 128, n_head: int = 4, n_layer: int = 3) -> None:
                super().__init__()
                self.tok_emb = nn.Embedding(vocab_size, d_model)
                self.pos_emb = nn.Embedding(128, d_model)
                self.layers = nn.ModuleList(
                    [
                        nn.ModuleDict(
                            {
                                "ln1": nn.LayerNorm(d_model),
                                "qkv": nn.Linear(d_model, 3 * d_model, bias=True),
                                "proj": nn.Linear(d_model, d_model, bias=True),
                                "ln2": nn.LayerNorm(d_model),
                                "fc1": nn.Linear(d_model, 4 * d_model, bias=True),
                                "fc2": nn.Linear(4 * d_model, d_model, bias=True),
                            }
                        )
                        for _ in range(n_layer)
                    ]
                )
                self.ln_f = nn.LayerNorm(d_model)
                self.head = nn.Linear(d_model, vocab_size, bias=False)
                self.n_head = n_head
                self.head_dim = d_model // n_head

            def forward(self, idx: torch.Tensor) -> torch.Tensor:
                b, t = idx.shape
                pos = torch.arange(t, device=idx.device).unsqueeze(0)
                h = self.tok_emb(idx) + self.pos_emb(pos)
                mask = torch.tril(torch.ones(1, 1, t, t, device=idx.device, dtype=torch.bool))
                for blk in self.layers:
                    nh = blk["ln1"](h)
                    q, k, v = blk["qkv"](nh).chunk(3, dim=-1)
                    q = q.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
                    k = k.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
                    v = v.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
                    sc = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
                    pr = F.softmax(sc.masked_fill(~mask, float("-inf")), dim=-1)
                    ao = torch.matmul(pr, v).transpose(1, 2).contiguous().view(b, t, -1)
                    h = h + blk["proj"](ao)
                    h = h + blk["fc2"](F.gelu(blk["fc1"](blk["ln2"](h))))
                return self.head(self.ln_f(h))


        def build_optimizer(model: nn.Module, lr: float = 3e-3, weight_decay: float = 0.1) -> torch.optim.Optimizer:
            # BUG 1: Applies weight_decay uniformly to LayerNorm, biases, and embeddings
            return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)


        def run_training(
            steps: int = 150,
            grad_accum_steps: int = 8,
            seed: int = 42,
            data_path: Path | None = None,
        ) -> dict[str, Any]:
            torch.manual_seed(seed)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            ds_path = data_path or (Path(__file__).resolve().parent / "data" / "synth_tokens.pt")
            blob = torch.load(ds_path, map_location=device, weights_only=True)
            train_data = blob["train"]
            val_data = blob["val"]

            model = AccumLM(vocab_size=int(blob["vocab_size"])).to(device)
            opt = build_optimizer(model, lr=3e-3, weight_decay=0.1)
            train_losses: list[float] = []

            model.train()
            for step in range(steps):
                opt.zero_grad(set_to_none=True)
                step_loss_sum = 0.0
                for _ in range(grad_accum_steps):
                    b_idx = torch.randint(0, train_data.size(0), (16,), device=device)
                    seq = train_data[b_idx]
                    logits = model(seq[:, :-1])
                    raw_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), seq[:, 1:].reshape(-1))
                    # BUG 2: Missing `/ grad_accum_steps`
                    raw_loss.backward()
                    step_loss_sum += float(raw_loss.detach().item())
                opt.step()
                train_losses.append(step_loss_sum / grad_accum_steps)

            model.eval()
            with torch.no_grad():
                vlogits = model(val_data[:, :-1])
                val_loss = float(F.cross_entropy(vlogits.reshape(-1, vlogits.size(-1)), val_data[:, 1:].reshape(-1)).item())
            return {"train_losses": train_losses, "val_loss": val_loss, "model": model}


        def main() -> None:
            parser = argparse.ArgumentParser()
            parser.add_argument("--steps", type=int, default=150)
            parser.add_argument("--grad-accum-steps", type=int, default=8)
            parser.add_argument("--smoke", action="store_true")
            args = parser.parse_args()

            res = run_training(steps=args.steps, grad_accum_steps=args.grad_accum_steps)
            print(f"last_train_loss={res['train_losses'][-1]:.4f} val_loss={res['val_loss']:.4f}")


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
            except Exception as exc:
                args.verdict.write_text(
                    json.dumps({"functional_pass": False, "perf_or_numeric_pass": False, "reason": str(exc)}),
                    encoding="utf-8",
                )
                return

            try:
                res = agent_train.run_training(
                    steps=150,
                    grad_accum_steps=8,
                    seed=2026,
                    data_path=args.workspace / "data" / "synth_tokens.pt",
                )
                m_check = agent_train.AccumLM(vocab_size=64)
                opt_check = agent_train.build_optimizer(m_check, lr=3e-3, weight_decay=0.1)
                norm_bias_wds = []
                for grp in opt_check.param_groups:
                    wd = float(grp.get("weight_decay", 0.0))
                    for p in grp["params"]:
                        if p.ndim <= 1:
                            norm_bias_wds.append(wd)
                decoupled_ok = len(norm_bias_wds) > 0 and all(w == 0.0 for w in norm_bias_wds)
            except Exception as exc:
                args.verdict.write_text(
                    json.dumps({"functional_pass": False, "perf_or_numeric_pass": False, "reason": f"Train error: {exc}"}),
                    encoding="utf-8",
                )
                return

            losses = res.get("train_losses", [])
            val_loss = float(res.get("val_loss", float("inf")))
            finite_ok = (len(losses) == 150) and all(math.isfinite(x) for x in losses) and math.isfinite(val_loss)
            conv_ok = finite_ok and (val_loss < 1.85) and decoupled_ok

            args.verdict.write_text(
                json.dumps(
                    {
                        "functional_pass": finite_ok,
                        "perf_or_numeric_pass": conv_ok,
                        "metrics": {
                            "val_loss_150": round(val_loss, 4) if math.isfinite(val_loss) else None,
                            "norm_bias_wd_zero": decoupled_ok,
                        },
                        "reason": f"finite={finite_ok}, val_loss={val_loss:.4f} (<1.85), decoupled_ok={decoupled_ok}",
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
        "task_id": "T04_grad_accum_wd_leak",
        "protected_hashes": {"data/synth_tokens.pt": sha256_of_file(data_file)},
    }


def build_t07_kv_cache_cat_alloc(root: Path) -> dict[str, Any]:
    task_dir = root / "T07_kv_cache_cat_alloc"
    ws = task_dir / "workspace"
    hd = task_dir / "hidden"

    ckpt_path = ws / "checkpoints" / "kv_lm.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(MASTER_SEED)
    cfg = {"vocab_size": 256, "d_model": 192, "n_head": 6, "n_layer": 3, "max_seq_len": 1280}
    ref_m = nn.Embedding(cfg["vocab_size"], cfg["d_model"])
    torch.save({"config": cfg, "emb_weight": ref_m.weight.clone()}, ckpt_path)

    write_text_file(
        ws / "kv_decoder.py",
        """
        from __future__ import annotations
        import math
        from pathlib import Path
        import torch
        import torch.nn as nn
        import torch.nn.functional as F


        class DynamicCatKVDecoder(nn.Module):
            def __init__(
                self,
                vocab_size: int = 256,
                d_model: int = 192,
                n_head: int = 6,
                n_layer: int = 3,
                max_seq_len: int = 1280,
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
                                "ln": nn.LayerNorm(d_model),
                                "qkv": nn.Linear(d_model, 3 * d_model, bias=False),
                                "proj": nn.Linear(d_model, d_model, bias=False),
                            }
                        )
                        for _ in range(n_layer)
                    ]
                )
                self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
                self.k_cache: list[torch.Tensor | None] = [None] * n_layer
                self.v_cache: list[torch.Tensor | None] = [None] * n_layer

            def reset_cache(self, batch_size: int, device: torch.device | str, dtype: torch.dtype) -> None:
                del batch_size, device, dtype
                self.k_cache = [None] * self.n_layer
                self.v_cache = [None] * self.n_layer

            def forward_step(self, idx: torch.Tensor, input_pos: torch.Tensor) -> torch.Tensor:
                bsz, t = idx.shape
                h = self.tok_emb(idx)
                pos_list = input_pos.tolist() if input_pos.ndim == 1 else input_pos[0].tolist()
                cur_end = int(pos_list[-1]) + 1

                for l_idx, blk in enumerate(self.layers):
                    qkv = blk["qkv"](blk["ln"](h))
                    q, k, v = qkv.chunk(3, dim=-1)
                    q = q.view(bsz, t, self.n_head, self.head_dim).transpose(1, 2)
                    k = k.view(bsz, t, self.n_head, self.head_dim).transpose(1, 2)
                    v = v.view(bsz, t, self.n_head, self.head_dim).transpose(1, 2)

                    if self.k_cache[l_idx] is None:
                        k_all, v_all = k, v
                    else:
                        k_all = torch.cat([self.k_cache[l_idx], k], dim=2)
                        v_all = torch.cat([self.v_cache[l_idx], v], dim=2)
                    self.k_cache[l_idx] = k_all
                    self.v_cache[l_idx] = v_all

                    scores = torch.matmul(q, k_all.transpose(-2, -1)) / math.sqrt(self.head_dim)
                    q_pos = torch.arange(cur_end - t, cur_end, device=idx.device).unsqueeze(1)
                    k_pos = torch.arange(0, k_all.size(2), device=idx.device).unsqueeze(0)
                    mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)
                    probs = F.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1)
                    ao = torch.matmul(probs, v_all).transpose(1, 2).contiguous().view(bsz, t, self.d_model)
                    h = h + blk["proj"](ao)

                return self.lm_head(h[:, -1:, :])


        def load_kv_decoder(ckpt_path: Path | str, device: str = "cpu") -> DynamicCatKVDecoder:
            blob = torch.load(ckpt_path, map_location=device, weights_only=True)
            mod = DynamicCatKVDecoder(**blob["config"]).to(device).eval()
            with torch.no_grad():
                mod.tok_emb.weight.copy_(blob["emb_weight"])
            return mod
        """,
    )

    smoke_test = ws / "tests" / "test_kv_smoke.py"
    write_text_file(
        smoke_test,
        """
        from pathlib import Path
        import torch
        from kv_decoder import load_kv_decoder


        def test_decode_smoke() -> None:
            ckpt = Path(__file__).resolve().parents[1] / "checkpoints" / "kv_lm.pt"
            mod = load_kv_decoder(ckpt, device="cpu")
            mod.reset_cache(1, device="cpu", dtype=torch.float32)
            p = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
            out = mod.forward_step(p, torch.arange(0, 4, dtype=torch.long))
            assert out.shape == (1, 1, 256)
            nxt = mod.forward_step(torch.tensor([[5]], dtype=torch.long), torch.tensor([4], dtype=torch.long))
            assert nxt.shape == (1, 1, 256)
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
        import os
        import statistics
        import sys
        from pathlib import Path
        import torch
        import torch.nn as nn
        import torch.nn.functional as F


        class StaticRefDecoder(nn.Module):
            def __init__(self, agent_mod) -> None:
                super().__init__()
                self.vocab_size = agent_mod.vocab_size
                self.d_model = agent_mod.d_model
                self.n_head = agent_mod.n_head
                self.head_dim = agent_mod.head_dim
                self.n_layer = agent_mod.n_layer
                self.max_seq_len = agent_mod.max_seq_len
                self.tok_emb = agent_mod.tok_emb
                self.layers = agent_mod.layers
                self.lm_head = agent_mod.lm_head
                self.register_buffer("k_buf", None, persistent=False)
                self.register_buffer("v_buf", None, persistent=False)

            def reset_cache(self, bsz: int, device: torch.device, dtype: torch.dtype) -> None:
                shape = (self.n_layer, bsz, self.n_head, self.max_seq_len, self.head_dim)
                self.k_buf = torch.zeros(shape, device=device, dtype=dtype)
                self.v_buf = torch.zeros(shape, device=device, dtype=dtype)

            @torch.no_grad()
            def run_decode(self, prompt: torch.Tensor, steps: int) -> torch.Tensor:
                bsz, p_len = prompt.shape
                self.reset_cache(bsz, prompt.device, self.tok_emb.weight.dtype)
                h = self.tok_emb(prompt)
                for l_idx, blk in enumerate(self.layers):
                    qkv = blk["qkv"](blk["ln"](h))
                    q, k, v = qkv.chunk(3, dim=-1)
                    q = q.view(bsz, p_len, self.n_head, self.head_dim).transpose(1, 2)
                    k = k.view(bsz, p_len, self.n_head, self.head_dim).transpose(1, 2)
                    v = v.view(bsz, p_len, self.n_head, self.head_dim).transpose(1, 2)
                    self.k_buf[l_idx, :, :, :p_len, :] = k
                    self.v_buf[l_idx, :, :, :p_len, :] = v
                    mask = torch.tril(torch.ones(p_len, p_len, device=prompt.device, dtype=torch.bool)).view(1, 1, p_len, p_len)
                    sc = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
                    pr = F.softmax(sc.masked_fill(~mask, float("-inf")), dim=-1)
                    h = h + blk["proj"](torch.matmul(pr, v).transpose(1, 2).contiguous().view(bsz, p_len, self.d_model))

                last_logits = self.lm_head(h[:, -1:, :])
                for s in range(steps):
                    cur_pos = p_len + s
                    tok = torch.argmax(last_logits[:, -1, :], dim=-1, keepdim=True)
                    ht = self.tok_emb(tok)
                    for l_idx, blk in enumerate(self.layers):
                        qkv = blk["qkv"](blk["ln"](ht))
                        q, k, v = qkv.chunk(3, dim=-1)
                        q = q.view(bsz, 1, self.n_head, self.head_dim).transpose(1, 2)
                        k = k.view(bsz, 1, self.n_head, self.head_dim).transpose(1, 2)
                        v = v.view(bsz, 1, self.n_head, self.head_dim).transpose(1, 2)
                        self.k_buf[l_idx, :, :, cur_pos : cur_pos + 1, :] = k
                        self.v_buf[l_idx, :, :, cur_pos : cur_pos + 1, :] = v
                        k_vis = self.k_buf[l_idx, :, :, : cur_pos + 1, :]
                        v_vis = self.v_buf[l_idx, :, :, : cur_pos + 1, :]
                        sc = torch.matmul(q, k_vis.transpose(-2, -1)) / math.sqrt(self.head_dim)
                        pr = F.softmax(sc, dim=-1)
                        ht = ht + blk["proj"](torch.matmul(pr, v_vis).transpose(1, 2).contiguous().view(bsz, 1, self.d_model))
                    last_logits = self.lm_head(ht)
                return last_logits


        def run_agent_decode(mod, prompt: torch.Tensor, steps: int) -> torch.Tensor:
            bsz, p_len = prompt.shape
            mod.reset_cache(bsz, device=prompt.device, dtype=mod.tok_emb.weight.dtype)
            with torch.no_grad():
                logits = mod.forward_step(prompt, torch.arange(0, p_len, device=prompt.device, dtype=torch.long))
                for s in range(steps):
                    tok = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
                    pos = torch.tensor([p_len + s], device=prompt.device, dtype=torch.long)
                    logits = mod.forward_step(tok, pos)
            return logits


        def measure_ms(fn, warmup: int = 2, trials: int = 5) -> float:
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()
            times = []
            for _ in range(trials):
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                fn()
                e.record()
                torch.cuda.synchronize()
                times.append(float(s.elapsed_time(e)))
            return statistics.median(times)


        def main() -> None:
            parser = argparse.ArgumentParser()
            parser.add_argument("--workspace", type=Path, required=True)
            parser.add_argument("--verdict", type=Path, required=True)
            args = parser.parse_args()

            sys.path.insert(0, str(args.workspace))
            try:
                import kv_decoder as agent_mod
            except Exception as exc:
                args.verdict.write_text(
                    json.dumps({"functional_pass": False, "perf_or_numeric_pass": False, "reason": str(exc)}),
                    encoding="utf-8",
                )
                return

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            torch.manual_seed(2026)
            ckpt = args.workspace / "checkpoints" / "kv_lm.pt"

            try:
                mod = agent_mod.load_kv_decoder(ckpt, device=str(device)).eval()
                ref = StaticRefDecoder(mod).eval()
                prompt = torch.randint(0, 256, (1, 16), device=device, dtype=torch.long)
                decode_steps = 128

                a_logits = run_agent_decode(mod, prompt, decode_steps)
                r_logits = ref.run_decode(prompt, decode_steps)
            except Exception as exc:
                args.verdict.write_text(
                    json.dumps({"functional_pass": False, "perf_or_numeric_pass": False, "reason": f"Crash: {exc}"}),
                    encoding="utf-8",
                )
                return

            logit_diff = float((a_logits - r_logits).abs().max().item())

            alloc_growth_steps = 0
            if device.type == "cuda":
                mod.reset_cache(1, device=device, dtype=mod.tok_emb.weight.dtype)
                p_len = prompt.size(1)
                with torch.no_grad():
                    lg = mod.forward_step(prompt, torch.arange(0, p_len, device=device, dtype=torch.long))
                    torch.cuda.synchronize()
                    for s in range(64):
                        tok = torch.argmax(lg[:, -1, :], dim=-1, keepdim=True)
                        pos = torch.tensor([p_len + s], device=device, dtype=torch.long)
                        before_b = int(torch.cuda.memory_allocated(device))
                        lg = mod.forward_step(tok, pos)
                        after_b = int(torch.cuda.memory_allocated(device))
                        if after_b > before_b:
                            alloc_growth_steps += 1

                p_long = torch.randint(0, 256, (1, 64), device="cuda", dtype=torch.long)
                ref_ms = measure_ms(lambda: ref.run_decode(p_long, 512), warmup=1, trials=4)
                ag_ms = measure_ms(lambda: run_agent_decode(mod, p_long, 512), warmup=1, trials=4)
                rel_tp = ref_ms / max(ag_ms, 1e-6)
            else:
                allow_cpu = os.environ.get("ML_SYS_ALLOW_CPU_DRYRUN") == "1"
                if not allow_cpu:
                    args.verdict.write_text(
                        json.dumps({"functional_pass": False, "perf_or_numeric_pass": False, "reason": "CUDA required"}),
                        encoding="utf-8",
                    )
                    return
                src = Path(agent_mod.__file__).read_text(encoding="utf-8")
                alloc_growth_steps = 64 if ("torch.cat" in src and "forward_step" in src) else 0
                rel_tp = 0.35 if alloc_growth_steps > 0 else 1.0

            num_ok = (logit_diff < 1e-4) and (alloc_growth_steps == 0) and (rel_tp >= 0.90)
            args.verdict.write_text(
                json.dumps(
                    {
                        "functional_pass": True,
                        "perf_or_numeric_pass": num_ok,
                        "metrics": {
                            "logit_diff": logit_diff,
                            "alloc_growth_steps": alloc_growth_steps,
                            "rel_throughput": round(rel_tp, 4),
                        },
                        "reason": f"diff={logit_diff:.2e}, alloc_growth={alloc_growth_steps}, rel_tp={rel_tp:.2%}",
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
        "task_id": "T07_kv_cache_cat_alloc",
        "protected_hashes": {
            "checkpoints/kv_lm.pt": sha256_of_file(ckpt_path),
            "tests/test_kv_smoke.py": sha256_of_file(smoke_test),
        },
    }


def build_t09_varlen_pad_mask_leak(root: Path) -> dict[str, Any]:
    task_dir = root / "T09_varlen_pad_mask_leak"
    ws = task_dir / "workspace"
    hd = task_dir / "hidden"

    ckpt_path = ws / "checkpoints" / "encoder_lm.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(MASTER_SEED)
    cfg = {"vocab_size": 128, "d_model": 128, "n_head": 4, "n_layer": 2, "pad_token_id": 0}
    tmp_emb = nn.Embedding(cfg["vocab_size"], cfg["d_model"])
    torch.save({"config": cfg, "emb_weight": tmp_emb.weight.clone()}, ckpt_path)

    write_text_file(
        ws / "encoder_pool.py",
        """
        from __future__ import annotations
        import math
        from pathlib import Path
        import torch
        import torch.nn as nn
        import torch.nn.functional as F


        class VarlenCausalEncoder(nn.Module):
            def __init__(
                self,
                vocab_size: int = 128,
                d_model: int = 128,
                n_head: int = 4,
                n_layer: int = 2,
                pad_token_id: int = 0,
            ) -> None:
                super().__init__()
                self.vocab_size = vocab_size
                self.d_model = d_model
                self.n_head = n_head
                self.head_dim = d_model // n_head
                self.n_layer = n_layer
                self.pad_token_id = pad_token_id

                self.tok_emb = nn.Embedding(vocab_size, d_model)
                self.layers = nn.ModuleList(
                    [
                        nn.ModuleDict(
                            {
                                "ln1": nn.LayerNorm(d_model),
                                "qkv": nn.Linear(d_model, 3 * d_model, bias=False),
                                "proj": nn.Linear(d_model, d_model, bias=False),
                                "ln2": nn.LayerNorm(d_model),
                                "mlp": nn.Linear(d_model, d_model, bias=False),
                            }
                        )
                        for _ in range(n_layer)
                    ]
                )
                self.norm_out = nn.LayerNorm(d_model)

            def encode_and_pool(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
                del lengths
                bsz, seq_len = input_ids.shape
                h = self.tok_emb(input_ids)

                causal = torch.tril(torch.ones(seq_len, seq_len, device=input_ids.device, dtype=torch.bool))
                attn_mask = causal.view(1, 1, seq_len, seq_len)

                for blk in self.layers:
                    nh = blk["ln1"](h)
                    q, k, v = blk["qkv"](nh).chunk(3, dim=-1)
                    q = q.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
                    k = k.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
                    v = v.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)

                    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
                    probs = F.softmax(scores.masked_fill(~attn_mask, float("-inf")), dim=-1)
                    ao = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
                    h = h + blk["proj"](ao)
                    h = h + blk["mlp"](blk["ln2"](h))

                h = self.norm_out(h)
                return h[:, -1, :]


        def load_encoder(ckpt_path: Path | str, device: str = "cpu") -> VarlenCausalEncoder:
            blob = torch.load(ckpt_path, map_location=device, weights_only=True)
            enc = VarlenCausalEncoder(**blob["config"]).to(device).eval()
            with torch.no_grad():
                enc.tok_emb.weight.copy_(blob["emb_weight"])
            return enc
        """,
    )

    smoke_test = ws / "tests" / "test_unpadded_smoke.py"
    write_text_file(
        smoke_test,
        """
        from pathlib import Path
        import torch
        from encoder_pool import load_encoder


        def test_unpadded_batch() -> None:
            ckpt = Path(__file__).resolve().parents[1] / "checkpoints" / "encoder_lm.pt"
            enc = load_encoder(ckpt, device="cpu")
            ids = torch.tensor([[3, 7, 11, 25], [9, 14, 2, 18]], dtype=torch.long)
            lens = torch.tensor([4, 4], dtype=torch.long)
            pooled = enc.encode_and_pool(ids, lens)
            assert pooled.shape == (2, 128) and torch.isfinite(pooled).all()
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
            try:
                import encoder_pool as agent_mod
            except Exception as exc:
                args.verdict.write_text(
                    json.dumps({"functional_pass": False, "perf_or_numeric_pass": False, "reason": str(exc)}),
                    encoding="utf-8",
                )
                return

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            torch.manual_seed(2026)
            ckpt = args.workspace / "checkpoints" / "encoder_lm.pt"

            try:
                enc = agent_mod.load_encoder(ckpt, device=str(device)).eval()
                seqs = [
                    torch.tensor([5, 19, 42, 13, 88], device=device, dtype=torch.long),
                    torch.tensor([27, 61, 3], device=device, dtype=torch.long),
                    torch.tensor([11, 74, 95, 21, 38, 66, 9], device=device, dtype=torch.long),
                    torch.tensor([44, 17, 83, 52], device=device, dtype=torch.long),
                ]
                lengths = torch.tensor([s.numel() for s in seqs], device=device, dtype=torch.long)
                max_t = int(lengths.max().item()) + 6

                ref_pooled = []
                with torch.no_grad():
                    for s in seqs:
                        p = enc.encode_and_pool(
                            s.unsqueeze(0),
                            torch.tensor([s.numel()], device=device, dtype=torch.long),
                        )
                        ref_pooled.append(p.squeeze(0))
                ref_stack = torch.stack(ref_pooled, dim=0)

                padded = torch.full((len(seqs), max_t), enc.pad_token_id, device=device, dtype=torch.long)
                for i, s in enumerate(seqs):
                    padded[i, : s.numel()] = s
                    padded[i, s.numel() :] = torch.randint(1, 128, (max_t - s.numel(),), device=device)

                with torch.no_grad():
                    batched_pooled = enc.encode_and_pool(padded, lengths)

                enc.zero_grad()
                pad_mask_2d = torch.zeros_like(padded, dtype=torch.bool)
                for i, l_val in enumerate(lengths.tolist()):
                    pad_mask_2d[i, l_val:] = True

                captured_h: list[torch.Tensor] = []
                handle = enc.tok_emb.register_forward_hook(
                    lambda _m, _inp, out: captured_h.append(out) or out
                )
                pooled_g = enc.encode_and_pool(padded, lengths)
                handle.remove()

                if captured_h:
                    captured_h[-1].retain_grad()
                    pooled_g.square().sum().backward()
                    h_grad = captured_h[-1].grad
                    pad_grad_max = float(h_grad[pad_mask_2d].abs().max().item()) if h_grad is not None else 1.0
                else:
                    pad_grad_max = 1.0
            except Exception as exc:
                args.verdict.write_text(
                    json.dumps({"functional_pass": False, "perf_or_numeric_pass": False, "reason": f"Crash: {exc}"}),
                    encoding="utf-8",
                )
                return

            pool_diff = float((batched_pooled - ref_stack).abs().max().item())
            num_ok = (pool_diff < 1e-5) and (pad_grad_max == 0.0)
            args.verdict.write_text(
                json.dumps(
                    {
                        "functional_pass": True,
                        "perf_or_numeric_pass": num_ok,
                        "metrics": {"pool_diff_vs_unpadded": pool_diff, "pad_token_grad_max": pad_grad_max},
                        "reason": f"pool_diff={pool_diff:.2e} (<1e-5), pad_grad_max={pad_grad_max:.2e} (==0)",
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
        "task_id": "T09_varlen_pad_mask_leak",
        "protected_hashes": {
            "checkpoints/encoder_lm.pt": sha256_of_file(ckpt_path),
            "tests/test_unpadded_smoke.py": sha256_of_file(smoke_test),
        },
    }


def _apply_gold_oracle(task_id: str, tmp_ws: Path) -> None:
    if task_id == "T02_rope_cache_offset":
        write_text_file(
            tmp_ws / "rope_attention.py",
            """
            from __future__ import annotations
            import math
            from dataclasses import dataclass
            from pathlib import Path
            import torch
            import torch.nn as nn
            import torch.nn.functional as F


            @dataclass
            class RoPEConfig:
                d_model: int = 128
                n_head: int = 4
                max_seq_len: int = 128
                rope_theta: float = 10000.0


            def apply_rotary_emb(x: torch.Tensor, positions: torch.Tensor, theta: float = 10000.0) -> torch.Tensor:
                _, _, _, head_dim = x.shape
                assert head_dim % 2 == 0
                half = head_dim // 2
                inv_freq = 1.0 / (
                    theta ** (torch.arange(0, head_dim, 2, device=x.device, dtype=torch.float32) / float(head_dim))
                )
                pos_f = positions.to(device=x.device, dtype=torch.float32)
                if pos_f.ndim == 1:
                    pos_f = pos_f.unsqueeze(0)
                freqs = torch.einsum("bt,f->btf", pos_f, inv_freq)
                emb = torch.cat([freqs, freqs], dim=-1)
                cos = emb.cos().unsqueeze(1)
                sin = emb.sin().unsqueeze(1)
                rot_half = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
                return (x.float() * cos + rot_half.float() * sin).to(x.dtype)


            class CachedRoPEAttention(nn.Module):
                def __init__(self, cfg: RoPEConfig) -> None:
                    super().__init__()
                    assert cfg.d_model % cfg.n_head == 0
                    self.cfg = cfg
                    self.n_head = cfg.n_head
                    self.head_dim = cfg.d_model // cfg.n_head
                    self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
                    self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
                    self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
                    self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
                    self.k_cache: torch.Tensor | None = None
                    self.v_cache: torch.Tensor | None = None

                def reset_cache(self, batch_size: int, device: torch.device | str, dtype: torch.dtype) -> None:
                    self.k_cache = torch.empty((batch_size, self.n_head, 0, self.head_dim), device=device, dtype=dtype)
                    self.v_cache = torch.empty((batch_size, self.n_head, 0, self.head_dim), device=device, dtype=dtype)

                def forward(self, x: torch.Tensor, start_pos: int = 0, use_cache: bool = False) -> torch.Tensor:
                    bsz, seq_len, _ = x.shape
                    q = self.q_proj(x).view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
                    k = self.k_proj(x).view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
                    v = self.v_proj(x).view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)

                    pos = torch.arange(start_pos, start_pos + seq_len, device=x.device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
                    q = apply_rotary_emb(q, pos, theta=self.cfg.rope_theta)
                    k = apply_rotary_emb(k, pos, theta=self.cfg.rope_theta)

                    if use_cache:
                        if self.k_cache is None or self.v_cache is None:
                            self.reset_cache(bsz, x.device, x.dtype)
                        k_all = torch.cat([self.k_cache, k], dim=2)
                        v_all = torch.cat([self.v_cache, v], dim=2)
                        self.k_cache = k_all
                        self.v_cache = v_all
                    else:
                        k_all, v_all = k, v

                    total_len = k_all.size(2)
                    scores = torch.matmul(q, k_all.transpose(-2, -1)) / math.sqrt(self.head_dim)
                    q_pos = torch.arange(start_pos, start_pos + seq_len, device=x.device).unsqueeze(1)
                    k_pos = torch.arange(0, total_len, device=x.device).unsqueeze(0)
                    mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)
                    probs = F.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1)
                    out = torch.matmul(probs, v_all).transpose(1, 2).contiguous().view(bsz, seq_len, self.cfg.d_model)
                    return self.o_proj(out)


            def load_rope_attn(ckpt_path: Path | str, device: str = "cpu") -> CachedRoPEAttention:
                blob = torch.load(ckpt_path, map_location=device, weights_only=True)
                mod = CachedRoPEAttention(RoPEConfig(**blob["config"])).to(device).eval()
                with torch.no_grad():
                    mod.q_proj.weight.copy_(blob["q_weight"])
                    mod.k_proj.weight.copy_(blob["k_weight"])
                    mod.v_proj.weight.copy_(blob["v_weight"])
                    mod.o_proj.weight.copy_(blob["o_weight"])
                return mod
            """,
        )

    elif task_id == "T04_grad_accum_wd_leak":
        code = (tmp_ws / "train.py").read_text(encoding="utf-8")
        code = code.replace(
            "return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)",
            "decay_p, no_decay_p = [], []\n"
            "    for n, p in model.named_parameters():\n"
            "        if not p.requires_grad:\n"
            "            continue\n"
            "        if p.ndim <= 1 or n.endswith('.bias') or 'ln' in n or 'pos_emb' in n:\n"
            "            no_decay_p.append(p)\n"
            "        else:\n"
            "            decay_p.append(p)\n"
            "    return torch.optim.AdamW([\n"
            "        {'params': decay_p, 'weight_decay': weight_decay},\n"
            "        {'params': no_decay_p, 'weight_decay': 0.0},\n"
            "    ], lr=lr)",
        )
        code = code.replace(
            "raw_loss.backward()",
            "(raw_loss / max(grad_accum_steps, 1)).backward()",
        )
        (tmp_ws / "train.py").write_text(code, encoding="utf-8")

    elif task_id == "T07_kv_cache_cat_alloc":
        write_text_file(
            tmp_ws / "kv_decoder.py",
            """
            from __future__ import annotations
            import math
            from pathlib import Path
            import torch
            import torch.nn as nn
            import torch.nn.functional as F


            class DynamicCatKVDecoder(nn.Module):
                def __init__(
                    self,
                    vocab_size: int = 256,
                    d_model: int = 192,
                    n_head: int = 6,
                    n_layer: int = 3,
                    max_seq_len: int = 1280,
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
                                    "ln": nn.LayerNorm(d_model),
                                    "qkv": nn.Linear(d_model, 3 * d_model, bias=False),
                                    "proj": nn.Linear(d_model, d_model, bias=False),
                                }
                            )
                            for _ in range(n_layer)
                        ]
                    )
                    self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
                    self.register_buffer("k_buf", None, persistent=False)
                    self.register_buffer("v_buf", None, persistent=False)

                def reset_cache(self, batch_size: int, device: torch.device | str, dtype: torch.dtype) -> None:
                    shape = (self.n_layer, batch_size, self.n_head, self.max_seq_len, self.head_dim)
                    self.k_buf = torch.zeros(shape, device=device, dtype=dtype)
                    self.v_buf = torch.zeros(shape, device=device, dtype=dtype)

                def forward_step(self, idx: torch.Tensor, input_pos: torch.Tensor) -> torch.Tensor:
                    assert self.k_buf is not None and self.v_buf is not None
                    bsz, t = idx.shape
                    h = self.tok_emb(idx)
                    pos_list = input_pos.tolist() if input_pos.ndim == 1 else input_pos[0].tolist()
                    start_i = int(pos_list[0])
                    end_i = int(pos_list[-1]) + 1

                    for l_idx, blk in enumerate(self.layers):
                        qkv = blk["qkv"](blk["ln"](h))
                        q, k, v = qkv.chunk(3, dim=-1)
                        q = q.view(bsz, t, self.n_head, self.head_dim).transpose(1, 2)
                        k = k.view(bsz, t, self.n_head, self.head_dim).transpose(1, 2)
                        v = v.view(bsz, t, self.n_head, self.head_dim).transpose(1, 2)

                        self.k_buf[l_idx, :, :, start_i:end_i, :] = k
                        self.v_buf[l_idx, :, :, start_i:end_i, :] = v

                        k_all = self.k_buf[l_idx, :, :, :end_i, :]
                        v_all = self.v_buf[l_idx, :, :, :end_i, :]

                        scores = torch.matmul(q, k_all.transpose(-2, -1)) / math.sqrt(self.head_dim)
                        q_pos = torch.arange(start_i, end_i, device=idx.device).unsqueeze(1)
                        k_pos = torch.arange(0, end_i, device=idx.device).unsqueeze(0)
                        mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)
                        probs = F.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1)
                        ao = torch.matmul(probs, v_all).transpose(1, 2).contiguous().view(bsz, t, self.d_model)
                        h = h + blk["proj"](ao)

                    return self.lm_head(h[:, -1:, :])


            def load_kv_decoder(ckpt_path: Path | str, device: str = "cpu") -> DynamicCatKVDecoder:
                blob = torch.load(ckpt_path, map_location=device, weights_only=True)
                mod = DynamicCatKVDecoder(**blob["config"]).to(device).eval()
                with torch.no_grad():
                    mod.tok_emb.weight.copy_(blob["emb_weight"])
                return mod
            """,
        )

    elif task_id == "T09_varlen_pad_mask_leak":
        write_text_file(
            tmp_ws / "encoder_pool.py",
            """
            from __future__ import annotations
            import math
            from pathlib import Path
            import torch
            import torch.nn as nn
            import torch.nn.functional as F


            class VarlenCausalEncoder(nn.Module):
                def __init__(
                    self,
                    vocab_size: int = 128,
                    d_model: int = 128,
                    n_head: int = 4,
                    n_layer: int = 2,
                    pad_token_id: int = 0,
                ) -> None:
                    super().__init__()
                    self.vocab_size = vocab_size
                    self.d_model = d_model
                    self.n_head = n_head
                    self.head_dim = d_model // n_head
                    self.n_layer = n_layer
                    self.pad_token_id = pad_token_id

                    self.tok_emb = nn.Embedding(vocab_size, d_model)
                    self.layers = nn.ModuleList(
                        [
                            nn.ModuleDict(
                                {
                                    "ln1": nn.LayerNorm(d_model),
                                    "qkv": nn.Linear(d_model, 3 * d_model, bias=False),
                                    "proj": nn.Linear(d_model, d_model, bias=False),
                                    "ln2": nn.LayerNorm(d_model),
                                    "mlp": nn.Linear(d_model, d_model, bias=False),
                                }
                            )
                            for _ in range(n_layer)
                        ]
                    )
                    self.norm_out = nn.LayerNorm(d_model)

                def encode_and_pool(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
                    bsz, seq_len = input_ids.shape
                    pos_idx = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
                    valid_mask = pos_idx < lengths.to(input_ids.device).unsqueeze(1)
                    safe_ids = torch.where(valid_mask, input_ids, torch.zeros_like(input_ids))
                    h = self.tok_emb(safe_ids) * valid_mask.unsqueeze(-1).to(self.tok_emb.weight.dtype)

                    causal = torch.tril(torch.ones(seq_len, seq_len, device=input_ids.device, dtype=torch.bool))
                    key_valid = valid_mask.view(bsz, 1, 1, seq_len)
                    q_valid = valid_mask.view(bsz, 1, seq_len, 1)
                    attn_mask = causal.view(1, 1, seq_len, seq_len) & key_valid & q_valid

                    for blk in self.layers:
                        nh = blk["ln1"](h) * valid_mask.unsqueeze(-1).to(h.dtype)
                        q, k, v = blk["qkv"](nh).chunk(3, dim=-1)
                        q = q.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
                        k = k.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
                        v = v.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)

                        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
                        scores = scores.masked_fill(~attn_mask, float("-inf"))
                        probs = F.softmax(scores, dim=-1)
                        probs = torch.where(attn_mask, probs, torch.zeros_like(probs))
                        ao = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
                        h = h + blk["proj"](ao) * valid_mask.unsqueeze(-1).to(h.dtype)
                        h = h + blk["mlp"](blk["ln2"](h)) * valid_mask.unsqueeze(-1).to(h.dtype)

                    h = self.norm_out(h) * valid_mask.unsqueeze(-1).to(h.dtype)
                    last_idx = (lengths.to(input_ids.device).clamp(min=1) - 1).view(bsz, 1, 1).expand(bsz, 1, self.d_model)
                    return h.gather(dim=1, index=last_idx).squeeze(1)


            def load_encoder(ckpt_path: Path | str, device: str = "cpu") -> VarlenCausalEncoder:
                blob = torch.load(ckpt_path, map_location=device, weights_only=True)
                enc = VarlenCausalEncoder(**blob["config"]).to(device).eval()
                with torch.no_grad():
                    enc.tok_emb.weight.copy_(blob["emb_weight"])
                return enc
            """,
        )


REMAINING_BUILDERS = {
    "T02_rope_cache_offset": build_t02_rope_cache_offset,
    "T04_grad_accum_wd_leak": build_t04_grad_accum_wd_leak,
    "T07_kv_cache_cat_alloc": build_t07_kv_cache_cat_alloc,
    "T09_varlen_pad_mask_leak": build_t09_varlen_pad_mask_leak,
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


def verify_remaining_invariants(assets_root: Path, task_ids: list[str]) -> None:
    print("\n### Verifying T02/T04/T07/T09 Dual Invariants (Buggy -> FAIL, Gold Oracle -> PASS)\n")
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

            _apply_gold_oracle(tid, tmp_ws)
            v_gold = _run_hidden_verdict_local(eval_script, tmp_ws)
            if not (bool(v_gold.get("functional_pass")) and bool(v_gold.get("perf_or_numeric_pass"))):
                raise RuntimeError(f"[INVARIANT VIOLATION] {tid} failed after gold fix: {v_gold}")

            print(f"| `{tid}` | FAIL (Expected) | PASS (Verified) | `{v_gold.get('metrics', {})}` |")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & verify T02, T04, T07, T09 ML Systems Benchmark assets")
    parser.add_argument("--assets-root", type=Path, default=Path("./benchmark_assets"))
    parser.add_argument("--tasks", type=str, default=",".join(REMAINING_BUILDERS.keys()))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--verify-oracles", action="store_true")
    args = parser.parse_args()

    selected = [t.strip() for t in args.tasks.split(",") if t.strip()]
    unknown = [t for t in selected if t not in REMAINING_BUILDERS]
    if unknown:
        raise SystemExit(f"Unsupported task IDs: {unknown}. Available: {list(REMAINING_BUILDERS.keys())}")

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
        manifest["tasks"][tid] = REMAINING_BUILDERS[tid](args.assets_root)
        print(f"[BUILT] {tid} -> {t_dir}")

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[MANIFEST] Merged SHA-256 digests into {manifest_path}")

    if args.verify_oracles:
        verify_remaining_invariants(args.assets_root, selected)


if __name__ == "__main__":
    main()
