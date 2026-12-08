"""
modelo.py -- the small decoder-only transformer shared by every condition of the paper ("modelo" = model).

  * UNTIED tables: the input table (wte) and the output table (lm_head) are two independent matrices. This is what
    makes it possible to degrade one without touching the other. No weight tying.
  * Merged ("dead") ids of the collapse never receive or contribute gradient:
      - output: their logits are set to -inf before the softmax (a mask over lm_head);
      - input: their rows are never indexed (the tokenized corpus does not contain them), and a gradient hook zeroes
        them anyway.
    The tables keep their NOMINAL size V x d (they do not shrink), so id k is the same string in every model.

Architecture: GPT-style causal decoder; with the paper's settings (d_model 768, 8 layers, 8 heads, context 512,
V = 16000) it has 81.7M parameters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ConfigModelo:
    vocab_size: int          # NOMINAL V (does not shrink)
    d_model: int = 768
    n_capas: int = 8         # layers
    n_cabezas: int = 8       # heads
    contexto: int = 512      # context
    dropout: float = 0.0
    bias: bool = True

    def params_no_embedding(self) -> int:
        """Approximate number of NON-embedding parameters."""
        d = self.d_model
        # per layer: attention (qkv + proj) = 4*d*d ; mlp (4d) = 2 * d*4d = 8*d*d
        por_capa = 4 * d * d + 8 * d * d
        return por_capa * self.n_capas


class BloqueCausal(nn.Module):
    def __init__(self, cfg: ConfigModelo):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model, bias=cfg.bias)
        self.attn = nn.MultiheadAttention(
            cfg.d_model, cfg.n_cabezas, dropout=cfg.dropout,
            bias=cfg.bias, batch_first=True,
        )
        self.ln2 = nn.LayerNorm(cfg.d_model, bias=cfg.bias)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, 4 * cfg.d_model, bias=cfg.bias),
            nn.GELU(),
            nn.Linear(4 * cfg.d_model, cfg.d_model, bias=cfg.bias),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x, mask_causal):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=mask_causal, need_weights=False)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x


class TransformerGemelo(nn.Module):
    """GPT-style decoder with UNTIED tables and a mask for merged ("dead") ids."""

    def __init__(self, cfg: ConfigModelo):
        super().__init__()
        self.cfg = cfg

        # ── UNTIED tables: two independent matrices ──
        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_model)   # input table
        self.wpe = nn.Embedding(cfg.contexto, cfg.d_model)     # positions
        self.drop = nn.Dropout(cfg.dropout)
        self.bloques = nn.ModuleList([BloqueCausal(cfg) for _ in range(cfg.n_capas)])
        self.ln_f = nn.LayerNorm(cfg.d_model, bias=cfg.bias)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)  # output table
        # NO tying: self.lm_head.weight is NOT self.wte.weight

        # ── mask of merged ids: a buffer, not a parameter ──
        # True at merged ids; their logits go to -inf. Set with set_muertos().
        self.register_buffer(
            "mask_muertos", torch.zeros(cfg.vocab_size, dtype=torch.bool), persistent=True
        )
        # defaults in case forward runs before set_muertos (control, no collapse)
        self._hay_muertos = False
        self.register_buffer(
            "_mask_muertos_col", torch.zeros(1, 1, cfg.vocab_size, dtype=torch.bool),
            persistent=False,
        )

        self.apply(self._init_pesos)
        # scaled initialization of the residual projections (GPT-2 style)
        for nombre, p in self.named_parameters():
            if nombre.endswith("mlp.2.weight") or nombre.endswith("attn.out_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_capas))

    def _init_pesos(self, mod):
        if isinstance(mod, nn.Linear):
            nn.init.normal_(mod.weight, mean=0.0, std=0.02)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)
        elif isinstance(mod, nn.Embedding):
            nn.init.normal_(mod.weight, mean=0.0, std=0.02)

    def set_muertos(self, ids_muertos: torch.Tensor) -> None:
        """Register the merged ids of the collapse. Their logits will be -inf.

        Called ONCE after building the model, with the merged ids of the collapse realization. For every other
        condition it is called with an empty tensor: no merged id.
        """
        m = torch.zeros(self.cfg.vocab_size, dtype=torch.bool)
        if ids_muertos is not None and len(ids_muertos) > 0:
            m[ids_muertos.long()] = True
        self.mask_muertos.copy_(m.to(self.mask_muertos.device))
        # Python flag (not a GPU tensor) so that forward can decide on masking without synchronizing; and the mask
        # already shaped as a column (1, 1, V) for masked_fill.
        self._hay_muertos = bool(m.any().item())   # evaluated ONCE, here, not in forward
        self.register_buffer(
            "_mask_muertos_col", self.mask_muertos[None, None, :], persistent=False
        )
        # cut the gradient of the merged rows of wte:
        # - lm_head: the -inf mask in forward already does it (no gradient flows through -inf columns)
        # - wte: those rows are never indexed (the corpus does not contain them); the hook guards against a merged
        #        id slipping in through a bug.
        # A precomputed float multiplier (1 alive / 0 merged); the hook only multiplies: no .any(), no branches, no
        # clone, so it never forces a GPU synchronization.
        keep = (~self.mask_muertos).to(self.wte.weight.dtype)[:, None]  # (V,1)
        self.register_buffer("_keep_wte", keep, persistent=False)
        self._registrar_hook_wte()

    def _registrar_hook_wte(self):
        """Light hook: multiplies the gradient of wte by the keep mask. Redundant with 'never indexed'; it guards
        against a bug in the corpus."""
        if getattr(self, "_hook_wte", None) is not None:
            self._hook_wte.remove()
        self._hook_wte = self.wte.weight.register_hook(lambda g: g * self._keep_wte)

    def _mask_causal(self, T, dev):
        """Cached causal mask (avoids rebuilding it at every forward)."""
        c = getattr(self, "_cache_mask", None)
        if c is None or c.size(0) < T or c.device != dev:
            self._cache_mask = torch.triu(
                torch.full((T, T), float("-inf"), device=dev), diagonal=1
            )
        return self._cache_mask[:T, :T]

    def forward(self, idx, targets=None):
        B, T = idx.shape
        dev = idx.device
        pos = torch.arange(T, device=dev)
        x = self.drop(self.wte(idx) + self.wpe(pos)[None, :, :])
        mask_causal = self._mask_causal(T, dev)
        for blk in self.bloques:
            x = blk(x, mask_causal)
        x = self.ln_f(x)
        logits = self.lm_head(x)                     # (B, T, V)

        # ── mask of merged ids: -inf in their columns ──
        # No .any() here (it would synchronize at every forward); self._hay_muertos is a Python bool set in
        # set_muertos.
        if self._hay_muertos:
            logits = logits.masked_fill(self._mask_muertos_col, float("-inf"))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-1,
            )
        return logits, loss

    @torch.no_grad()
    def generar(self, idx, max_nuevos, temp=1.0, top_k=None):
        """Simple autoregressive generation (a quick coherence check)."""
        for _ in range(max_nuevos):
            idx_cond = idx[:, -self.cfg.contexto:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temp
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            idx_sig = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, idx_sig], dim=1)
        return idx
