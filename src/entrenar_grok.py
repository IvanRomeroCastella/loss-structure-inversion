"""
entrenar_grok.py -- small transformer (~1.6M parameters) trained on (a + b) mod p until it groks ("entrenar" =
train). Substrate of the positive control (control_positivo.py).

Input [a, b, =] (= is token p); the sum is predicted at the last position. Two blocks, width 256, four heads, MLP
1024, no LayerNorm, untied embedding and unembedding, learned positions (3 places). AdamW lr 1e-3, weight decay 1.0,
betas (0.9, 0.98), full batch, 30% of the table for training. Checkpoints in runs_grok/grok_s<seed>/.
Runs on the GPU when one is available, otherwise on the CPU (the paper's checkpoints were trained on the GPU).

USAGE: python entrenar_grok.py [--pasos 40000] [--seed 0]     (the paper uses seeds 0, 1 and 2)
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn as nn

SRC = os.path.dirname(os.path.abspath(__file__))
AQUI = os.path.dirname(SRC)   # repo root
sys.path.insert(0, SRC)
from provenance import registrar_metadata  # noqa: E402

P = 113


class Bloque(nn.Module):
    def __init__(self, d, h, dm):
        super().__init__()
        self.h, self.dh = h, d // h
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.mlp_in = nn.Linear(d, dm)
        self.mlp_out = nn.Linear(dm, d)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, -1)
        f = lambda t: t.view(B, T, self.h, self.dh).transpose(1, 2)
        q, k, v = f(q), f(k), f(v)
        a = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh)
        a = a.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1), float("-inf"))
        y = (a.softmax(-1) @ v).transpose(1, 2).reshape(B, T, D)
        x = x + self.o(y)
        return x + self.mlp_out(torch.relu(self.mlp_in(x)))


class Grok(nn.Module):
    def __init__(self, d=256, capas=2, h=4, dm=1024, p=P):
        super().__init__()
        self.emb = nn.Embedding(p + 1, d)
        self.pos = nn.Embedding(3, d)
        self.bloques = nn.ModuleList([Bloque(d, h, dm) for _ in range(capas)])
        self.unemb = nn.Linear(d, p, bias=False)
        for prm in self.parameters():
            if prm.dim() > 1:
                nn.init.normal_(prm, 0, 1 / math.sqrt(prm.shape[-1]))

    def forward(self, x):
        h = self.emb(x) + self.pos.weight[None, : x.shape[1]]
        for b in self.bloques:
            h = b(h)
        return self.unemb(h[:, -1])


REGLAS = {
    "suma": lambda a, b, p: (a + b) % p,
}


def datos(p, frac, seed, dev, tarea="suma"):
    a, b = torch.meshgrid(torch.arange(p), torch.arange(p), indexing="ij")
    a, b = a.reshape(-1), b.reshape(-1)
    x = torch.stack([a, b, torch.full_like(a, p)], 1)
    y = REGLAS[tarea](a, b, p)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(p * p, generator=g)
    n = int(frac * p * p)
    return x.to(dev), y.to(dev), perm[:n].to(dev), perm[n:].to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasos", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frac", type=float, default=0.3)
    ap.add_argument("--out", default=os.path.join(AQUI, "runs_grok"))
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    x, y, itr, ite = datos(P, a.frac, a.seed, dev)
    m = Grok().to(dev)
    n_par = sum(p.numel() for p in m.parameters())
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1.0, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10))
    rd = os.path.join(a.out, f"grok_s{a.seed}")
    os.makedirs(rd, exist_ok=True)
    guardar = sorted(set([0, 10, 30, 100, 300] + list(range(500, a.pasos + 1, 500))))
    curva = []
    t0 = time.time()
    print(f"  {n_par:,} parameters | train {len(itr)} | test {len(ite)}", flush=True)
    for paso in range(a.pasos + 1):
        if paso in guardar:
            torch.save(dict(modelo=m.state_dict(), paso=paso, seed=a.seed, p=P, frac=a.frac),
                       os.path.join(rd, f"ckpt_{paso:06d}.pt"))
        m.train()
        loss = nn.functional.cross_entropy(m(x[itr]), y[itr])
        if paso < a.pasos:
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if paso % 100 == 0:
            m.eval()
            with torch.no_grad():
                lo = m(x)
                lte = float(nn.functional.cross_entropy(lo[ite], y[ite]))
                acc_tr = float((lo[itr].argmax(-1) == y[itr]).float().mean())
                acc_te = float((lo[ite].argmax(-1) == y[ite]).float().mean())
            curva.append(dict(paso=paso, loss_train=float(loss.detach()), loss_test=lte, acc_train=acc_tr, acc_test=acc_te,
                              norma=float(sum((p ** 2).sum() for p in m.parameters()) ** 0.5)))
            if paso % 2000 == 0:
                print(f"  step {paso:6d}  train {float(loss.detach()):.4f} ({100*acc_tr:5.1f}%)  test {lte:.4f} "
                      f"({100*acc_te:5.1f}%)  ({time.time()-t0:.0f}s)", flush=True)
    with open(os.path.join(rd, "curva.json"), "w") as f:
        json.dump(dict(n_parametros=n_par, curva=curva, args=vars(a)), f)
    registrar_metadata(os.path.join(rd, "curva.json"), fuentes=None, params=vars(a), comando=sys.argv, imprimir=False)


if __name__ == "__main__":
    main()
