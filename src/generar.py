#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
generar.py -- prompts, decoding and batched generation ("generar" = generate): the library used by circuito.py
(free generation, Section 5.3, Table 2, Appendix C). It has no experiment of its own; run it with --autotest.

PROMPTS: validation documents 0, 20, ..., 1980 (100). Prompt = the first 200 characters, cut back to the last word
boundary (it ends right after a word). Same string for every model; each model tokenizes it with its own
tokenizer (bpe with its leading space; collapse = bpe + remapping). SHIFTED ("corrido"): its trigram grid is
anchored at the start of the document, and a prompt ending in the middle of a trigram would give it a last token it
never saw in training, so circuito.py cuts its prompt to the last multiple of 3 characters.
GENERATION: generar_lote() extends a batch of prompts token by token with a sliding context of CTX tokens, by
sampling at a given temperature (or by argmax when no temperature is given, which the autotest uses), never emitting
a merged ("dead") id of the collapse. reset/shifted: ids -> bytes -> UTF-8 with replacement (Decodificador).

USAGE:  python generar.py --autotest
"""

import os
import sys
import argparse

import numpy as np
import torch

SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)

SEEDS = (42, 43, 44)
CONDICIONES = ["control", "colapso09", "deg_ent", "deg_sal", "alpha05", "ciego", "ambas_congel",
               "reset", "corrido"]
N_CHARS_PROMPT, N_CHARS_GEN, MAX_NUEVOS, CTX = 200, 600, 400, 512


def prompts(textos):
    out = []
    for d in range(0, 2000, 20):
        t = textos[d]
        k = N_CHARS_PROMPT
        while k > 0 and not (t[k - 1:k].strip() and (k >= len(t) or t[k].isspace())):
            k -= 1
        out.append({"doc": d, "corte": k, "prompt": t[:k], "real": t[k:k + N_CHARS_GEN]})
    return out


class Decodificador:
    def __init__(self, tk):
        self.tk = tk
        if tk.tipo in ("reset", "corrido"):
            self.inv = [bytes([b]) for b in range(256)] + [p.encode("utf-8") for p in
                                                          sorted(tk.vocab, key=tk.vocab.get)]

    def __call__(self, ids):
        if self.tk.tipo in ("bpe", "colapso"):
            return self.tk.tok.decode([int(i) for i in ids])
        return b"".join(self.inv[int(i)] for i in ids).decode("utf-8", errors="replace")


@torch.no_grad()
def generar_lote(modelo, prompts_ids, dev, temperatura=None, gen=None, parar=None):
    """Greedy (or sampled) batched generation with right padding; logits only at the last real position."""
    seqs = [list(map(int, p)) for p in prompts_ids]
    n0 = [len(s) for s in seqs]
    activos = list(range(len(seqs)))
    for _ in range(MAX_NUEVOS):
        if not activos:
            break
        entrada = {i: seqs[i][-CTX:] for i in activos}            # sliding window beyond the context
        T = max(len(e) for e in entrada.values())
        x = torch.zeros(len(activos), T, dtype=torch.long)
        for r, i in enumerate(activos):
            x[r, :len(entrada[i])] = torch.tensor(entrada[i])
        x = x.to(dev)
        ult = torch.tensor([min(len(seqs[i]), CTX) - 1 for i in activos], device=dev)
        h = modelo.drop(modelo.wte(x) + modelo.wpe(torch.arange(T, device=dev))[None])
        mask = modelo._mask_causal(T, dev)
        for blk in modelo.bloques:
            h = blk(h, mask)
        lg = modelo.lm_head(modelo.ln_f(h[torch.arange(len(activos), device=dev), ult])).double()
        if modelo._hay_muertos:
            lg = lg.masked_fill(modelo.mask_muertos[None, :], float("-inf"))
        if temperatura is None:
            nxt = lg.argmax(-1)
        else:
            nxt = torch.multinomial(torch.softmax(lg / temperatura, -1).cpu(), 1, generator=gen)[:, 0]
        for r, i in enumerate(activos):
            seqs[i].append(int(nxt[r]))
        activos = [i for i in activos if not (parar and parar(i, seqs[i][n0[i]:]))]
    return [s[n0[k]:] for k, s in enumerate(seqs)]


# ============================================================ autotest
def autotest():
    print("=" * 70 + "\n  AUTOTEST generar.py (CPU)\n" + "=" * 70)
    fallos = 0

    def chequeo(n, ok):
        nonlocal fallos
        fallos += not ok
        print(f"  {n:60s} {'OK' if ok else 'FAIL'}")

    textos = ["word " * 100] * 2000
    textos[0] = "x" * 50 + " " + "abcdefghij " * 30
    ps = prompts(textos)
    chequeo("100 prompts, <= 200 characters, ending after a word",
            len(ps) == 100 and all(len(p["prompt"]) <= 200 and p["prompt"][-1:].strip()
                                   and (p["corte"] == len(textos[p["doc"]]) or textos[p["doc"]][p["corte"]].isspace())
                                   for p in ps))
    from modelo import ConfigModelo, TransformerGemelo
    torch.manual_seed(0)
    m = TransformerGemelo(ConfigModelo(vocab_size=40, d_model=32, n_capas=2, n_cabezas=4, contexto=32)).eval()
    m.set_muertos(torch.tensor([7]))
    pr = [np.array([1, 2, 3]), np.array([5, 6, 7 - 1, 8, 9, 10])]
    global MAX_NUEVOS, CTX
    MAX_NUEVOS, CTX = 40, 32
    lote = generar_lote(m, pr, torch.device("cpu"))
    uno = [generar_lote(m, [p], torch.device("cpu"))[0] for p in pr]
    ref = []
    with torch.no_grad():
        for p in pr:
            s = list(map(int, p))
            for _ in range(MAX_NUEVOS):
                lg = m(torch.tensor([s[-CTX:]]))[0][0, -1]
                s.append(int(lg.argmax()))
            ref.append(s[len(p):])
    chequeo("batched argmax == one at a time == hand-written generate (window > context)",
            lote == uno == ref)
    chequeo("never generates a merged (dead) id", all(7 not in g for g in lote))
    print("=" * 70 + f"\n  AUTOTEST: {'ALL OK' if fallos == 0 else str(fallos) + ' FAILURE(S)'}\n" + "=" * 70)
    return fallos


def main():
    ap = argparse.ArgumentParser(description="Library for circuito.py; only --autotest runs on its own.")
    ap.add_argument("--autotest", action="store_true")
    a = ap.parse_args()
    if not a.autotest:
        ap.print_help()
        return 2
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return 1 if autotest() else 0


if __name__ == "__main__":
    sys.exit(main())
