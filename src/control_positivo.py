#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
control_positivo.py -- positive control of the similarity measure (Appendix A): does it read structure that is known
to be there, and does it stay silent where there is none?

Substrate with KNOWN TRUTH: small transformers trained on (a + b) mod 113 until they grok (entrenar_grok.py, seeds 0, 1,
2). Grokked networks of this kind place the numbers on a few circles of known frequencies (the "clock"; Nanda et
al. 2023, Zhong et al. 2023). Exactly the same measure as the paper (vara.py: profile against anchors, distances /
JS, Pearson per unit). On the side of the truth, the same profile computed on the planted structure.

CHECKS (each with its pass threshold):
  A. Table (unit = number; 38 anchors = multiples of 3, 75 targets):
     A1 grokked s0 (step 40000) vs ITS clock (its key frequencies)        r >= 0.80
     A2 grokked s0 vs the number line (numeric closeness, frequency 1)    |r| < 0.20
     A3 untrained (step 0) vs the grokked clock                           |r| < 0.20
     A4 memorizing (step 500) vs the clock                                r < 0.50
     A5 permuted floor of the grokked table vs its clock                  |r| < 0.10
  B. Hidden states at the "=" position (3000 pairs; unit = value, state averaged over the pairs with that value,
     the analogue of averaging a word's occurrences; 38 anchors, 75 targets):
     B1 block 2, unit = sum, vs the clock of the sum                      r >= 0.80
     B2 block 1, unit = b,   vs the clock of b                            r >= 0.50
     B3 block 2, unit = a,   vs the clock of a                            r < B1
  C. JS (unit = pair (a, b); 300 targets from the UNSEEN split; 113 anchors from the seen split, one per sum;
     truth = 0 same sum, 1 different sum):
     C1 grokked s0 (step 40000)                                           r >= 0.90
     C2 memorizing (step 500)                                             r < 0.50
  D. Across grokked seeds (step 10000; they choose different frequencies):
     D1 table, model vs model (distances)                                 |r| < 0.30
     D2 JS by pairs, model vs model                                       r >= 0.90

USAGE: python control_positivo.py      (CPU, ~1 min; writes results/control_positivo.json)
"""

import os
import sys
import json

import numpy as np
import torch

SRC = os.path.dirname(os.path.abspath(__file__))
AQUI = os.path.dirname(SRC)   # repo root: corpus/, runs/, cache/, results/
GROK = os.path.join(AQUI, "runs_grok")   # written by entrenar_grok.py
sys.path.insert(0, SRC)
import vara as V                                       # noqa: E402
from entrenar_grok import Grok, datos, P               # noqa: E402

NUM = np.arange(P)
ANC = NUM[NUM % 3 == 0]                                # 38 anchors
OBJ = NUM[NUM % 3 != 0]                                # 75 targets


def ck(seed, paso):
    return torch.load(os.path.join(GROK, f"grok_s{seed}", f"ckpt_{paso:06d}.pt"),
                      map_location="cpu", weights_only=False)["modelo"]


def claves(E, n=3):
    F = np.fft.fft(E - E.mean(0), axis=0)
    e = (np.abs(F) ** 2).sum(1)
    pliegue = np.zeros(P // 2 + 1)
    for k in range(P):
        pliegue[min(k, P - k)] += e[k]
    pliegue[0] = 0
    ks = [int(k) for k in np.argsort(pliegue)[::-1][:n]]
    return ks, [float(pliegue[k] / pliegue.sum()) for k in ks]


def reloj(vals, ks, pesos):
    vals = np.asarray(vals, float)
    return np.concatenate([np.sqrt(w) * np.stack([np.cos(2 * np.pi * k * vals / P),
                                                  np.sin(2 * np.pi * k * vals / P)], 1)
                           for k, w in zip(ks, pesos)], 1)


@torch.no_grad()
def forward(sd, a, b):
    m = Grok()
    m.load_state_dict(sd)
    m.eval()
    x = torch.stack([torch.tensor(a), torch.tensor(b), torch.full((len(a),), P)], 1)
    h = m.emb(x) + m.pos.weight[None, :3]
    capas = []
    for blk in m.bloques:
        h = blk(h)
        capas.append(h[:, -1].double().numpy())
    return capas, torch.softmax(m.unemb(h[:, -1]).double(), -1).numpy()


def promedio_por(valores, H):
    return np.stack([H[valores == v].mean(0) for v in NUM])


def r_geo(XA, XB, obj=OBJ, anc=ANC):
    return V.vara(V.perfiles_distancia(XA, obj, anc), V.perfiles_distancia(XB, obj, anc))[1]


def main():
    res, rng = {}, np.random.default_rng(0)
    E40 = ck(0, 40000)["emb.weight"].numpy()[:P].astype(np.float64)
    ks, pesos = claves(E40)
    R = reloj(NUM, ks, pesos)
    res["frecuencias_s0"] = ks
    print(f"  s0 key frequencies {ks}")

    # ---------------- A: table
    tab = lambda s, p: ck(s, p)["emb.weight"].numpy()[:P].astype(np.float64)
    pA, pR = V.perfiles_distancia(E40, OBJ, ANC), V.perfiles_distancia(R, OBJ, ANC)
    res["A1_grok_vs_su_reloj"] = V.vara(pA, pR)[1]
    res["A2_grok_vs_recta"] = r_geo(E40, reloj(NUM, [1], [1.0]))
    res["A3_virgen_vs_reloj"] = r_geo(tab(0, 0), R)
    res["A4_memorizando_vs_reloj"] = r_geo(tab(0, 500), R)
    res["A5_piso_permutado"] = V.piso_permutado(pA, pR, rng)

    # ---------------- B: hidden states at "="
    a, b = rng.integers(0, P, 3000), rng.integers(0, P, 3000)
    c = (a + b) % P
    capas, _ = forward(ck(0, 40000), a, b)
    res["B1_bloque2_suma_vs_reloj_suma"] = r_geo(promedio_por(c, capas[1]), R)
    res["B2_bloque1_b_vs_reloj_b"] = r_geo(promedio_por(b, capas[0]), R)
    res["B3_bloque2_a_vs_reloj_a"] = r_geo(promedio_por(a, capas[1]), R)

    # ---------------- C: JS by pairs, truth = same sum
    x, y, itr, ite = datos(P, 0.3, 0, "cpu")
    itr, ite = itr.numpy(), ite.numpy()
    ga, gb = x[:, 0].numpy(), x[:, 1].numpy()
    suma = (ga + gb) % P
    objp = rng.choice(ite, 300, replace=False)
    ancp = np.array([itr[suma[itr] == s][0] for s in NUM])   # one seen anchor per sum
    idx = np.concatenate([objp, ancp])
    o, an = np.arange(300), np.arange(300, 300 + P)
    verdad = (suma[idx][o][:, None] != suma[idx][an][None, :]).astype(float)

    def js_vs_verdad(sd):
        _, pr = forward(sd, ga[idx], gb[idx])
        return V.vara(V.perfiles_js(pr, o, an), verdad)[1], pr

    res["C1_grok_js_vs_verdad"], _ = js_vs_verdad(ck(0, 40000))
    res["C2_memorizando_js_vs_verdad"], _ = js_vs_verdad(ck(0, 500))

    # ---------------- D: across grokked seeds (step 10000)
    res["frecuencias_por_semilla"] = {s: claves(tab(s, 10000))[0] for s in (0, 1, 2)}
    res["D1_tabla_entre_semillas"], res["D2_js_entre_semillas"] = {}, {}
    prs = {s: forward(ck(s, 10000), ga[idx], gb[idx])[1] for s in (0, 1, 2)}
    for s, t in ((0, 1), (0, 2), (1, 2)):
        res["D1_tabla_entre_semillas"][f"{s}-{t}"] = r_geo(tab(s, 10000), tab(t, 10000))
        res["D2_js_entre_semillas"][f"{s}-{t}"] = V.vara(V.perfiles_js(prs[s], o, an),
                                                       V.perfiles_js(prs[t], o, an))[1]

    pred = {
        "A1_grok_vs_su_reloj": lambda r: r >= 0.80,
        "A2_grok_vs_recta": lambda r: abs(r) < 0.20,
        "A3_virgen_vs_reloj": lambda r: abs(r) < 0.20,
        "A4_memorizando_vs_reloj": lambda r: r < 0.50,
        "A5_piso_permutado": lambda r: abs(r) < 0.10,
        "B1_bloque2_suma_vs_reloj_suma": lambda r: r >= 0.80,
        "B2_bloque1_b_vs_reloj_b": lambda r: r >= 0.50,
        "B3_bloque2_a_vs_reloj_a": lambda r: r < res["B1_bloque2_suma_vs_reloj_suma"],
        "C1_grok_js_vs_verdad": lambda r: r >= 0.90,
        "C2_memorizando_js_vs_verdad": lambda r: r < 0.50,
        "D1_tabla_entre_semillas": lambda d: all(abs(v) < 0.30 for v in d.values()),
        "D2_js_entre_semillas": lambda d: all(v >= 0.90 for v in d.values()),
    }
    res["predicciones"] = {}
    print()
    for k, f in pred.items():
        ok = bool(f(res[k]))
        res["predicciones"][k] = ok
        v = res[k] if not isinstance(res[k], dict) else {kk: round(vv, 3) for kk, vv in res[k].items()}
        print(f"  {k:34s} {v if isinstance(v, dict) else f'{v:+.3f}'}   {'PASS' if ok else 'FAIL'}")
    print(f"\n  frequencies per seed (step 10000): {res['frecuencias_por_semilla']}")
    print(f"  checks passed: {sum(res['predicciones'].values())}/{len(pred)}")

    os.makedirs(os.path.join(AQUI, "results"), exist_ok=True)
    dst = os.path.join(AQUI, "results", "control_positivo.json")
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=float)
    try:
        from provenance import registrar_metadata
        registrar_metadata(dst, params={"fuente": "runs_grok/grok_s0, grok_s1, grok_s2",
                                        "anclas": ANC.tolist()}, comando=sys.argv, imprimir=False)
    except ImportError:
        pass
    print(f"  -> {dst}")


if __name__ == "__main__":
    main()
