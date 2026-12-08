#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
curvas.py -- per-layer curves of the hidden-state reading ("curvas" = curves): mean r~ over the 6 cross-seed pairs
(condition_s vs control_s'), for layers 0..8, with the same normalization as plano.py (floor = untrained twin,
ceiling = pairs of controls, the collapse's own word set when it is involved). For the control: mean of the 3
ceiling pairs. Also writes every pair's curve (<salida>_pares.json), used by Figure 2a.

USAGE:  python curvas.py [--cache cache] [--salida results/curvas_forward.json]
"""

import os
import sys
import json
import argparse

import numpy as np

SRC = os.path.dirname(os.path.abspath(__file__))
AQUI = os.path.dirname(SRC)   # repo root
sys.path.insert(0, SRC)
import plano as P  # noqa: E402
from plano import SEEDS, V, normalizado, ck_de  # noqa: E402

CONDS = ["control", "colapso09", "deg_ent", "deg_sal", "alpha05", "ciego", "ambas_congel", "reset", "corrido"]


def curvas(D, por_par=None):
    """Mean over pairs, per layer; if por_par is a dict, every pair is stored there: {cond: {"s-s2": [layers]}}."""
    out = {}
    for c in CONDS:
        pares = V.cruzados(SEEDS)[1] if c == "control" else V.cruzados(SEEDS)[0]
        vs = [normalizado(D, c, s, s2, "forward", ck_de(c, s)) for s, s2 in pares]
        out[c] = np.mean(vs, axis=0)
        if por_par is not None:
            por_par[c] = {f"{s}-{s2}": v.tolist() for (s, s2), v in zip(pares, vs)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(AQUI, "cache"))
    ap.add_argument("--salida", default=os.path.join(AQUI, "results", "curvas_forward.json"))
    a = ap.parse_args()
    with open(os.path.join(AQUI, "results", "seleccion.json"), encoding="utf-8") as f:
        sel = json.load(f)
    lo = os.path.join(AQUI, "results", "loss")
    tocados = {}
    for s in SEEDS:
        with open(os.path.join(AQUI, "corpus", f"colapso_p09_s{s}.json"), encoding="utf-8") as f:
            r = json.load(f)
        tocados[s] = set(r["ids_muertos"]) | set(r["representantes"])

    def cargar_npz(n):
        z = np.load(os.path.join(a.cache, f"{n}.npz"))
        return {"estados": z["estados"], "js": z["js"]}

    def sin_tabla(*_):
        raise RuntimeError("curvas.py does not use the tables")

    def sin_nll(*_):
        raise RuntimeError("curvas.py does not use the loss")

    D = P.Datos(sel, cargar_npz, sin_tabla, sin_nll, np.load(os.path.join(lo, "chars_por_token_bpe.npy")),
                np.load(os.path.join(lo, "ids_bpe.npy")), None, tocados)
    pp = {}
    res = curvas(D, pp)
    for c, v in res.items():
        print(f"  {c:13s} " + " ".join(f"{x:+.2f}" for x in v))
    with open(a.salida, "w", encoding="utf-8") as f:
        json.dump({c: v.tolist() for c, v in res.items()}, f, indent=1)
    dst_pp = a.salida.replace(".json", "_pares.json")
    with open(dst_pp, "w", encoding="utf-8") as f:
        json.dump(pp, f, indent=1)
    from provenance import registrar_metadata
    registrar_metadata(a.salida, params={"cache": a.cache}, comando=sys.argv, imprimir=False)
    registrar_metadata(dst_pp, params={"cache": a.cache}, comando=sys.argv, imprimir=False)
    print(f"-> {a.salida}\n-> {dst_pp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
