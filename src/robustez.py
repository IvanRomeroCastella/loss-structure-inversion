#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
robustez.py -- robustness checks of the main plane ("robustez" = robustness), run after the main results:

  forward_cka : linear CKA (Kornblith et al. 2019), layer by layer, between the hidden states of the target words in
                the condition and in the control (centred; invariant to rotation, isotropic scale and translation).
                A global, standard measure of the field, different from our anchor-profile measure.
  forward_std : our measure (profile of Euclidean distances to anchors, Pearson per word) with every dimension
                STANDARDIZED (z-score over the 7,675 words, per model and layer) before the distances: answers the
                concern about a few dominant dimensions (Timkey & van Schijndel 2021).

Same criteria as plano.py (normalization between the untrained-twin floor and the control-control ceiling, layer
by layer; mean and worst layer over layers 1..6; complete separation; inversions). The loss axis is the same.
USAGE: python robustez.py --autotest  |  python robustez.py
       python robustez.py --cache ../cache_media --planos forward forward_cka --salida ../results/robustez_media.json
       (cache_media: a word read as the mean of its tokens)
"""

import os
import sys
import json
import argparse
from functools import lru_cache

import numpy as np

SRC = os.path.dirname(os.path.abspath(__file__))
AQUI = os.path.dirname(SRC)   # repo root: corpus/, runs/, cache/, results/
sys.path.insert(0, SRC)
import vara as V   # noqa: E402
import plano as P  # noqa: E402


def cka_lineal(X, Y):
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    num = np.linalg.norm(Y.T @ X, "fro") ** 2
    den = np.linalg.norm(X.T @ X, "fro") * np.linalg.norm(Y.T @ Y, "fro")
    return float(num / den) if den > 0 else np.nan


def estandarizar(E):
    sd = E.std(0)
    return (E - E.mean(0)) / np.where(sd > 0, sd, 1.0)


class DatosRobustez(P.Datos):
    @lru_cache(maxsize=None)
    def r(self, a, b, lectura, ck):
        if lectura not in ("forward_cka", "forward_std"):
            return super().r(a, b, lectura, ck)
        C = self.conj[ck]
        Ea, Eb = self.npz(a)["estados"], self.npz(b)["estados"]
        out = []
        for L in range(Ea.shape[0]):
            A, B = Ea[L].astype(np.float64), Eb[L].astype(np.float64)
            if lectura == "forward_cka":
                out.append(cka_lineal(A[C["obj"]], B[C["obj"]]))
            else:
                A, B = estandarizar(A), estandarizar(B)
                out.append(V.vara(V.perfiles_distancia(A, C["obj"], C["anc"]),
                                  V.perfiles_distancia(B, C["obj"], C["anc"]))[1])
        return np.array(out)


def autotest():
    print("=" * 66 + "\n  AUTOTEST robustez.py\n" + "=" * 66)
    fallos = 0

    def chequeo(n, ok):
        nonlocal fallos
        fallos += not ok
        print(f"  {n:54s} {'OK' if ok else 'FAIL'}")

    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 20)) @ rng.normal(size=(20, 20))
    Q, _ = np.linalg.qr(rng.normal(size=(20, 20)))
    chequeo("CKA(X, X) = 1", abs(cka_lineal(X, X) - 1) < 1e-12)
    chequeo("CKA invariant to rotation + scale + translation",
            abs(cka_lineal(X, 3 * X @ Q + 5) - 1) < 1e-9)
    chequeo("CKA against independent noise is small", cka_lineal(X, rng.normal(size=(300, 20))) < 0.2)
    S = np.diag(rng.uniform(0.1, 50, 20))
    obj, anc = np.arange(50, 300), np.arange(50)
    r = V.vara(V.perfiles_distancia(estandarizar(X), obj, anc),
               V.perfiles_distancia(estandarizar(X @ S + 7), obj, anc))[1]
    chequeo("standardized measure invariant to scaling each dimension", abs(r - 1) < 1e-9)
    print("=" * 66 + f"\n  AUTOTEST: {'ALL OK' if fallos == 0 else str(fallos) + ' FAILURE(S)'}\n" + "=" * 66)
    return fallos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(AQUI, "cache"))
    ap.add_argument("--planos", nargs="+", default=["forward_cka", "forward_std"])
    ap.add_argument("--salida", default=os.path.join(AQUI, "results", "robustez.json"))
    ap.add_argument("--autotest", action="store_true")
    a = ap.parse_args()
    if a.autotest:
        return 1 if autotest() else 0
    with open(os.path.join(AQUI, "results", "seleccion.json"), encoding="utf-8") as f:
        sel = json.load(f)
    lo = os.path.join(AQUI, "results", "loss")
    with open(os.path.join(lo, "streams.json"), encoding="utf-8") as f:
        st = json.load(f)
    toc = {}
    for s in P.SEEDS:
        with open(os.path.join(AQUI, "corpus", f"colapso_p09_s{s}.json"), encoding="utf-8") as f:
            r = json.load(f)
        toc[s] = set(r["ids_muertos"]) | set(r["representantes"])
    D = DatosRobustez(sel, lambda n: dict(np.load(os.path.join(a.cache, f"{n}.npz"))), None,
                      lambda n: np.load(os.path.join(lo, f"{n}.npz"))["nll"],
                      np.load(os.path.join(lo, "chars_por_token_bpe.npy")), np.load(os.path.join(lo, "ids_bpe.npy")),
                      st["chars_texto"], toc)
    res = P.armar(D, planos=tuple(a.planos))
    for plano, pl in res.items():
        print(f"\n=== {plano} ===")
        for c, v in pl["contra_control"].items():
            print(f"  {c:13s} y_mean {v['y_area']:.3f} y_worst {v['y_peor']:.3f} | structure {v['tejido']} | {v['patron']}")
        for k, v in pl["pares"].items():
            print(f"  {k:22s} structure {v['tejido']} -> {v['patron']}")
        print(f"  C1: {pl['C1']}\n  C2: {pl['C2']}")
    dst = a.salida
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    from provenance import registrar_metadata
    registrar_metadata(dst, params={"nota": "robustness check run after the main results", "cache": a.cache,
                                    "planos": a.planos}, comando=sys.argv, imprimir=False)
    print(f"\n-> {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
