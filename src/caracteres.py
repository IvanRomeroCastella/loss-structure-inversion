#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
caracteres.py -- token-based quantities put on a per-character footing ("caracteres" = characters). Two readings
quoted in the text:

1. SEGMENTATION AT AN EQUAL NUMBER OF CHARACTERS SEEN (Section 6). Characters seen at step t = t * 16 * 512 *
   (characters per training token of that tokenizer and seed). The bits per character of the shifted model
   ("corrido") are interpolated linearly between its checkpoints (22000..30000) at the point where it had seen as
   many characters as reset at step 30000. D_s = bpc(reset@30000) - bpc(shifted@t*); verdict with
   vara.loss_ruido_difs against the differences between the BPE controls. Also: passes over the training data at
   step 30000 for the BPE, reset and shifted corpora (tokens seen / tokens in the corpus).
2. THE COLLAPSE IN ITS OWN VOCABULARY (Section 6). The validation loss the collapsed model reports during training
   is computed against the collapsed targets. Its gap to the control's (same seed, same sampled validation windows,
   step 30000, nats per token) is converted to bits per character with the average characters per BPE token of the
   validation text: an approximate conversion, quoted in the text as "about".

USAGE: python caracteres.py --autotest  |  python caracteres.py
"""

import os
import sys
import json
import itertools
import argparse

import numpy as np

SRC = os.path.dirname(os.path.abspath(__file__))
AQUI = os.path.dirname(SRC)   # repo root: corpus/, runs/, cache/, results/
sys.path.insert(0, SRC)
import vara as V  # noqa: E402

SEEDS = (42, 43, 44)
PASOS_CK = (22000, 24000, 26000, 28000, 30000)
PASOS, LOTE, CONTEXTO = 30000, 16, 512


def interpolar(pasos, valores, t):
    return float(np.interp(t, pasos, valores))


def nats_por_ficha_a_bpc(nats, chars_por_ficha):
    return nats / np.log(2) / chars_por_ficha


def ultima_loss_val(curva):
    """loss_val at the last step of a run's curva.jsonl."""
    with open(curva, encoding="utf-8") as f:
        filas = [json.loads(l) for l in f if l.strip()]
    ult = max(filas, key=lambda r: r["paso"])
    if ult["paso"] != PASOS:
        raise RuntimeError(f"{curva}: last step {ult['paso']}, expected {PASOS}")
    return float(ult["loss_val"])


# ============================================================ autotest
def autotest():
    print("=" * 66 + "\n  AUTOTEST caracteres.py\n" + "=" * 66)
    fallos = 0

    def chequeo(n, ok):
        nonlocal fallos
        fallos += not ok
        print(f"  {n:54s} {'OK' if ok else 'FAIL'}")

    chequeo("linear interpolation between checkpoints", interpolar([2, 4], [10.0, 6.0], 3) == 8.0)
    chequeo("ln 2 nats per token of 1 character = 1 bit per character",
            abs(nats_por_ficha_a_bpc(np.log(2), 1.0) - 1.0) < 1e-12)
    chequeo("2 ln 2 nats per token of 4 characters = 0.5 bpc", abs(nats_por_ficha_a_bpc(2 * np.log(2), 4.0) - 0.5) < 1e-12)
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "curva.jsonl")
        with open(p, "w") as f:
            f.write(json.dumps({"paso": 2000, "loss_val": 5.0}) + "\n" + json.dumps({"paso": 30000, "loss_val": 3.5}) + "\n")
        chequeo("loss_val read at step 30000", ultima_loss_val(p) == 3.5)
    print("=" * 66 + f"\n  AUTOTEST: {'ALL OK' if fallos == 0 else str(fallos) + ' FAILURE(S)'}\n" + "=" * 66)
    return fallos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(AQUI, "runs"))
    ap.add_argument("--autotest", action="store_true")
    a = ap.parse_args()
    if a.autotest:
        return 1 if autotest() else 0
    lo = os.path.join(AQUI, "results", "loss")
    with open(os.path.join(lo, "streams.json"), encoding="utf-8") as f:
        streams = json.load(f)
    nll = lambda n: np.load(os.path.join(lo, f"{n}.npz"))["nll"]
    res = {"caracteres_vistos": {}, "pasadas": {}, "colapso_vocab_propio": {}}

    # 1. segmentation at an equal number of characters seen, and passes over the data
    bpc = lambda n: float(np.nansum(nll(n)[1:]) / np.log(2) / streams["chars_texto"])
    Lc = [bpc(f"control_s{s}") for s in SEEDS]
    difs = [abs(x - y) for x, y in itertools.combinations(Lc, 2)]
    deltas = []
    vistos = PASOS * LOTE * CONTEXTO
    for s in SEEDS:
        with open(os.path.join(AQUI, "corpus", f"texto_s{s}.jsonl"), encoding="utf-8") as f:
            chars = sum(len(json.loads(l)["text"]) for l in f)
        fichas = {c: np.load(os.path.join(AQUI, "corpus", f"train_{c}_s{s}.npy"), mmap_mode="r").size
                  for c in ("bpe", "reset", "corrido")}
        res["pasadas"][s] = {c: vistos / n for c, n in fichas.items()}
        cpt = {c: chars / fichas[c] for c in ("reset", "corrido")}
        t_star = vistos * cpt["reset"] / (LOTE * CONTEXTO * cpt["corrido"])
        curva = [bpc(f"corrido_s{s}" + ("" if p == PASOS else f"_paso{p}")) for p in PASOS_CK]
        b_corr = interpolar(PASOS_CK, curva, t_star)
        b_reset = bpc(f"reset_s{s}")
        deltas.append(b_reset - b_corr)
        res["caracteres_vistos"][s] = {"chars_por_token": cpt, "paso_equivalente_corrido": t_star,
                                       "bpc_reset_30000": b_reset, "bpc_corrido_equivalente": b_corr,
                                       "bpc_corrido_30000": curva[-1]}
        print(f"  characters seen s{s}: shifted model at the equivalent step {t_star:,.0f} | reset {b_reset:.4f} "
              f"vs shifted {b_corr:.4f} (at 30000: {curva[-1]:.4f}) | passes "
              + " ".join(f"{c} {v:.2f}" for c, v in res["pasadas"][s].items()))
    res["caracteres_vistos"]["veredicto"] = V.loss_ruido_difs(deltas, difs)
    res["caracteres_vistos"]["deltas"] = deltas
    for k in ("bpc_reset_30000", "bpc_corrido_equivalente", "bpc_corrido_30000"):
        res["caracteres_vistos"][f"media_{k}"] = float(np.mean([res["caracteres_vistos"][s][k] for s in SEEDS]))
    res["pasadas"]["media"] = {c: float(np.mean([res["pasadas"][s][c] for s in SEEDS]))
                               for c in ("bpe", "reset", "corrido")}
    print(f"  verdict at an equal number of characters seen: {res['caracteres_vistos']['veredicto']} "
          f"(deltas = {[round(x, 4) for x in deltas]})")

    # 2. the collapse in its own (collapsed) vocabulary, during training
    cpt_val = streams["chars_texto"] / streams["streams"]["bpe"]["n_tokens"]
    gaps = []
    for s in SEEDS:
        lc = ultima_loss_val(os.path.join(a.runs, f"colapso09_s{s}", "curva.jsonl"))
        lk = ultima_loss_val(os.path.join(a.runs, f"control_s{s}", "curva.jsonl"))
        gaps.append(nats_por_ficha_a_bpc(lc - lk, cpt_val))
        res["colapso_vocab_propio"][s] = {"loss_val_colapso_nats": lc, "loss_val_control_nats": lk,
                                          "brecha_bpc_aprox": gaps[-1]}
        print(f"  collapse s{s}: training validation loss {lc:.4f} vs control {lk:.4f} nats/token "
              f"-> about {gaps[-1]:+.3f} bpc")
    res["colapso_vocab_propio"]["chars_por_token_val_bpe"] = cpt_val
    res["colapso_vocab_propio"]["media_brecha_bpc_aprox"] = float(np.mean(gaps))

    dst = os.path.join(AQUI, "results", "caracteres.json")
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=float)
    from provenance import registrar_metadata
    registrar_metadata(dst, params={"pasos": PASOS, "lote": LOTE, "contexto": CONTEXTO}, comando=sys.argv,
                       imprimir=False)
    print(f"-> {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
