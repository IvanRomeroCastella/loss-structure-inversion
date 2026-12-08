#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
medir_loss.py -- the validation loss of the paper ("medir loss" = measure the loss). Saves the NLL PER TOKEN; bits
per character, the collapse's common support and the noise between controls are computed later (plano.py) without
running the models again.

PROTOCOL: the WHOLE validation text, re-tokenized with each condition's tokenizer (bpe with its leading space per
document; reset/shifted with their grid anchored at the start of each document; collapse = bpe + the remapping of
its realization), documents concatenated in order as in training. Windows of 512 with stride 256: the first one
scores its 511 targets; each later one only its last 256 (>= 256 tokens of context). Every token except the first
of the stream is scored EXACTLY once. nll[t] = -ln p(x_t | x_<t).

WHAT IS MEASURED: the 27 trained models at step 30000; reset and shifted also at 22000/24000/26000/28000 (reading at
an equal number of characters seen). Output: results/loss/<name>.npz (nll float64, n_tokens) +
results/loss/streams.json (characters of the text, start of each document in tokens, per tokenizer) + characters
per token of the bpe stream (for the collapse's support). Resumable.

USAGE:  python medir_loss.py --autotest
        python medir_loss.py --gpu
"""

import os
import sys
import json
import time
import argparse

import numpy as np
import torch

SRC = os.path.dirname(os.path.abspath(__file__))
AQUI = os.path.dirname(SRC)   # repo root: corpus/, runs/, cache/, results/
sys.path.insert(0, SRC)
from extraer import Tokenizador, tipo_tok, cargar_modelo  # noqa: E402

SEEDS = (42, 43, 44)
CONDICIONES = ["control", "colapso09", "deg_ent", "deg_sal", "alpha05", "ciego", "ambas_congel",
               "reset", "corrido"]
PASOS_EXTRA = {"reset": (22000, 24000, 26000, 28000), "corrido": (22000, 24000, 26000, 28000)}
VENTANA, PASO = 512, 256


def trabajos():
    out = []
    for s in SEEDS:
        for c in CONDICIONES:
            out.append((f"{c}_s{s}", c, s, 30000))
            for p in PASOS_EXTRA.get(c, ()):
                out.append((f"{c}_s{s}_paso{p}", c, s, p))
    return out


def stream(textos, tk):
    """Concatenated ids, start of each document (in tokens) and offsets per document."""
    ids, inicios, offs = [], [], []
    n = 0
    for t in textos:
        a, o = tk(t)
        ids.append(a); offs.append(o); inicios.append(n)
        n += a.size
    return np.concatenate(ids), np.asarray(inicios), offs


def chars_por_token(offs_por_doc):
    """Characters contributed by each token (bytes of one character: the first one counts it)."""
    out = []
    for o in offs_por_doc:
        c = np.zeros(len(o), np.int64)
        visto = -1
        for k, (a, b) in enumerate(o):
            ini = max(a, visto)
            c[k] = max(0, b - ini)
            visto = max(visto, b)
        out.append(c)
    return np.concatenate(out)


def ventanas(n):
    """[(start, from)]: the window [start, start+VENTANA) scores the targets t in [from, end).
    Each window starts scoring where the previous one stopped (from = start + VENTANA - PASO)."""
    out = [(0, 1)]
    fin = min(VENTANA, n)
    ini = PASO
    while fin < n:
        out.append((ini, fin))
        fin = min(ini + VENTANA, n)
        ini += PASO
    return out


@torch.no_grad()
def nll_stream(modelo, ids, dev, lote=16):
    """nll[t] for t = 1..n-1 (nll[0] = nan). Each target once, with >= 256 tokens of context except at the start."""
    n = ids.size
    nll = np.full(n, np.nan)
    vs = ventanas(n)
    x_all = torch.from_numpy(ids.astype(np.int64))
    for b in range(0, len(vs), lote):
        grupo = vs[b:b + lote]
        L = [min(VENTANA, n - ini) for ini, _ in grupo]
        T = max(L)
        x = torch.zeros(len(grupo), T, dtype=torch.long)
        for r, (ini, _) in enumerate(grupo):
            x[r, :L[r]] = x_all[ini:ini + L[r]]
        x = x.to(dev)
        h = modelo.drop(modelo.wte(x) + modelo.wpe(torch.arange(T, device=dev))[None])
        mask = modelo._mask_causal(T, dev)
        for blk in modelo.bloques:
            h = blk(h, mask)
        for r, (ini, desde) in enumerate(grupo):
            pos = torch.arange(desde - ini - 1, L[r] - 1, device=dev)      # positions that predict
            lg = modelo.lm_head(modelo.ln_f(h[r, pos]))
            if modelo._hay_muertos:
                lg = lg.masked_fill(modelo.mask_muertos[None, :], float("-inf"))
            lp = torch.log_softmax(lg.double(), -1)
            obj = x[r, pos + 1]
            nll[ini + pos.cpu().numpy() + 1] = -lp.gather(1, obj[:, None])[:, 0].cpu().numpy()
    return nll


def cargar_en_paso(cond, seed, paso, dev, runs, corpus):
    from entrenar_paper import nombre_corrida, ruta_ckpt
    modelo, _ = cargar_modelo(cond, seed, False, dev, runs, corpus)
    ck = ruta_ckpt(os.path.join(runs, nombre_corrida(cond, seed)), paso)
    modelo.load_state_dict(torch.load(ck, map_location=dev, weights_only=False)["modelo"])
    return modelo.eval(), ck


# ============================================================ autotest
def autotest():
    print("=" * 70 + "\n  AUTOTEST medir_loss.py (CPU)\n" + "=" * 70)
    fallos = 0

    def chequeo(n, ok):
        nonlocal fallos
        fallos += not ok
        print(f"  {n:60s} {'OK' if ok else 'FAIL'}")

    global VENTANA, PASO
    VENTANA, PASO = 16, 8
    for n in (5, 16, 17, 40, 41, 100):
        vs = ventanas(n)
        cub = np.zeros(n, int)
        ctx_ok = True
        for ini, desde in vs:
            fin = min(ini + VENTANA, n)
            cub[desde:fin] += 1
            ctx_ok &= all(t - ini >= min(VENTANA - PASO, t) for t in range(desde, fin))
        ok = cub[0] == 0 and np.all(cub[1:] == 1) and ctx_ok
        chequeo(f"n={n:3d}: every token but the first exactly once, context >= min(8, t)", ok)
    from modelo import ConfigModelo, TransformerGemelo
    torch.manual_seed(0)
    m = TransformerGemelo(ConfigModelo(vocab_size=50, d_model=32, n_capas=2, n_cabezas=4, contexto=16)).eval()
    m.set_muertos(torch.tensor([4]))
    ids = np.random.default_rng(0).integers(0, 50, 100)
    ids[ids == 4] = 5
    nll = nll_stream(m, ids, torch.device("cpu"), lote=3)
    ref = np.full(100, np.nan)
    with torch.no_grad():
        for ini, desde in ventanas(100):
            x = torch.from_numpy(ids[ini:ini + VENTANA])[None]
            lp = torch.log_softmax(m(x)[0][0].double(), -1)
            for t in range(desde, min(ini + VENTANA, 100)):
                ref[t] = -lp[t - ini - 1, ids[t]].item()
    chequeo("batched NLL == model forward window by window",
            np.isnan(nll[0]) and np.allclose(nll[1:], ref[1:], atol=1e-9))
    chequeo("merged ids never appear and the NLL is finite", np.all(np.isfinite(nll[1:])))
    offs = [np.array([[0, 2], [2, 3], [3, 4], [3, 4], [3, 4], [4, 9]]), np.array([[0, 5]])]
    chequeo("characters per token: bytes of one character count once",
            chars_por_token(offs).tolist() == [2, 1, 1, 0, 0, 5, 5])
    print("=" * 70 + f"\n  AUTOTEST: {'ALL OK' if fallos == 0 else str(fallos) + ' FAILURE(S)'}\n" + "=" * 70)
    VENTANA, PASO = 512, 256
    return fallos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(AQUI, "runs"))
    ap.add_argument("--corpus", default=os.path.join(AQUI, "corpus"))
    ap.add_argument("--out", default=os.path.join(AQUI, "results", "loss"))
    ap.add_argument("--solo", nargs="+")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--autotest", action="store_true")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if a.autotest:
        return 1 if autotest() else 0
    from provenance import registrar_metadata, exigir_pool
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if a.gpu and torch.cuda.is_available() else "cpu")
    with open(os.path.join(AQUI, "corpus", "texto_val.jsonl"), encoding="utf-8") as f:
        textos = [json.loads(l)["text"] for l in f]
    f_txt = exigir_pool(os.path.join(AQUI, "corpus", "texto_val.jsonl"))

    meta_p = os.path.join(a.out, "streams.json")
    if not os.path.exists(meta_p):
        meta = {"chars_texto": int(sum(len(t) for t in textos)), "streams": {}}
        for tt in ("bpe", "reset", "corrido"):
            ids, ini, offs = stream(textos, Tokenizador(tt))
            meta["streams"][tt] = {"n_tokens": int(ids.size), "inicio_doc": ini.tolist()}
            if tt == "bpe":
                np.save(os.path.join(a.out, "chars_por_token_bpe.npy"), chars_por_token(offs))
                np.save(os.path.join(a.out, "ids_bpe.npy"), ids)
        with open(meta_p, "w", encoding="utf-8") as f:
            json.dump(meta, f)
        print(f"[streams] characters of the text {meta['chars_texto']:,}; tokens "
              + ", ".join(f"{k} {v['n_tokens']:,}" for k, v in meta["streams"].items()))

    cache_tok = {}
    tr = [t for t in trabajos() if not a.solo or t[0] in a.solo]
    for i, (nombre, cond, seed, paso) in enumerate(tr, 1):
        dst = os.path.join(a.out, f"{nombre}.npz")
        if os.path.exists(dst):
            continue
        t0 = time.time()
        clave = (tipo_tok(cond), seed if cond == "colapso09" else None)
        if clave not in cache_tok:
            cache_tok[clave] = stream(textos, Tokenizador(*clave))[0]
        ids = cache_tok[clave]
        modelo, ck = cargar_en_paso(cond, seed, paso, dev, a.runs, a.corpus)
        nll = nll_stream(modelo, ids, dev)
        np.savez(dst + ".tmp.npz", nll=nll, n_tokens=ids.size)
        os.replace(dst + ".tmp.npz", dst)
        registrar_metadata(dst, fuentes=[f_txt], params={"nombre": nombre, "condicion": cond, "seed": seed,
                           "paso": paso, "checkpoint": ck, "ventana": VENTANA, "paso_ventana": PASO},
                           comando=sys.argv, imprimir=False)
        print(f"[{i}/{len(tr)}] {nombre}: {time.time() - t0:.0f}s", flush=True)
        del modelo
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
