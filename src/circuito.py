#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
circuito.py -- free generation in closed loop ("circuito" = circuit; Section 5.3, Table 2, Appendix C).

Does free generation break according to the loss or according to the internal damage? The loss is measured with the
true context; when generating, a model feeds on its own output. Measure: control models OF ANOTHER SEED read what
each model wrote (bits per character), in windows of characters, to see whether the damage grows with position.

GENERATE (GPU): the 100 prompts of generar.py; 2 samples per prompt (torch.Generator seeds 0 and 1), T = 1.0, no
truncation of the distribution; 1000 characters of continuation; the 27 trained models. Shifted: prompt cut to a
multiple of 3 characters (as in generar.py).
  -> results/circuito/<name>.json  (resumable)
SCORE (GPU): every continuation, with the model's prompt as context, is read by control_s' (s' != s; also for the
control -> noise ceiling). The REAL continuation (1000 characters after the prompt) is read by the 3 controls. NLL per
token; each token goes to the window (200 characters) where it starts; tokens crossing the prompt/continuation
boundary do not count. Texts > 512 tokens: windows of 512 with stride 256 (each token read with >= 256 of context).
  -> results/circuito_bpc.json  (bits and characters per window, per sample and reader)
SUMMARIZE (CPU): B (bpc of the whole continuation), dB vs control, drift ("deriva") = bpc(window 5) - bpc(window 1),
fraction of generated words that occur in the training text of the writer's seed; and the comparisons reported in
the paper: "tablas" (input table vs output table, in dB and in drift, mean and per seed), "orden_dB" (the conditions
ranked by generation cost) and "correlaciones" (rank correlations of dB and drift with loss and with damage).
  -> results/circuito_resumen.json

USAGE:  python circuito.py --autotest
        python circuito.py --gpu --generar && python circuito.py --gpu --puntuar && python circuito.py --resumir
        add --sin_cola to --puntuar/--resumir for the version without the cut-off last word (used in the paper)
"""

import os
import re
import sys
import json
import time
import argparse

import numpy as np
import torch

SRC = os.path.dirname(os.path.abspath(__file__))
AQUI = os.path.dirname(SRC)   # repo root: corpus/, runs/, cache/, results/
sys.path.insert(0, SRC)
import generar as G  # noqa: E402
from extraer import Tokenizador, tipo_tok, cargar_modelo  # noqa: E402

SEEDS = G.SEEDS
CONDICIONES = G.CONDICIONES
N_GEN, VENTANA, N_VENT = 1000, 200, 5
SEMILLAS_MUESTRA = (0, 1)
CTX = 512
OUT_GEN = os.path.join(AQUI, "results", "circuito")
OUT_BPC = os.path.join(AQUI, "results", "circuito_bpc.json")
OUT_RES = os.path.join(AQUI, "results", "circuito_resumen.json")
# Correction made after the first run (Appendix C): the continuation is cut at character 1000, in the middle of a
# word, and that fragment raises the last window in EVERY condition, the human text included. With --sin_cola
# ("without the tail") the cut-off word is dropped (cut at the last space) and the outputs go to *_sin_cola files.
SIN_COLA = False


def sin_cola(t):
    return t[:t.rfind(" ")] if SIN_COLA and " " in t else t


# ============================================================ generate
def generar_modelo(modelo, tk, ps, dev, seed_gen):
    dec = G.Decodificador(tk)
    ids_p, textos_p = [], []
    for p in ps:
        texto_p = p["prompt"] if tk.tipo != "corrido" else p["prompt"][: len(p["prompt"]) // 3 * 3]
        ids_p.append(tk(texto_p)[0])
        textos_p.append(dec(ids_p[-1]))
    largo = lambda i, nuevos: len(dec(list(ids_p[i]) + nuevos)) - len(textos_p[i]) >= N_GEN
    gen = torch.Generator().manual_seed(seed_gen)
    nuevos = G.generar_lote(modelo, ids_p, dev, 1.0, gen, parar=largo)
    return [{"doc": ps[i]["doc"], "muestra": seed_gen, "prompt_modelo": textos_p[i],
             "continuacion": dec(list(ids_p[i]) + nv)[len(textos_p[i]):][:N_GEN], "tokens_nuevos": len(nv)}
            for i, nv in enumerate(nuevos)]


# ============================================================ score
@torch.no_grad()
def nll_texto(modelo, ids, dev, ctx=CTX):
    """NLL (nats) of each token t >= 1 given the previous ones; nll[0] = nan. If len > ctx: windows of ctx, stride ctx/2."""
    n = len(ids)
    out = np.full(n, np.nan)
    ini, hecho = 0, 1
    while hecho < n:
        fin = min(ini + ctx, n)
        x = torch.tensor(ids[ini:fin], device=dev)[None]
        lp = torch.log_softmax(modelo(x)[0][0].double(), -1)
        tgt = x[0, 1:]
        nll = -lp[:-1].gather(1, tgt[:, None])[:, 0].cpu().numpy()   # nll of tokens ini+1 .. fin-1
        desde = max(hecho, ini + 1)
        out[desde:fin] = nll[desde - ini - 1:]
        hecho = fin
        ini += ctx // 2
    return out


@torch.no_grad()
def nll_lote(modelo, lista_ids, dev, ctx=CTX, lote=32):
    """Like nll_texto, batched with right padding for texts <= ctx (causal: the padding has no effect)."""
    out = [None] * len(lista_ids)
    cortos = [i for i, s in enumerate(lista_ids) if len(s) <= ctx]
    for i in set(range(len(lista_ids))) - set(cortos):
        out[i] = nll_texto(modelo, lista_ids[i], dev, ctx)
    for k in range(0, len(cortos), lote):
        idx = cortos[k:k + lote]
        T = max(len(lista_ids[i]) for i in idx)
        x = torch.zeros(len(idx), T, dtype=torch.long)
        for r, i in enumerate(idx):
            x[r, :len(lista_ids[i])] = torch.tensor(lista_ids[i])
        x = x.to(dev)
        lp = torch.log_softmax(modelo(x)[0].double(), -1)
        nll = -lp[:, :-1].gather(2, x[:, 1:, None])[..., 0].cpu().numpy()
        for r, i in enumerate(idx):
            n = len(lista_ids[i])
            v = np.full(n, np.nan)
            v[1:] = nll[r, :n - 1]
            out[i] = v
    return out


def por_ventana(nll, offs, n_prompt, n_gen=N_GEN, ventana=VENTANA, n_vent=N_VENT):
    """(bits[n_vent], chars[n_vent]) of the continuation's tokens, each in the window where it starts."""
    bits, chars = np.zeros(n_vent), np.zeros(n_vent)
    for t in range(1, len(nll)):
        a, b = int(offs[t, 0]), int(offs[t, 1])
        if a < n_prompt or a >= n_prompt + n_gen:
            continue
        w = (a - n_prompt) // ventana
        bits[w] += nll[t] / np.log(2)
        chars[w] += b - a
    return bits, chars


def puntuar(dev, runs, corpus):
    from provenance import registrar_metadata
    tk = Tokenizador("bpe")
    with open(os.path.join(AQUI, "corpus", "texto_val.jsonl"), encoding="utf-8") as f:
        textos = [json.loads(l)["text"] for l in f]
    ps = G.prompts(textos)
    humanos = [{"doc": p["doc"], "muestra": -1, "prompt_modelo": p["prompt"],
                "continuacion": textos[p["doc"]][p["corte"]:p["corte"] + N_GEN]} for p in ps]
    gens = {}
    for s in SEEDS:
        for c in CONDICIONES:
            n = f"{c}_s{s}"
            with open(os.path.join(OUT_GEN, f"{n}.json"), encoding="utf-8") as f:
                gens[n] = (s, json.load(f)["muestras"])
    res = {}
    for s2 in SEEDS:
        t0 = time.time()
        lector, _ = cargar_modelo("control", s2, True, dev, runs, corpus)
        trabajos = [(n, m) for n, (s, m) in gens.items() if s != s2] + [("humano", humanos)]
        for n, muestras in trabajos:
            textos_m = [m["prompt_modelo"] + sin_cola(m["continuacion"]) for m in muestras]
            enc = [tk(t) for t in textos_m]
            nlls = nll_lote(lector, [e[0] for e in enc], dev)
            filas = []
            for m, (ids, offs), nll in zip(muestras, enc, nlls):
                b, ch = por_ventana(nll, offs, len(m["prompt_modelo"]))
                filas.append({"doc": m["doc"], "muestra": m["muestra"], "bits": b.tolist(), "chars": ch.tolist()})
            res.setdefault(n, {})[f"control_s{s2}"] = filas
        print(f"reader control_s{s2}: {time.time() - t0:.0f}s", flush=True)
        del lector
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    with open(OUT_BPC + ".tmp", "w", encoding="utf-8") as f:
        json.dump(res, f)
    os.replace(OUT_BPC + ".tmp", OUT_BPC)
    registrar_metadata(OUT_BPC, params={"N_GEN": N_GEN, "VENTANA": VENTANA, "CTX": CTX}, comando=sys.argv,
                       imprimir=False)
    print(f"-> {OUT_BPC}")


# ============================================================ summarize
def resumen_condicion(filas_por_lector):
    """bpc per window (bits/chars summed over samples) per reader -> B, drift, curve; mean over readers."""
    curvas, B = [], []
    for filas in filas_por_lector.values():
        bits = np.sum([f["bits"] for f in filas], 0)
        ch = np.sum([f["chars"] for f in filas], 0)
        curvas.append(bits / ch)
        B.append(bits.sum() / ch.sum())
    curvas = np.array(curvas)
    return {"B_por_lector": B, "B": float(np.mean(B)), "curva": curvas.mean(0).tolist(),
            "deriva_por_lector": (curvas[:, -1] - curvas[:, 0]).tolist(),
            "deriva": float(np.mean(curvas[:, -1] - curvas[:, 0]))}


PAL = re.compile(r"[A-Za-z]+")


def vocab_palabras(seed):
    v = set()
    with open(os.path.join(AQUI, "corpus", f"texto_s{seed}.jsonl"), encoding="utf-8") as f:
        for l in f:
            v.update(w.lower() for w in PAL.findall(json.loads(l)["text"]))
    return v


def frac_palabras(textos, vocab):
    w = [x.lower() for t in textos for x in PAL.findall(t)]
    return sum(x in vocab for x in w) / len(w) if w else float("nan")


def resumir():
    from scipy.stats import spearmanr
    from provenance import registrar_metadata
    with open(OUT_BPC, encoding="utf-8") as f:
        bpc = json.load(f)
    pl = json.load(open(os.path.join(AQUI, "results", "plano.json")))["forward"]["contra_control"]
    out = {"humano": resumen_condicion(bpc["humano"]), "por_semilla": {}, "condiciones": {}}
    vocab = {s: vocab_palabras(s) for s in SEEDS}
    for c in CONDICIONES:
        por_s = {}
        for s in SEEDS:
            n = f"{c}_s{s}"
            r = resumen_condicion(bpc[n])
            with open(os.path.join(OUT_GEN, f"{n}.json"), encoding="utf-8") as f:
                r["frac_palabras"] = frac_palabras([m["continuacion"] for m in json.load(f)["muestras"]], vocab[s])
            por_s[s] = r
        out["por_semilla"][c] = por_s
        out["condiciones"][c] = {k: float(np.mean([por_s[s][k] for s in SEEDS]))
                                 for k in ("B", "deriva", "frac_palabras")}
        out["condiciones"][c]["curva"] = np.mean([por_s[s]["curva"] for s in SEEDS], 0).tolist()
    ctrl = out["condiciones"]["control"]
    techo_B = [out["por_semilla"]["control"][s]["B"] for s in SEEDS]
    out["ruido_B_controles"] = float(np.max(techo_B) - np.min(techo_B))
    for c, v in out["condiciones"].items():
        v["dB"] = v["B"] - ctrl["B"]
        v["d_deriva"] = v["deriva"] - ctrl["deriva"]
        # paired by seed: dB_s = B(c_s) - B(control_s), both read by the controls s' != s
        v["dB_por_semilla"] = [out["por_semilla"][c][s]["B"] - out["por_semilla"]["control"][s]["B"] for s in SEEDS]
        v["d_deriva_por_semilla"] = [out["por_semilla"][c][s]["deriva"] - out["por_semilla"]["control"][s]["deriva"]
                                     for s in SEEDS]
    C = out["condiciones"]
    out["tablas"] = {"dB_deg_ent_ge_deg_sal": C["deg_ent"]["dB"] >= C["deg_sal"]["dB"],
                     "dB_por_semilla": [a >= b for a, b in zip(C["deg_ent"]["dB_por_semilla"],
                                                               C["deg_sal"]["dB_por_semilla"])],
                     "deriva_deg_ent_gt_deg_sal": C["deg_ent"]["deriva"] > C["deg_sal"]["deriva"],
                     "deriva_por_semilla": [a > b for a, b in zip(C["deg_ent"]["d_deriva_por_semilla"],
                                                                  C["deg_sal"]["d_deriva_por_semilla"])]}
    siete = ["colapso09", "deg_ent", "deg_sal", "alpha05", "ciego", "reset", "corrido"]
    orden_gen = sorted(siete, key=lambda k: -C[k]["dB"])
    out["orden_dB"] = orden_gen
    L = [np.mean(pl[k]["delta_bpc"]) for k in siete]
    Y = [pl[k]["y_area"] for k in siete]
    D = [C[k]["d_deriva"] for k in siete]
    out["correlaciones"] = {"rho_deriva_loss": float(spearmanr(D, L)[0]),
                            "rho_deriva_tejido": float(spearmanr(D, Y)[0]),
                            "rho_dB_loss": float(spearmanr([C[k]["dB"] for k in siete], L)[0]),
                            "rho_dB_tejido": float(spearmanr([C[k]["dB"] for k in siete], Y)[0])}
    print(f"human text B {out['humano']['B']:.3f}  curve " + " ".join(f"{x:.3f}" for x in out["humano"]["curva"]))
    print(f"noise of B between controls {out['ruido_B_controles']:.4f}")
    for c, v in C.items():
        print(f"  {c:13s} B {v['B']:.3f} dB {v['dB']:+.3f} drift {v['deriva']:+.3f} (d {v['d_deriva']:+.3f}) "
              f"palabras {v['frac_palabras']:.3f} | " + " ".join(f"{x:.3f}" for x in v["curva"]))
    print("input vs output table:", out["tablas"])
    print("ranked by generation cost:", out["orden_dB"])
    print("rank correlations:", out["correlaciones"])
    with open(OUT_RES, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    registrar_metadata(OUT_RES, params={"fuente": OUT_BPC}, comando=sys.argv, imprimir=False)
    print(f"-> {OUT_RES}")


# ============================================================ autotest
def autotest():
    print("=" * 70 + "\n  AUTOTEST circuito.py (CPU)\n" + "=" * 70)
    fallos = 0

    def chequeo(n, ok):
        nonlocal fallos
        fallos += not ok
        print(f"  {n:64s} {'OK' if ok else 'FAIL'}")

    from modelo import ConfigModelo, TransformerGemelo
    torch.manual_seed(0)
    m = TransformerGemelo(ConfigModelo(vocab_size=40, d_model=32, n_capas=2, n_cabezas=4, contexto=16)).eval()
    cpu = torch.device("cpu")
    rng = np.random.default_rng(0)
    cortos = [list(rng.integers(0, 40, n)) for n in (5, 16, 9)]
    largo = list(rng.integers(0, 40, 40))
    # hand reference: token t with the context of its window (start = largest multiple of 8 with t - start < 16)
    with torch.no_grad():
        def ref_ficha(ids, t, ctx=16):
            ini = 0
            while t - ini >= ctx:
                ini += ctx // 2
            lp = torch.log_softmax(m(torch.tensor([ids[ini:t + 1]]))[0][0, -2].double(), -1)
            return float(-lp[ids[t]])
        ok = all(abs(nll_texto(m, s, cpu, 16)[t] - ref_ficha(s, t)) < 1e-6 for s in cortos + [largo]
                 for t in range(1, len(s)))
    chequeo("nll_texto == token by token by hand, +-1e-6 fp32 (also > context)", ok)
    lote = nll_lote(m, cortos + [largo], cpu, ctx=16, lote=2)
    uno = [nll_texto(m, s, cpu, 16) for s in cortos + [largo]]
    chequeo("nll_lote (right padding) == one at a time",
            all(np.allclose(a[1:], b[1:], atol=1e-9) and np.isnan(a[0]) for a, b in zip(lote, uno)))
    chequeo("every token (>= 1) has a finite nll", all(np.isfinite(v[1:]).all() for v in lote))
    offs = np.array([[0, 3], [3, 6], [6, 10], [10, 15], [15, 30], [30, 31], [31, 52]])
    nll = np.array([np.nan, 1, 2, 3, 4, 5, 6.0])
    b, ch = por_ventana(nll, offs, n_prompt=8, n_gen=40, ventana=10, n_vent=4)
    # token [6,10) crosses the boundary -> out; [10,15) w0, [15,30) w0, [30,31) w2, [31,52) w2 (starts at 31 < 48)
    chequeo("por_ventana: boundary token out, window by start",
            np.allclose(ch, [20, 0, 22, 0]) and np.allclose(b * np.log(2), [3 + 4, 0, 5 + 6, 0]))
    G.MAX_NUEVOS, G.CTX = 30, 16
    pr = [np.array([1, 2, 3]), np.array([4, 5])]
    g1 = G.generar_lote(m, pr, cpu, 1.0, torch.Generator().manual_seed(0))
    g2 = G.generar_lote(m, pr, cpu, 1.0, torch.Generator().manual_seed(0))
    g3 = G.generar_lote(m, pr, cpu, 1.0, torch.Generator().manual_seed(1))
    chequeo("sampling reproducible with the same seed, different with another", g1 == g2 and g1 != g3)
    r = resumen_condicion({"a": [{"bits": [2, 4], "chars": [2, 2]}, {"bits": [2, 4], "chars": [2, 2]}],
                           "b": [{"bits": [1, 1], "chars": [1, 1]}]})
    chequeo("summary: B weighted by characters, drift = last - first",
            np.allclose(r["B_por_lector"], [1.5, 1.0]) and np.allclose(r["deriva_por_lector"], [1.0, 0.0]))
    global SIN_COLA
    SIN_COLA = True
    chequeo("sin_cola cuts at the last space", sin_cola("uno dos tre") == "uno dos")
    SIN_COLA = False
    chequeo("frac_palabras", abs(frac_palabras(["The cat, the zzq."], {"the", "cat"}) - 0.75) < 1e-12)
    print("=" * 70 + f"\n  AUTOTEST: {'ALL OK' if fallos == 0 else str(fallos) + ' FAILURE(S)'}\n" + "=" * 70)
    return fallos


# ============================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(AQUI, "runs"))
    ap.add_argument("--corpus", default=os.path.join(AQUI, "corpus"))
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--generar", action="store_true")
    ap.add_argument("--puntuar", action="store_true")
    ap.add_argument("--resumir", action="store_true")
    ap.add_argument("--solo", nargs="+")
    ap.add_argument("--sin_cola", action="store_true")
    ap.add_argument("--autotest", action="store_true")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if a.autotest:
        return 1 if autotest() else 0
    dev = torch.device("cuda" if a.gpu and torch.cuda.is_available() else "cpu")
    if a.sin_cola:
        global SIN_COLA, OUT_BPC, OUT_RES
        SIN_COLA = True
        OUT_BPC, OUT_RES = OUT_BPC.replace(".json", "_sin_cola.json"), OUT_RES.replace(".json", "_sin_cola.json")
    if a.generar:
        from provenance import registrar_metadata
        G.MAX_NUEVOS = 1500                      # safety cap; the cut is by characters (N_GEN)
        os.makedirs(OUT_GEN, exist_ok=True)
        with open(os.path.join(AQUI, "corpus", "texto_val.jsonl"), encoding="utf-8") as f:
            textos = [json.loads(l)["text"] for l in f]
        ps = G.prompts(textos)
        tr = [(f"{c}_s{s}", c, s) for s in SEEDS for c in CONDICIONES]
        for i, (nombre, cond, seed) in enumerate(tr, 1):
            dst = os.path.join(OUT_GEN, f"{nombre}.json")
            if (a.solo and nombre not in a.solo) or os.path.exists(dst):
                continue
            t0 = time.time()
            modelo, fuente = cargar_modelo(cond, seed, True, dev, a.runs, a.corpus)
            tk = Tokenizador(tipo_tok(cond), seed)
            muestras = [r for sg in SEMILLAS_MUESTRA for r in generar_modelo(modelo, tk, ps, dev, sg)]
            cortas = sum(len(r["continuacion"]) < N_GEN for r in muestras)
            with open(dst + ".tmp", "w", encoding="utf-8") as f:
                json.dump({"nombre": nombre, "muestras": muestras, "cortas": cortas}, f, ensure_ascii=False)
            os.replace(dst + ".tmp", dst)
            registrar_metadata(dst, params={"nombre": nombre, "modelo_fuente": fuente, "N_GEN": N_GEN, "T": 1.0,
                                            "semillas_muestra": SEMILLAS_MUESTRA}, comando=sys.argv, imprimir=False)
            print(f"[{i}/{len(tr)}] {nombre}: {time.time() - t0:.0f}s, short samples {cortas}", flush=True)
            del modelo
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    if a.puntuar:
        puntuar(dev, a.runs, a.corpus)
    if a.resumir:
        resumir()
    return 0


if __name__ == "__main__":
    sys.exit(main())
