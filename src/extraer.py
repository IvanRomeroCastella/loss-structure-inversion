#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extraer.py -- per model, what the similarity measure needs ("extraer" = extract), written to a cache.

For each word of results/seleccion.json (7,675 types), in its 10 fixed occurrences:
  - context: the tokens of the SAME document that start within the 1000 characters before the end of the word
    (<= 512), tokenizing the whole document as in training (bpe with its leading space; reset/shifted with their
    grid anchored at the start of the document; collapse = bpe + the remapping of its realization);
  - position: the last token that starts before the end of the word (= the one containing its last character; in
    the shifted vocabulary it may include 1-2 characters of the next word);
  - saved, AVERAGED over the 10 occurrences: the hidden state at layers 0..8 (layer 0 = wte + wpe; 1..8 = output of
    each block; no final LayerNorm) and the predictive distribution (softmax of lm_head after the final LayerNorm;
    collapse: merged ids at -inf). Of the distribution only the JS matrix (bits) against `anclas_union` is kept.

MODELS: the 27 trained models (step 30000) and the untrained twins ("virgen"; the initialization of each condition,
rebuilt exactly with `entrenar_paper.construir`): control/alpha05/ciego share their initialization, so there is one
untrained "control" per seed; plus colapso09, deg_ent, deg_sal, ambas_congel, reset, corrido -> 21 untrained twins.
48 models in total.

Output: <cache>/<name>.npz (estados float32 (9, n_types, 768), js float32 (n_types, n_anclas_union), n_apariciones)
        + manifest. Resumable: what exists is skipped.
--modo ultimo (default): a word is read at its last token. --modo media: the mean over the word's tokens (written to
cache_media; robustness check).

USAGE:  python extraer.py --autotest
        python extraer.py --listar
        python extraer.py --gpu                       (the 48, in order; hours)
        python extraer.py --gpu --solo control_s42 virgen_control_s42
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

SEEDS = (42, 43, 44)
CONTEXTO_CHARS = 1000
CTX_MAX = 512
CAPAS = 9
CONDICIONES = ["control", "colapso09", "deg_ent", "deg_sal", "alpha05", "ciego", "ambas_congel",
               "reset", "corrido"]
VIRGEN_DE = {"control": "control", "alpha05": "control", "ciego": "control", "colapso09": "colapso09",
             "deg_ent": "deg_ent", "deg_sal": "deg_sal", "ambas_congel": "ambas_congel",
             "reset": "reset", "corrido": "corrido"}
CACHE_DEFAULT = os.path.join(AQUI, "cache")


def tipo_tok(cond):
    return {"reset": "reset", "corrido": "corrido", "colapso09": "colapso"}.get(cond, "bpe")


def trabajos():
    """[(name, condition, seed, trained)] in order: the trained models of each seed and their untrained twins."""
    out = []
    for s in SEEDS:
        for c in CONDICIONES:
            out.append((f"{c}_s{s}", c, s, True))
        for v in dict.fromkeys(VIRGEN_DE.values()):
            out.append((f"virgen_{v}_s{s}", v, s, False))
    return out


# ============================================================ tokenization with positions
def cinta(t):
    return "".join(" " if c.isspace() else c for c in t)


def tokenizar_trigramas(texto, regla, vocab):
    """ids + character offsets of reset/shifted, identical to preparar_corpus (bytes share the span of their
    piece)."""
    c = cinta(texto)
    if regla == "reset":
        segs = [(m.start(), m.group()) for m in re.finditer(r"\s*\S+|\s+$", c)]
    else:
        segs = [(0, c)]
    ids, offs = [], []
    for ini, seg in segs:
        for i in range(0, len(seg), 3):
            p = seg[i:i + 3]
            sp = (ini + i, ini + i + len(p))
            tid = vocab.get(p)
            if tid is not None:
                ids.append(tid); offs.append(sp)
            else:
                for b in p.encode("utf-8"):
                    ids.append(b); offs.append(sp)
    return np.asarray(ids, np.int64), np.asarray(offs, np.int64)


def cargar_vocab(regla):
    with open(os.path.join(AQUI, "assets", f"vocab_{regla}.json"), encoding="utf-8") as f:
        v = json.load(f)
    return {p: v["n_bytes"] + i for i, p in enumerate(v["piezas"])}


class Tokenizador:
    def __init__(self, tipo, seed=None):
        self.tipo = tipo
        if tipo in ("bpe", "colapso"):
            from tokenizers import Tokenizer
            self.tok = Tokenizer.from_file(os.path.join(AQUI, "assets",
                                                        "tokenizer_bpe_16000.json"))
            if tipo == "colapso":
                with open(os.path.join(AQUI, "corpus", f"colapso_p09_s{seed}.json"), encoding="utf-8") as f:
                    r = json.load(f)
                self.remap = np.arange(r["V"], dtype=np.int64)
                for m, rep in r["muerto_a_representante"].items():
                    self.remap[int(m)] = rep
        else:
            self.vocab = cargar_vocab(tipo)

    def __call__(self, texto):
        if self.tipo in ("bpe", "colapso"):
            e = self.tok.encode(texto)
            ids = np.asarray(e.ids, np.int64)
            if self.tipo == "colapso":
                ids = self.remap[ids]
            return ids, np.asarray(e.offsets, np.int64)
        return tokenizar_trigramas(texto, self.tipo, self.vocab)


def ubicar(offs, fin, contexto_chars=CONTEXTO_CHARS, ctx_max=CTX_MAX):
    """(i, j): j = last token starting before `fin`; i = first token starting at >= fin - context."""
    j = int(np.searchsorted(offs[:, 0], fin, side="left")) - 1
    if j < 0 or offs[j, 1] < fin:
        raise RuntimeError(f"no token contains character {fin - 1}")
    i = int(np.searchsorted(offs[:, 0], fin - contexto_chars, side="left"))
    return max(i, j - ctx_max + 1), j


def secuencias(sel, textos, tk):
    """List of (type_index, ids, p0) for every occurrence; p0 = position, within ids, of the first token that
    touches the word (for the 'media' mode)."""
    docs = sorted({d for w in sel["tipos"] for d, _, _ in sel["apariciones"][w]})
    tokd = {d: tk(textos[d]) for d in docs}
    out = []
    for k, w in enumerate(sel["tipos"]):
        for d, ini, fin in sel["apariciones"][w]:
            ids, offs = tokd[d]
            i, j = ubicar(offs, fin)
            k0 = min(max(int(np.searchsorted(offs[:, 1], ini, side="right")), i), j)
            out.append((k, ids[i:j + 1], k0 - i))
    return out


# ============================================================ forward
@torch.no_grad()
def pasar(modelo, seqs, n_tipos, dev, lote=32, modo="ultimo"):
    """Means per type: states (CAPAS, n_types, d) and predictive distribution (n_types, V), float64.
    seqs: (type, ids, p0) with p0 = position of the word's first token within the sequence.
    modo 'ultimo' (main reading): state at the last position of the word.
    modo 'media' (robustness check): mean of the states at ALL positions of the word (p0..last).
    The predictive distribution is always the one at the last position (it predicts what comes next)."""
    d, V = modelo.cfg.d_model, modelo.cfg.vocab_size
    est = torch.zeros(CAPAS, n_tipos, d, dtype=torch.float64, device=dev)
    dist = torch.zeros(n_tipos, V, dtype=torch.float64, device=dev)
    cuenta = torch.zeros(n_tipos, dtype=torch.float64, device=dev)
    orden = sorted(range(len(seqs)), key=lambda q: len(seqs[q][1]))
    for b in range(0, len(orden), lote):
        grupo = [seqs[q] for q in orden[b:b + lote]]
        T = max(len(s) for _, s, _ in grupo)
        idx = torch.zeros(len(grupo), T, dtype=torch.long)
        for r, (_, s, _) in enumerate(grupo):
            idx[r, :len(s)] = torch.from_numpy(s)
        idx = idx.to(dev)
        ult = torch.tensor([len(s) - 1 for _, s, _ in grupo], device=dev)
        tipos = torch.tensor([k for k, _, _ in grupo], device=dev)
        filas = torch.arange(len(grupo), device=dev)
        if modo == "media":
            pos = torch.arange(T, device=dev)[None, :]
            p0 = torch.tensor([p for _, _, p in grupo], device=dev)[:, None]
            W = ((pos >= p0) & (pos <= ult[:, None])).to(torch.float32)
            W = W / W.sum(1, keepdim=True)
            leer = lambda h: (h * W[:, :, None]).sum(1)
        else:
            leer = lambda h: h[filas, ult]
        x = modelo.drop(modelo.wte(idx) + modelo.wpe(torch.arange(T, device=dev))[None])
        mask = modelo._mask_causal(T, dev)
        capas = [leer(x)]
        for blk in modelo.bloques:
            x = blk(x, mask)
            capas.append(leer(x))
        logits = modelo.lm_head(modelo.ln_f(x[filas, ult]))
        if modelo._hay_muertos:
            logits = logits.masked_fill(modelo.mask_muertos[None, :], float("-inf"))
        p = torch.softmax(logits.double(), -1)
        for c in range(CAPAS):
            est[c].index_add_(0, tipos, capas[c].double())
        dist.index_add_(0, tipos, p)
        cuenta.index_add_(0, tipos, torch.ones(len(grupo), dtype=torch.float64, device=dev))
    return est / cuenta[None, :, None], dist / cuenta[:, None], cuenta


@torch.no_grad()
def js_gpu(P, Q, bloque=8):
    """JS in bits (n, m) between rows of P and of Q, in fp32 on the GPU (identical to vara.js_bits)."""
    P, Q = P.float(), Q.float()
    H = lambda X: -(torch.special.xlogy(X, X).sum(-1)) / np.log(2)
    hP, hQ = H(P), H(Q)
    out = torch.empty(P.shape[0], Q.shape[0], device=P.device)
    for i in range(0, P.shape[0], bloque):
        M = 0.5 * (P[i:i + bloque, None, :] + Q[None, :, :])
        out[i:i + bloque] = H(M) - 0.5 * (hP[i:i + bloque, None] + hQ[None, :])
    return out.clamp_(0.0, 1.0)


# ============================================================ one model
def cargar_modelo(cond, seed, entrenado, dev, runs_dir, corpus_dir):
    from entrenar_paper import construir, RECETA, ckpts, nombre_corrida
    modelo, _, _, _, _ = construir(cond, seed, RECETA, dev, runs_dir, corpus_dir)
    fuente = "init (construir)"
    if entrenado:
        ult = ckpts(os.path.join(runs_dir, nombre_corrida(cond, seed)))[-1]
        if ult[0] != RECETA["pasos"]:
            raise RuntimeError(f"{cond}_s{seed}: last checkpoint {ult[0]}, not {RECETA['pasos']}")
        modelo.load_state_dict(torch.load(ult[1], map_location=dev, weights_only=False)["modelo"])
        fuente = ult[1]
    modelo.eval()
    return modelo, fuente


def extraer_uno(nombre, cond, seed, entrenado, sel, textos, dev, cache, runs_dir, corpus_dir, modo="ultimo"):
    from provenance import registrar_metadata, exigir_pool
    dst = os.path.join(cache, f"{nombre}.npz")
    if os.path.exists(dst):
        return "already there"
    t0 = time.time()
    modelo, fuente = cargar_modelo(cond, seed, entrenado, dev, runs_dir, corpus_dir)
    tk = Tokenizador(tipo_tok(cond), seed)
    seqs = secuencias(sel, textos, tk)
    est, dist, cuenta = pasar(modelo, seqs, len(sel["tipos"]), dev, modo=modo)
    if not torch.all(cuenta == 10):
        raise RuntimeError("some type does not have 10 occurrences")
    pos = {w: k for k, w in enumerate(sel["tipos"])}
    anc = torch.tensor([pos[w] for w in sel["anclas_union"]], device=dev)
    js = js_gpu(dist, dist[anc])
    tmp = dst + ".tmp.npz"
    np.savez(tmp, estados=est.float().cpu().numpy(), js=js.cpu().numpy(),
             n_apariciones=cuenta.cpu().numpy())
    os.replace(tmp, dst)
    registrar_metadata(dst, fuentes=[exigir_pool(os.path.join(AQUI, "results", "seleccion.json"))],
                       params={"nombre": nombre, "condicion": cond, "seed": seed, "entrenado": entrenado,
                               "modelo_fuente": fuente, "tokenizador": tipo_tok(cond),
                               "contexto_chars": CONTEXTO_CHARS, "n_secuencias": len(seqs), "modo": modo,
                               "tokens_medios": float(np.mean([len(s) for _, s, _ in seqs])),
                               "tokens_por_palabra_medios": float(np.mean([len(s) - p for _, s, p in seqs]))},
                       comando=sys.argv, imprimir=False, hash_completo=False)
    del modelo, est, dist
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return (f"{time.time() - t0:.0f}s, {len(seqs):,} sequences, {np.mean([len(s) for _, s, _ in seqs]):.0f} tokens "
            f"on average, {np.mean([len(s) - p for _, s, p in seqs]):.2f} tokens/word")


# ============================================================ autotest
def autotest():
    print("=" * 70 + "\n  AUTOTEST extraer.py (CPU)\n" + "=" * 70)
    fallos = 0

    def chequeo(n, ok):
        nonlocal fallos
        fallos += not ok
        print(f"  {n:60s} {'OK' if ok else 'FAIL'}")

    from modelo import ConfigModelo, TransformerGemelo
    import vara as V
    torch.manual_seed(0)
    cfg = ConfigModelo(vocab_size=64, d_model=32, n_capas=8, n_cabezas=4, contexto=64)
    m = TransformerGemelo(cfg).eval()
    m.set_muertos(torch.tensor([3, 7]))
    rng = np.random.default_rng(0)
    seqs = []
    for k in range(23):
        s = rng.integers(0, 64, int(rng.integers(2, 40)))
        seqs.append((k % 5, s, int(rng.integers(0, len(s)))))
    ult_seqs = [(k, s, len(s) - 1) for k, s, _ in seqs]
    est, dist, cuenta = pasar(m, seqs, 5, torch.device("cpu"), lote=4)
    # truth: each sequence alone, with the model's forward
    ref_p = torch.zeros(5, 64, dtype=torch.float64)
    ref_e0 = torch.zeros(5, 32, dtype=torch.float64)
    with torch.no_grad():
        for k, s, _ in seqs:
            x = torch.from_numpy(s)[None]
            ref_p[k] += torch.softmax(m(x)[0][0, -1].double(), -1)
            ref_e0[k] += (m.wte(x) + m.wpe(torch.arange(len(s)))[None])[0, -1].double()
    ref_p /= cuenta[:, None]; ref_e0 /= cuenta[:, None]
    chequeo("batched predictive with padding == model forward, one by one",
            torch.allclose(dist, ref_p, atol=1e-6))
    chequeo("layer 0 == wte + wpe at the last position", torch.allclose(est[0], ref_e0, atol=1e-6))
    chequeo("merged ids with probability 0", float(dist[:, [3, 7]].abs().max()) == 0.0)
    est2, dist2, _ = pasar(m, seqs, 5, torch.device("cpu"), lote=23)
    chequeo("independent of batch size", torch.allclose(est, est2, atol=1e-6)
            and torch.allclose(dist, dist2, atol=1e-9))
    estu, distu, _ = pasar(m, ult_seqs, 5, torch.device("cpu"), lote=4, modo="media")
    chequeo("mean mode with a 1-token word == last mode", torch.allclose(estu, est, atol=1e-6)
            and torch.allclose(distu, dist, atol=1e-9))
    estm, distm, _ = pasar(m, seqs, 5, torch.device("cpu"), lote=4, modo="media")
    ref_m = torch.zeros(5, 32, dtype=torch.float64)
    with torch.no_grad():
        for k, s, p in seqs:
            x = torch.from_numpy(s)[None]
            h = m.wte(x) + m.wpe(torch.arange(len(s)))[None]
            for blk in m.bloques:
                h = blk(h, m._mask_causal(len(s), torch.device("cpu")))
            ref_m[k] += h[0, p:].mean(0).double()
    ref_m /= cuenta[:, None]
    chequeo("mean mode == hand-computed mean over the word's positions (last layer)",
            torch.allclose(estm[-1], ref_m, atol=1e-5))
    chequeo("mean mode does not change the predictive (always the last position)", torch.allclose(distm, dist, atol=1e-9))
    P = dist.numpy()
    chequeo("GPU JS (fp32) == vara.js_bits", np.allclose(js_gpu(dist, dist[:3]).numpy(),
                                                                V.js_bits(P, P[:3]), atol=1e-5))
    offs = np.array([[0, 3], [3, 7], [7, 7 + 1], [8, 12]])
    chequeo("locate: token containing the last character", ubicar(offs, 7)[1] == 1
            and ubicar(offs, 12)[1] == 3 and ubicar(offs, 12, contexto_chars=5)[0] == 2)
    voc = {"a b": 300, " bi": 301, "the": 302}
    txt = "the a\tbig 漢 end"
    for regla in ("reset", "corrido"):
        ids, of = tokenizar_trigramas(txt, regla, voc)
        rec = b"".join(bytes([i]) if i < 256 else {v: k for k, v in voc.items()}[i].encode() for i in ids)
        spans = sorted({tuple(o) for o in of})
        chequeo(f"[{regla}] ids rebuild the tape; spans cover it without gaps",
                rec.decode() == cinta(txt) and "".join(cinta(txt)[a:b] for a, b in spans) == cinta(txt))
    chequeo("48 jobs: 27 trained + 21 untrained twins",
            len(trabajos()) == 48 and sum(t[3] for t in trabajos()) == 27)
    print("=" * 70 + f"\n  AUTOTEST: {'ALL OK' if fallos == 0 else str(fallos) + ' FAILURE(S)'}\n" + "=" * 70)
    return fallos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=None, help="default: <repo>/cache (last token) or <repo>/cache_media")
    ap.add_argument("--modo", choices=["ultimo", "media"], default="ultimo",
                    help="ultimo = main reading (last token); media = robustness check (mean of the word's tokens)")
    ap.add_argument("--runs", default=os.path.join(AQUI, "runs"))
    ap.add_argument("--corpus", default=os.path.join(AQUI, "corpus"))
    ap.add_argument("--solo", nargs="+")
    ap.add_argument("--listar", action="store_true")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--autotest", action="store_true")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if a.autotest:
        return 1 if autotest() else 0
    if a.cache is None:
        a.cache = CACHE_DEFAULT + ("_media" if a.modo == "media" else "")
    tr = [t for t in trabajos() if not a.solo or t[0] in a.solo]
    if a.listar:
        for t in tr:
            print(f"  {t[0]:26s} {'done' if os.path.exists(os.path.join(a.cache, t[0] + '.npz')) else 'pending'}")
        return 0
    os.makedirs(a.cache, exist_ok=True)
    dev = torch.device("cuda" if a.gpu and torch.cuda.is_available() else "cpu")
    with open(os.path.join(AQUI, "results", "seleccion.json"), encoding="utf-8") as f:
        sel = json.load(f)
    with open(os.path.join(AQUI, "corpus", "texto_val.jsonl"), encoding="utf-8") as f:
        textos = [json.loads(l)["text"] for l in f]
    for i, (nombre, cond, seed, ent) in enumerate(tr, 1):
        print(f"[{i}/{len(tr)}] {nombre}: ", end="", flush=True)
        print(extraer_uno(nombre, cond, seed, ent, sel, textos, dev, a.cache, a.runs, a.corpus, a.modo), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
