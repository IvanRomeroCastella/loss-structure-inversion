#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
preparar_corpus.py -- every training and validation corpus of the paper, per seed, from the downloaded text
(descargar_texto.py). Writes token-id arrays (uint16) to corpus/.

CONDITIONS (vocabulary size V = 16000 everywhere, so every model has 16000 x 768 tables):
  bpe        : byte-level BPE, assets/tokenizer_bpe_16000.json. Documents are concatenated without a separator and
               the stream is cut to n*512 + 1 tokens (whole training windows).
  colapso09  : collapse. The bpe ids remapped with colapso.simular_colapso(V, 0.9, 3.0, seed): 90% of the vocabulary
               enters a random many-to-one lottery (Poisson group depth, mean 3); every merged ("dead") id is replaced
               by its group's representative. The realization seed equals the training seed; it is saved as JSON.
               The validation text of the collapse is the bpe validation remapped with the realization of that seed.
  reset      : character trigrams. On the normalized tape (every whitespace character -> " "), a space OPENS the next
               word and the 3-character window restarts at every word boundary ('a big cat' -> 'a',' bi','g',' ca','t').
  corrido    : ("shifted") the same tape cut into non-overlapping 3-character windows that run freely across words.
               reset and corrido encode exactly the same string; they differ only in whether the window restarts.
               Vocabulary of both = 256 bytes (ids 0..255) + 15744 trigrams (ids 256..15999), fixed for every seed,
               read from assets/vocab_{reset,corrido}.json. The trigrams are the most frequent ones in a separate
               sample of FineWeb-Edu text (construir_vocab shows how; that text is not shipped). A trigram outside the
               vocabulary falls back to its UTF-8 bytes: lossless, no UNK.

OUTPUTS (in --out, default ./corpus):
  train_{bpe,colapso09,reset,corrido}_s{42,43,44}.npy, val_{bpe,reset,corrido}.npy, val_colapso09_s{s}.npy,
  colapso_p09_s{42,43,44}.json, preparar_corpus_stats.json, and a manifest per artefact.
Resumable: an artefact that already exists is skipped.

USAGE:
  python preparar_corpus.py --autotest
  python preparar_corpus.py --procesos 24
"""

import os
import re
import sys
import json
import time
import hashlib
import argparse
from collections import Counter
from multiprocessing import Pool

import numpy as np

SRC = os.path.dirname(os.path.abspath(__file__))
AQUI = os.path.dirname(SRC)   # repo root
sys.path.insert(0, SRC)

V = 16000
N_BYTES = 256
K = 3
SEEDS = (42, 43, 44)
CONTEXTO = 512
PERILLAS = {"colapso09": 0.9}
MEDIA_POISSON = 3.0


# ============================================================ segmentation rules
def cinta_normalizada(texto):
    return "".join(" " if c.isspace() else c for c in texto)


def piezas_reset(texto, k=K):
    """RESET: on the normalized tape, a space OPENS the word that follows and the k-character window RESTARTS at
    every boundary.
    'a big cat' -> 'a', ' bi', 'g', ' ca', 't'. Encodes the SAME string as shifted (the tape); the only difference
    with shifted is whether the window restarts at a word boundary.
"""
    out = []
    for seg in re.findall(r"\s*\S+|\s+$", cinta_normalizada(texto)):
        for i in range(0, len(seg), k):
            out.append(seg[i:i + k])
    return out


def piezas_corrido(texto, k=K):
    cinta = cinta_normalizada(texto)
    return [cinta[i:i + k] for i in range(0, len(cinta), k)]


REGLAS = {"reset": piezas_reset, "corrido": piezas_corrido}


def esperado_roundtrip(texto, regla):
    return cinta_normalizada(texto)          # reset and shifted encode the same string


# ============================================================ trigram + byte vocabulary
def _contar(args):
    regla, textos = args
    c = Counter()
    fn = REGLAS[regla]
    for t in textos:
        c.update(fn(t))
    return c


def construir_vocab(textos, regla, v_total=V, procesos=1):
    """How the trigram vocabularies in assets/ were built. Ids 0..255 = bytes; 256.. = the top (v_total - 256)
    trigrams by frequency (ties broken by string). Returns (pieces in id order from 256, stats)."""
    trozos = [(regla, textos[i:i + 2000]) for i in range(0, len(textos), 2000)]
    cont = Counter()
    if procesos > 1:
        with Pool(procesos) as p:
            for c in p.imap_unordered(_contar, trozos):
                cont.update(c)
    else:
        for tr in trozos:
            cont.update(_contar(tr))
    # a 1-byte piece (e.g. a word-final "a") ALREADY has an id: its byte. It gets no other one
    # (otherwise the same string would have two ids depending on whether it came as a piece or as a fallback).
    un_byte = sum(f for p, f in cont.items() if len(p.encode("utf-8")) == 1)
    items = sorted(((p, f) for p, f in cont.items() if len(p.encode("utf-8")) > 1),
                   key=lambda kv: (-kv[1], kv[0]))
    n_tri = v_total - N_BYTES
    piezas = [p for p, _ in items[:n_tri]]
    total = sum(cont.values())
    stats = {"tipos_totales": len(cont), "ocurrencias_totales": int(total),
             "n_trigramas_en_vocab": len(piezas),
             "ocurrencias_pieza_de_un_byte": int(un_byte),
             "cobertura_ocurrencias": (sum(f for _, f in items[:n_tri]) + un_byte) / max(total, 1),
             "frecuencia_ultimo_trigrama": int(items[n_tri - 1][1]) if len(items) >= n_tri else None}
    return piezas, stats


_VOCAB = None      # dict piece -> id, global for the workers (fork)
_REGLA = None


def _init_worker(vocab, regla):
    global _VOCAB, _REGLA
    _VOCAB, _REGLA = vocab, regla


def tokenizar_doc(texto, vocab, regla):
    ids = []
    for pieza in REGLAS[regla](texto):
        tid = vocab.get(pieza)
        if tid is not None:
            ids.append(tid)
        else:
            ids.extend(pieza.encode("utf-8"))      # bytes 0..255 = ids 0..255
    return ids


def _tok_trozo(textos):
    out, n_bytes = [], 0
    for t in textos:
        ids = tokenizar_doc(t, _VOCAB, _REGLA)
        out.extend(ids)
    a = np.asarray(out, dtype=np.int64)
    return a, int((a < N_BYTES).sum())


def tokenizar_corpus(textos, vocab, regla, procesos=1):
    trozos = [textos[i:i + 1000] for i in range(0, len(textos), 1000)]
    if procesos > 1:
        with Pool(procesos, initializer=_init_worker, initargs=(vocab, regla)) as p:
            res = list(p.imap(_tok_trozo, trozos))     # imap keeps the order
    else:
        _init_worker(vocab, regla)
        res = [_tok_trozo(t) for t in trozos]
    ids = np.concatenate([r[0] for r in res]) if res else np.zeros(0, np.int64)
    return a_uint16(ids, regla), sum(r[1] for r in res)


def destokenizar(ids, inv):
    """inv[id] = bytes of the piece. Returns str (strict UTF-8: a failure is a bug)."""
    return b"".join(inv[i] for i in ids).decode("utf-8")


def inverso(piezas):
    return [bytes([b]) for b in range(N_BYTES)] + [p.encode("utf-8") for p in piezas]


def a_uint16(ids, nombre):
    ids = np.asarray(ids)
    if ids.size and (int(ids.min()) < 0 or int(ids.max()) >= V):
        raise RuntimeError(f"[{nombre}] ids outside [0,{V}): [{int(ids.min())}, {int(ids.max())}]")
    return ids.astype(np.uint16)


def tokenizar_bpe(textos, tok, contexto=CONTEXTO, lote=1000):
    """Byte-level BPE ids of the documents concatenated without separator, cut to n*contexto + 1 tokens."""
    partes = []
    for i in range(0, len(textos), lote):
        partes.extend(np.asarray(e.ids, dtype=np.int64) for e in tok.encode_batch(textos[i:i + lote]))
    ids = np.concatenate(partes) if partes else np.zeros(0, np.int64)
    return a_uint16(ids[: ((ids.size - 1) // contexto) * contexto + 1], "bpe")


# ============================================================ collapse
def realizacion(perilla, seed):
    from colapso import simular_colapso
    return simular_colapso(V, perilla, MEDIA_POISSON, seed)


def remap_de(real):
    remap = np.arange(V, dtype=np.int64)
    for m, r in real.muerto_a_representante.items():
        remap[m] = r
    return remap


def realizacion_a_json(real):
    return {"V": real.V, "fraccion_perilla": real.fraccion_perilla, "seed": real.seed,
            "media_poisson": real.media_poisson, "n_muertos": real.n_muertos,
            "ids_muertos": [int(x) for x in real.ids_muertos],
            "representantes": [int(x) for x in real.representantes],
            "muerto_a_representante": {str(k): int(v) for k, v in
                                       sorted(real.muerto_a_representante.items())}}


# ============================================================ io
def leer_jsonl(ruta, clave):
    with open(ruta, encoding="utf-8") as f:
        return [json.loads(l)[clave] for l in f]


def sha16(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()[:16]


def guardar_npy(ruta, ids, fuentes, params):
    tmp = ruta + ".tmp.npy"
    np.save(tmp, ids)
    os.replace(tmp, ruta)
    try:
        from provenance import registrar_metadata
        registrar_metadata(ruta, fuentes=fuentes, params=params, comando=sys.argv, imprimir=False)
    except ImportError:
        print("  [warning] provenance not importable: no manifest")
    print(f"    -> {os.path.basename(ruta)}  {ids.size:,} tokens  max_id={int(ids.max())}", flush=True)


def guardar_json(ruta, obj, fuentes, params):
    with open(ruta + ".tmp", "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(ruta + ".tmp", ruta)
    try:
        from provenance import registrar_metadata
        registrar_metadata(ruta, fuentes=fuentes, params=params, comando=sys.argv, imprimir=False)
    except ImportError:
        pass


# ============================================================ pipeline
def preparar(a):
    from provenance import exigir_pool
    from tokenizers import Tokenizer
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    stats = {"V": V, "media_poisson": MEDIA_POISSON, "k_trigrama": K,
             "sha_colapso_py": sha16(os.path.join(SRC, "colapso.py"))}
    ruta = lambda n: os.path.join(a.out, n)
    textos_path = {s: ruta(f"texto_s{s}.jsonl") for s in SEEDS}
    textos_path["val"] = ruta("texto_val.jsonl")
    firmas_txt = {k: exigir_pool(p) for k, p in textos_path.items()}

    # ---- 1. reset / corrido vocabularies (fixed, from assets/)
    vocabs, invs = {}, {}
    for regla in REGLAS:
        src_vocab = os.path.join(AQUI, "assets", f"vocab_{regla}.json")
        exigir_pool(src_vocab)
        with open(src_vocab, encoding="utf-8") as f:
            piezas = json.load(f)["piezas"]
        if len(piezas) != V - N_BYTES or len(set(piezas)) != len(piezas):
            raise RuntimeError(f"vocab {regla}: {len(piezas)} pieces (expected {V - N_BYTES}, unique)")
        vocabs[regla] = {p: N_BYTES + i for i, p in enumerate(piezas)}
        invs[regla] = inverso(piezas)

    # ---- 2. bpe, reset, shifted for s42/43/44 and val
    tok = Tokenizer.from_file(a.tokenizer)
    if tok.get_vocab_size() != V:
        raise RuntimeError(f"bpe tokenizer with V={tok.get_vocab_size()}")
    for tag in list(SEEDS) + ["val"]:
        pref = "val" if tag == "val" else "train"
        suf = "" if tag == "val" else f"_s{tag}"
        textos = None
        st_tag = stats.setdefault(f"{pref}{suf}", {})

        dst = ruta(f"{pref}_bpe{suf}.npy")
        if not os.path.exists(dst):
            textos = leer_jsonl(textos_path[tag], "text")
            print(f"[{tag} bpe] tokenizing {len(textos):,} docs...", flush=True)
            ids = tokenizar_bpe(textos, tok)
            guardar_npy(dst, ids, [firmas_txt[tag], exigir_pool(a.tokenizer)],
                        {"objeto": "bpe", "tag": str(tag), "contexto": CONTEXTO})

        for regla in REGLAS:
            dst = ruta(f"{pref}_{regla}{suf}.npy")
            if os.path.exists(dst):
                continue
            if textos is None:
                textos = leer_jsonl(textos_path[tag], "text")
            print(f"[{tag} {regla}] tokenizing {len(textos):,} docs...", flush=True)
            ids, n_bytes = tokenizar_corpus(textos, vocabs[regla], regla, a.procesos)
            # round-trip: all of val, a sample of train
            muestra = textos if tag == "val" else textos[:: max(1, len(textos) // 1000)]
            for t in muestra:
                if destokenizar(tokenizar_doc(t, vocabs[regla], regla), invs[regla]) != \
                        esperado_roundtrip(t, regla):
                    raise RuntimeError(f"[{tag} {regla}] ROUND-TRIP FAILED")
            n_chars = sum(len(esperado_roundtrip(t, regla)) for t in muestra)
            frac_b = n_bytes / max(ids.size, 1)
            st_tag[regla] = {"n_tokens": int(ids.size), "frac_tokens_byte": frac_b,
                             "roundtrip_docs": len(muestra), "chars_roundtrip": n_chars}
            print(f"    round-trip OK on {len(muestra):,} docs | {frac_b*100:.3f}% of tokens are bytes")
            guardar_npy(dst, ids, [firmas_txt[tag], exigir_pool(os.path.join(AQUI, "assets", f"vocab_{regla}.json"))],
                        {"objeto": regla, "tag": str(tag), "V": V, "frac_tokens_byte": frac_b})
        del textos

    # ---- 3. collapse: one realization per seed, remapping of train + val
    for nombre, perilla in PERILLAS.items():
        for s in SEEDS:
            real = realizacion(perilla, s)
            dst_r = ruta(f"colapso_p{nombre[-2:]}_s{s}.json")
            if not os.path.exists(dst_r):
                guardar_json(dst_r, realizacion_a_json(real), None,
                             {"perilla": perilla, "seed": s, "media_poisson": MEDIA_POISSON})
            remap = remap_de(real)
            muertos = real.ids_muertos
            for pref, base, suf in (("train", f"train_bpe_s{s}.npy", f"_s{s}"),
                                    ("val", "val_bpe.npy", f"_s{s}")):
                dst = ruta(f"{pref}_{nombre}{suf}.npy")
                if os.path.exists(dst):
                    continue
                b = np.load(ruta(base))
                ids = a_uint16(remap[b.astype(np.int64)], nombre)
                if np.isin(ids, muertos).any():
                    raise RuntimeError(f"[{nombre} s{s}] a merged id remained in the remapped corpus")
                frac = float(np.isin(b, muertos).mean())
                stats.setdefault(f"{pref}_s{s}" if pref == "train" else "val", {}).setdefault(
                    nombre + (f"_s{s}" if pref == "val" else ""), {})["frac_posiciones_remapeadas"] = frac
                print(f"[{nombre} s{s} {pref}] {frac*100:.1f}% of positions remapped", flush=True)
                guardar_npy(dst, ids, [exigir_pool(ruta(base)), exigir_pool(dst_r)],
                            {"objeto": nombre, "seed_realizacion": s, "perilla": perilla,
                             "n_muertos": real.n_muertos})

    stats["segundos"] = round(time.time() - t0, 1)
    dst = ruta("preparar_corpus_stats.json")
    prev = {}
    if os.path.exists(dst):
        with open(dst, encoding="utf-8") as f:
            prev = json.load(f)
    for k, v in stats.items():                      # resumable: keep what earlier passes wrote
        if isinstance(v, dict) and isinstance(prev.get(k), dict):
            prev[k].update(v)
        else:
            prev[k] = v
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(prev, f, ensure_ascii=False, indent=2)
    print(f"\n[OK] paper corpora ready in {a.out} ({stats['segundos']:.0f}s). Stats: {dst}")


# ============================================================ autotest
def autotest():
    print("=" * 70); print("  AUTOTEST preparar_corpus (synthetic text)"); print("=" * 70)
    fallos = 0
    textos = ["the dog runs the dog runs the cat", "café ñoño 漢字テスト über   tabs\tand\nnewlines",
              "science research models data science research", "a b c d e f emoji 🙂 fin"] * 30

    def chequeo(nombre, ok):
        nonlocal fallos
        fallos += not ok
        print(f"  {nombre:62s} {'OK' if ok else 'FAIL'}")

    for regla in REGLAS:
        piezas, st = construir_vocab(textos, regla, v_total=N_BYTES + 12)
        voc = {p: N_BYTES + i for i, p in enumerate(piezas)}
        inv = inverso(piezas)
        chequeo(f"[{regla}] vocab = 256 bytes + 12 trigrams, unique",
                len(piezas) == 12 and len(set(piezas)) == 12)
        rt = all(destokenizar(tokenizar_doc(t, voc, regla), inv) == esperado_roundtrip(t, regla)
                 for t in textos)
        chequeo(f"[{regla}] exact round-trip (incl. accents, CJK, emoji, \\t, \\n)", rt)
        ids = tokenizar_doc("漢", voc, regla)
        chequeo(f"[{regla}] character outside the vocabulary -> its 3 UTF-8 bytes",
                ids == list("漢".encode("utf-8")))
        chequeo(f"[{regla}] no 1-byte piece has its own id (it uses its byte)",
                all(len(p.encode("utf-8")) > 1 for p in piezas)
                and tokenizar_doc("a", voc, regla) == [97])
        a1, nb1 = tokenizar_corpus(textos, voc, regla, procesos=1)
        a2, nb2 = tokenizar_corpus(textos, voc, regla, procesos=3)
        chequeo(f"[{regla}] parallel == serial (order kept), uint16",
                np.array_equal(a1, a2) and nb1 == nb2 and a1.dtype == np.uint16)
    chequeo("[reset] a space opens the word; [shifted] runs across words",
            piezas_reset("a big cat") == ["a", " bi", "g", " ca", "t"]
            and piezas_corrido("a big cat") == ["a b", "ig ", "cat"])
    chequeo("[reset] leading, repeated and trailing spaces are kept",
            "".join(piezas_reset("  a\n\nbig  ")) == "  a  big  ")
    chequeo("reset and shifted rebuild EXACTLY the same string (the tape)",
            all("".join(piezas_reset(t)) == "".join(piezas_corrido(t)) == cinta_normalizada(t)
                for t in textos))

    try:
        a_uint16(np.array([V]), "t"); ok = False
    except RuntimeError:
        ok = True
    chequeo("id >= V stops (no wraparound / outside the table)", ok)

    real = realizacion(0.9, 42)
    remap = remap_de(real)
    b = np.random.default_rng(0).integers(0, V, 50000)
    r = remap[b]
    chequeo("collapse: remapped without merged ids, representatives intact",
            not np.isin(r, real.ids_muertos).any() and np.array_equal(remap[real.representantes],
                                                                        real.representantes))
    chequeo("collapse: deterministic realization (same seed -> same merged ids)",
            np.array_equal(realizacion(0.9, 42).ids_muertos, real.ids_muertos)
            and not np.array_equal(realizacion(0.9, 43).ids_muertos, real.ids_muertos))
    j = realizacion_a_json(real)
    chequeo("collapse: complete realization json",
            j["n_muertos"] == len(j["ids_muertos"]) == len(j["muerto_a_representante"]))
    print("=" * 70); print(f"  AUTOTEST: {'ALL OK' if fallos == 0 else str(fallos) + ' FAILURE(S)'}"); print("=" * 70)
    return fallos


def main():
    ap = argparse.ArgumentParser(description="Paper corpora per seed (bpe, collapse, reset, shifted)")
    ap.add_argument("--out", default=os.path.join(AQUI, "corpus"),
                    help="also where the texto_*.jsonl files are")
    ap.add_argument("--tokenizer", default=os.path.join(AQUI, "assets", "tokenizer_bpe_16000.json"))
    ap.add_argument("--procesos", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--autotest", action="store_true")
    a = ap.parse_args()
    if a.autotest:
        return 1 if autotest() else 0
    preparar(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
