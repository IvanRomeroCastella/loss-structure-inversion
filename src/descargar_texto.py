#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
descargar_texto.py -- download the text of every corpus used in the paper ("descargar texto" = download text).

Recipe (one text per seed, plus one validation text):
  HuggingFaceFW/fineweb-edu, config sample-10BT, revision 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9 (the one used for
  the paper), split train, streaming, shuffle(seed, buffer_size=10000), empty
  documents skipped, first N documents kept in stream order.
    train seeds 42, 43, 44 : N = 100,000 documents each
    validation (seed 999)  : N = 2,000 documents
Each document is written as one JSON line {"i": index, "id": FineWeb id, "text": ...} to corpus/texto_<tag>.jsonl.

The streamed order depends on the `datasets` library and on the dataset's shard layout. To make a silent change
visible, each written file is compared with the SHA-256 of the file used in the paper (assets/corpus_text_sha256.json).
A mismatch is reported loudly but the file is kept and the script exits with 0, so the pipeline can still run on the
new text; with --estricto ("strict") a mismatch makes it exit with 1.
When the four texts are present, the script also checks that no FineWeb document id is shared between the
validation text and any training text, nor between two training texts (the paper's texts share none); a shared
document is an error.

USAGE:
  python descargar_texto.py --autotest
  python descargar_texto.py                 # all four texts
  python descargar_texto.py --solo val      # one of: s42 s43 s44 val
  python descargar_texto.py --estricto      # exit with 1 if a text differs from the paper's
"""

import argparse
import hashlib
import json
import os
import sys
import time

SRC = os.path.dirname(os.path.abspath(__file__))
AQUI = os.path.dirname(SRC)   # repo root
sys.path.insert(0, SRC)

BUFFER_SHUFFLE = 10_000
REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
TEXTOS = {"s42": (42, 100_000), "s43": (43, 100_000), "s44": (44, 100_000), "val": (999, 2_000)}


def stream_fineweb(seed):
    """Documents of FineWeb-Edu sample-10BT in the shuffled stream order of `seed`."""
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True,
                      revision=REVISION)
    yield from ds.shuffle(seed=seed, buffer_size=BUFFER_SHUFFLE)


def escribir(seed, n_docs, destino, fuente=stream_fineweb):
    """Write the first `n_docs` non-empty documents of the stream to `destino` (atomically). Returns n written."""
    tmp = destino + ".tmp"
    n = 0
    t0 = time.time()
    gen = fuente(seed)
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            for ej in gen:
                if not ej.get("text", ""):
                    continue
                f.write(json.dumps({"i": n, "id": ej.get("id"), "text": ej["text"]}, ensure_ascii=False) + "\n")
                n += 1
                if n % 10_000 == 0:
                    print(f"    {n:>7,}/{n_docs:,} documents | {time.time() - t0:5.0f}s", flush=True)
                if n >= n_docs:
                    break
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    finally:
        if hasattr(gen, "close"):
            gen.close()
    if n != n_docs:
        os.remove(tmp)
        raise RuntimeError(f"the stream gave {n} non-empty documents, {n_docs} expected")
    os.replace(tmp, destino)
    return n


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def solapamientos(rutas):
    """Number of FineWeb document ids shared by each pair of texts {tag: path}."""
    ids = {}
    for tag, ruta in rutas.items():
        with open(ruta, encoding="utf-8") as f:
            ids[tag] = {json.loads(l)["id"] for l in f}
    tags = sorted(ids)
    return {f"{a}&{b}": len(ids[a] & ids[b]) for i, a in enumerate(tags) for b in tags[i + 1:]}


def autotest():
    import tempfile
    print("=" * 70 + "\n  AUTOTEST descargar_texto.py (toy stream)\n" + "=" * 70)
    fallos = 0
    docs = [{"id": f"d{i}", "text": "" if i in (3, 7) else f"doc {i}"} for i in range(30)]
    with tempfile.TemporaryDirectory() as tmp:
        dst = os.path.join(tmp, "t.jsonl")
        n = escribir(0, 20, dst, fuente=lambda s: iter(docs))
        lineas = [json.loads(l) for l in open(dst, encoding="utf-8")]
        ok = n == 20 and [l["text"] for l in lineas] == [d["text"] for d in docs if d["text"]][:20] \
            and [l["i"] for l in lineas] == list(range(20))
        fallos += not ok
        print(f"  first 20 non-empty documents, in order, empty ones skipped   {'OK' if ok else 'FAIL'}")
        try:
            escribir(0, 50, os.path.join(tmp, "c.jsonl"), fuente=lambda s: iter(docs))
            ok = False
        except RuntimeError:
            ok = not os.path.exists(os.path.join(tmp, "c.jsonl"))
        fallos += not ok
        print(f"  short stream -> error, nothing written                       {'OK' if ok else 'FAIL'}")
        escribir(1, 5, os.path.join(tmp, "b.jsonl"), fuente=lambda s: iter(docs[18:]))
        so = solapamientos({"a": dst, "b": os.path.join(tmp, "b.jsonl")})
        ok = so == {"a&b": 4}       # a = docs 0..21 without the empty 3 and 7; b = docs 18..22 -> 18..21 shared
        fallos += not ok
        print(f"  shared document ids counted                                  {'OK' if ok else 'FAIL'}")
    print("=" * 70 + f"\n  AUTOTEST: {'ALL OK' if fallos == 0 else str(fallos) + ' FAILURE(S)'}\n" + "=" * 70)
    return fallos


def main():
    ap = argparse.ArgumentParser(description="Download the FineWeb-Edu texts used in the paper")
    ap.add_argument("--out", default=os.path.join(AQUI, "corpus"))
    ap.add_argument("--solo", choices=list(TEXTOS), nargs="+")
    ap.add_argument("--estricto", action="store_true", help="exit with 1 if a text differs from the paper's")
    ap.add_argument("--autotest", action="store_true")
    a = ap.parse_args()
    if a.autotest:
        return 1 if autotest() else 0
    from provenance import registrar_metadata
    with open(os.path.join(AQUI, "assets", "corpus_text_sha256.json"), encoding="utf-8") as f:
        esperados = json.load(f)
    os.makedirs(a.out, exist_ok=True)
    distintos = 0
    for tag, (seed, n_docs) in TEXTOS.items():
        if a.solo and tag not in a.solo:
            continue
        nombre = f"texto_{tag}.jsonl"
        destino = os.path.join(a.out, nombre)
        print(f"\n[{tag}] seed={seed} n_docs={n_docs:,}", flush=True)
        if os.path.exists(destino):
            print(f"  {destino} already exists; skipped (delete it to download again)")
            continue
        t0 = time.time()
        escribir(seed, n_docs, destino)
        h = sha256(destino)
        igual = h == esperados[nombre]["sha256"]
        distintos += not igual
        registrar_metadata(destino, params={"seed_shuffle": seed, "buffer_shuffle": BUFFER_SHUFFLE,
                                            "revision": REVISION,
                                            "n_docs": n_docs, "igual_al_paper": igual}, comando=sys.argv,
                           imprimir=False)
        print(f"  -> {destino} ({os.path.getsize(destino) / 2**20:.0f} MB, {time.time() - t0:.0f}s) "
              + ("identical to the paper's text" if igual else
                 "*** DIFFERS from the paper's text (different `datasets` version or dataset revision?) ***"))
    rutas = {tag: os.path.join(a.out, f"texto_{tag}.jsonl") for tag in TEXTOS}
    if all(os.path.exists(r) for r in rutas.values()):
        so = solapamientos(rutas)
        print("\nshared FineWeb document ids: " + ", ".join(f"{k} {v}" for k, v in so.items()))
        if any(so.values()):
            print("*** ERROR: a document appears in two texts ***")
            return 1
    if distintos:
        print(f"\n{distintos} text(s) differ from the paper's; the pipeline continues on them"
              + (" (--estricto: exit 1)" if a.estricto else ""))
    return 1 if (distintos and a.estricto) else 0


if __name__ == "__main__":
    codigo = main()
    # The HF streaming iterator can leave non-daemon threads alive and keep the interpreter from exiting;
    # everything has been written and renamed at this point.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(codigo)
