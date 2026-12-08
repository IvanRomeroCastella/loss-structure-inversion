#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
seleccion.py -- freezes the measurement units of the paper ("seleccion" = selection), ONLY from the validation text
and the tokenizers: no model involved. Writes results/seleccion.json.

  words        : whitespace-delimited occurrences that are lowercase alphabetic (^[a-z]+$); types with >= 10
                 occurrences; per type, its FIRST 10 occurrences in validation order (doc, char_start, char_end).
  anchors      : the 400 most frequent types that are a single BPE token (" word" -> 1 id).
  targets      : the types with >= 10 occurrences that are not anchors.
  collapse     : per realization s (0.9): targets = types whose BPE tokens are ALL untouched (neither merged nor
                 representatives); anchors = the 200 most frequent untouched single-token types.
  anclas_union : global anchors + the collapse anchors of the 3 seeds (the JS reading is computed against it).

USAGE: python seleccion.py            (seconds; does not overwrite an existing selection without --forzar)
       python seleccion.py --autotest
"""

import os
import re
import sys
import json
import argparse
from collections import defaultdict

SRC = os.path.dirname(os.path.abspath(__file__))
AQUI = os.path.dirname(SRC)   # repo root: corpus/, runs/, cache/, results/
sys.path.insert(0, SRC)

PAL = re.compile(r"^[a-z]+$")
K_APARICIONES = 10
N_ANCLAS = 400
N_ANCLAS_COLAPSO = 200
SEEDS = (42, 43, 44)


def ocurrencias(textos):
    """{type: [(doc, start, end), ...]} in validation order, only lowercase alphabetic words."""
    occ = defaultdict(list)
    for d, t in enumerate(textos):
        for m in re.finditer(r"\S+", t):
            if PAL.match(m.group()):
                occ[m.group()].append((d, m.start(), m.end()))
    return occ


def seleccionar(textos, ids_de, tocados):
    """ids_de(w) -> BPE ids of " w"; tocados (touched): {seed: set(ids)}."""
    occ = ocurrencias(textos)
    frec = {w: len(v) for w, v in occ.items()}
    tipos = sorted((w for w in occ if frec[w] >= K_APARICIONES), key=lambda w: (-frec[w], w))
    ids = {w: ids_de(w) for w in tipos}
    uno = [w for w in tipos if len(ids[w]) == 1]
    anclas = uno[:N_ANCLAS]
    s_anc = set(anclas)
    sel = {
        "tipos": tipos,
        "frecuencia": {w: frec[w] for w in tipos},
        "apariciones": {w: occ[w][:K_APARICIONES] for w in tipos},
        "ids_bpe": ids,
        "anclas": anclas,
        "objetivos": [w for w in tipos if w not in s_anc],
        "colapso": {},
    }
    union = list(anclas)
    for s, toc in tocados.items():
        limpio = [w for w in tipos if all(i not in toc for i in ids[w])]
        anc_c = [w for w in limpio if len(ids[w]) == 1][:N_ANCLAS_COLAPSO]
        sc = set(anc_c)
        sel["colapso"][str(s)] = {"anclas": anc_c, "objetivos": [w for w in limpio if w not in sc]}
        union += [w for w in anc_c if w not in union]
    sel["anclas_union"] = union
    return sel


def autotest():
    print("=" * 66 + "\n  AUTOTEST seleccion.py\n" + "=" * 66)
    fallos = 0

    def chequeo(n, ok):
        nonlocal fallos
        fallos += not ok
        print(f"  {n:54s} {'OK' if ok else 'FAIL'}")

    textos = ["the dog runs. The dog, the cat " * 6, "dog dog cat bird " * 4]
    vocab = {"the": [1], "dog": [2], "cat": [3], "bird": [4, 5], "runs": [6]}
    global K_APARICIONES, N_ANCLAS, N_ANCLAS_COLAPSO
    K_APARICIONES, N_ANCLAS, N_ANCLAS_COLAPSO = 4, 2, 1
    sel = seleccionar(textos, lambda w: vocab[w], {42: {2}})
    chequeo("only lowercase alphabetic ('runs.' 'The' 'dog,' excluded)",
            "runs" not in sel["tipos"] and all(PAL.match(w) for w in sel["tipos"]))
    o = sel["apariciones"]["dog"]
    chequeo("first K occurrences, in order, with exact spans",
            len(o) == 4 and o == sorted(o) and all(textos[d][a:b] == "dog" for d, a, b in o))
    chequeo("anchors = the most frequent single-token types (dog 14, the 12)", sel["anclas"] == ["dog", "the"])
    chequeo("targets exclude anchors", not set(sel["objetivos"]) & set(sel["anclas"]))
    c = sel["colapso"]["42"]
    chequeo("collapse: no types with touched tokens (dog)", "dog" not in c["anclas"] + c["objetivos"])
    chequeo("anclas_union without repeats", len(set(sel["anclas_union"])) == len(sel["anclas_union"]))
    print("=" * 66 + f"\n  AUTOTEST: {'ALL OK' if fallos == 0 else str(fallos) + ' FAILURE(S)'}\n" + "=" * 66)
    return fallos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--forzar", action="store_true")
    ap.add_argument("--autotest", action="store_true")
    a = ap.parse_args()
    if a.autotest:
        return 1 if autotest() else 0
    dst = os.path.join(AQUI, "results", "seleccion.json")
    if os.path.exists(dst) and not a.forzar:
        print(f"{dst} already exists (frozen); use --forzar to redo it")
        return 0
    from tokenizers import Tokenizer
    from provenance import exigir_pool, registrar_metadata
    f_txt = exigir_pool(os.path.join(AQUI, "corpus", "texto_val.jsonl"))
    tok_path = os.path.join(AQUI, "assets", "tokenizer_bpe_16000.json")
    tok = Tokenizer.from_file(tok_path)
    with open(os.path.join(AQUI, "corpus", "texto_val.jsonl"), encoding="utf-8") as f:
        textos = [json.loads(l)["text"] for l in f]
    tocados = {}
    for s in SEEDS:
        with open(os.path.join(AQUI, "corpus", f"colapso_p09_s{s}.json"), encoding="utf-8") as f:
            r = json.load(f)
        tocados[s] = set(r["ids_muertos"]) | set(r["representantes"])
    sel = seleccionar(textos, lambda w: tok.encode(" " + w).ids, tocados)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(sel, f, ensure_ascii=False)
    registrar_metadata(dst, fuentes=[f_txt], params={"k": K_APARICIONES, "n_anclas": N_ANCLAS,
                       "n_anclas_colapso": N_ANCLAS_COLAPSO}, comando=sys.argv, imprimir=False)
    print(f"types {len(sel['tipos']):,} | targets {len(sel['objetivos']):,} | anchors {len(sel['anclas'])} "
          f"(minimum frequency {sel['frecuencia'][sel['anclas'][-1]]}) | anclas_union {len(sel['anclas_union'])}")
    for s, c in sel["colapso"].items():
        print(f"  collapse s{s}: targets {len(c['objetivos'])} | anchors {len(c['anclas'])} "
              f"(minimum frequency {sel['frecuencia'][c['anclas'][-1]]})")
    print(f"-> {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
