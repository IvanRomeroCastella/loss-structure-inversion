#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plano.py -- builds the plane ("plano" = plane: loss cost against structural damage) and applies the paper's
criteria. Numbers only (results/plano.json + a summary on screen); the figures are made by figuras.py.

Y AXIS (structure, "tejido"). For each reading (forward = hidden states, layers 0..8; js = output distributions;
tabla_wte / tabla_lm = input / output table; tabla_intervenida = each table degradation at its own table) and each
cross-seed pair (X_s vs control_s', s != s'): r = the anchor-profile measure (vara.py; distances / JS to anchors,
Pearson per word, mean). Normalization per pair and per layer: r~ = (r - floor)/(ceiling - floor), floor =
untrained twin of X_s vs control_s', ceiling = mean of the 3 pairs control_a vs control_b, all on the SAME set of
words and anchors. Scalars of the forward reading over layers 1..6: "area" (mean) and "peor" (worst = minimum).
Damage y = 1 - r~. Collapse: the own word set of its realization s (untouched words/anchors); every pair involving
collapse_s is evaluated on that set (the other member of the pair and the controls too).

X AXIS (loss). bpc = sum of NLL / ln 2 / characters. BPE family: D_s paired by seed. Collapse: on the common support
left untouched by its realization (positions whose BPE target token was not touched; bits over the characters of
those tokens), with the other member and the controls on the same support. Noise reference: the differences
between controls on the SAME quantity. reset/shifted: bpc of their own stream (same text, same denominator); their
noise reference is the BPE controls.

CRITERIA: loss "fuera" (outside) / "dentro" (inside) / "indeterminado" (vara.loss_ruido); structure "fuera" =
complete separation (the condition's 6 cross pairs below the 3 ceiling pairs; pair i-j: 6 below 6), "dentro" = the
condition's mean >= the ceiling's minimum; robust inversion ("inversion_robusta") = loss outside in one direction
and structure outside in the other, with mean and worst layer agreeing (if they disagree: "inversion_localizada");
vertical / horizontal dissociation against the control. C1 = at least one robust inversion within a family (main
plane = forward). C2 = per arm, the strongest pattern. Both-frozen ("ambas_congel") is computed and marked: outside
the claims.

USAGE:  python plano.py --autotest
        python plano.py            (reads cache/, results/loss/, runs/)
"""

import os
import sys
import json
import itertools
import argparse
from functools import lru_cache

import numpy as np

SRC = os.path.dirname(os.path.abspath(__file__))
AQUI = os.path.dirname(SRC)   # repo root: corpus/, runs/, cache/, results/
sys.path.insert(0, SRC)
import vara as V  # noqa: E402

SEEDS = (42, 43, 44)
CAPAS_ESCALAR = slice(1, 7)
VIRGEN_DE = {"control": "control", "alpha05": "control", "ciego": "control", "colapso09": "colapso09",
             "deg_ent": "deg_ent", "deg_sal": "deg_sal", "ambas_congel": "ambas_congel",
             "reset": "reset", "corrido": "corrido"}
FAMILIA_BPE = ["colapso09", "deg_ent", "deg_sal", "alpha05", "ciego"]
FAMILIA_SEG = ["reset", "corrido"]
ILUSTRATIVAS = ["ambas_congel"]
BRAZOS = {"identidad": ["colapso09"], "resolución": ["deg_ent", "deg_sal"],
          "segmentación": ["reset", "corrido"], "congelamiento": ["alpha05", "ciego"]}
TABLA_OK = set(FAMILIA_BPE + ILUSTRATIVAS + ["control"])
DEG_TABLA = {"deg_ent": "tabla_wte", "deg_sal": "tabla_lm"}


# ============================================================ data
class Datos:
    """Lazy access to the extraction cache, the tables, the NLL and the word selection."""

    def __init__(self, sel, cargar_npz, cargar_tabla, cargar_nll, chars_tok, ids_bpe, chars_texto, tocados):
        self.sel, self._npz, self._tabla, self._nll = sel, cargar_npz, cargar_tabla, cargar_nll
        self.chars_tok, self.ids_bpe, self.chars_texto, self.tocados = chars_tok, ids_bpe, chars_texto, tocados
        pos = {w: k for k, w in enumerate(sel["tipos"])}
        posu = {w: k for k, w in enumerate(sel["anclas_union"])}
        ids = sel["ids_bpe"]

        def conj(obj, anc):
            o1 = [w for w in obj if len(ids[w]) == 1]
            return {"obj": np.array([pos[w] for w in obj]), "anc": np.array([pos[w] for w in anc]),
                    "anc_u": np.array([posu[w] for w in anc]),
                    "obj1": np.array([pos[w] for w in o1]),
                    "ids_obj1": np.array([ids[w][0] for w in o1]),
                    "ids_anc": np.array([ids[w][0] for w in anc])}
        self.conj = {"G": conj(sel["objetivos"], sel["anclas"])}
        for s in SEEDS:
            c = sel["colapso"][str(s)]
            self.conj[f"C{s}"] = conj(c["objetivos"], c["anclas"])
        self.soporte = {f"C{s}": np.array([t for t in range(1, len(ids_bpe))
                                           if ids_bpe[t] not in tocados[s]]) for s in SEEDS}
        self._cache_npz = {}

    def npz(self, nombre):
        if nombre not in self._cache_npz:
            if len(self._cache_npz) > 24:
                self._cache_npz.pop(next(iter(self._cache_npz)))
            self._cache_npz[nombre] = self._npz(nombre)
        return self._cache_npz[nombre]

    @lru_cache(maxsize=None)
    def r(self, a, b, lectura, ck):
        """r of the measure between models a and b: a vector per layer (forward) or a scalar."""
        C = self.conj[ck]
        if lectura == "forward":
            Ea, Eb = self.npz(a)["estados"], self.npz(b)["estados"]
            return np.array([V.vara(V.perfiles_distancia(Ea[L], C["obj"], C["anc"]),
                                    V.perfiles_distancia(Eb[L], C["obj"], C["anc"]))[1]
                             for L in range(Ea.shape[0])])
        if lectura == "js":
            Ja, Jb = self.npz(a)["js"], self.npz(b)["js"]
            return V.vara(Ja[C["obj"]][:, C["anc_u"]], Jb[C["obj"]][:, C["anc_u"]])[1]
        cual = "wte" if lectura == "tabla_wte" else "lm"
        Ta, Tb = self._tabla(a, cual), self._tabla(b, cual)
        filas = np.concatenate([C["ids_obj1"], C["ids_anc"]])
        n1 = len(C["ids_obj1"])
        o, an = np.arange(n1), np.arange(n1, len(filas))
        return V.vara(V.perfiles_distancia(Ta[filas], o, an), V.perfiles_distancia(Tb[filas], o, an))[1]

    def bpc(self, nombre, ck):
        nll = self._nll(nombre)
        if ck == "G":
            return float(np.nansum(nll[1:]) / np.log(2) / self.chars_texto)
        S = self.soporte[ck]
        return float(nll[S].sum() / np.log(2) / self.chars_tok[S].sum())


# ============================================================ y: normalized structure
def nombre(c, s):
    return f"{c}_s{s}"


def techo(D, lectura, ck):
    return np.mean([D.r(nombre("control", a), nombre("control", b), lectura, ck)
                    for a, b in itertools.combinations(SEEDS, 2)], axis=0)


def normalizado(D, c, s, s2, lectura, ck):
    """r~ of the pair (c_s, ctrl_s2): a vector per layer or a scalar."""
    r = D.r(nombre(c, s), nombre("control", s2), lectura, ck)
    f = D.r(f"virgen_{VIRGEN_DE[c]}_s{s}", nombre("control", s2), lectura, ck)
    return V.normalizar(r, f, techo(D, lectura, ck))


def escalares(rt, lectura):
    if lectura.startswith("forward"):          # forward and its robustness variants (curve per layer)
        return {"area": float(np.mean(rt[CAPAS_ESCALAR])), "peor": float(np.min(rt[CAPAS_ESCALAR]))}
    return {"area": float(rt), "peor": float(rt)}


def ck_de(c, s, otro=None):
    """Word set: the collapse's own if the pair involves it."""
    return f"C{s}" if "colapso09" in (c, otro) else "G"


def valores_tejido(D, c, lectura, otro=None):
    """{scalar: [6 cross values]} and {scalar: [3 ceiling values]} on the corresponding word set."""
    cruz, tech = {"area": [], "peor": []}, {"area": [], "peor": []}
    for s, s2 in V.cruzados(SEEDS)[0]:
        e = escalares(normalizado(D, c, s, s2, lectura, ck_de(c, s, otro)), lectura)
        for k in cruz:
            cruz[k].append(e[k])
    for s, s2 in V.cruzados(SEEDS)[1]:
        e = escalares(normalizado(D, "control", s, s2, lectura, ck_de(c, s, otro)), lectura)
        for k in tech:
            tech[k].append(e[k])
    return cruz, tech


def veredicto_tejido_vs_control(cruz, tech):
    out = {}
    for k in ("area", "peor"):
        sep, p = V.separacion_completa(cruz[k], tech[k])
        out[k] = "fuera" if sep else ("dentro" if np.mean(cruz[k]) >= min(tech[k]) else "indeterminado")
    return out


# ============================================================ x: loss
def deltas(D, i, j, colapso=False):
    """D_s = bpc(i_s) - bpc(j_s) per seed and the differences between controls on the SAME quantity: with the
    collapse, each D_s and each |ctrl_a - ctrl_b| on the support of realization s (9 differences)."""
    d, difs, Lc_media = [], [], []
    for s in SEEDS:
        ck = f"C{s}" if colapso else "G"
        d.append(D.bpc(nombre(i, s), ck) - D.bpc(nombre(j, s), ck))
        Lc = [D.bpc(nombre("control", s2), ck) for s2 in SEEDS]
        difs += [abs(x - y) for x, y in itertools.combinations(Lc, 2)]
        Lc_media.append(Lc)
        if not colapso:
            break
    return d if colapso else [D.bpc(nombre(i, s), "G") - D.bpc(nombre(j, s), "G") for s in SEEDS], difs


# ============================================================ patterns
def lectura_de(c, plano):
    if plano == "tabla_intervenida":
        return DEG_TABLA.get(c, "tabla_wte")
    return plano


def tejido_par(D, i, j, plano):
    """Per scalar: 'i_peor' / 'j_peor' (i / j worse: complete separation 6 vs 6), 'dentro' (no separation and the
    difference of means is smaller than the width of the ceiling = seed noise), or 'indeterminado'."""
    ti, tech = valores_tejido(D, i, lectura_de(i, plano), otro=j)
    tj, _ = valores_tejido(D, j, lectura_de(j, plano), otro=i)
    out = {}
    for k in ("area", "peor"):
        if V.separacion_completa(ti[k], tj[k])[0]:
            out[k] = "i_peor"
        elif V.separacion_completa(tj[k], ti[k])[0]:
            out[k] = "j_peor"
        elif abs(np.mean(ti[k]) - np.mean(tj[k])) < max(tech[k]) - min(tech[k]):
            out[k] = "dentro"
        else:
            out[k] = "indeterminado"
    medias = {"y_area_i": 1 - float(np.mean(ti["area"])), "y_area_j": 1 - float(np.mean(tj["area"]))}
    return out, medias


def par(D, i, j, plano):
    """Pattern between two conditions of the same family."""
    d, difs = deltas(D, i, j, colapso="colapso09" in (i, j))
    vl = V.loss_ruido_difs(d, difs)
    tej, medias = tejido_par(D, i, j, plano)
    i_cuesta = float(np.mean(d)) > 0
    t = (tej["area"], tej["peor"])
    sep = [x in ("i_peor", "j_peor") for x in t]
    if vl == "fuera":
        inv = [x == ("j_peor" if i_cuesta else "i_peor") for x in t]
        if all(inv):
            patron = "inversion_robusta"
        elif any(inv):
            patron = "inversion_localizada"
        elif all(sep):
            patron = "alineado"
        elif t == ("dentro", "dentro"):
            patron = "disociacion_par_loss"        # different cost, same damage
        else:
            patron = "ninguno"
    elif vl == "dentro" and all(sep) and t[0] == t[1]:
        patron = "disociacion_par_tejido"          # same cost, different damage
    elif vl == "dentro" and any(sep):
        patron = "tejido_localizado"
    else:
        patron = "ninguno"
    # y_area_i / y_area_j: mean damage of each member over its 6 pairs, on the word set of the pair (the collapse's
    # own set if the pair involves it)
    return {"loss": vl, "delta_bpc": d, "i_cuesta_mas": i_cuesta, "tejido": tej, "patron": patron, **medias}


def contra_control(D, c, plano):
    d, difs = deltas(D, c, "control", colapso=c == "colapso09")
    vl = V.loss_ruido_difs(d, difs)
    cruz, tech = valores_tejido(D, c, lectura_de(c, plano))
    vt = veredicto_tejido_vs_control(cruz, tech)
    if vl == "dentro" and vt["area"] == vt["peor"] == "fuera":
        patron = "vertical"
    elif vl == "fuera" and vt["area"] == vt["peor"] == "dentro":
        patron = "horizontal"
    elif vl == "fuera" and vt["area"] == vt["peor"] == "fuera":
        patron = "ambos_fuera"
    elif "fuera" in (vt["area"], vt["peor"]) and vt["area"] != vt["peor"]:
        patron = "tejido_localizado"
    else:
        patron = "ninguno"
    esc = float(np.mean(difs))
    return {"loss": vl, "delta_bpc": d, "x_ruido": float(np.mean(d)) / esc if esc else None,
            "tejido": vt, "y_area": 1 - float(np.mean(cruz["area"])), "y_peor": 1 - float(np.mean(cruz["peor"])),
            "cruzados": cruz, "techo": tech, "patron": patron,
            "entre_familias": c in FAMILIA_SEG}


ORDEN = ["inversion_robusta", "vertical", "horizontal", "disociacion_par_tejido", "disociacion_par_loss",
         "inversion_localizada", "tejido_localizado"]
PLANOS = ("forward", "js", "tabla_wte", "tabla_lm", "tabla_intervenida")


def armar(D, planos=PLANOS):
    out = {}
    for plano in planos:
        if plano == "tabla_intervenida":          # each table degradation at its own table
            conds = [c for c in ("deg_ent", "deg_sal") if c in FAMILIA_BPE]
            fams = [conds]
        elif plano.startswith("tabla"):
            conds = [c for c in FAMILIA_BPE + ILUSTRATIVAS if c in TABLA_OK]
            fams = [[c for c in FAMILIA_BPE if c in TABLA_OK]]
        else:
            conds = FAMILIA_BPE + FAMILIA_SEG + ILUSTRATIVAS
            fams = [FAMILIA_BPE, FAMILIA_SEG]
        pl = {"contra_control": {c: contra_control(D, c, plano) for c in conds}, "pares": {}}
        for fam in fams:
            for i, j in itertools.combinations(fam, 2):
                pl["pares"][f"{i}|{j}"] = par(D, i, j, plano)
        inv = [k for k, v in pl["pares"].items() if v["patron"] == "inversion_robusta"]
        pl["C1"] = {"cumple": bool(inv), "inversiones_robustas": inv}
        c2 = {}
        for brazo, cs in BRAZOS.items():
            en_familia, entre = [], []
            for c in cs:
                if c not in conds:
                    continue
                (entre if c in FAMILIA_SEG else en_familia).append(pl["contra_control"][c]["patron"])
                en_familia += [v["patron"] for k, v in pl["pares"].items() if c in k.split("|")]
            mejor = next((p for p in ORDEN if p in en_familia), None)
            if mejor:
                c2[brazo] = {"patron": mejor, "fuente": "dentro_de_familia"}
            else:
                sec = next((p for p in ORDEN if p in entre), "ninguno")
                c2[brazo] = {"patron": sec, "fuente": "entre_familias (secundaria)" if sec != "ninguno" else "-"}
        pl["C2"] = c2
        out[plano] = pl
    return out


# ============================================================ autotest (known truth)
def autotest():
    print("=" * 72 + "\n  AUTOTEST plano.py (synthetic models with a known answer)\n" + "=" * 72)
    rng = np.random.default_rng(0)
    n_t, d, n_anc = 160, 24, 30
    tipos = [f"w{k}" for k in range(n_t)]
    anclas = tipos[:n_anc]
    sel = {"tipos": tipos, "anclas": anclas, "objetivos": tipos[n_anc:], "anclas_union": anclas,
           "ids_bpe": {w: [k] for k, w in enumerate(tipos)},
           "colapso": {str(s): {"anclas": anclas[:20], "objetivos": tipos[n_anc:120]} for s in SEEDS}}
    latente = rng.normal(size=(n_t, d))
    datos, nll = {}, {}
    n_tok = 3000

    def modelo(ruido_estructura, s, bpc_extra):
        g = np.random.default_rng(hash((ruido_estructura, s, bpc_extra)) % 2**32)
        Q, _ = np.linalg.qr(g.normal(size=(d, d)))
        E = np.stack([(latente + ruido_estructura * g.normal(size=(n_t, d)) + 0.15 * g.normal(size=(n_t, d))) @ Q
                      for _ in range(9)])
        P = np.abs(E[-1][:, :12]) + 1e-3
        P /= P.sum(1, keepdims=True)
        js = V.js_bits(P, P[:n_anc])
        base = 1.0 + 0.002 * g.normal()
        return {"estados": E, "js": js}, np.r_[np.nan, np.full(n_tok - 1, (base + bpc_extra) * np.log(2) / 1)]

    especies = {"control": (0.0, 0.0), "rompe": (3.0, 0.0), "cuesta": (0.0, 0.5),
                "rompe_poco": (0.8, 0.0), "virgen": (50.0, 0.0)}
    for s in SEEDS:
        for esp, (re_, be) in especies.items():
            datos[f"{esp}_s{s}"], nll[f"{esp}_s{s}"] = modelo(re_, s, be)
    # map onto the paper's names: "rompe" (breaks) = alpha05, "cuesta" (costs) = deg_sal
    alias = {"alpha05": "rompe", "deg_sal": "cuesta", "ciego": "rompe_poco", "control": "control"}
    for s in SEEDS:
        for c, esp in alias.items():
            datos[f"{c}_s{s}"], nll[f"{c}_s{s}"] = datos[f"{esp}_s{s}"], nll[f"{esp}_s{s}"]
        for v in ("control", "deg_sal", "ciego"):
            datos[f"virgen_{v}_s{s}"] = datos[f"virgen_s{s}"]
    global FAMILIA_BPE, FAMILIA_SEG, ILUSTRATIVAS, BRAZOS
    guardado = (FAMILIA_BPE, FAMILIA_SEG, ILUSTRATIVAS, BRAZOS)
    FAMILIA_BPE, FAMILIA_SEG, ILUSTRATIVAS = ["alpha05", "deg_sal", "ciego"], [], []
    BRAZOS = {"congelamiento": ["alpha05", "ciego"], "resolución": ["deg_sal"]}
    D = Datos(sel, lambda n: datos[n], None, lambda n: nll[n], np.ones(n_tok), np.arange(n_tok) % n_t,
              n_tok, {s: set() for s in SEEDS})
    res = armar(D, planos=("forward", "js"))
    FAMILIA_BPE, FAMILIA_SEG, ILUSTRATIVAS, BRAZOS = guardado
    fallos = 0

    def chequeo(n, ok):
        nonlocal fallos
        fallos += not ok
        print(f"  {n:62s} {'OK' if ok else 'FAIL'}")

    f = res["forward"]
    print(f"    breaks: loss {f['contra_control']['alpha05']['loss']}, structure {f['contra_control']['alpha05']['tejido']}"
          f", y_area {f['contra_control']['alpha05']['y_area']:.2f}")
    print(f"    costs: loss {f['contra_control']['deg_sal']['loss']}, structure {f['contra_control']['deg_sal']['tejido']}"
          f", y_area {f['contra_control']['deg_sal']['y_area']:.2f}")
    chequeo("'breaks' (structure broken, same loss) -> vertical", f["contra_control"]["alpha05"]["patron"] == "vertical")
    chequeo("'costs' (worse loss, same structure) -> horizontal",
            f["contra_control"]["deg_sal"]["patron"] == "horizontal")
    chequeo("pair breaks|costs -> robust inversion", f["pares"]["alpha05|deg_sal"]["patron"] == "inversion_robusta")
    chequeo("C1 holds; C2 finds a pattern in each arm",
            f["C1"]["cumple"] and all(v["patron"] != "ninguno" for v in f["C2"].values()))
    chequeo("pair breaks|breaks-a-little (same loss, different damage) -> structure dissociation",
            f["pares"]["alpha05|ciego"]["patron"] == "disociacion_par_tejido")
    chequeo("pair costs|breaks-a-little -> inversion (loss: costs; structure: breaks-a-little)",
            f["pares"]["deg_sal|ciego"]["patron"] == "inversion_robusta")
    chequeo("normalized ceiling ~ 1 (control against itself only changes seed)",
            abs(np.mean(f["contra_control"]["alpha05"]["techo"]["area"]) - 1) < 0.15)
    print("=" * 72 + f"\n  AUTOTEST: {'ALL OK' if fallos == 0 else str(fallos) + ' FAILURE(S)'}\n" + "=" * 72)
    return fallos


# ============================================================ main (real data)
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(AQUI, "cache"))
    ap.add_argument("--runs", default=os.path.join(AQUI, "runs"))
    ap.add_argument("--autotest", action="store_true")
    a = ap.parse_args()
    if a.autotest:
        return 1 if autotest() else 0
    import torch
    with open(os.path.join(AQUI, "results", "seleccion.json"), encoding="utf-8") as f:
        sel = json.load(f)
    lo = os.path.join(AQUI, "results", "loss")
    with open(os.path.join(lo, "streams.json"), encoding="utf-8") as f:
        streams = json.load(f)
    tocados = {}
    for s in SEEDS:
        with open(os.path.join(AQUI, "corpus", f"colapso_p09_s{s}.json"), encoding="utf-8") as f:
            r = json.load(f)
        tocados[s] = set(r["ids_muertos"]) | set(r["representantes"])

    def cargar_npz(n):
        z = np.load(os.path.join(a.cache, f"{n}.npz"))
        return {"estados": z["estados"], "js": z["js"]}

    @lru_cache(maxsize=64)
    def cargar_tabla(n, cual):
        from extraer import cargar_modelo
        partes = n.rsplit("_s", 1)
        cond, s = partes[0], int(partes[1])
        virgen = cond.startswith("virgen_")
        cond = cond.replace("virgen_", "")
        m, _ = cargar_modelo(cond, s, not virgen, torch.device("cpu"), a.runs, os.path.join(AQUI, "corpus"))
        w = m.wte.weight if cual == "wte" else m.lm_head.weight
        return w.detach().double().numpy()

    def cargar_nll(n):
        return np.load(os.path.join(lo, f"{n}.npz"))["nll"]

    D = Datos(sel, cargar_npz, cargar_tabla, cargar_nll, np.load(os.path.join(lo, "chars_por_token_bpe.npy")),
              np.load(os.path.join(lo, "ids_bpe.npy")), streams["chars_texto"], tocados)
    res = armar(D)
    for plano, pl in res.items():
        print(f"\n=== plane {plano} ===")
        for c, v in pl["contra_control"].items():
            print(f"  {c:13s} loss {v['loss']:13s} delta_bpc {np.mean(v['delta_bpc']):+.4f} | structure "
                  f"mean {v['tejido']['area']:13s} worst {v['tejido']['peor']:13s} y_mean {v['y_area']:.3f} | {v['patron']}")
        for k, v in pl["pares"].items():
            print(f"  {k:22s} loss {v['loss']:13s} structure {v['tejido']} -> {v['patron']}")
        print(f"  C1: {pl['C1']}\n  C2: {pl['C2']}")
    # the seed noise of the loss quoted in the text: the differences between the three BPE controls on the whole text
    Lc = [D.bpc(nombre("control", s), "G") for s in SEEDS]
    difs = [abs(x - y) for x, y in itertools.combinations(Lc, 2)]
    res["ruido_loss"] = {"bpc_controles": Lc, "difs_controles": difs, "max": max(difs), "media": float(np.mean(difs))}
    print(f"\n  seed noise of the loss: max |control_a - control_b| = {max(difs):.5f} bpc")
    dst = os.path.join(AQUI, "results", "plano.json")
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    from provenance import registrar_metadata
    registrar_metadata(dst, params={"cache": a.cache}, comando=sys.argv, imprimir=False)
    print(f"\n-> {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
