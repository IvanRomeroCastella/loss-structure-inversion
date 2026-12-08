#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
vara.py -- the paper's similarity measure ("vara" = yardstick) as a library. No models, no GPU: only matrices.
Used by the positive control, by the measurement of the 27 models and by the construction of the plane.

ESTIMATOR: neighbourhood correlation by PROFILE AGAINST ANCHORS. For each unit (a word), its profile is the list of
its distances to a fixed set of anchor units, computed INSIDE each model; r_unit = Pearson correlation between the
unit's profile in model A and in model B. It compares relations, not positions, so it does not depend on the frame
of either space. The relation can be geometric (Euclidean distance between hidden states: no origin involved) or
informational (Jensen-Shannon divergence between predictive distributions): same machinery, different currency.

CRITERIA: normalization (r - floor) / (ceiling - floor); complete separation between cross-seed pairs and ceiling
pairs; loss inside / outside the seed-to-seed noise.

AUTOTEST (construction, against known truth):  python vara.py --autotest
"""

import sys
import itertools

import numpy as np


# ============================================================ profiles
def perfiles_distancia(X, obj, anc):
    """Geometric profile: Euclidean distances unit-anchor, shape (len(obj), len(anc)). Invariant to rotation and
    TRANSLATION: no origin is involved. (The Pearson correlation also makes it invariant to scale.)"""
    X = np.asarray(X, dtype=np.float64)
    A, B = X[obj], X[anc]
    sq = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2 * A @ B.T
    return np.sqrt(np.clip(sq, 0.0, None))


def js_bits(P, Q, bloque=256):
    """Jensen-Shannon divergence in bits between each row of P (n, V) and each row of Q (m, V): matrix (n, m) in
    [0, 1]. JS = H(M) - (H(P) + H(Q))/2, M = (P + Q)/2. Computed in blocks to avoid materializing n*m*V at once."""
    P = np.asarray(P, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)

    def H(X):
        with np.errstate(divide="ignore", invalid="ignore"):
            return -np.where(X > 0, X * np.log2(X), 0.0).sum(-1)

    hP, hQ = H(P), H(Q)
    out = np.empty((P.shape[0], Q.shape[0]))
    for i in range(0, P.shape[0], bloque):
        M = 0.5 * (P[i:i + bloque, None, :] + Q[None, :, :])
        out[i:i + bloque] = H(M) - 0.5 * (hP[i:i + bloque, None] + hQ[None, :])
    return np.clip(out, 0.0, 1.0)


def perfiles_js(Pdist, obj, anc):
    """Informational profile: JS divergences (bits) unit-anchor. A distance, like the geometric one."""
    return js_bits(Pdist[obj], Pdist[anc])


# ============================================================ the measure
def pearson_filas(A, B):
    """Row-wise Pearson correlation between two profile matrices (n, m). A constant row gives nan."""
    A = A - A.mean(1, keepdims=True)
    B = B - B.mean(1, keepdims=True)
    den = np.sqrt((A * A).sum(1) * (B * B).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (A * B).sum(1) / den, np.nan)


def vara(perfil_A, perfil_B):
    """r per unit (vector) and r of the model (mean, ignoring nan)."""
    r = pearson_filas(perfil_A, perfil_B)
    return r, float(np.nanmean(r))


def piso_permutado(perfil_A, perfil_B, rng, k=25):
    """Sanity floor: pair each unit of A with ANOTHER unit of B (a permutation). Mean over k permutations."""
    n = perfil_A.shape[0]
    return float(np.mean([np.nanmean(pearson_filas(perfil_A, perfil_B[rng.permutation(n)]))
                          for _ in range(k)]))


def normalizar(r, piso, techo):
    """(r - floor)/(ceiling - floor): 1 = like changing the seed, 0 = like not having trained."""
    return (np.asarray(r, dtype=np.float64) - piso) / (techo - piso)


# ============================================================ criteria of the plane
def separacion_completa(bajos, altos):
    """Are all values of `bajos` (low) below all values of `altos` (high)? Returns (bool, indicative probability
    under exchangeability = 1 / C(n_low + n_high, n_low)). The pairs share models, so this probability is NOT a
    formal p-value."""
    bajos, altos = np.asarray(bajos, float), np.asarray(altos, float)
    from math import comb
    return bool(bajos.max() < altos.min()), 1.0 / comb(bajos.size + altos.size, bajos.size)


def loss_ruido(deltas, L_controles):
    """deltas: D_s = L_i,s - L_j,s paired by seed. L_controles: the control's loss per seed (same quantity and
    support). 'fuera' (outside) if all D_s have the same sign and |mean| > the LARGEST difference between controls;
    'dentro' (inside) if |mean| < the SMALLEST; otherwise 'indeterminado' (undetermined)."""
    return loss_ruido_difs(deltas, [abs(a - b) for a, b in itertools.combinations(L_controles, 2)])


def loss_ruido_difs(deltas, difs):
    """Same as loss_ruido, with the differences between controls already computed (e.g. one per support of the
    collapse: each |L_ctrl,a - L_ctrl,b| on the support of each realization)."""
    d = np.asarray(deltas, float)
    m = abs(d.mean())
    if (np.all(d > 0) or np.all(d < 0)) and m > max(difs):
        return "fuera"
    if m < min(difs):
        return "dentro"
    return "indeterminado"


def cruzados(seeds=(42, 43, 44)):
    """Pairs (s, s') with s != s': the 6 cross pairs condition_s vs control_s', and the 3 ceiling pairs."""
    return ([(a, b) for a in seeds for b in seeds if a != b],
            list(itertools.combinations(seeds, 2)))


# ============================================================ autotest
def autotest():
    print("=" * 70 + "\n  AUTOTEST vara.py (construction, known truth)\n" + "=" * 70)
    fallos = 0

    def chequeo(nombre, ok):
        nonlocal fallos
        fallos += not ok
        print(f"  {nombre:60s} {'OK' if ok else 'FAIL'}")

    rng = np.random.default_rng(0)
    n, d = 600, 64
    obj, anc = np.arange(100, n), np.arange(100)
    # shared latent structure: 8 groups
    centros = rng.normal(size=(8, d))
    X = centros[rng.integers(0, 8, n)] + 0.5 * rng.normal(size=(n, d))
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    t = 20.0 * rng.normal(size=d)                    # large common component
    Y = 3.7 * X @ Q + t                               # another frame: rotation + scale + TRANSLATION
    _, r_rot = vara(perfiles_distancia(X, obj, anc), perfiles_distancia(Y, obj, anc))
    chequeo("frame: rotation + scale + translation -> r = 1 exactly", abs(r_rot - 1) < 1e-9)
    G = rng.normal(size=(n, d))                       # gaussian twin
    _, r_g = vara(perfiles_distancia(X, obj, anc), perfiles_distancia(G, obj, anc))
    chequeo(f"gaussian twin -> ~0 (got {r_g:+.3f})", abs(r_g) < 0.05)
    pA, pB = perfiles_distancia(X, obj, anc), perfiles_distancia(Y, obj, anc)
    pp = piso_permutado(pA, pB, rng)
    chequeo(f"permuted floor of an 8-group structure ({pp:+.3f}) << 1", pp < 0.5)
    rs = [vara(pA, perfiles_distancia(X + s * rng.normal(size=(n, d)), obj, anc))[1] for s in (0.2, 1, 3, 10)]
    chequeo(f"increasing noise -> decreasing r {[round(x, 2) for x in rs]}", all(np.diff(rs) < 0))
    chequeo("distance profile == direct distance",
            np.allclose(perfiles_distancia(X, obj[:5], anc[:7]),
                        np.linalg.norm(X[obj[:5], None, :] - X[None, anc[:7], :], axis=-1)))

    V = 50
    Pd = rng.dirichlet(np.ones(V) * 0.3, size=n)
    J = js_bits(Pd[:5], Pd[:5])
    chequeo("JS(p, p) = 0 and symmetric", np.allclose(np.diag(J), 0, atol=1e-12) and np.allclose(J, J.T))
    a = np.zeros(V); a[:10] = 0.1
    b = np.zeros(V); b[10:20] = 0.1
    chequeo("JS of disjoint supports = 1 bit", abs(js_bits(a[None], b[None])[0, 0] - 1) < 1e-12)
    _, r_js = vara(perfiles_js(Pd, obj, anc), perfiles_js(Pd.copy(), obj, anc))
    chequeo("JS measure of a model against itself = 1", abs(r_js - 1) < 1e-9)
    perm = rng.permutation(V)                         # another vocabulary: same distributions, shuffled ids
    _, r_v = vara(perfiles_js(Pd, obj, anc), perfiles_js(Pd[:, perm], obj, anc))
    chequeo("JS measure invariant to renaming the vocabulary", abs(r_v - 1) < 1e-9)
    chequeo("JS in blocks == JS at once (block 7 vs 1000)",
            np.allclose(js_bits(Pd[:30], Pd[:20], bloque=7), js_bits(Pd[:30], Pd[:20], bloque=1000)))

    chequeo("normalize: floor -> 0, ceiling -> 1",
            np.allclose(normalizar([0.2, 0.8], 0.2, 0.8), [0, 1]))
    ok, p = separacion_completa([0.1, 0.2, 0.3, 0.2, 0.1, 0.25], [0.5, 0.6, 0.55])
    chequeo(f"complete separation 6 below 3 -> True, prob 1/84 ({p:.4f})", ok and abs(p - 1 / 84) < 1e-12)
    chequeo("separation with one overlap -> False",
            not separacion_completa([0.1, 0.56], [0.5, 0.6, 0.55])[0])
    Lc = [3.76, 3.78, 3.77]                            # differences between controls: 0.02, 0.01, 0.01
    chequeo("loss: large deltas of equal sign -> outside", loss_ruido([0.5, 0.4, 0.6], Lc) == "fuera")
    chequeo("loss: tiny deltas -> inside", loss_ruido([0.001, -0.002, 0.0], Lc) == "dentro")
    chequeo("loss: mixed signs, even if large -> undetermined",
            loss_ruido([0.5, -0.4, 0.6], Lc) == "indeterminado")
    cr, te = cruzados()
    chequeo("6 cross pairs s != s' and 3 ceiling pairs", len(cr) == 6 and len(te) == 3
            and all(a != b for a, b in cr))
    print("=" * 70 + f"\n  AUTOTEST: {'ALL OK' if fallos == 0 else str(fallos) + ' FAILURE(S)'}\n" + "=" * 70)
    return fallos


if __name__ == "__main__":
    if "--autotest" in sys.argv:
        sys.exit(1 if autotest() else 0)
    print(__doc__)
