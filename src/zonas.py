#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
zonas.py -- reading by depth ("zonas" = zones): does the structural damage order the conditions as the loss does,
and how does that change from the first layer to the last? (Added after the main results; Section 5.1, Figure 2b.)

Per layer: Spearman correlation between the mean loss cost (delta bits per character vs control) and the mean
damage = 1 - r~ (hidden states), over the 7 conditions (both-frozen excluded: its layer 0 is the floor by
construction), and over the 5 conditions of the BPE family. Also: the sign of the 3 inversions at every layer, and
three zones, low (layers 0-2) / middle (3-5) / high (6-8). With 5-7 conditions and means of 6 pairs, these
correlations describe a trend; they do not test it.

USAGE:  python zonas.py [--curvas results/curvas_forward.json] [--salida results/zonas.json]
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

SRC = os.path.dirname(os.path.abspath(__file__))
AQUI = os.path.dirname(SRC)   # repo root
sys.path.insert(0, SRC)

CONDS = ['colapso09', 'deg_ent', 'deg_sal', 'alpha05', 'ciego', 'reset', 'corrido']
PARES = [('deg_ent', 'deg_sal'), ('colapso09', 'ciego'), ('deg_sal', 'ciego')]
ZONAS = {'baja': [0, 1, 2], 'media': [3, 4, 5], 'alta': [6, 7, 8]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--curvas', default=os.path.join(AQUI, 'results', 'curvas_forward.json'))
    ap.add_argument('--plano', default=os.path.join(AQUI, 'results', 'plano.json'))
    ap.add_argument('--salida', default=os.path.join(AQUI, 'results', 'zonas.json'))
    a = ap.parse_args()
    cur = json.load(open(a.curvas))
    pl = json.load(open(a.plano))['forward']['contra_control']
    L = np.array([np.mean(pl[k]['delta_bpc']) for k in CONDS])
    D = {k: 1 - np.array(cur[k]) for k in CONDS}
    n = len(D[CONDS[0]])
    out = {'nota': 'added after the main results; n=7 conditions', 'curvas': os.path.basename(a.curvas),
           'orden_loss': [CONDS[i] for i in np.argsort(-L)], 'capas': [], 'zonas': {}, 'pares': {}}
    print('order by loss:', out['orden_loss'])
    for c in range(n):
        d = np.array([D[k][c] for k in CONDS])
        r = float(spearmanr(L, d)[0])
        out['capas'].append({'capa': c, 'rho': r, 'orden_dano': [CONDS[i] for i in np.argsort(-d)]})
        print(f'layer {c}  rho {r:+.2f}  {out["capas"][-1]["orden_dano"]}')
    bpe = [k for k in CONDS if k not in ('reset', 'corrido')]
    Lb = np.array([L[CONDS.index(k)] for k in bpe])
    out['capas_bpe'] = [{'capa': c, 'rho': float(spearmanr(Lb, [D[k][c] for k in bpe])[0])} for c in range(n)]
    print('BPE family only (n=5):', ' '.join(f"{x['rho']:+.1f}" for x in out['capas_bpe']))
    for z, rg in ZONAS.items():
        d = np.array([D[k][rg].mean() for k in CONDS])
        out['zonas'][z] = {'rho': float(spearmanr(L, d)[0]), 'dano': dict(zip(CONDS, map(float, d)))}
        print(f'zone {z:5s} rho {out["zonas"][z]["rho"]:+.2f}')
    for a_, b_ in PARES:
        barato, caro = (a_, b_) if L[CONDS.index(a_)] < L[CONDS.index(b_)] else (b_, a_)
        s = ['inv' if D[barato][c] > D[caro][c] else 'ali' for c in range(n)]
        out['pares'][f'{barato}|{caro}'] = {'signo': s, 'dano_barato': D[barato].tolist(),
                                             'dano_caro': D[caro].tolist()}
        print(f'{barato} (cheaper) vs {caro} (costlier): {" ".join(s)}   (inv = inverted, ali = aligned)')
    json.dump(out, open(a.salida, 'w'), indent=1)
    from provenance import registrar_metadata
    registrar_metadata(a.salida, params={'curvas': os.path.basename(a.curvas)}, comando=sys.argv, imprimir=False)
    print('->', a.salida)


if __name__ == '__main__':
    main()
