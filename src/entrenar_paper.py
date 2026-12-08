#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
entrenar_paper.py -- ONE launcher, ONE recipe, the condition as a flag ("entrenar" = train).

THE RECIPE (identical for every condition):
  decoder-only transformer (modelo.py), d 768, 8 layers, 8 heads, context 512, UNTIED tables, V = 16000. Batch 16,
  learning rate 3e-4, linear warmup over 200 steps then constant, AdamW(0.9, 0.95, weight decay 0.1), gradient clip
  1.0, 30000 steps, fp32 (no autocast; TF32 matmul off).

SEED: torch.manual_seed(seed) ONCE, then the model is built. Everything starts from that initialization (also the
  frozen input table of "ciego" and the body of "ambas_congel"), so within a seed all conditions share their
  initialization. Batches: np.random.default_rng(seed + 10_000), the SAME stream for every condition (for conditions
  with the same tokenizer, exactly the same positions).

CONDITIONS:
  control       bpe, nothing changed.
  colapso09     collapsed corpus + set_muertos (realization colapso_p09_s<seed>.json).
  deg_ent       input table (wte) truncated to a 2-bit mantissa from the initialization, re-truncated after every step.
  deg_sal       output table (lm_head), the same.
  alpha05       learning rate (and so AdamW's decay) of wte multiplied by 0.5.
  ciego         ("blind") learning rate 0: wte frozen at its initialization.
  ambas_congel  ("both frozen") wte and lm_head copied from the FINAL control of the same seed and frozen; the body
                starts from the seed's initialization. Requires that control to be finished.
  reset/corrido corpus of their trigram tokenizer (V = 16000, bytes + trigrams).

CHECKPOINTS: every 2000 steps in runs/<cond>_s<seed>/. Atomic writes (.tmp + rename) and a manifest. Only the last
  one keeps the optimizer state (earlier ones are thinned), so a run resumes exactly. At every checkpoint: validation
  loss on 20 fixed batches of its tokenizer's validation text (curva.jsonl).
COMPLETE: at step 30000 it writes COMPLETA.json with the sha256 of every file; with --espejo ("mirror") it copies the
  folder to a second disk and checks every hash -> ESPEJO_OK.json. A file runs/PARAR ("stop") makes the queue stop
  cleanly at the next checkpoint.

USAGE:
  python entrenar_paper.py --autotest                    # CPU, tiny model, known truth
  python entrenar_paper.py --listar                      # state of the queue
  python entrenar_paper.py --cola --gpu                  # the whole queue (27 runs; resumable)
  python entrenar_paper.py --cola --hasta 3 --gpu        # only the next 3
  python entrenar_paper.py --condicion control --seed 42 --gpu
"""

import os
import sys
import json
import time
import glob
import shutil
import hashlib
import argparse

import numpy as np
import torch

SRC = os.path.dirname(os.path.abspath(__file__))
AQUI = os.path.dirname(SRC)   # repo root: corpus/, runs/, cache/, results/
sys.path.insert(0, SRC)

SEEDS = (42, 43, 44)
M_ESTRELLA = 2

RECETA = dict(vocab_size=16000, d_model=768, n_capas=8, n_cabezas=8, contexto=512,
              batch=16, lr=3e-4, warmup=200, betas=(0.9, 0.95), weight_decay=0.1, clip=1.0,
              pasos=30000, cada=2000, log_cada=200, lotes_val=20, seed_val=12345)

CONDICIONES = {
    "control":      dict(corpus="bpe"),
    "colapso09":    dict(corpus="colapso09", colapso="p09"),
    "deg_ent":      dict(corpus="bpe", truncar="wte.weight"),
    "deg_sal":      dict(corpus="bpe", truncar="lm_head.weight"),
    "alpha05":      dict(corpus="bpe", alpha=0.5),
    "ciego":        dict(corpus="bpe", alpha=0.0),
    "ambas_congel": dict(corpus="bpe", alpha=0.0, congelar_salida=True, tablas_de="control"),
    "reset":        dict(corpus="reset"),
    "corrido":      dict(corpus="corrido"),
}

# queue order (ambas_congel after its control)
GRUPOS_COLA = [["control"], ["colapso09"], ["deg_ent", "deg_sal"],
               ["alpha05", "ciego", "ambas_congel"], ["reset", "corrido"]]


def armar_cola():
    return [(c, s) for g in GRUPOS_COLA for c in g for s in SEEDS]


# ============================================================ paths and files
def nombre_corrida(cond, seed):
    return f"{cond}_s{seed}"


def ruta_ckpt(dir_run, paso):
    return os.path.join(dir_run, f"ckpt_paso{paso:07d}.pt")


def ckpts(dir_run):
    out = []
    for f in glob.glob(os.path.join(dir_run, "ckpt_paso*.pt")):
        out.append((int(os.path.basename(f)[9:16]), f))
    return sorted(out)


def corpus_de(corpus_dir, cond, seed):
    obj = CONDICIONES[cond]["corpus"]
    train = os.path.join(corpus_dir, f"train_{obj}_s{seed}.npy")
    val = os.path.join(corpus_dir, f"val_{obj}_s{seed}.npy" if obj.startswith("colapso")
                       else f"val_{obj}.npy")
    return train, val


def sha256(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def estado(runs_dir, cond, seed, pasos):
    d = os.path.join(runs_dir, nombre_corrida(cond, seed))
    if os.path.exists(os.path.join(d, "COMPLETA.json")):
        return "completa"
    c = ckpts(d)
    if c:
        return f"at {c[-1][0]}/{pasos} (running or interrupted)"
    return "pending"


# ============================================================ mantissa truncation
@torch.no_grad()
def truncar_(w, m):
    if m >= 23:
        return
    bits = w.data.view(torch.int32)
    bits &= torch.tensor(~((1 << (23 - m)) - 1), dtype=torch.int32, device=w.device)


@torch.no_grad()
def bits_bajos_en_cero(w, m):
    bits = w.data.view(torch.int32)
    return bool(((bits & torch.tensor((1 << (23 - m)) - 1, dtype=torch.int32,
                                      device=w.device)) == 0).all().item())


# ============================================================ data
def lote(ids, batch, ctx, dev, rng):
    inis = rng.integers(0, ids.size - ctx - 1, size=batch)
    x = np.stack([ids[i:i + ctx] for i in inis]).astype(np.int64)
    y = np.stack([ids[i + 1:i + 1 + ctx] for i in inis]).astype(np.int64)
    return torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)


@torch.no_grad()
def loss_val(modelo, ids_val, r, dev):
    rng = np.random.default_rng(r["seed_val"])
    modelo.eval()
    tot = 0.0
    for _ in range(r["lotes_val"]):
        x, y = lote(ids_val, r["batch"], r["contexto"], dev, rng)
        tot += float(modelo(x, y)[1])
    modelo.train()
    return tot / r["lotes_val"]


# ============================================================ build the condition
def construir(cond, seed, r, dev, runs_dir, corpus_dir):
    from modelo import ConfigModelo, TransformerGemelo
    spec = CONDICIONES[cond]
    cfg = ConfigModelo(vocab_size=r["vocab_size"], d_model=r["d_model"], n_capas=r["n_capas"],
                       n_cabezas=r["n_cabezas"], contexto=r["contexto"])
    torch.manual_seed(seed)
    modelo = TransformerGemelo(cfg)
    notas = {}

    muertos = None
    if "colapso" in spec:
        with open(os.path.join(corpus_dir, f"colapso_{spec['colapso']}_s{seed}.json"),
                  encoding="utf-8") as f:
            real = json.load(f)
        if real["seed"] != seed or real["V"] != r["vocab_size"]:
            raise RuntimeError("the collapse realization does not match this seed/V")
        muertos = torch.tensor(real["ids_muertos"], dtype=torch.long)
        notas["n_muertos"] = real["n_muertos"]

    if spec.get("tablas_de"):
        ref = os.path.join(runs_dir, nombre_corrida(spec["tablas_de"], seed))
        if not os.path.exists(os.path.join(ref, "COMPLETA.json")):
            raise RuntimeError(f"{cond} needs {ref} COMPLETE (its trained tables)")
        ult = ckpts(ref)[-1][1]
        sd = torch.load(ult, map_location="cpu", weights_only=False)["modelo"]
        with torch.no_grad():
            modelo.wte.weight.copy_(sd["wte.weight"])
            modelo.lm_head.weight.copy_(sd["lm_head.weight"])
        notas["tablas_de"] = os.path.relpath(ult, runs_dir)

    modelo = modelo.to(dev)
    if muertos is not None:
        modelo.set_muertos(muertos)          # -inf mask on lm_head + gradient hook on wte

    alpha = spec.get("alpha", 1.0)
    if alpha == 0.0:
        modelo.wte.weight.requires_grad_(False)
    if spec.get("congelar_salida"):
        modelo.lm_head.weight.requires_grad_(False)

    trunc = spec.get("truncar")
    p_trunc = dict(modelo.named_parameters())[trunc] if trunc else None
    if p_trunc is not None:
        truncar_(p_trunc, M_ESTRELLA)

    wte = [p for n, p in modelo.named_parameters() if n == "wte.weight" and p.requires_grad]
    resto = [p for n, p in modelo.named_parameters() if n != "wte.weight" and p.requires_grad]
    grupos = [{"params": resto, "lr": r["lr"], "nombre": "resto", "lr_base": r["lr"]}]
    if wte:
        grupos.append({"params": wte, "lr": r["lr"] * alpha, "nombre": "wte",
                       "lr_base": r["lr"] * alpha})
    opt = torch.optim.AdamW(grupos, betas=tuple(r["betas"]), weight_decay=r["weight_decay"])
    return modelo, opt, p_trunc, cfg, notas


# ============================================================ train one run
def adelgazar(ruta):
    est = torch.load(ruta, map_location="cpu", weights_only=False)
    if "opt" not in est:
        return
    est.pop("opt")
    est["opt_adelgazado"] = True
    torch.save(est, ruta + ".tmp")
    os.replace(ruta + ".tmp", ruta)
    man = ruta + ".manifest.json"
    if os.path.exists(man):
        try:
            from provenance import registrar_metadata, leer_manifiesto
            m = leer_manifiesto(ruta)
            registrar_metadata(ruta, fuentes=m.get("fuentes"),
                               params={**m.get("params", {}), "opt_adelgazado": True},
                               comando=m.get("comando"), imprimir=False)
        except Exception as e:
            print(f"  [warning] could not rewrite the manifest of {ruta}: {e}")


def entrenar(cond, seed, r, dev, runs_dir, corpus_dir, espejo=None):
    from provenance import exigir_pool, registrar_metadata
    nombre = nombre_corrida(cond, seed)
    d = os.path.join(runs_dir, nombre)
    os.makedirs(d, exist_ok=True)
    if os.path.exists(os.path.join(d, "COMPLETA.json")):
        print(f"[{nombre}] already complete")
        if espejo:
            espejar(d, espejo)
        return
    print("=" * 74 + f"\n  {nombre}   spec={CONDICIONES[cond]}\n" + "=" * 74, flush=True)

    train, val = corpus_de(corpus_dir, cond, seed)
    fuentes = [exigir_pool(train), exigir_pool(val)]
    ids = np.load(train)
    ids_val = np.load(val)
    if int(ids.max()) >= r["vocab_size"] or int(ids_val.max()) >= r["vocab_size"]:
        raise RuntimeError("ids outside the table")
    print(f"  [corpus] {os.path.basename(train)} {ids.size:,} tok | val {os.path.basename(val)} "
          f"{ids_val.size:,} tok | {r['pasos']*r['batch']*r['contexto']/ids.size:.2f} passes")

    modelo, opt, p_trunc, cfg, notas = construir(cond, seed, r, dev, runs_dir, corpus_dir)

    hechos = ckpts(d)
    paso0 = 0
    if hechos:
        paso0, ult = hechos[-1]
        est = torch.load(ult, map_location=dev, weights_only=False)
        if "opt" not in est:
            raise RuntimeError(f"{ult} has no optimizer state: cannot resume exactly. STOP.")
        modelo.load_state_dict(est["modelo"])
        opt.load_state_dict(est["opt"])
        print(f"  [resume] {os.path.basename(ult)}")
    if p_trunc is not None:
        if not (bits_bajos_en_cero(p_trunc, M_ESTRELLA)):
            raise RuntimeError("MANTISSA GATE failed at start. STOP.")
        otra = modelo.lm_head.weight if p_trunc is modelo.wte.weight else modelo.wte.weight
        if bits_bajos_en_cero(otra, M_ESTRELLA):
            raise RuntimeError("MANTISSA GATE: the other table is truncated too. STOP.")
        print(f"  [gate] {CONDICIONES[cond]['truncar']} at m*={M_ESTRELLA}: OK, the other table full: OK")

    rng = np.random.default_rng(seed + 10_000)
    for _ in range(paso0):                                   # re-align the batch stream
        rng.integers(0, ids.size - r["contexto"] - 1, size=r["batch"])

    params_man = {"condicion": cond, "seed": seed, "receta": r, "spec": CONDICIONES[cond], **notas,
                  "torch": torch.__version__, "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                  "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"}
    modelo.train()
    acc = torch.zeros((), device=dev)
    t0 = time.time()
    prev = hechos[-1][1] if hechos else None
    for paso in range(paso0, r["pasos"]):
        esc = min(1.0, (paso + 1) / r["warmup"])
        for g in opt.param_groups:
            g["lr"] = g["lr_base"] * esc
        x, y = lote(ids, r["batch"], r["contexto"], dev, rng)
        _, loss = modelo(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], r["clip"])
        opt.step()
        if p_trunc is not None:
            truncar_(p_trunc, M_ESTRELLA)
        acc += loss.detach()

        n = paso + 1
        if n % r["log_cada"] == 0:
            lm = float(acc) / r["log_cada"]
            acc.zero_()
            tasa = (n - paso0) / max(time.time() - t0, 1e-9)
            print(f"  . {n:>6}/{r['pasos']} loss={lm:.4f} | {tasa:.1f} steps/s | "
                  f"ETA {(r['pasos'] - n) / tasa / 3600:.2f}h", flush=True)
        if n % r["cada"] == 0 or n == r["pasos"]:
            lv = loss_val(modelo, ids_val, r, dev)
            ck = ruta_ckpt(d, n)
            torch.save({"modelo": modelo.state_dict(), "opt": opt.state_dict(), "cfg": cfg.__dict__,
                        "paso": n, "seed": seed, "condicion": cond, "nombre": nombre,
                        "spec": CONDICIONES[cond], "receta": r, **notas}, ck + ".tmp")
            os.replace(ck + ".tmp", ck)
            registrar_metadata(ck, fuentes=fuentes, params={**params_man, "paso": n, "loss_val": lv},
                               comando=sys.argv, imprimir=False, hash_completo=False)
            if prev and os.path.exists(prev):
                adelgazar(prev)
            prev = ck
            if p_trunc is not None and not bits_bajos_en_cero(p_trunc, M_ESTRELLA):
                raise RuntimeError("MANTISSA GATE lost during training. STOP.")
            with open(os.path.join(d, "curva.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"paso": n, "loss_val": lv, "t": time.time()}) + "\n")
            print(f"  [ckpt {n}] loss_val={lv:.4f}", flush=True)
            parar = os.path.join(runs_dir, "PARAR")
            if os.path.exists(parar) and n < r["pasos"]:
                os.remove(parar)                     # so that the relaunch does not stop again
                print(f"  [PARAR] clean stop at step {n}. Run the same command again to continue.",
                      flush=True)
                return "parado"

    shas = {os.path.basename(f): sha256(f) for f in sorted(glob.glob(os.path.join(d, "*")))
            if not f.endswith(".tmp")}
    with open(os.path.join(d, "COMPLETA.json"), "w", encoding="utf-8") as f:
        json.dump({"nombre": nombre, "pasos": r["pasos"], "sha256": shas,
                   "fin_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, f, indent=1)
    print(f"  [{nombre}] COMPLETE", flush=True)
    if espejo:
        espejar(d, espejo)


def espejar(d, espejo):
    """Copy the complete run to espejo/<name>/ and check every sha256 of COMPLETA.json."""
    nombre = os.path.basename(d)
    dst = os.path.join(espejo, nombre)
    if os.path.exists(os.path.join(dst, "ESPEJO_OK.json")):
        return
    with open(os.path.join(d, "COMPLETA.json"), encoding="utf-8") as f:
        shas = json.load(f)["sha256"]
    os.makedirs(dst, exist_ok=True)
    for fn in list(shas) + ["COMPLETA.json"]:
        shutil.copy2(os.path.join(d, fn), os.path.join(dst, fn))
    malos = [fn for fn, h in shas.items() if sha256(os.path.join(dst, fn)) != h]
    if malos:
        raise RuntimeError(f"MIRROR of {nombre}: different hash in {malos}. STOP.")
    with open(os.path.join(dst, "ESPEJO_OK.json"), "w", encoding="utf-8") as f:
        json.dump({"archivos": len(shas), "verificado_utc":
                   time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, f)
    print(f"  [mirror] {nombre} -> {dst} ({len(shas)} files, hashes OK)", flush=True)


# ============================================================ autotest
def autotest():
    import tempfile
    print("=" * 74 + "\n  AUTOTEST entrenar_paper (CPU, tiny model)\n" + "=" * 74)
    fallos = 0

    def chequeo(nombre, ok):
        nonlocal fallos
        fallos += not ok
        print(f"  {nombre:64s} {'OK' if ok else 'FAIL'}", flush=True)

    r = dict(RECETA, vocab_size=64, d_model=32, n_capas=2, n_cabezas=2, contexto=16, batch=4,
             lr=1e-3, warmup=3, pasos=20, cada=10, log_cada=10, lotes_val=2)
    dev = torch.device("cpu")
    from modelo import ConfigModelo, TransformerGemelo
    sys.path.insert(0, SRC)
    from preparar_corpus import remap_de  # noqa: F401  (same remapping mechanics)

    with tempfile.TemporaryDirectory() as tmp:
        cdir, rdir, edir = (os.path.join(tmp, x) for x in ("corpus", "runs", "espejo"))
        os.makedirs(cdir)
        g = np.random.default_rng(0)
        muertos = [5, 9, 33]
        for s in SEEDS:
            base = g.integers(0, 64, 5000).astype(np.uint16)
            for obj in ("bpe", "reset", "corrido"):
                np.save(os.path.join(cdir, f"train_{obj}_s{s}.npy"), base)
            for p in ("p09",):
                with open(os.path.join(cdir, f"colapso_{p}_s{s}.json"), "w") as f:
                    json.dump({"seed": s, "V": 64, "n_muertos": 3, "ids_muertos": muertos}, f)
                rem = base.copy(); rem[np.isin(rem, muertos)] = 0
                np.save(os.path.join(cdir, f"train_colapso{p[1:]}_s{s}.npy"), rem)
                np.save(os.path.join(cdir, f"val_colapso{p[1:]}_s{s}.npy"), rem[:800])
        for obj in ("bpe", "reset", "corrido"):
            np.save(os.path.join(cdir, f"val_{obj}.npy"), g.integers(0, 64, 800).astype(np.uint16))

        def correr(cond, s=42, rr=r, esp=None):
            entrenar(cond, s, rr, dev, rdir, cdir, espejo=esp)
            return torch.load(ckpts(os.path.join(rdir, nombre_corrida(cond, s)))[-1][1],
                              map_location="cpu", weights_only=False)

        def init(s=42):
            torch.manual_seed(s)
            return TransformerGemelo(ConfigModelo(vocab_size=64, d_model=32, n_capas=2,
                                                  n_cabezas=2, contexto=16)).state_dict()

        i42 = init(42)
        chequeo("same seed -> same initialization (two builds)",
                all(torch.equal(i42[k], init(42)[k]) for k in i42))
        ctl = correr("control", esp=edir)["modelo"]
        chequeo("control: wte, lm_head and blocks move",
                all(not torch.equal(ctl[k], i42[k]) for k in
                    ("wte.weight", "lm_head.weight", "bloques.0.mlp.0.weight")))
        d_ctl = os.path.join(rdir, "control_s42")
        c10 = torch.load(ruta_ckpt(d_ctl, 10), weights_only=False)
        c20 = torch.load(ruta_ckpt(d_ctl, 20), weights_only=False)
        chequeo("thinning: intermediate without optimizer, last with optimizer", "opt" not in c10 and "opt" in c20)
        chequeo("validation curve written at every checkpoint",
                len(open(os.path.join(d_ctl, "curva.jsonl")).readlines()) == 2)
        chequeo("mirror: copy + verified hashes",
                os.path.exists(os.path.join(edir, "control_s42", "ESPEJO_OK.json")))

        cie = correr("ciego")["modelo"]
        chequeo("ciego: final wte == the seed's initial wte (exact)",
                torch.equal(cie["wte.weight"], i42["wte.weight"]))
        chequeo("ciego: lm_head does move", not torch.equal(cie["lm_head.weight"], i42["lm_head.weight"]))
        a05 = correr("alpha05")["modelo"]
        dw = lambda sd: float((sd["wte.weight"] - i42["wte.weight"]).norm())
        chequeo("alpha05: wte moves, less than in the control", 0 < dw(a05) < dw(ctl))

        amb = correr("ambas_congel")["modelo"]
        chequeo("ambas_congel: tables == those of the final control, frozen",
                torch.equal(amb["wte.weight"], ctl["wte.weight"])
                and torch.equal(amb["lm_head.weight"], ctl["lm_head.weight"]))
        try:
            entrenar("ambas_congel", 43, r, dev, rdir, cdir); ok = False
        except RuntimeError:
            ok = True
        chequeo("ambas_congel stops if the control of its seed is not complete", ok)

        de = correr("deg_ent")["modelo"]; ds = correr("deg_sal")["modelo"]
        chequeo("deg_ent: wte with low bits at 0, lm_head full",
                bits_bajos_en_cero(de["wte.weight"], 2) and not bits_bajos_en_cero(de["lm_head.weight"], 2))
        chequeo("deg_sal: lm_head with low bits at 0, wte full",
                bits_bajos_en_cero(ds["lm_head.weight"], 2) and not bits_bajos_en_cero(ds["wte.weight"], 2))

        col = correr("colapso09")["modelo"]
        # with no gradient, a merged row only changes through AdamW's decoupled decay:
        # p_final = p_init * prod_t (1 - lr_t * wd)
        decay = float(np.prod([1 - r["lr"] * min(1.0, (t + 1) / r["warmup"]) * r["weight_decay"]
                               for t in range(r["pasos"])]))
        chequeo("collapse: mask registered; merged rows of wte = init x decay (no gradient)",
                col["mask_muertos"].nonzero().flatten().tolist() == muertos
                and torch.allclose(col["wte.weight"][muertos], i42["wte.weight"][muertos] * decay,
                                   rtol=1e-5, atol=1e-8)
                and not torch.allclose(col["wte.weight"][[1, 2]], i42["wte.weight"][[1, 2]] * decay))
        with torch.no_grad():
            from modelo import ConfigModelo as C2
            m = TransformerGemelo(C2(vocab_size=64, d_model=32, n_capas=2, n_cabezas=2, contexto=16))
            m.load_state_dict(col); m.set_muertos(torch.tensor(muertos))
            lg, _ = m(torch.zeros(1, 4, dtype=torch.long))
        chequeo("collapse: logits of merged ids = -inf", bool(torch.isinf(lg[..., muertos]).all()))

        # exact resume: 20 steps + extend to 30  ==  30 steps in one go (deterministic CPU)
        r30 = dict(r, pasos=30)
        correr("reset", rr=r)
        os.remove(os.path.join(rdir, "reset_s42", "COMPLETA.json"))   # = interruption at step 20 of 30
        res_a = correr("reset", rr=r30)["modelo"]
        shutil.rmtree(os.path.join(rdir, "reset_s42"))
        res_b = correr("reset", rr=r30)["modelo"]
        chequeo("resume: 20 + 10 steps == 30 in one go (bit for bit)",
                all(torch.equal(res_a[k], res_b[k]) for k in res_a))
        # PARAR: clean stop at the next checkpoint, removes the signal, and resumes just as exactly
        open(os.path.join(rdir, "PARAR"), "w").close()
        ret = entrenar("deg_ent", 43, r, dev, rdir, cdir)
        d43 = os.path.join(rdir, "deg_ent_s43")
        ok = (ret == "parado" and [p for p, _ in ckpts(d43)] == [10]
              and not os.path.exists(os.path.join(d43, "COMPLETA.json"))
              and not os.path.exists(os.path.join(rdir, "PARAR")))
        entrenar("deg_ent", 43, r, dev, rdir, cdir)
        ok = ok and os.path.exists(os.path.join(d43, "COMPLETA.json"))
        chequeo("PARAR: stops at the next checkpoint, removes the signal, resumes to completion", ok)
        # interrupted mirror: without ESPEJO_OK it is redone
        os.remove(os.path.join(edir, "control_s42", "ESPEJO_OK.json"))
        os.remove(os.path.join(edir, "control_s42", "curva.jsonl"))
        espejar(os.path.join(rdir, "control_s42"), edir)
        chequeo("half-done mirror is redone and verified",
                os.path.exists(os.path.join(edir, "control_s42", "ESPEJO_OK.json"))
                and os.path.exists(os.path.join(edir, "control_s42", "curva.jsonl")))
        co42 = correr("corrido")["modelo"]
        chequeo("same corpus, same stream: corrido_s42 == reset_s42 at 20 steps (determinism)",
                all(torch.equal(co42[k], torch.load(ruta_ckpt(os.path.join(rdir, 'reset_s42'), 20),
                                                    weights_only=False)["modelo"][k]) for k in co42))
        chequeo("queue: 27 runs, control before ambas_congel",
                len(armar_cola()) == 27
                and armar_cola().index(("control", 44)) < armar_cola().index(("ambas_congel", 42)))
    print("=" * 74 + f"\n  AUTOTEST: {'ALL OK' if fallos == 0 else str(fallos) + ' FAILURE(S)'}\n" + "=" * 74)
    return fallos


def main():
    ap = argparse.ArgumentParser(description="Single launcher of the paper's training runs")
    ap.add_argument("--condicion", choices=list(CONDICIONES))
    ap.add_argument("--seed", type=int, choices=SEEDS)
    ap.add_argument("--cola", action="store_true", help="run the queue in order (resumable)")
    ap.add_argument("--hasta", type=int, default=None, help="with --cola: at most this many runs")
    ap.add_argument("--listar", action="store_true")
    ap.add_argument("--runs", default=os.path.join(AQUI, "runs"))
    ap.add_argument("--corpus", default=os.path.join(AQUI, "corpus"))
    ap.add_argument("--espejo", default=None, help="mirror folder on a second disk (optional)")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--autotest", action="store_true")
    a = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False       # true fp32
    torch.backends.cudnn.allow_tf32 = False
    if a.autotest:
        return 1 if autotest() else 0

    cola = armar_cola()
    if a.listar:
        for c, s in cola:
            print(f"  {nombre_corrida(c, s):22s} {estado(a.runs, c, s, RECETA['pasos'])}")
        return 0

    dev = torch.device("cuda" if a.gpu and torch.cuda.is_available() else "cpu")
    if dev.type != "cuda":
        print("[WARNING] no GPU (missing --gpu?)")
    else:
        print(f"[gpu] {torch.cuda.get_device_name(0)}")
    if a.espejo and not os.path.isdir(os.path.dirname(a.espejo.rstrip("/")) or "/"):
        raise RuntimeError(f"the parent of the mirror {a.espejo} does not exist (disk not mounted?)")

    if a.cola:
        if a.espejo:                                 # mirrors left half-done by an interruption
            for c, s in cola:
                if estado(a.runs, c, s, RECETA["pasos"]) == "completa":
                    espejar(os.path.join(a.runs, nombre_corrida(c, s)), a.espejo)
        pend = [(c, s) for c, s in cola if estado(a.runs, c, s, RECETA["pasos"]) != "completa"]
        for i, (c, s) in enumerate(pend[: a.hasta] if a.hasta else pend):
            print(f"\n######## queue {i + 1}/{len(pend)}: {nombre_corrida(c, s)}", flush=True)
            if entrenar(c, s, RECETA, dev, a.runs, a.corpus, espejo=a.espejo) == "parado":
                print("[queue] stopped by PARAR.")
                return 0
        print("\n[queue] done. State:")
        for c, s in cola:
            print(f"  {nombre_corrida(c, s):22s} {estado(a.runs, c, s, RECETA['pasos'])}")
        return 0

    if not (a.condicion and a.seed):
        print("Pass --condicion and --seed, or --cola, or --listar, or --autotest.")
        return 1
    entrenar(a.condicion, a.seed, RECETA, dev, a.runs, a.corpus, espejo=a.espejo)
    return 0


if __name__ == "__main__":
    sys.exit(main())
