#!/usr/bin/env python3
"""
run_pipeline.py -- run the whole study, or only the report, and write two files at the repo root:

  pipeline_results_raw.txt   every step's output, in order (plain text)
  pipeline_report.html       status table, the paper's key numbers, and every figure (self-contained)

Two modes:
  python run_pipeline.py --report-only     minutes, CPU. Recomputes the depth analysis, the figures, Table 2 and
                                           the report from the results shipped in results/.
  python run_pipeline.py                   the full pipeline: download the text, build the corpora, train the
                                           27 models and the 3 grokking models, extract, measure, analyse, report.
                                           About 100 hours on one RTX 5060 Ti (16 GB). Resumable. Steps whose
                                           outputs are already in results/ (the paper's) are skipped.
  python run_pipeline.py --from-scratch    the same, recomputing every result: the paper's results/ is first copied
                                           to results_paper/ (for comparison) and emptied. Run the same command
                                           again to resume an interrupted run (results_paper/ is then left alone).

Other options:
  --dry-run            show what would run, run nothing (does not touch the .txt or the .html)
  --list-steps         print the step names
  --force-step NAME    run that step even if its outputs exist (repeatable)

Every step is skipped when all its declared outputs already exist, so an interrupted run resumes where it stopped.
Each step's output is kept in .pipeline_done/<step>.log.json, and the .txt and the .html are rewritten after every
step, so nothing already done is lost if the run is interrupted.

Exit codes: 0 all steps OK or skipped | 1 a step failed | 2 bad arguments | 130 interrupted (Ctrl+C).
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
RES = ROOT / "results"
RES_PAPER = ROOT / "results_paper"
FIG = RES / "figuras"
DONE = ROOT / ".pipeline_done"
SEEDS = (42, 43, 44)
CONDS = ["control", "colapso09", "deg_ent", "deg_sal", "alpha05", "ciego", "ambas_congel", "reset", "corrido"]
VIRGENES = ["control", "colapso09", "deg_ent", "deg_sal", "ambas_congel", "reset", "corrido"]


@dataclass
class Step:
    name: str
    script: str
    args: list = field(default_factory=list)
    outputs: list = field(default_factory=list)     # paths relative to ROOT
    full_only: bool = True                           # skipped in --report-only
    what: str = ""


def _modelos():
    return [f"{c}_s{s}" for s in SEEDS for c in CONDS] + [f"virgen_{c}_s{s}" for s in SEEDS for c in VIRGENES]


STEPS = [
    Step("download_text", "descargar_texto.py", [],
         [f"corpus/texto_{t}.jsonl" for t in ("s42", "s43", "s44", "val")],
         what="FineWeb-Edu text: 3 x 100,000 training documents + 2,000 validation documents"),
    Step("prepare_corpus", "preparar_corpus.py", [],
         ["corpus/preparar_corpus_stats.json"] +
         [f"corpus/train_{c}_s{s}.npy" for s in SEEDS for c in ("bpe", "colapso09", "reset", "corrido")],
         what="token ids for every condition and seed"),
    Step("select_words", "seleccion.py", [], ["results/seleccion.json"],
         what="the 7,675 words, 400 anchors and the collapse's own word sets"),
    Step("train", "entrenar_paper.py", ["--cola", "--gpu"],
         [f"runs/{c}_s{s}/COMPLETA.json" for s in SEEDS for c in CONDS],
         what="the 27 models (30,000 steps each)"),
    Step("extract", "extraer.py", ["--gpu"], [f"cache/{m}.npz" for m in _modelos()],
         what="hidden states and output JS of 48 models (27 trained + 21 untrained twins), last token"),
    Step("extract_mean", "extraer.py", ["--gpu", "--modo", "media"], [f"cache_media/{m}.npz" for m in _modelos()],
         what="the same, reading a word as the mean of its tokens"),
    Step("measure_loss", "medir_loss.py", ["--gpu"],
         ["results/loss/streams.json"] + [f"results/loss/{c}_s{s}.npz" for s in SEEDS for c in CONDS]
         + [f"results/loss/{c}_s{s}_paso{p}.npz" for s in SEEDS for c in ("reset", "corrido")
            for p in (22000, 24000, 26000, 28000)],
         what="validation NLL per token (and at the last checkpoints of the trigram models)"),
    Step("plane", "plano.py", [], ["results/plano.json"], what="the plane and the paper's criteria"),
    Step("robustness", "robustez.py", [], ["results/robustez.json"], what="CKA and standardized dimensions"),
    Step("robustness_mean", "robustez.py",
         ["--cache", "../cache_media", "--planos", "forward", "forward_cka", "--salida", "../results/robustez_media.json"],
         ["results/robustez_media.json"], what="robustness with the mean-over-tokens readout"),
    Step("curves", "curvas.py", [], ["results/curvas_forward.json", "results/curvas_forward_pares.json"],
         what="damage per layer"),
    Step("curves_mean", "curvas.py",
         ["--cache", "../cache_media", "--salida", "../results/curvas_forward_media.json"],
         ["results/curvas_forward_media.json"], what="damage per layer, mean-over-tokens readout"),
    Step("depth", "zonas.py", [], ["results/zonas.json"], full_only=False,
         what="rank correlation of loss and damage, layer by layer"),
    Step("depth_mean", "zonas.py",
         ["--curvas", "../results/curvas_forward_media.json", "--salida", "../results/zonas_media.json"],
         ["results/zonas_media.json"], full_only=False, what="the same, mean-over-tokens readout"),
    Step("characters", "caracteres.py", [], ["results/caracteres.json"],
         what="segmentation pair at an equal number of characters seen; passes over the data; the collapse's "
              "training loss in bits per character"),
    Step("generate", "circuito.py", ["--gpu", "--generar"], [f"results/circuito/{c}_s{s}.json" for s in SEEDS for c in CONDS],
         what="free generation: 100 prompts x 2 samples x 1,000 characters, 27 models"),
    Step("score_generation", "circuito.py", ["--gpu", "--puntuar", "--resumir", "--sin_cola"],
         ["results/circuito_bpc_sin_cola.json", "results/circuito_resumen_sin_cola.json"],
         what="generated text read by controls of other seeds"),
    Step("score_generation_with_tail", "circuito.py", ["--gpu", "--puntuar", "--resumir"],
         ["results/circuito_bpc.json", "results/circuito_resumen.json"],
         what="the same, keeping the cut-off last word (the first pass, Appendix C)"),
    Step("train_grok", "entrenar_grok.py", [], [], what="three grokking models for the positive control"),
    Step("positive_control", "control_positivo.py", [], ["results/control_positivo.json"],
         what="12 checks of the measure on known structure"),
    Step("figures", "figuras.py", [],
         [f"results/figuras/{f}.pdf" for f in ("fig1_inversion", "fig2_profundidad", "fig3_plano", "figA_circuito")]
         + ["results/figuras/tabla_circuito.tex"], full_only=False, what="Figures 1-3, Figure A and Table 2"),
]
# entrenar_grok trains one seed per call
_grok = next(s for s in STEPS if s.name == "train_grok")
_grok_index = STEPS.index(_grok)
STEPS[_grok_index:_grok_index + 1] = [
    Step(f"train_grok_s{s}", "entrenar_grok.py", ["--seed", str(s)], [f"runs_grok/grok_s{s}/curva.json"],
         what=f"grokking model, seed {s}") for s in (0, 1, 2)]


@dataclass
class Result:
    name: str
    status: str            # OK / FAIL / SKIPPED / DRY
    seconds: float = 0.0
    stdout: str = ""
    stderr: str = ""
    command: str = ""


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _missing(step: Step) -> list:
    return [p for p in step.outputs if not (ROOT / p).exists()]


def _log_path(step: Step) -> Path:
    return DONE / f"{step.name}.log.json"


def run_step(step: Step, force: bool, dry: bool) -> Result:
    cmd = [sys.executable, str(SRC / step.script)] + step.args
    shown = " ".join(["python", f"src/{step.script}"] + step.args)
    if step.outputs and not _missing(step) and not force:
        r = Result(step.name, "SKIPPED", command=shown)
        if _log_path(step).exists():                       # keep the output of the run that made the files
            prev = json.loads(_log_path(step).read_text(encoding="utf-8"))
            r.stdout, r.stderr, r.seconds = prev.get("stdout", ""), prev.get("stderr", ""), prev.get("seconds", 0)
        return r
    if dry:
        return Result(step.name, "DRY", command=shown)
    t0 = time.time()
    p = subprocess.run(cmd, cwd=SRC, capture_output=True, text=True)
    ok = p.returncode == 0 and not _missing(step)
    r = Result(step.name, "OK" if ok else "FAIL", time.time() - t0, p.stdout, p.stderr, shown)
    DONE.mkdir(exist_ok=True)
    prev_ok = _log_path(step).exists() and json.loads(_log_path(step).read_text())["status"] == "OK"
    if ok or not prev_ok:                                   # never overwrite a good log with a failed one
        _write_atomic(_log_path(step), json.dumps(r.__dict__, ensure_ascii=False))
    return r


# ============================================================ key numbers for the report
def _load(name):
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def key_numbers() -> list:
    """[(title, header, rows)] read from results/."""
    import numpy as np
    out = []
    pl = _load("plano.json")
    if pl:
        cc = pl["forward"]["contra_control"]
        rows = [[c, f"{np.mean(v['delta_bpc']):+.4f}", f"{v['y_area']:.2f}", v["patron"]] for c, v in cc.items()]
        out.append(("Loss cost and structural damage (hidden layers 1-6) vs control",
                    ["condition", "delta bits/char", "damage", "pattern"], rows))
        if "ruido_loss" in pl:
            rl = pl["ruido_loss"]
            out.append(("Seed noise of the loss: the three BPE controls",
                        ["control bits/char (s42, s43, s44)", "largest difference", "mean difference"],
                        [[", ".join(f"{x:.4f}" for x in rl["bpc_controles"]), f"{rl['max']:.5f}",
                          f"{rl['media']:.5f}"]]))
        ti = pl["tabla_intervenida"]["contra_control"]
        rows = [[c, f"{np.mean(ti[c]['delta_bpc']):+.4f}",
                 f"{1 - max(ti[c]['cruzados']['area']):.2f} - {1 - min(ti[c]['cruzados']['area']):.2f}"]
                for c in ("deg_ent", "deg_sal")]
        out.append(("Figure 1a: each table degradation measured at its own table",
                    ["condition", "delta bits/char", "damage (range over 6 pairs)"], rows))
        rows = [[k, ", ".join(v["inversiones_robustas"]) if k == "C1" else "", ""] for k, v in
                [("C1", pl["forward"]["C1"])]]
        rows += [[arm, v["patron"], v["fuente"]] for arm, v in pl["forward"]["C2"].items()]
        out.append(("Robust inversions (C1) and strongest pattern per arm (C2), hidden-state reading",
                    ["", "inversions / pattern", "source"], rows))
    rob, robm = _load("robustez.json"), _load("robustez_media.json")
    if pl and rob and robm:
        pares = ["deg_ent|deg_sal", "colapso09|ciego", "deg_sal|ciego", "deg_ent|ciego"]
        cols = [pl["forward"], rob["forward_cka"], rob["forward_std"], robm["forward"], robm["forward_cka"]]
        rows = [[p] + [c["pares"][p]["patron"] for c in cols] for p in pares]
        out.append(("Appendix B: verdicts under three measures and two readouts",
                    ["pair", "ours", "CKA", "standardized", "ours (mean)", "CKA (mean)"], rows))
    z, zm = _load("zonas.json"), _load("zonas_media.json")
    if z:
        rows = [["last token"] + [f"{c['rho']:+.1f}" for c in z["capas_bpe"]]]
        if zm:
            rows.append(["mean over tokens"] + [f"{c['rho']:+.1f}" for c in zm["capas_bpe"]])
        out.append(("Figure 2b: Spearman rho(loss cost, damage) per layer, BPE family",
                    ["readout", "emb"] + [str(i) for i in range(1, 9)], rows))
    cr = _load("circuito_resumen_sin_cola.json")
    if cr:
        rows = [[c, f"{v['dB']:+.2f}", f"{v['d_deriva']:+.3f}", f"{v['frac_palabras']:.2f}"]
                for c, v in cr["condiciones"].items()]
        out.append(("Table 2: free generation (read by controls of other seeds)",
                    ["condition", "generation delta bits/char", "drift vs control", "real words"], rows))
    pc = _load("control_positivo.json")
    if pc:
        rows = [[k, "pass" if v else "FAIL"] for k, v in pc["predicciones"].items()]
        out.append((f"Appendix A: positive control, {sum(pc['predicciones'].values())}/{len(rows)} checks passed",
                    ["check", "result"], rows))
    ca = _load("caracteres.json")
    if ca:
        cv, pa = ca["caracteres_vistos"], ca["pasadas"]
        rows = [[str(s), f"{cv[str(s)]['bpc_reset_30000']:.3f}", f"{cv[str(s)]['bpc_corrido_equivalente']:.3f}",
                 f"{pa[str(s)]['bpe']:.2f}", f"{pa[str(s)]['reset']:.2f}", f"{pa[str(s)]['corrido']:.2f}"]
                for s in SEEDS]
        out.append((f"Segmentation at an equal number of characters seen (verdict: {cv['veredicto']}), and passes "
                    "over the training data",
                    ["seed", "reset bits/char", "shifted bits/char", "passes BPE", "passes reset",
                     "passes shifted"], rows))
        co = ca["colapso_vocab_propio"]
        rows = [[str(s), f"{co[str(s)]['brecha_bpc_aprox']:+.3f}"] for s in SEEDS]
        out.append(("Collapse: training validation loss in its own vocabulary vs control (approx. bits/char)",
                    ["seed", "gap"], rows))
    return out


# ============================================================ outputs
def write_raw(results: list, path: Path) -> None:
    lines = [f"run_pipeline.py -- {time.strftime('%Y-%m-%d %H:%M:%S')}", ""]
    for r in results:
        lines += ["=" * 100, f"[{r.status}] {r.name}   ({r.seconds:.0f} s)   $ {r.command}", "=" * 100,
                  r.stdout.rstrip()]
        if r.stderr.strip():
            lines += ["--- stderr ---", r.stderr.rstrip()]
        lines.append("")
    lines += ["=" * 100, "KEY NUMBERS", "=" * 100]
    for title, header, rows in key_numbers():
        lines += ["", title, "  " + " | ".join(header)] + ["  " + " | ".join(map(str, r)) for r in rows]
    _write_atomic(path, "\n".join(lines) + "\n")


def write_html(results: list, path: Path) -> None:
    e = html.escape
    color = {"OK": "#0a7d32", "SKIPPED": "#666666", "FAIL": "#b3261e", "DRY": "#666666"}
    parts = ["<!doctype html><html lang='en'><head><meta charset='utf-8'>",
             "<meta name='viewport' content='width=device-width, initial-scale=1'>",
             "<title>Loss and internal structure rank degradations differently -- pipeline report</title>",
             "<style>body{font-family:system-ui,-apple-system,Segoe UI,sans-serif;max-width:1000px;margin:2rem auto;"
             "padding:0 1rem;color:#191919;line-height:1.45}h1{font-size:1.4rem}h2{font-size:1.1rem;margin-top:2rem}"
             "table{border-collapse:collapse;margin:.5rem 0 1rem;font-size:.88rem}td,th{border-bottom:1px solid #ddd;"
             "padding:.25rem .6rem;text-align:left}th{font-weight:600}img{max-width:100%;border:1px solid #eee}"
             "code{background:#f4f4f4;padding:0 .25rem}.muted{color:#666}</style></head><body>",
             "<h1>Loss and internal structure rank degradations differently: an input/output inversion in a small "
             "language model</h1>",
             f"<p class='muted'>Pipeline report, {e(time.strftime('%Y-%m-%d %H:%M'))}. Raw output of every step: "
             "<code>pipeline_results_raw.txt</code>.</p>",
             "<h2>Steps</h2><table><tr><th>step</th><th>status</th><th>seconds</th><th>command</th></tr>"]
    for r in results:
        parts.append(f"<tr><td>{e(r.name)}</td><td style='color:{color.get(r.status, '#191919')}'>{e(r.status)}"
                     f"</td><td>{r.seconds:.0f}</td><td><code>{e(r.command)}</code></td></tr>")
    parts.append("</table>")
    for title, header, rows in key_numbers():
        parts.append(f"<h2>{e(title)}</h2><table><tr>" + "".join(f"<th>{e(h)}</th>" for h in header) + "</tr>")
        parts += ["<tr>" + "".join(f"<td>{e(str(c))}</td>" for c in r) + "</tr>" for r in rows]
        parts.append("</table>")
    parts.append("<h2>Figures</h2>")
    for f in ("fig1_inversion", "fig2_profundidad", "fig3_plano", "figA_circuito"):
        p = FIG / f"{f}.png"
        if p.exists():
            b64 = base64.b64encode(p.read_bytes()).decode()
            parts.append(f"<p><strong>{e(f)}</strong></p><img alt='{e(f)}' src='data:image/png;base64,{b64}'>")
    parts.append("</body></html>")
    _write_atomic(path, "\n".join(parts))


def preparar_desde_cero(dry: bool) -> None:
    """--from-scratch: keep the shipped results in results_paper/ and start from an empty results/ (once)."""
    if RES_PAPER.exists():
        print(f"{RES_PAPER.name}/ exists: resuming the from-scratch run (results/ is not emptied again)")
        return
    if dry:
        print(f"would copy results/ to {RES_PAPER.name}/, empty results/ and .pipeline_done/, then run every step")
        return
    shutil.copytree(RES, RES_PAPER)
    for p in RES.iterdir():
        shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()
    if DONE.exists():
        shutil.rmtree(DONE)
    print(f"the paper's results were copied to {RES_PAPER.name}/; results/ is empty and every step will run")


def main() -> int:
    ap = argparse.ArgumentParser(description="Run the pipeline and write the report.")
    ap.add_argument("--report-only", action="store_true", help="only the analysis and report steps (CPU, minutes)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--list-steps", action="store_true")
    ap.add_argument("--force-step", action="append", default=[])
    ap.add_argument("--from-scratch", action="store_true",
                    help="recompute every result (the shipped results/ is kept in results_paper/)")
    try:
        a = ap.parse_args()
    except SystemExit:
        return 2
    names = [s.name for s in STEPS]
    if a.list_steps:
        for s in STEPS:
            print(f"  {s.name:20s} {'' if s.full_only else '[report] '}{s.what}")
        return 0
    bad = [n for n in a.force_step if n not in names]
    if bad:
        print(f"unknown step(s): {bad}. Use --list-steps.")
        return 2
    if a.from_scratch and a.report_only:
        print("--from-scratch and --report-only exclude each other")
        return 2
    if a.from_scratch:
        preparar_desde_cero(a.dry_run)
    steps = [s for s in STEPS if not (a.report_only and s.full_only)]
    raw, rep = ROOT / "pipeline_results_raw.txt", ROOT / "pipeline_report.html"
    results = []
    try:
        for s in steps:
            print(f"[{len(results) + 1}/{len(steps)}] {s.name}: {s.what}", flush=True)
            forzar = s.name in a.force_step or (a.report_only and not s.full_only)   # report steps always rerun
            r = run_step(s, forzar, a.dry_run)
            results.append(r)
            print(f"    -> {r.status} ({r.seconds:.0f} s)", flush=True)
            if not a.dry_run:
                write_raw(results, raw)
                write_html(results, rep)
            if r.status == "FAIL":
                print(f"\nStep {s.name} failed. See pipeline_results_raw.txt.")
                return 1
    except KeyboardInterrupt:
        if not a.dry_run and results:
            write_raw(results, raw)
        print("\ninterrupted")
        return 130
    if not a.dry_run:
        print(f"\n-> {raw.name}\n-> {rep.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
