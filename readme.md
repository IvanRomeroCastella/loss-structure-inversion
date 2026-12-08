# Loss and internal structure rank degradations differently

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24987763.svg)](https://doi.org/10.5281/zenodo.24987763)

Code, results and paper for *"Loss and internal structure rank degradations differently: an input/output inversion
in a small language model"* (Ivan Romero Castella, 2026).

## What this repo is about

The loss of a language model is routinely used to judge how much an intervention harmed it. That assumes the loss
*ranks* harm, not only that it detects it. We train an 82M-parameter decoder-only model under eight controlled
degradations of one recipe, three seeds each, and measure for every model its loss cost and the damage to the
structure of its word representations, both against seed-to-seed variation.

- **The loss detects every degradation.** All eight are outside the seed noise of the loss (0.0023 bits per
  character, the largest difference between the three control seeds).
- **It does not rank them as the structure does.** Degrading the output embedding table costs more loss than
  degrading the input table (+0.53 vs +0.36 bits per character) but damages its table far less (0.29 vs 0.82 on a
  scale from seed-to-seed variation to an untrained model), in every pair of seeds. In the hidden layers the
  inversion holds under three similarity measures and two ways of reading a word.
- **The disagreement lives inside.** It is largest in the early layers and flattens with depth. It reaches neither
  the structure of the output distribution nor free generation, which follows the loss.

The scope is deliberately small: one model size, one dataset, three seeds. The paper says what this setting
supports and what it does not.

## Quick start

```bash
git clone https://github.com/IvanRomeroCastella/loss-structure-inversion.git
cd loss-structure-inversion
pip install -r requirements.txt

# Minutes, CPU: rebuild the depth analysis, every figure, Table 2 and the report from the results in results/
python run_pipeline.py --report-only

# Everything from scratch (about 100 GPU hours on one RTX 5060 Ti, resumable)
python run_pipeline.py --from-scratch
```

Both write `pipeline_report.html` (step status, the paper's key numbers, every figure) and
`pipeline_results_raw.txt` (the output of every step) at the repo root. `--dry-run` shows what would run,
`--list-steps` lists the steps, `--force-step NAME` reruns one step. A step is skipped when its outputs exist, so an
interrupted run resumes where it stopped. Because `results/` ships with the paper's results, a plain
`python run_pipeline.py` skips every step whose outputs are already there. `--from-scratch` first copies the
shipped `results/` to `results_paper/` and empties `results/`, so every result, figure and table is recomputed from
your own run and can be compared with the paper's; run the same command again to resume it.

The figures and Table 2 of the paper are shipped in `results/figuras/` and are rebuilt from `results/` by the
`figures` step (same data, same bytes). To compile the paper:
`cd paper && pdflatex paper && bibtex paper && pdflatex paper && pdflatex paper`.

## Repository structure

```
loss-structure-inversion/
├── readme.md, LICENSE.md (MIT, code), LICENSE-paper.md (CC BY 4.0, paper and results), requirements.txt
├── run_pipeline.py            runs every step in order and writes the report
├── paper/                     paper.tex, refs.bib, paper.pdf
├── assets/                    fixed inputs: BPE tokenizer, trigram vocabularies, SHA-256 of the corpus text
├── results/                   the result files behind every number of the paper (JSON), generated samples,
│                              and the figures and Table 2 (figuras/)
└── src/
    ├── provenance.py          input checks and a manifest next to every artefact
    ├── descargar_texto.py     1. download the FineWeb-Edu text
    ├── preparar_corpus.py     2. token ids for every condition (uses colapso.py)
    ├── seleccion.py           3. the words and anchors that are measured
    ├── entrenar_paper.py      4. train the 27 models (uses modelo.py)
    ├── extraer.py             5. hidden states and output distributions of 48 models
    ├── medir_loss.py          6. validation loss per token
    ├── vara.py                   the similarity measure (library)
    ├── plano.py               7. the plane: loss cost vs structural damage, and the criteria
    ├── robustez.py            8. CKA and standardized dimensions
    ├── curvas.py, zonas.py    9. damage per layer and its rank correlation with the loss
    ├── caracteres.py         10. segmentation pair at an equal number of characters seen; passes over the data
    ├── circuito.py           11. free generation read by controls of other seeds (uses generar.py, a library)
    ├── entrenar_grok.py      12. small models that grok modular addition
    ├── control_positivo.py   13. positive control of the measure on them
    └── figuras.py            14. Figures 1-3, Figure A and Table 2
```

## The pipeline

| step | script | GPU | what it does |
|---|---|---|---|
| download_text | `descargar_texto.py` | | FineWeb-Edu sample-10BT, `shuffle(seed, 10000)`: 100,000 documents per seed (42, 43, 44) and 2,000 validation documents (seed 999) |
| prepare_corpus | `preparar_corpus.py` | | byte-level BPE (16k), the collapse, and two 16k character-trigram vocabularies |
| select_words | `seleccion.py` | | 7,675 lowercase word types with at least 10 validation occurrences: 7,275 targets + 400 anchors |
| train | `entrenar_paper.py` | yes | 9 conditions x 3 seeds, 30,000 steps each (~3.4 h per run) |
| extract, extract_mean | `extraer.py` | yes | per word: hidden states of layers 0-8 and output distribution, for 27 trained models and 21 untrained twins |
| measure_loss | `medir_loss.py` | yes | validation NLL per token, windows of 512 with stride 256 (also at the last four checkpoints of the trigram models) |
| plane | `plano.py` | | the paper's main results (Figure 1, Figure 3) |
| robustness, robustness_mean | `robustez.py` | | Appendix B |
| curves, curves_mean, depth, depth_mean | `curvas.py`, `zonas.py` | | Figure 2 |
| characters | `caracteres.py` | | segmentation pair at an equal number of characters seen, passes over the data, the collapse's training loss in bits per character (Section 6) |
| generate, score_generation, score_generation_with_tail | `circuito.py` | yes | Table 2, Appendix C (with and without the cut-off last word) |
| train_grok_s0..s2, positive_control | `entrenar_grok.py`, `control_positivo.py` | if present | Appendix A |
| figures | `figuras.py` | | every figure and Table 2 |

Every script also runs on its own. The scripts that compute something have an `--autotest` mode that checks them
against a known answer on synthetic data (`python src/vara.py --autotest`, ...): `descargar_texto`, `preparar_corpus`,
`seleccion`, `entrenar_paper`, `extraer`, `medir_loss`, `vara`, `plano`, `robustez`, `caracteres`, `generar`,
`circuito`. The others only read results already checked (`curvas`, `zonas`, `figuras`), are libraries (`modelo`,
`colapso`, `provenance`) or are checked by their output (`entrenar_grok` reproduces the paper's checkpoints;
`control_positivo` runs twelve checks with known answers).

## Data and fixed inputs

- **Text.** FineWeb-Edu (Penedo et al., 2024; ODC-By), config `sample-10BT`, dataset revision
  `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, streamed with `datasets==3.6.0`. The streamed order depends on the
  library version and the dataset revision, so `descargar_texto.py` compares each downloaded file with the SHA-256
  of the text used in the paper (`assets/corpus_text_sha256.json`) and says whether it is identical. A mismatch is
  reported and the pipeline continues on the new text (`--estricto` makes it stop instead). It also checks that the
  validation text shares no document with any training text, and the training texts none with each other: in the
  paper's texts, no FineWeb document id appears in two of the four texts.
- **Tokenizer and vocabularies.** Shipped as fixed inputs.
  `assets/tokenizer_bpe_16000.json` is a byte-level BPE with 16,000 ids trained with Hugging Face `tokenizers`
  (`models.BPE(unk_token="<unk>")`, `pre_tokenizers.ByteLevel(add_prefix_space=True)`, `decoders.ByteLevel()`,
  `trainers.BpeTrainer(vocab_size=16000, special_tokens=["<unk>", "<pad>", "<bos>", "<eos>"])`, otherwise default
  settings) on the first 200,000 non-empty documents of FineWeb-Edu `sample-10BT` streamed with
  `shuffle(seed=0, buffer_size=10000)`. `assets/vocab_{reset,corrido}.json` (256 bytes + 15,744 character trigrams)
  hold the most frequent trigrams of another sample of FineWeb-Edu text; `preparar_corpus.construir_vocab` shows
  how they were built.
- **Model weights are not shipped.** `run_pipeline.py` trains them.

## Hardware and software

Developed and run on one NVIDIA RTX 5060 Ti (16 GB), Intel i7-14700F, 64 GB RAM, Ubuntu 24.04, Python 3.13,
PyTorch 2.10 (CUDA 12.8). Training is in full fp32 (TF32 off). The full pipeline takes about 100 GPU hours, almost all
of it training (27 runs x ~3.4 h). `--report-only` needs no GPU. Disk: the full pipeline writes about 170 GB:
~140 GB of checkpoints (15 per run, every 2,000 steps; only the last keeps the optimizer state), ~22 GB of
extraction caches (`cache/`, `cache_media/`), ~5 GB of token ids (`corpus/`) and ~1 GB of per-token losses.
The grokking models train on the GPU when one is present, otherwise on the CPU.

## Reproducibility

- Seeds are fixed everywhere: model initialization (`torch.manual_seed`), batch order, collapse lottery, word
  selection, generation, permutation nulls.
- Every artefact gets a `.manifest.json` next to it (script, command, parameters, sources, SHA-256). Paths in a
  manifest are written relative to the repo (`<repo>/...`), and an artefact rewritten with the same bytes keeps
  its manifest, so `--report-only` leaves the tracked files unchanged.
- Before release, this repo's code was checked against the files the paper was computed from. Rerunning the analysis
  on the original extraction caches reproduces every file in `results/` exactly (plane, robustness, curves, depth,
  segmentation, generation scores, positive control); `descargar_texto.py` downloads the same validation text
  (same SHA-256); `preparar_corpus.py` and `seleccion.py` reproduce every token-id array and the word selection byte
  for byte; `entrenar_grok.py` reproduces the grokking checkpoints exactly.
- Training the language models on a GPU is not bit-reproducible, not even on the same machine: CUDA's backward pass
  for embeddings and attention accumulates in a nondeterministic order. Two runs of the same code, seed and data
  already differ by ~1e-7 after 30 steps; after 2,000 steps the validation loss differs by ~0.0004 nats per token.
  A full rerun will therefore give numbers close to, not identical with, `results/`. The paper's claims rest on
  differences far larger than the seed-to-seed variation, which is the reference every number is measured against.

## A note on names

Identifiers, result keys and file names are in Spanish; comments, documentation and output are in English. The words
that appear most often:

| name | meaning |
|---|---|
| `vara` | the similarity measure ("yardstick") |
| `tejido` | internal structure (literally "tissue") |
| `plano` | the plane: loss cost (x) against structural damage (y) |
| `piso`, `techo` | floor (untrained twin) and ceiling (another control seed) of the damage scale |
| `deg_ent`, `deg_sal` | degraded input table, degraded output table |
| `colapso09` | vocabulary collapse (90% of the vocabulary enters the merge lottery) |
| `alpha05`, `ciego`, `ambas_congel` | input learning rate x0.5, frozen random input table ("blind"), both tables frozen |
| `reset`, `corrido` | trigram vocabularies: grid restarting at every word, grid running freely ("shifted") |
| `virgen` | untrained twin (same initialization and degradation, no training) |
| `fuera`, `dentro`, `indeterminado` | outside, inside, undetermined (relative to seed noise) |
| `inversion_robusta`, `alineado` | robust inversion, aligned |
| `capa`, `palabra`, `ancla`, `semilla` | layer, word, anchor, seed |

## Citation

```
@misc{romerocastella2026lossstructure,
  title  = {Loss and internal structure rank degradations differently:
            an input/output inversion in a small language model},
  author = {Romero Castella, Ivan},
  year   = {2026},
  doi    = {10.5281/zenodo.24987763},
  howpublished = {\url{https://github.com/IvanRomeroCastella/loss-structure-inversion}}
}
```

## License

Code: MIT (`LICENSE.md`). Paper and results: CC BY 4.0 (`LICENSE-paper.md`), except the FineWeb-Edu text quoted
in `results/circuito/` (prompts) and what is derived from it, which stay under ODC-By 1.0 and the Common Crawl terms
of use (see `LICENSE-paper.md`).
