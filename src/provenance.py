"""
provenance.py -- minimal provenance bookkeeping used by every script of this repo.

Two ideas:
  * a script never runs on a missing or empty input: `exigir_pool(path)` ("require source") checks the input
    and returns a small signature of it (path, files, sizes, a cheap hash);
  * every artefact a script writes gets a `<artefact>.manifest.json` next to it (`registrar_metadata`, "record
    metadata"): which script wrote it, when, with which command and parameters, from which sources, and the
    SHA-256 of the artefact itself.

Paths inside a manifest are written relative to the repo root (`<repo>/...`) and to the home folder (`~/...`), so
that a manifest never records where the repo was cloned. If an artefact is rewritten with exactly the same bytes,
its existing manifest is kept as it is (a rerun of the analysis does not change tracked files).

The manifest field names are kept in Spanish ("fuentes" = sources, "params", "comando" = command, ...) because the
results shipped in `results/` carry manifests written with these names.
"""

import datetime
import glob as _glob
import hashlib
import json
import os
import sys

MANIFEST_VERSION = 1
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOME = os.path.expanduser("~")


class PoolInvalido(RuntimeError):
    """Raised when a required input is missing or empty."""


def exigir_pool(ruta, patron="*", min_archivos=1, verbose=True):
    """Check that `ruta` (a file, or a folder with at least `min_archivos` files matching `patron`) exists and is
    not empty, and return its signature. Raises PoolInvalido otherwise: no silent fallback."""
    ruta_abs = os.path.abspath(os.path.expanduser(ruta))
    if not os.path.exists(ruta_abs):
        raise PoolInvalido(f"required input not found: {ruta} (resolved to {ruta_abs}, cwd {os.getcwd()})")
    if os.path.isdir(ruta_abs):
        archivos = [a for a in sorted(_glob.glob(os.path.join(ruta_abs, patron))) if os.path.isfile(a)]
        if len(archivos) < min_archivos:
            raise PoolInvalido(f"folder {ruta_abs} has {len(archivos)} files matching {patron!r}, "
                               f"at least {min_archivos} required")
        es_carpeta = True
    else:
        if os.path.getsize(ruta_abs) == 0:
            raise PoolInvalido(f"required input is empty: {ruta_abs}")
        archivos = [ruta_abs]
        es_carpeta = False
    firma_txt = "|".join(f"{os.path.basename(a)}:{os.path.getsize(a)}" for a in archivos)
    firma = {
        "ruta_pedida": ruta,
        "ruta_efectiva": ruta_abs,
        "es_carpeta": es_carpeta,
        "patron": patron if es_carpeta else None,
        "n_archivos": len(archivos),
        "archivos": [os.path.basename(a) for a in archivos],
        "size_total_bytes": sum(os.path.getsize(a) for a in archivos),
        "firma_hash": hashlib.sha256(firma_txt.encode()).hexdigest(),
        "fallback_usado": False,
    }
    if verbose:
        print(f"  [source OK] {ruta_abs} ({firma['n_archivos']} file(s), {firma['size_total_bytes']:,} bytes)",
              flush=True)
    return firma


def _sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def anonimizar(o):
    """Replace the repo root by <repo> and the home folder by ~ in every string of `o` (recursively)."""
    if isinstance(o, str):
        o = o.replace(REPO, "<repo>")
        return o.replace(HOME, "~") if HOME not in ("", "/") else o
    if isinstance(o, dict):
        return {k: anonimizar(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [anonimizar(v) for v in o]
    return o


def registrar_metadata(artefacto, fuentes=None, params=None, comando=None, extra=None, hash_completo=True,
                       imprimir=True):
    """Write `<artefacto>.manifest.json`. Call it after the artefact has been written."""
    if not os.path.exists(artefacto):
        raise FileNotFoundError(f"registrar_metadata: artefact does not exist yet: {artefacto}")
    if fuentes is None:
        fuentes = []
    elif isinstance(fuentes, dict):
        fuentes = [fuentes]
    manifiesto = {
        "manifest_version": MANIFEST_VERSION,
        "artefacto": os.path.basename(artefacto),
        "generado_por": os.path.basename(sys.argv[0]) if sys.argv and sys.argv[0] else "?",
        "fecha_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "comando": comando,
        "comando_str": " ".join(comando) if isinstance(comando, (list, tuple)) else comando,
        "params": params if params is not None else {},
        "fuentes": fuentes,
        "algun_fallback": any(f.get("fallback_usado", False) for f in fuentes),
        "artefacto_hash_sha256": _sha256(artefacto) if hash_completo else None,
        "artefacto_hash_completo": hash_completo,
        "artefacto_size_bytes": os.path.getsize(artefacto),
    }
    if extra:
        manifiesto["extra"] = extra
    manifiesto = anonimizar(manifiesto)
    ruta = artefacto + ".manifest.json"
    previo = leer_manifiesto(artefacto)
    if previo is not None and hash_completo and previo.get("artefacto_hash_sha256") == manifiesto[
            "artefacto_hash_sha256"]:
        if imprimir:
            print(f"  [manifest] {os.path.basename(ruta)} (artefact unchanged, manifest kept)", flush=True)
        return ruta
    with open(ruta, "w") as f:
        json.dump(manifiesto, f, indent=2, ensure_ascii=False, default=str)
    if imprimir:
        print(f"  [manifest] {os.path.basename(ruta)}", flush=True)
    return ruta


def leer_manifiesto(artefacto):
    """Return the manifest dict of an artefact (or of a manifest path), or None if it has none."""
    ruta = artefacto if artefacto.endswith(".manifest.json") else artefacto + ".manifest.json"
    if not os.path.exists(ruta):
        return None
    with open(ruta) as f:
        return json.load(f)
