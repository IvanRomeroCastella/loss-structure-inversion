"""
colapso.py -- the random many-to-one merge of the vocabulary used by the collapse condition ("colapso" = collapse).

Pure counting (no GPU, no corpus, no torch):
  * representative = one of the original ids of its group (no new id); the other members of the group are merged
    ("dead") ids, and their occurrences are remapped to the representative. The string -> id map of the collapsed
    model is a SUBSET of the original one: untouched ids keep their ids in every model;
  * grouping is purely random: the types that enter the lottery are split into groups AT RANDOM, and the depth of
    each group is drawn from a Poisson distribution. Nothing is grouped by content or by frequency.

The single knob is the FRACTION OF TYPES that enters the lottery (0.9 in the paper).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class RealizacionColapso:
    """Everything one realization of the collapse produces ("realizacion" = realization).

      muerto_a_representante : dict[int, int]  -- each merged id -> its representative
      representantes         : np.ndarray[int] -- ids that keep their row (representatives)
      ids_muertos            : np.ndarray[int] -- ids that disappear (remapped)
      V                      : int             -- nominal vocabulary size (does NOT change)
      fraccion_perilla       : float           -- fraction of types that entered the lottery
      seed                   : int
      media_poisson          : float
    """
    V: int
    fraccion_perilla: float
    seed: int
    media_poisson: float
    muerto_a_representante: dict[int, int]
    representantes: np.ndarray
    ids_muertos: np.ndarray
    grupos: list[np.ndarray] = field(default_factory=list, repr=False)

    @property
    def n_muertos(self) -> int:
        return int(self.ids_muertos.size)

    @property
    def n_vivos(self) -> int:
        """Ids that stay alive in the collapsed model = nominal minus merged."""
        return int(self.V - self.ids_muertos.size)

    @property
    def ids_no_tocados(self) -> np.ndarray:
        """Ids that did NOT enter any group: neither merged nor representatives. A representative WAS touched
        (it absorbed the occurrences of others) even though it keeps its row, so it is excluded too."""
        tocados = np.concatenate([self.ids_muertos, self.representantes]) \
            if self.representantes.size else self.ids_muertos
        no_tocados = np.setdiff1d(np.arange(self.V), tocados, assume_unique=False)
        return no_tocados


def simular_colapso(
    V: int,
    fraccion_perilla: float,
    media_poisson: float,
    seed: int,
    *,
    freqs: Optional[np.ndarray] = None,
) -> RealizacionColapso:
    """Plant the many-to-one merge ("simular colapso" = simulate the collapse).

    V                : nominal vocabulary size. It does NOT shrink (the tables stay V x d).
    fraccion_perilla : fraction of the vocabulary's TYPES that enters the lottery, in [0, 1). The rest is untouched.
    media_poisson    : mean of the Poisson distribution of group DEPTH (how many strings merge into a representative).
    seed             : seed of the lottery.
    freqs            : optional frequency vector per id. NOT used for grouping (grouping is pure chance over indices);
                       only its length is checked.

    Groups: the chosen ids are shuffled and consumed in groups of size 1 + Poisson(mean - 1). A group merges only if it
    has at least 2 members; a leftover group of size 1 returns its member to the untouched set (no one-member
    "collapse" is made). Representative = FIRST member of the group after shuffling (uniform choice).
    """
    if not (0.0 <= fraccion_perilla < 1.0):
        raise ValueError(f"fraccion_perilla must be in [0,1); got {fraccion_perilla}")
    if media_poisson <= 1.0:
        raise ValueError(f"media_poisson must be > 1; got {media_poisson}")
    if freqs is not None and freqs.shape[0] != V:
        raise ValueError(f"freqs has length {freqs.shape[0]} != V={V}")

    rng = np.random.default_rng(seed)

    # 1) how many types enter the lottery
    n_al_sorteo = int(round(fraccion_perilla * V))
    if n_al_sorteo < 2:
        # knob too low for even one group: empty collapse, everything untouched
        return RealizacionColapso(
            V=V, fraccion_perilla=fraccion_perilla, seed=seed,
            media_poisson=media_poisson,
            muerto_a_representante={},
            representantes=np.array([], dtype=np.int64),
            ids_muertos=np.array([], dtype=np.int64),
            grupos=[],
        )

    # 2) choose AT RANDOM which ids enter the lottery (no content criterion)
    elegidos = rng.choice(V, size=n_al_sorteo, replace=False)
    rng.shuffle(elegidos)  # random order -> representative = first of each group

    # 3) split the chosen ids into groups whose DEPTH is drawn from a Poisson distribution:
    #    depth = 1 + Poisson(mean - 1), at least 1. A group merges only if its final depth is >= 2; groups of size 1
    #    return their single member to the untouched set.
    grupos: list[np.ndarray] = []
    muerto_a_rep: dict[int, int] = {}
    reps: list[int] = []
    muertos: list[int] = []

    i = 0
    n = elegidos.size
    while i < n:
        # size of the next group
        prof = 1 + int(rng.poisson(max(media_poisson - 1.0, 1e-9)))
        prof = max(prof, 1)
        grupo = elegidos[i:i + prof]
        i += prof
        if grupo.size >= 2:
            rep = int(grupo[0])                 # representative = first (random)
            reps.append(rep)
            grupos.append(grupo.copy())
            for m in grupo[1:]:
                mm = int(m)
                muertos.append(mm)
                muerto_a_rep[mm] = rep
        # grupo.size == 1 -> no merge; its member stays untouched (not recorded)

    return RealizacionColapso(
        V=V,
        fraccion_perilla=fraccion_perilla,
        seed=seed,
        media_poisson=media_poisson,
        muerto_a_representante=muerto_a_rep,
        representantes=np.array(sorted(reps), dtype=np.int64),
        ids_muertos=np.array(sorted(muertos), dtype=np.int64),
        grupos=grupos,
    )
