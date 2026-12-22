"""Punkty odniesienia, których router musi nie być gorszy.

`single_best` i `domain_table` są zwykłymi routerami (patrz `routers.py`).
Tutaj zostaje wyrocznia, bo nie jest polityką — korzysta z wyniku, którego
w chwili decyzji nie ma.
"""
from __future__ import annotations

import numpy as np

from .results import Results


def honest_oracle(res: Results, test: np.ndarray, w: np.ndarray | None = None,
                  rng: np.random.Generator | None = None) -> float | None:
    """Wyrocznia **uczciwa**: wybiera agenta z jednej połowy prób, ocenia na drugiej.

    Naiwna wyrocznia (wybór i ocena z tych samych prób) zawyża zysk o szum —
    przy czterech próbach potrafi to być kilkanaście punktów procentowych.
    Zwraca `None`, gdy prób jest za mało, żeby je rozdzielić.
    """
    if res.S < 2:
        return None
    rng = np.random.default_rng(0) if rng is None else rng
    test = np.asarray(test)
    perm = rng.permutation(res.S)
    half = res.S // 2
    wybor, ocena = perm[:half], perm[half:]

    c_wyb = np.nan_to_num(np.nanmean(res.R[:, :, wybor], axis=2))[:, test]
    c_oce = np.nan_to_num(np.nanmean(res.R[:, :, ocena], axis=2))[:, test]
    picks = np.argmax(c_wyb, axis=0)

    p = np.full(test.size, 1.0 / test.size) if w is None else np.asarray(w, dtype=float)[test]
    p = p / p.sum()
    return float((c_oce[picks, np.arange(test.size)] * p).sum())


def naive_oracle(res: Results, test: np.ndarray, w: np.ndarray | None = None) -> float:
    """Wyrocznia naiwna — wybór i ocena z tych samych prób. Raportowana wyłącznie
    po to, żeby pokazać, o ile zawyża."""
    test = np.asarray(test)
    c = res.c[:, test]
    p = np.full(test.size, 1.0 / test.size) if w is None else np.asarray(w, dtype=float)[test]
    p = p / p.sum()
    return float((c.max(axis=0) * p).sum())
