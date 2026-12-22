"""Sondy — diagnostyka mechanistyczna routera, liczona na zadaniach testowych.

Definicje są tu **zapisane od nowa**, spójnie z rozkładem przewagi A = ū + Ã:
ū to część logitów niezależna od zadania („reputacja" agenta), Ã to część zależna.
Liczby nie są więc porównywalne z wcześniejszymi przebiegami innych implementacji.
"""
from __future__ import annotations

import numpy as np


def collapse(picks: np.ndarray, n_agents: int, w: np.ndarray | None = None) -> dict:
    """Udział najczęściej wybieranego agenta i pary najczęstszych.

    Para jest potrzebna, bo kryterium „jeden agent > 50%" przeocza kolaps na dwóch.
    """
    picks = np.asarray(picks)
    w = np.full(picks.size, 1.0 / picks.size) if w is None else np.asarray(w, dtype=float)
    w = w / w.sum()
    share = np.zeros(n_agents)
    np.add.at(share, picks, w)
    order = np.sort(share)[::-1]
    return {"udzial_faworyta": float(order[0]),
            "udzial_pary": float(order[:2].sum()),
            "efektywnych_agentow": float(np.exp(-(share[share > 0] *
                                                  np.log(share[share > 0])).sum()))}


def reputation(router, test: np.ndarray, w: np.ndarray | None = None,
               const_tol: float = 0.01) -> dict:
    """Udział reputacji ū w logitach + liczba prawie stałych neuronów ukrytych.

    Logity są najpierw centrowane w obrębie zadania (softmax jest niewrażliwy na
    przesunięcie wspólne dla agentów), potem rozkładane na część niezależną od
    zadania (ū_a) i resztę (Ã). Udział reputacji = moc ū / (moc ū + moc Ã).

    Działa tylko dla routerów z polityką (atrybut `policy`); inaczej zwraca puste.
    """
    policy = getattr(router, "policy", None)
    if policy is None:
        return {"udzial_reputacji": None, "stale_neurony": None}

    import torch
    test = np.asarray(test)
    X = router._X[test]
    with torch.no_grad():
        z = policy.logits(X).cpu().numpy().astype(float)        # (n, A)
        h = policy.hidden(X).cpu().numpy().astype(float)        # (n, hidden)

    p = np.full(test.size, 1.0 / test.size) if w is None else np.asarray(w, dtype=float)[test]
    p = p / p.sum()

    y = z - z.mean(axis=1, keepdims=True)        # tylko różnice między agentami znaczą
    u = p @ y                                    # (A,) część niezależna od zadania
    g = y - u[None, :]                           # reszta, zależna od zadania
    moc_u = float((u ** 2).sum())
    moc_g = float((p[:, None] * g ** 2).sum())
    udzial = moc_u / (moc_u + moc_g) if (moc_u + moc_g) > 0 else 0.0

    sd = h.std(axis=0)
    return {"udzial_reputacji": float(udzial),
            "stale_neurony": int((sd < const_tol).sum()),
            "neuronow": int(h.shape[1])}
