"""Testy integracyjne scalenia — sprawdzają, że warstwy się spinają.

Zakres jest celowo wąski: czy graf się buduje, czy trzy drogi wykonania dają to
samo, czy `Study` zwraca tabelę. **Żadnych twierdzeń o zjawiskach** — od badania
czegokolwiek są osobne przebiegi, nie zestaw testów.

Uruchomienie: `python -u tests/test_zgodnosc.py` albo pytest.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from maxi import fit_graph, mermaid, to_langgraph                      # noqa: E402
from maxi.routing import (KNNRouter, PolicyRouter, Star, Study,        # noqa: E402
                          evaluate_graph, stratified_folds, synthetic,
                          value_of)


def _maly():
    res = synthetic(n_agents=4, n_domains=3, n_tasks=120, n_samples=4,
                    task_spread=0.10, task_signal=0.9, seed=0)
    test = stratified_folds(res, 3, 0)[0]
    train = np.setdiff1d(np.arange(res.N), test)
    return res, train, test


def test_trzy_sciezki():
    """Wektorowa, MIGraph i LangGraph wybierają identycznych agentów.

    To jest test, bez którego scalenie jest niesprawdzalne: pętla pomiarowa
    celowo **nie** przechodzi przez graf (`invoke` kopiuje stan i buduje
    `StepRecord` na każdym węźle), więc ktoś musi pilnować, że obie drogi się
    nie rozjechały.
    """
    res, train, test = _maly()

    g = Star(res, KNNRouter(k=10))
    fit_graph(g, res, train, None)
    graf = evaluate_graph(g, res, test)["wybory"]

    r = KNNRouter(k=10)
    r.fit(res, train, None)
    wektor = np.asarray(r.choose(test))
    assert np.array_equal(wektor, graf), "ścieżka wektorowa ≠ ścieżka grafowa"
    assert abs(value_of(res, wektor, test) - value_of(res, graf, test)) < 1e-12

    try:
        app = to_langgraph(g).compile()
    except ImportError:
        print("  (langgraph niedostępny — pominięto trzecią ścieżkę)", end=" ")
        return
    lg = np.array([res.agents.index(app.invoke({"i": int(i), "s": 0})["wybor"])
                   for i in test])
    assert np.array_equal(lg, graf), "LangGraph ≠ MIGraph"


def test_mermaid_ma_krawedzie_warunkowe():
    """Krawędź routera musi być warunkowa (kreskowana), a każdy agent prowadzić do oceny."""
    res, _, _ = _maly()
    m = mermaid(Star(res, KNNRouter(k=10)))
    assert "flowchart TD" in m
    assert "-.->|deleguj|" in m
    assert m.count("--> ocena") == res.A


def test_replay_backend_zwraca_odpowiedz_wybranego_agenta():
    """Zworka: węzeł agenta dostaje odpowiedź z zapisanego pomiaru."""
    res, train, test = _maly()
    g = Star(res, KNNRouter(k=10))
    fit_graph(g, res, train, None)
    st = g.invoke({"i": int(test[0]), "s": 0})
    assert st["wybor"] in res.agents
    assert st["wybor"] in st["odpowiedz"], "odpowiedź ma pochodzić od wybranego agenta"
    assert isinstance(st["poprawne"], bool)


def test_study_zwraca_tabele():
    """`Study` przechodzi przez wszystkie warstwy i oddaje tabelę z sondami.

    Ustawienia są najmniejsze, jakie przechodzą — chodzi o instalację, nie o wynik,
    więc nic tu nie jest twierdzeniem o wartościach.
    """
    res, _, _ = _maly()
    df = Study(results=res, folds=2, seeds=1, weights="domains",
               router=PolicyRouter(method="grpo", episodes=20)).run()
    systemy = set(df["system"])
    assert {"single_best", "domain_table", "grpo"} <= systemy
    for kolumna in ("wartosc", "udzial_faworyta", "udzial_reputacji", "stale_neurony"):
        assert kolumna in df.columns, f"brak kolumny {kolumna}"
    assert df["wartosc"].notna().all()


def test_fit_graph_uczy_wezly_majace_fit():
    """`fit_graph` ma dosięgnąć routera opakowanego adapterem."""
    res, train, _ = _maly()
    g = Star(res, KNNRouter(k=10))
    assert callable(getattr(g.nodes["router"], "fit", None)), \
        "adapter ma przenieść `fit` na węzeł"
    fit_graph(g, res, train, None)
    assert g.nodes["router"].source_fn._names == list(res.agents)


if __name__ == "__main__":
    for nazwa, fn in sorted(globals().items()):
        if nazwa.startswith("test_") and callable(fn):
            print(f"• {nazwa} ...", end=" ", flush=True)
            fn()
            print("OK")
    print("\nwszystkie testy integracyjne przeszły")
