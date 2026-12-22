"""Węzły grafu systemu dla przypadku routingu.

Konwencja jak w LangGraphie: węzeł to wywoływalny obiekt `state → częściowa
aktualizacja`. Do grafu MAXI wchodzą przez `maxi.adapters.as_function_node`.
"""
from __future__ import annotations

import numpy as np

from .results import Results


class Route:
    """Router jako węzeł: zapisuje w stanie `wybor` (nazwa agenta).

    Za nim idzie krawędź **warunkowa** — to jest ten moment, w którym polityka
    staje się topologią. `fit` żyje poza grafem i jest wołany przez `fit_graph`.
    """

    def __init__(self, router, name: str = "router") -> None:
        self.router, self.name = router, name
        self._names: list[str] = []
        self._cache: dict[int, str] = {}

    def fit(self, res: Results, train, w=None) -> "Route":
        self.router.fit(res, train, w)
        self._names = list(res.agents)
        self._cache = {}
        return self

    def __call__(self, st) -> dict:
        i = int(st["i"])
        if i not in self._cache:
            pick = int(np.asarray(self.router.choose(np.array([i])))[0])
            self._cache[i] = self._names[pick]
        return {"wybor": self._cache[i]}


class Grade:
    """Oceniający: czy odpowiedź wybranego agenta na tym zadaniu była poprawna."""

    def __init__(self, res: Results) -> None:
        self.res = res
        self.aix = {n: i for i, n in enumerate(res.agents)}

    def __call__(self, st) -> dict:
        a = self.aix[st["wybor"]]
        i, s = int(st["i"]), int(st.get("s", 0))
        return {"poprawne": bool(self.res.R[a, i, s] == 1),
                "wywolania": int(st.get("wywolania", 0)) + 1}


def follow_choice(st) -> str:
    """Krawędź warunkowa: idź do węzła agenta wskazanego przez router.

    Działa i na `MIState`, i na zwykłym diccie — oba wspierają `[]`. To dlatego
    ta sama funkcja obsługuje graf MAXI i graf LangGrapha.
    """
    return st["wybor"]
