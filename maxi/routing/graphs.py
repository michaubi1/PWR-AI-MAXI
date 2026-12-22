"""Gotowe topologie dla routingu. `Star` to przypadek z jedną delegacją."""
from __future__ import annotations

import numpy as np

from maxi_framework import InstrumentedAgentNode, MIGraph

from ..adapters import as_function_node
from ..backends import ReplayBackend
from .nodes import Grade, Route, follow_choice
from .results import Results
from .study import value_of


def Star(res: Results, router, name: str = "Star") -> MIGraph:
    """router → (warunkowo) jeden z agentów → ocena.

    Odpowiada decyzji „komu delegować" w izolacji: brak dekompozycji zadania,
    jedna delegacja, odpowiedź weryfikowana automatycznie.
    """
    backend = ReplayBackend(res)
    route = Route(router)
    graph = MIGraph(name=name)

    graph.add_node(as_function_node("router", route, role="Router",
                                   description="polityka wyboru agenta"))
    for a in res.agents:
        graph.add_node(InstrumentedAgentNode(
            name=a, backend=backend,
            prompt_builder=lambda st: f"zadanie {st['i']}",
            output_key="odpowiedz", role="Agent",
            description="agent wykonawczy (powtórka pomiaru)"))
    graph.add_node(as_function_node("ocena", Grade(res), role="Grader",
                                    description="weryfikacja odpowiedzi"))

    graph.add_conditional_edge("router", follow_choice, list(res.agents), label="deleguj")
    for a in res.agents:
        graph.add_edge(a, "ocena")
    graph.set_entry_point("router")
    return graph


def evaluate_graph(graph: MIGraph, res: Results, test, w=None) -> dict:
    """Ocena przez **przejście grafu**, zadanie po zadaniu.

    To jest ścieżka wolna i służy do demonstracji, instrumentacji i testu
    zgodności — nie do pomiaru. Pomiar idzie przez `Study`, wektorowo (patrz
    zasada „graf opisuje system, pętla pomiarowa go nie przechodzi").
    """
    test = np.asarray(test)
    picks, ok = [], []
    for i in test:
        state = graph.invoke({"i": int(i), "s": 0})
        picks.append(res.agents.index(state["wybor"]))
        ok.append(bool(state["poprawne"]))
    picks = np.asarray(picks, dtype=int)
    return {"wybory": picks,
            "wartosc": value_of(res, picks, test, w),
            "trafione_probki": float(np.mean(ok))}
