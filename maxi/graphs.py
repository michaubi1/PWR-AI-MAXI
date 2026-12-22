"""Narzędzia nad `MIGraph`: rysowanie, eksport do LangGraph, faza uczenia.

Rdzeń MAXI ma `topology_dict()`, ale nie ma trzech rzeczy, które były po drugiej
stronie scalenia i które zostają:

  * `mermaid()`      — graf jako diagram do wklejenia w dokumentację,
  * `to_langgraph()` — ten sam graf jako `StateGraph` (tryb na żywo),
  * `fit_graph()`    — faza uczenia; rdzeń MAXI nie zna pojęcia uczenia w ogóle.
"""
from __future__ import annotations

from typing import Any

from maxi_framework import MIGraph, MIState


def mermaid(graph: MIGraph) -> str:
    """Graf jako diagram Mermaid. Krawędzie warunkowe kreskowane."""
    top = graph.topology_dict()
    out = [f"flowchart TD", f"    %% {top['name']}"]
    safe = lambda s: s.replace(" ", "_").replace("-", "_")          # noqa: E731
    for n in top["nodes"]:
        mark = " ⟵" if n["id"] == top["entry_point"] else ""
        hooks = f"<br/><i>{len(n['hooks'])} hooków</i>" if n["hooks"] else ""
        out.append(f'    {safe(n["id"])}["{n["id"]}<br/><small>{n["role"]}{mark}</small>{hooks}"]')
    for e in top["edges"]:
        arrow = "-.->" if e["kind"] == "conditional" else "-->"
        label = f'|{e["label"]}|' if e["label"] else ""
        out.append(f'    {safe(e["src"])} {arrow}{label} {safe(e["dst"])}')
    return "\n".join(out)


def fit_graph(graph: MIGraph, *args: Any, **kwargs: Any) -> MIGraph:
    """Uczy te węzły grafu, które mają `fit` (routery, kodowanie).

    Kolejność jest kolejnością dodawania węzłów, więc kodowanie musi być dodane
    przed routerem, który z niego korzysta.
    """
    for node in graph.nodes.values():
        fit = getattr(node, "fit", None)
        if callable(fit):
            fit(*args, **kwargs)
    return graph


def _terminal_nodes(graph: MIGraph) -> list[str]:
    has_out = {e.src for e in graph.edges} | set(graph.conditional_routers)
    return [n for n in graph.nodes if n not in has_out]


def _langgraph_fn(graph: MIGraph, name: str):
    """Węzeł MAXI jako funkcja LangGrapha: dict → **pełny** stan.

    Celowo pełny, nie częściowy. `StateGraph(dict)` bez schematu `TypedDict`
    traktuje stan jako jeden kanał i **zastępuje** go tym, co węzeł zwróci — przy
    zwracaniu samej aktualizacji z gałęzi wypadają klucze ustawione wcześniej
    (np. indeks zadania). Zwrócenie scalonego stanu jest poprawne w obu
    konwencjach, więc nie wymaga od użytkownika deklarowania schematu.
    """
    node = graph.nodes[name]
    source = getattr(node, "source_fn", None)
    if source is not None:
        return lambda st: {**st, **(source(st) or {})}

    def run_instrumented(st: dict) -> dict:
        state = MIState(data=dict(st))
        new_state, _ = node.run(state=state, interventions=[],
                                reference_activations=None, step_index=0)
        key = getattr(node, "output_key", None)
        return {**st, key: new_state[key]} if key else dict(st)
    return run_instrumented


def to_langgraph(graph: MIGraph):
    """Ten sam graf jako `StateGraph` LangGrapha — tryb na żywo.

    Węzły opakowane adapterem (`source_fn`) trafiają tam wprost, bo konwencja
    „zwróć częściową aktualizację" jest właśnie LangGraphowa. Węzły agentów
    wykonują się przez `node.run` i oddają swój `output_key`.
    """
    try:
        from langgraph.graph import END, StateGraph
    except ImportError as e:
        raise ImportError(
            "to_langgraph() wymaga pakietu `langgraph` (pip install langgraph). "
            "Opis topologii bez niego daje mermaid(graph) albo graph.topology_dict()."
        ) from e

    if graph.entry_point is None:
        raise ValueError("Ustaw entry_point przed eksportem do LangGrapha.")

    sg = StateGraph(dict)
    for name in graph.nodes:
        sg.add_node(name, _langgraph_fn(graph, name))
    for e in graph.edges:
        if e.kind == "flow":
            sg.add_edge(e.src, e.dst)
    for src, (router_fn, targets, _label) in graph.conditional_routers.items():
        sg.add_conditional_edges(src, router_fn, {t: t for t in targets})
    sg.set_entry_point(graph.entry_point)
    for n in _terminal_nodes(graph):
        sg.add_edge(n, END)
    return sg
