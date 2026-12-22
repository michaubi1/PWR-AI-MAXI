"""Adapter kontraktu węzła: grafmas → MAXI.

Węzły pisane w konwencji LangGraph zwracają **częściową** aktualizację stanu,
a `FunctionNode.fn` z rdzenia MAXI oczekuje pełnego `MIState`. To jedyna
niezgodność między obiema stronami i mieści się w kilku linijkach — po stronie
nowej warstwy, bez zmiany `maxi_framework.py`.
"""
from __future__ import annotations

from typing import Callable

from maxi_framework import FunctionNode, MIState


def as_function_node(name: str, fn: Callable, role: str = "Function",
                     description: str = "") -> FunctionNode:
    """Opakowuje `fn(state) -> dict` (częściowa aktualizacja) jako węzeł MAXI.

    Zachowuje dwie rzeczy potrzebne dalej:
      * `source_fn` — oryginalna funkcja, używana przy eksporcie do LangGraph,
      * `fit`       — faza uczenia, jeśli `fn` ją ma (routery, kodowanie).
    """
    def wrapped(st: MIState) -> MIState:
        for k, v in (fn(st) or {}).items():
            st[k] = v                      # MIState.__setitem__ pisze do .data
        return st

    node = FunctionNode(name=name, fn=wrapped, role=role, description=description)
    node.source_fn = fn                    # type: ignore[attr-defined]
    if hasattr(fn, "fit"):
        node.fit = fn.fit                  # type: ignore[attr-defined]
    return node
