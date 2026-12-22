"""Warstwa routingu: wybór agenta jako uczona krawędź warunkowa grafu.

Rdzeń MAXI zajmuje się tym, **co płynie** przez graf (aktywacje, cechy, interwencje).
Ta warstwa zajmuje się tym, **kto dostaje zadanie** — i jest jedynym miejscem,
które zna pojęcie uczenia polityki.
"""
from .baselines import honest_oracle, naive_oracle
from .graphs import Star, evaluate_graph
from .nodes import Grade, Route, follow_choice
from .probes import collapse, reputation
from .results import Results, common_component, prepare, synthetic, task_weights
from .routers import DomainTable, KNNRouter, PolicyRouter, SingleBest
from .study import Study, stratified_folds, value_of

__all__ = [
    "Results", "synthetic", "task_weights", "prepare", "common_component",
    "SingleBest", "DomainTable", "KNNRouter", "PolicyRouter",
    "Study", "stratified_folds", "value_of",
    "Star", "evaluate_graph", "Route", "Grade", "follow_choice",
    "collapse", "reputation", "honest_oracle", "naive_oracle",
]
