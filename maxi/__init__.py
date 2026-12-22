"""MAXI + warstwa routingu.

Rdzeń (`maxi_framework.py`) wchodzi tu **bez zmian** — graf, stan, hooki,
interwencje, sondy cech i przebiegi kauzalne. Dołożone jest to, czego nie miał:

  * `ReplayBackend`     — zmierzone wyniki jako trzeci `ModelBackend`,
  * `maxi.routing`      — router jako uczona krawędź warunkowa, `Study`, odniesienia, sondy,
  * `mermaid`, `to_langgraph`, `fit_graph` — rysowanie, tryb na żywo, faza uczenia,
  * `maxi.decision`     — wartość decyzyjna pomiaru: czy to, co wykryte, jest też sprawcze,
  * `maxi.rundiff`      — porównanie dwóch przebiegów: co interwencja zrobiła systemowi,
  * `maxi.store`        — zbierz raz, analizuj wiele razy (rdzeń nie umie wczytywać),
  * `maxi.runner`       — przebieg na zbiorze, z izolacją awarii i wznawianiem,
  * `maxi.strength`     — siła interwencji względem normy stanu, przenośna między modelami,
  * `maxi.textdiff`     — porównanie przebiegów na **kanale tekstowym**: tam informacja naprawdę płynie,
  * `maxi.latent`       — kanał latentny między agentami: wektory zamiast tekstu (eksperymentalne).
"""
from maxi_framework import (
    ActivationRecord, ActivationStore, CausalExperiment, DifferenceInMeansProbe,
    FeatureFlowAnalyzer, FunctionNode, HookSpec, HuggingFaceHookBackend,
    InstrumentedAgentNode, InterventionSpec, LinearProbe, LinearSAE, MIGraph,
    MIState, MockModelBackend, MockNodeProfile,
)

from . import decision, latent, routing, rundiff, runner, store, strength, textdiff
from .adapters import as_function_node
from .decision import (
    Ceilings, Decomposition, MarginNull, PairedSweep, ReferenceLevels, SweepTable,
    paired_sweep_from_records, sweep_table_from_records,
)
from .backends import ReplayBackend
from .graphs import fit_graph, mermaid, to_langgraph
from .rundiff import NodeDiff, RunDiff, SiteDiff, diff_runs
from .runner import DatasetRun, ExampleResult, run_dataset
from .store import (
    load_activations, load_analyzer, load_state, save_activations, save_analyzer,
    save_state,
)
from .strength import as_relative, relative_alpha, site_norm
from .textdiff import (
    MessageDiff, TextRunDiff, diff_messages, markers_along_path, similarity,
)
from .latent import LatentBackendMixin, LatentChannel, zbierz_rezydualy
from .policy import AgentPolicyMLP, GRPOConfig, fit_grpo

__all__ = [
    # rdzeń MAXI (bez zmian)
    "MIGraph", "MIState", "HookSpec", "InterventionSpec", "ActivationStore",
    "ActivationRecord", "InstrumentedAgentNode", "FunctionNode", "MockModelBackend",
    "MockNodeProfile", "HuggingFaceHookBackend", "CausalExperiment",
    "FeatureFlowAnalyzer", "LinearSAE", "LinearProbe", "DifferenceInMeansProbe",
    # dołożone
    "ReplayBackend", "as_function_node", "mermaid", "to_langgraph", "fit_graph",
    "AgentPolicyMLP", "GRPOConfig", "fit_grpo", "routing",
    "decision", "SweepTable", "ReferenceLevels", "Decomposition", "MarginNull",
    "sweep_table_from_records", "PairedSweep", "Ceilings", "paired_sweep_from_records",
    "rundiff", "diff_runs", "RunDiff", "NodeDiff", "SiteDiff",
    "store", "save_activations", "load_activations", "save_analyzer", "load_analyzer",
    "save_state", "load_state",
    "runner", "run_dataset", "DatasetRun", "ExampleResult",
    "strength", "relative_alpha", "site_norm", "as_relative",
    "textdiff", "diff_messages", "markers_along_path", "MessageDiff",
    "TextRunDiff", "similarity",
    "latent", "LatentChannel", "LatentBackendMixin", "zbierz_rezydualy",
]
