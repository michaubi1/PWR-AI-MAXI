"""`ReplayBackend` — zworka między zmierzonymi wynikami a rdzeniem MAXI.

Rdzeń ma protokół `ModelBackend` z dwiema implementacjami: `MockModelBackend`
(bez GPU) i `HuggingFaceHookBackend` (prawdziwe hooki). Tryb powtórki — czytanie
odpowiedzi z zapisanej macierzy `R[agent, zadanie, próba]` — jest po prostu
**trzecim backendem**. Dzięki temu `InstrumentedAgentNode` nie wie i nie musi
wiedzieć, czy pod spodem jest model, atrapa, czy pomiar sprzed miesiąca.

To jest powód, dla którego eksperymenty z routerem są tanie: agentów mierzy się
raz, a potem trenuje się nad nimi politykę tysiące razy.
"""
from __future__ import annotations

from typing import Optional, Sequence

from maxi_framework import ActivationRecord, ActivationStore, HookSpec, InterventionSpec, MIState

from .routing.results import Results


class ReplayBackend:
    """Spełnia protokół `ModelBackend`. Nazwa węzła musi być nazwą agenta.

    Stan musi nieść `i` (indeks zadania) i `s` (indeks próby). Hooki są ignorowane —
    w powtórce nie ma aktywacji; żeby je mieć, trzeba trybu na żywo.
    """

    def __init__(self, results: Results) -> None:
        self.results = results
        self.agent_index = {n: i for i, n in enumerate(results.agents)}

    def generate_with_hooks(
        self,
        node_name: str,
        prompt: str,
        hooks: Sequence[HookSpec],
        interventions: Sequence[InterventionSpec],
        state: MIState,
        reference_activations: Optional[ActivationStore] = None,
    ) -> tuple[str, list[ActivationRecord]]:
        if node_name not in self.agent_index:
            raise KeyError(
                f"Węzeł '{node_name}' nie jest agentem w tych wynikach. "
                f"Dostępni: {', '.join(self.results.agents)}"
            )
        a = self.agent_index[node_name]
        i, s = int(state["i"]), int(state.get("s", 0))
        return self.results.text(a, i, s), []
