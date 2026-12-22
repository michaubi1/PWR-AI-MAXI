"""Siła interwencji w jednostkach względnych, a nie bezwzględnych.

`InterventionSpec.alpha` jest liczbą bezwzględną, a skala stanu różni się
między modelami: w eksperymencie SQuAD 2 było `‖h‖ = 97.44` na Qwen 1.5B i
`133.52` na 7B. Dlatego w raporcie siły podane są jako `rel=0.30 (α=40.05)` —
przeliczane ręcznie, osobno dla każdego modelu.

Skutek jest taki, że **α dostrojone na jednym modelu nic nie znaczy na drugim**,
a że jest zwykłą liczbą, nic o tym nie przypomni. Ten moduł pozwala podać siłę
jako ułamek normy stanu w miejscu interwencji i przeliczyć ją na α dla
konkretnego przebiegu.

    base = graph.invoke(dane)
    iv = relative_alpha(szkic, base.activations, rel=0.30)
    inny = graph.invoke(dane, interventions=[iv], reference_activations=base.activations)

Ten sam `rel` przenosi się między modelami bez przeliczania.
"""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Optional, Sequence

from maxi_framework import ActivationStore, InterventionSpec

__all__ = ["site_norm", "relative_alpha", "as_relative"]


def _l2(v: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def site_norm(
    activations: ActivationStore,
    node: str,
    layer: int,
    component: str = "resid_post",
) -> float:
    """Norma stanu w danym miejscu, czyli skala, do której odnosi się `rel`."""
    rec = activations.get(node, layer=layer, component=component)
    if rec is None:
        raise KeyError(
            f"brak aktywacji dla {node} L{layer}.{component} — "
            "najpierw wykonaj przebieg bazowy z podpiętym hookiem w tym miejscu"
        )
    return _l2(rec.residual_vector)


def relative_alpha(
    spec: InterventionSpec,
    activations: ActivationStore,
    rel: float,
    unit_direction: bool = True,
) -> InterventionSpec:
    """Zwraca kopię `spec` z `alpha` wyliczonym jako `rel * ‖h‖` w miejscu celu.

    `unit_direction` normalizuje też kierunek, bo inaczej `rel` mieszałoby skalę
    stanu ze skalą kierunku i przestałoby być porównywalne. Wyłącz tylko wtedy,
    gdy długość kierunku sama coś znaczy.
    """
    norma = site_norm(activations, spec.target_node, spec.layer, spec.component)
    kierunek = list(spec.direction or [])
    if unit_direction and kierunek:
        dl = _l2(kierunek)
        if dl > 0:
            kierunek = [x / dl for x in kierunek]
    etykieta = spec.label or ""
    znacznik = f"rel={rel:g}"
    return replace(
        spec,
        alpha=rel * norma,
        direction=kierunek or spec.direction,
        label=f"{etykieta} {znacznik}".strip() if znacznik not in etykieta else etykieta,
    )


def as_relative(
    alpha: float,
    activations: ActivationStore,
    node: str,
    layer: int,
    component: str = "resid_post",
) -> float:
    """Przelicza istniejące bezwzględne `alpha` na `rel` — do odczytu cudzych wyników."""
    norma = site_norm(activations, node, layer, component)
    return alpha / norma if norma > 0 else float("nan")
