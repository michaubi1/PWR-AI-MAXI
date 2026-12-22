"""Porównanie dwóch przebiegów tego samego grafu.

`FeatureFlowAnalyzer` z rdzenia porównuje **różne węzły w jednym przebiegu** —
to samo miejsce u Workera kontra u Polishera. To jest jedna oś. Brakuje osi
prostopadłej: **ten sam węzeł w dwóch przebiegach**, czyli „co moja interwencja
zrobiła systemowi".

W pojedynczym modelu to pytanie jest nudne: podmieniłeś wektor, więc wektor się
zmienił. W grafie wieloagentowym nudne nie jest, bo różnica musi **przeżyć
przejście przez kolejnych agentów** — i zwykle nie przeżywa. Dokładnie to
zobaczył Feng na SQuAD 2: cecha wyraźna u Workera, zerowa u Polishera. Ten moduł
robi z tej obserwacji narzędzie.

Trzy rzeczy, których nie widać inaczej:

  * **rozjazd ścieżki** — czy przebiegi w ogóle poszły tą samą trasą przez graf.
    Interwencja może przestawić krawędź warunkową, a wtedy porównywanie wyjść
    węzeł po węźle nie ma sensu, bo to już inny eksperyment.
  * **pierwszy węzeł, który się zmienił** — gdzie różnica weszła.
  * **propagacja** — czy w kolejnych węzłach różnica rośnie, czy gaśnie.

Użycie:

    base = graph.invoke(dane)
    inny = graph.invoke(dane, interventions=[iv], reference_activations=base.activations)
    d = diff_runs(base, inny, graph=graph)
    print(d.summary())
    print(d.mermaid())        # graf z podświetleniem tego, co się zmieniło
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from maxi_framework import ActivationRecord, MIGraph, MIState

__all__ = ["SiteDiff", "NodeDiff", "RunDiff", "diff_runs"]


def _l2(v: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    na, nb = _l2(a), _l2(b)
    if na == 0 or nb == 0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


@dataclass(frozen=True)
class SiteDiff:
    """Różnica w jednym miejscu podpięcia: ten sam węzeł, warstwa, krok."""

    node: str
    layer: int
    component: str
    step_index: int
    cosine: float
    l2_delta: float
    rel_delta: float                 # ‖Δ‖ / ‖baseline‖ — bezwymiarowa, porównywalna
    feature_deltas: Dict[str, float] = field(default_factory=dict)

    @property
    def hook_key(self) -> str:
        return f"L{self.layer}.{self.component}"


@dataclass
class NodeDiff:
    """Różnica w jednym węźle: wyjście, routing, miejsca podpięcia."""

    node: str
    step_index: Optional[int]
    output_changed: bool
    output_base: str = ""
    output_other: str = ""
    routed_base: List[str] = field(default_factory=list)
    routed_other: List[str] = field(default_factory=list)
    sites: List[SiteDiff] = field(default_factory=list)
    only_in: Optional[str] = None     # "base" / "other" — węzeł wykonany tylko raz
    instrumented: bool = False        # czy w ogóle miał podpięte hooki

    @property
    def rel_delta(self) -> float:
        """Największa względna zmiana reprezentacji w tym węźle."""
        return max((s.rel_delta for s in self.sites), default=0.0)

    @property
    def abs_delta(self) -> float:
        """Największa bezwzględna zmiana ‖Δ‖ w tym węźle.

        Podawana obok `rel_delta`, bo te dwie liczby mogą iść w przeciwne
        strony: jeśli kolejny węzeł ma mniejszą normę stanu, ta sama zmiana
        bezwzględna daje większą względną i wygląda na wzmocnienie.
        """
        return max((s.l2_delta for s in self.sites), default=0.0)

    @property
    def routing_changed(self) -> bool:
        return self.routed_base != self.routed_other

    @property
    def changed(self) -> bool:
        return (
            self.output_changed
            or self.routing_changed
            or self.only_in is not None
            or self.rel_delta > 0.0
        )


@dataclass
class RunDiff:
    """Co interwencja zrobiła systemowi, węzeł po węźle."""

    graph_name: str
    path_base: List[str]
    path_other: List[str]
    path_diverged_at: Optional[int]
    nodes: List[NodeDiff]
    metric_deltas: Dict[str, float]
    tol: float

    # ---- odczyty -----------------------------------------------------------

    @property
    def path_changed(self) -> bool:
        return self.path_diverged_at is not None

    @property
    def first_changed(self) -> Optional[str]:
        """Pierwszy węzeł w kolejności wykonania, w którym cokolwiek się zmieniło."""
        for nd in self.nodes:
            if nd.changed:
                return nd.node
        return None

    def propagation(self) -> List[Tuple[str, float]]:
        """Względna zmiana reprezentacji w kolejności wykonania.

        To jest krzywa, dla której ten moduł powstał: różnica wchodzi w jednym
        węźle i albo przeżywa dalej, albo gaśnie.

        Uwzględnia **każdy** instrumentowany węzeł, także te bez żadnej różnicy —
        wpisane jako 0.0. Pominięcie ich byłoby mylące dokładnie w tym przypadku,
        o który chodzi: gdy różnica gaśnie, zero poniżej jest wynikiem, a brak
        wiersza wyglądałby jak brak pomiaru.
        """
        return [(nd.node, nd.rel_delta) for nd in self.nodes if nd.instrumented]

    def survived(self, of_peak: float = 0.1) -> bool:
        """Czy różnica dotarła do ostatniego instrumentowanego węzła.

        `of_peak` to ułamek szczytowej zmiany, poniżej którego uznajemy, że
        różnica wygasła. Dla samego odczytu, nie dla twierdzeń — próg jest
        umowny i widać go w `propagation()`.
        """
        krzywa = self.propagation()
        if not krzywa:
            return False
        szczyt = max(v for _, v in krzywa)
        return szczyt > 0 and krzywa[-1][1] >= of_peak * szczyt

    def node(self, name: str) -> Optional[NodeDiff]:
        return next((nd for nd in self.nodes if nd.node == name), None)

    # ---- przedstawienie ----------------------------------------------------

    def summary(self, top_features: int = 3) -> str:
        w = [f"graf: {self.graph_name}   (próg zmiany: rel > {self.tol:g})"]

        if self.path_changed:
            i = self.path_diverged_at
            w.append(
                f"\nŚCIEŻKA SIĘ ROZJECHAŁA na pozycji {i}: "
                f"{' → '.join(self.path_base[i:i+3])}...  kontra  "
                f"{' → '.join(self.path_other[i:i+3])}..."
            )
            w.append("  Dalsze porównanie węzeł po węźle dotyczy już innych tras.")
        else:
            w.append(f"\nścieżka bez zmian: {' → '.join(self.path_base)}")

        pierwszy = self.first_changed
        w.append(f"pierwsza zmiana w: {pierwszy if pierwszy else '— nic się nie zmieniło'}")

        krzywa = self.propagation()
        if krzywa:
            szczyt = max(v for _, v in krzywa)
            w.append("\npropagacja (słupek = względna, obok bezwzględna ‖Δ‖):")
            abs_po_wezle = {nd.node: nd.abs_delta for nd in self.nodes}
            for nazwa, v in krzywa:
                dlugosc = int(round(24 * v / szczyt)) if szczyt > 0 else 0
                w.append(f"  {nazwa:<18s} rel {v:7.4f}  abs {abs_po_wezle.get(nazwa, 0.0):7.4f}  "
                         f"{'█' * dlugosc}")
            if len(krzywa) > 1:
                los = "PRZEŻYŁA" if self.survived() else "WYGASŁA"
                w.append(f"  -> różnica {los} do końca grafu")

        zmiany = [nd for nd in self.nodes if nd.output_changed or nd.routing_changed]
        if zmiany:
            w.append("\nzmiany zachowania:")
            for nd in zmiany:
                if nd.routing_changed:
                    w.append(
                        f"  {nd.node}: routing {nd.routed_base} -> {nd.routed_other}"
                    )
                if nd.output_changed:
                    w.append(f"  {nd.node}: wyjście inne")
                    w.append(f"      base : {nd.output_base[:90]}")
                    w.append(f"      inny : {nd.output_other[:90]}")

        cechy: Dict[str, float] = {}
        for nd in self.nodes:
            for s in nd.sites:
                for f, d in s.feature_deltas.items():
                    if abs(d) > abs(cechy.get(f, 0.0)):
                        cechy[f] = d
        if cechy:
            naj = sorted(cechy.items(), key=lambda kv: -abs(kv[1]))[:top_features]
            w.append("\nnajwiększe zmiany cech: " +
                     ", ".join(f"{f} {d:+.4f}" for f, d in naj))

        if self.metric_deltas:
            w.append("\nmetryki: " +
                     ", ".join(f"{k} {v:+.4f}" for k, v in self.metric_deltas.items()))
        return "\n".join(w)

    def mermaid(self, graph: Optional[MIGraph] = None) -> str:
        """Graf z podświetleniem: co się zmieniło i jak mocno."""
        safe = lambda s: s.replace(" ", "_").replace("-", "_")      # noqa: E731
        out = ["flowchart TD", f"    %% diff: {self.graph_name}"]

        krzywa = dict(self.propagation())
        szczyt = max(krzywa.values(), default=0.0)
        for nd in self.nodes:
            etykiety = []
            if nd.rel_delta > 0:
                etykiety.append(f"rel {nd.rel_delta:.3f}")
            if nd.output_changed:
                etykiety.append("wyjście≠")
            if nd.routing_changed:
                etykiety.append("routing≠")
            if nd.only_in:
                etykiety.append(f"tylko w: {nd.only_in}")
            opis = f"<br/><small>{', '.join(etykiety)}</small>" if etykiety else ""
            out.append(f'    {safe(nd.node)}["{nd.node}{opis}"]')

        kroki = [nd.node for nd in self.nodes]
        for a, b in zip(kroki, kroki[1:]):
            out.append(f"    {safe(a)} --> {safe(b)}")

        mocne = [nd.node for nd in self.nodes
                 if szczyt > 0 and nd.rel_delta >= 0.5 * szczyt]
        slabe = [nd.node for nd in self.nodes
                 if 0 < nd.rel_delta < 0.5 * szczyt]
        zachowanie = [nd.node for nd in self.nodes
                      if nd.output_changed or nd.routing_changed]
        if mocne:
            out.append(f"    classDef mocna fill:#f88,stroke:#900,stroke-width:2px")
            out.append(f"    class {','.join(safe(n) for n in mocne)} mocna")
        if slabe:
            out.append(f"    classDef slaba fill:#fe8,stroke:#a70")
            out.append(f"    class {','.join(safe(n) for n in slabe)} slaba")
        if zachowanie:
            out.append(f"    classDef zach stroke-dasharray:4 3,stroke-width:3px")
            out.append(f"    class {','.join(safe(n) for n in zachowanie)} zach")
        return "\n".join(out)


def _klucz(r: ActivationRecord) -> Tuple[str, int, str, int]:
    return (r.node_name, r.layer, r.component, r.step_index)


def diff_runs(
    base: MIState,
    other: MIState,
    graph: Optional[MIGraph] = None,
    tol: float = 1e-6,
) -> RunDiff:
    """Porównuje dwa przebiegi tego samego grafu.

    `tol` to próg względnej zmiany ‖Δ‖/‖baseline‖, poniżej którego miejsce
    uznajemy za nietknięte — bez tego arytmetyka zmiennoprzecinkowa zaśmieca
    wynik miejscami, których nikt nie ruszał.
    """
    sciezka_b = [s.node_name for s in base.trace]
    sciezka_i = [s.node_name for s in other.trace]
    rozjazd = next(
        (i for i, (a, b) in enumerate(zip(sciezka_b, sciezka_i)) if a != b),
        None,
    )
    if rozjazd is None and len(sciezka_b) != len(sciezka_i):
        rozjazd = min(len(sciezka_b), len(sciezka_i))

    kroki_b = {(s.node_name, s.step_index): s for s in base.trace}
    kroki_i = {(s.node_name, s.step_index): s for s in other.trace}

    akt_b = {_klucz(r): r for r in base.activations.records}
    akt_i = {_klucz(r): r for r in other.activations.records}

    wezly: List[NodeDiff] = []
    for klucz_kroku, krok_b in kroki_b.items():
        nazwa, idx = klucz_kroku
        krok_i = kroki_i.get(klucz_kroku)
        if krok_i is None:
            wezly.append(NodeDiff(node=nazwa, step_index=idx, output_changed=True,
                                  output_base=krok_b.output_text, only_in="base",
                                  routed_base=list(krok_b.routed_to)))
            continue

        miejsca: List[SiteDiff] = []
        instrumentowany = False
        for k, rb in akt_b.items():
            if k[0] != nazwa or k[3] != idx:
                continue
            instrumentowany = True
            ri = akt_i.get(k)
            if ri is None:
                continue
            delta = [y - x for x, y in zip(rb.residual_vector, ri.residual_vector)]
            nb = _l2(rb.residual_vector)
            rel = _l2(delta) / nb if nb > 0 else 0.0
            if rel <= tol:
                continue
            miejsca.append(SiteDiff(
                node=nazwa, layer=k[1], component=k[2], step_index=idx,
                cosine=_cosine(rb.residual_vector, ri.residual_vector),
                l2_delta=_l2(delta), rel_delta=rel,
                feature_deltas={
                    f: ri.features.get(f, 0.0) - rb.features.get(f, 0.0)
                    for f in sorted(set(rb.features) | set(ri.features))
                    if abs(ri.features.get(f, 0.0) - rb.features.get(f, 0.0)) > tol
                },
            ))
        miejsca.sort(key=lambda s: (s.layer, s.component))

        wezly.append(NodeDiff(
            node=nazwa, step_index=idx,
            output_changed=krok_b.output_text != krok_i.output_text,
            output_base=krok_b.output_text, output_other=krok_i.output_text,
            routed_base=list(krok_b.routed_to), routed_other=list(krok_i.routed_to),
            sites=miejsca, instrumented=instrumentowany,
        ))

    for klucz_kroku, krok_i in kroki_i.items():
        if klucz_kroku not in kroki_b:
            nazwa, idx = klucz_kroku
            wezly.append(NodeDiff(node=nazwa, step_index=idx, output_changed=True,
                                  output_other=krok_i.output_text, only_in="other",
                                  routed_other=list(krok_i.routed_to)))

    wezly.sort(key=lambda nd: (nd.step_index if nd.step_index is not None else 1 << 30))

    klucze_metryk = sorted(set(base.metrics) | set(other.metrics))
    return RunDiff(
        graph_name=graph.name if graph is not None else "?",
        path_base=sciezka_b,
        path_other=sciezka_i,
        path_diverged_at=rozjazd,
        nodes=wezly,
        metric_deltas={
            k: other.metrics.get(k, 0.0) - base.metrics.get(k, 0.0)
            for k in klucze_metryk
            if abs(other.metrics.get(k, 0.0) - base.metrics.get(k, 0.0)) > tol
        },
        tol=tol,
    )
