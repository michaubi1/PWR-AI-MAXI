"""Przebieg grafu na zbiorze, a nie na jednym przykładzie.

`MIGraph.invoke` bierze **jeden** `initial_data`. Pętla po zbiorze, znakowanie
wyników przykładem, agregacja i zapis to w praktyce większość każdego skryptu
eksperymentu — w przebiegu SQuAD 2 było to kilkaset linii obok biblioteki,
i każdy następny użytkownik napisze je od nowa.

Dochodzą dwie rzeczy, które mają znaczenie dopiero wtedy, gdy przebieg trwa
dwie godziny na H100:

  * **izolacja awarii** — jeden przykład rzucający wyjątkiem nie kasuje całej
    pracy; ląduje w `failures` z treścią błędu, reszta leci dalej,
  * **wznawianie** — wyniki dopisują się do pliku na bieżąco, więc po przerwaniu
    wznowienie pomija to, co już policzone.

Magazyn aktywacji nie ma pojęcia przykładu, więc każdy rekord dostaje
`metadata["example_id"]` — bez tego po scaleniu przebiegów nie da się
powiedzieć, co skąd pochodzi.
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Any, Callable, Dict, Iterable, List, Optional, Sequence, Union,
)

from maxi_framework import ActivationStore, InterventionSpec, MIGraph, MIState

from .store import load_activations, save_activations

__all__ = ["ExampleResult", "DatasetRun", "run_dataset"]

Sciezka = Union[str, Path]


@dataclass
class ExampleResult:
    """Lekki wynik jednego przykładu — bez aktywacji, żeby dało się to zapisywać."""

    example_id: str
    ok: bool
    metrics: Dict[str, float] = field(default_factory=dict)
    outputs: Dict[str, str] = field(default_factory=dict)
    path: List[str] = field(default_factory=list)
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "example_id": self.example_id, "ok": self.ok, "metrics": self.metrics,
            "outputs": self.outputs, "path": self.path, "error": self.error,
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> ExampleResult:
        return ExampleResult(
            example_id=d["example_id"], ok=d["ok"], metrics=d.get("metrics", {}),
            outputs=d.get("outputs", {}), path=d.get("path", []), error=d.get("error"),
        )


@dataclass
class DatasetRun:
    """Wyniki przebiegu po zbiorze."""

    results: List[ExampleResult] = field(default_factory=list)
    activations: Optional[ActivationStore] = None
    elapsed: float = 0.0

    @property
    def ok(self) -> List[ExampleResult]:
        return [r for r in self.results if r.ok]

    @property
    def failures(self) -> List[ExampleResult]:
        return [r for r in self.results if not r.ok]

    def metric(self, name: str) -> List[float]:
        """Wartości jednej metryki po udanych przykładach, w kolejności przebiegu."""
        return [r.metrics[name] for r in self.ok if name in r.metrics]

    def records(self, score_of: Optional[Callable[[ExampleResult], float]] = None,
                **extra: Callable[[ExampleResult], Any]) -> List[Dict[str, Any]]:
        """Płaskie rekordy — gotowe wejście dla `maxi.decision` i dla analizy."""
        out = []
        for r in self.ok:
            rek: Dict[str, Any] = {"example_id": r.example_id, **r.metrics}
            if score_of is not None:
                rek["score"] = score_of(r)
            for k, fn in extra.items():
                rek[k] = fn(r)
            out.append(rek)
        return out

    def summary(self) -> str:
        w = [f"przykładów: {len(self.results)}  udanych: {len(self.ok)}  "
             f"nieudanych: {len(self.failures)}  czas: {self.elapsed:.0f}s"]
        if self.failures:
            w.append("\nnieudane:")
            for r in self.failures[:5]:
                pierwsza = (r.error or "").strip().splitlines()[-1:] or [""]
                w.append(f"  {r.example_id}: {pierwsza[0][:110]}")
            if len(self.failures) > 5:
                w.append(f"  ... i {len(self.failures) - 5} więcej")
        klucze = sorted({k for r in self.ok for k in r.metrics})
        if klucze:
            w.append("\nśrednie metryki:")
            for k in klucze:
                v = self.metric(k)
                if v:
                    w.append(f"  {k:<24s} {sum(v)/len(v):+.4f}  (n={len(v)})")
        if self.activations is not None:
            w.append(f"\naktywacji: {len(self.activations.records)}")
        return "\n".join(w)


def _id_of(example: Any, i: int) -> str:
    if isinstance(example, dict):
        for k in ("example_id", "id", "qid", "uid"):
            if k in example:
                return str(example[k])
    return str(i)


def run_dataset(
    graph: MIGraph,
    dataset: Iterable[Any],
    *,
    to_data: Optional[Callable[[Any], Dict[str, Any]]] = None,
    interventions_for: Optional[Callable[[Any], Sequence[InterventionSpec]]] = None,
    reference_activations: Optional[ActivationStore] = None,
    metrics_from: Optional[Callable[[MIState, Any], Dict[str, float]]] = None,
    on_state: Optional[Callable[[MIState, Any], None]] = None,
    collect_activations: bool = True,
    checkpoint: Optional[Sciezka] = None,
    resume: bool = True,
    progress: bool = True,
    stop_after_failures: Optional[int] = None,
) -> DatasetRun:
    """Wykonuje graf na każdym przykładzie zbioru.

    `to_data` zamienia przykład na `initial_data`; domyślnie przykład musi już
    być słownikiem. `metrics_from` pozwala dopisać metryki liczone poza grafem
    (np. względem złotej odpowiedzi, której graf nie widzi).

    `on_state` dostaje pełny `MIState` każdego udanego przykładu, zanim zostanie
    porzucony — tędy zapisuje się przebiegi przez `save_state`, gdy potrzebne są
    później w całości (`maxi.rundiff` czyta ślad, nie same aktywacje).

    `checkpoint` to plik JSONL dopisywany po każdym przykładzie. Przy `resume`
    przykłady już w nim obecne są pomijane — i to jest cała wartość tej funkcji
    przy długich przebiegach. Aktywacje zapisują się obok, w `<checkpoint>.npz`,
    i też są wznawiane.

    `stop_after_failures` przerywa po tylu nieudanych przykładach z rzędu;
    domyślnie nie przerywa, bo przy 2 h na GPU lepiej mieć wyniki częściowe niż
    żadne — ale przy błędzie konfiguracji wolisz się dowiedzieć od razu.
    """
    t0 = time.time()
    zrobione: Dict[str, ExampleResult] = {}
    sciezka_ckpt = Path(checkpoint) if checkpoint else None
    sciezka_akt = sciezka_ckpt.with_suffix(".npz") if sciezka_ckpt else None

    store = ActivationStore() if collect_activations else None
    if resume and sciezka_ckpt and sciezka_ckpt.exists():
        for linia in sciezka_ckpt.read_text(encoding="utf-8").splitlines():
            if linia.strip():
                r = ExampleResult.from_dict(json.loads(linia))
                zrobione[r.example_id] = r
        if progress:
            print(f"[wznowienie] {len(zrobione)} przykładów już policzonych",
                  file=sys.stderr, flush=True)
        if store is not None and sciezka_akt and sciezka_akt.exists():
            try:
                store = load_activations(sciezka_akt)
            except Exception as e:                       # noqa: BLE001
                print(f"[wznowienie] aktywacji nie dało się wczytać ({e}); "
                      "liczę je od nowa dla nowych przykładów",
                      file=sys.stderr, flush=True)

    wyniki: List[ExampleResult] = []
    pod_rzad = 0
    plik = sciezka_ckpt.open("a", encoding="utf-8") if sciezka_ckpt else None
    try:
        for i, przyklad in enumerate(dataset):
            eid = _id_of(przyklad, i)
            if eid in zrobione:
                wyniki.append(zrobione[eid])
                continue

            dane = to_data(przyklad) if to_data else dict(przyklad)
            ivs = list(interventions_for(przyklad)) if interventions_for else None
            try:
                state = graph.invoke(
                    dane, interventions=ivs,
                    reference_activations=reference_activations,
                )
                metryki = dict(state.metrics)
                if metrics_from:
                    metryki.update(metrics_from(state, przyklad))
                r = ExampleResult(
                    example_id=eid, ok=True, metrics=metryki,
                    outputs={s.node_name: s.output_text for s in state.trace},
                    path=[s.node_name for s in state.trace],
                )
                if on_state is not None:
                    on_state(state, przyklad)
                if store is not None:
                    for rec in state.activations.records:
                        rec.metadata = {**rec.metadata, "example_id": eid}
                        store.add(rec)
                pod_rzad = 0
            except Exception:                            # noqa: BLE001
                r = ExampleResult(example_id=eid, ok=False,
                                  error=traceback.format_exc())
                pod_rzad += 1

            wyniki.append(r)
            if plik:
                plik.write(json.dumps(r.to_dict()) + "\n")
                plik.flush()
            if progress:
                znak = "." if r.ok else "x"
                print(znak, end="", file=sys.stderr, flush=True)
                if (i + 1) % 50 == 0:
                    print(f" {i+1}", file=sys.stderr, flush=True)

            if stop_after_failures and pod_rzad >= stop_after_failures:
                print(f"\n[przerwane] {pod_rzad} bledow z rzedu",
                      file=sys.stderr, flush=True)
                break
    finally:
        if plik:
            plik.close()
        if store is not None and sciezka_akt and store.records:
            save_activations(store, sciezka_akt)
    if progress:
        print("", file=sys.stderr, flush=True)

    return DatasetRun(results=wyniki, activations=store, elapsed=time.time() - t0)
