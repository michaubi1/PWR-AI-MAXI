"""Zbierz raz, analizuj wiele razy.

Rdzeń MAXI nie ma **żadnej ścieżki wczytywania** — `ActivationStore.to_dict()`
i `export_workbench_payload()` prowadzą na zewnątrz, do przeglądarki HTML, i
z powrotem do Pythona się nie wraca. Dla biblioteki, której podstawowa operacja
kosztuje godziny GPU, to jest najdroższy brak: każda ponowna analiza tych samych
danych znaczy ponowne policzenie wszystkiego, a wyników z klastra nie da się
tknąć na laptopie.

Ten moduł domyka obieg:

    store = zebrane_aktywacje(...)      # raz, na GPU
    save_activations(store, "run.npz")  # ---- granica maszyny ----
    store = load_activations("run.npz") # na laptopie, bez GPU ani wag

Razem z `ReplayBackend` (który odtwarza wyjścia agentów bez modelu) daje to
graf w całości odtwarzalny offline.

Format: tensory w `npz`, metadane jako JSON w tym samym pliku. JSON na same
wektory odpada — rezydualne × warstwy × przykłady puchnie szybko, a
`to_dict()` z rdzenia dodatkowo zaokrągla do 4 miejsc, więc nie nadaje się
do zapisu danych, tylko do podglądu.

Rdzeń zostaje nietknięty: to są funkcje obok, nie metody dopisane do jego klas.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Union

import numpy as np

from maxi_framework import (
    ActivationRecord, ActivationStore, DifferenceInMeansProbe, LinearProbe, LinearSAE,
    MIState, StepRecord,
)

__all__ = [
    "save_activations", "load_activations",
    "save_analyzer", "load_analyzer",
    "save_state", "load_state",
]

Sciezka = Union[str, Path]
_WERSJA = 1


def save_activations(
    store: ActivationStore,
    path: Sciezka,
    dtype: str = "float64",
) -> Path:
    """Zapisuje cały magazyn aktywacji.

    `dtype` domyślnie `float64`, czyli bezstratnie względem tego, co magazyn
    trzyma (zwykłe Pythonowe floaty). To nie jest przesada: obietnicą tego
    modułu jest, że analiza z dysku da **ten sam** wynik co na żywo, a przy
    `float32` wielkości pochodne rozjeżdżają się na ósmym miejscu i porównania
    przestają wychodzić. `float32` wybieraj świadomie, gdy plik ma być o połowę
    mniejszy i ta zgodność nie jest potrzebna.
    """
    if dtype not in ("float64", "float32"):
        raise ValueError(f"dtype musi być float64 albo float32, nie {dtype!r}")
    np_dtype = np.float64 if dtype == "float64" else np.float32
    path = Path(path)
    rekordy = store.records
    if not rekordy:
        raise ValueError("pusty magazyn aktywacji — nie ma czego zapisać")

    dlugosci = {len(r.residual_vector) for r in rekordy}
    if len(dlugosci) == 1:
        wektory: Dict[str, np.ndarray] = {
            "vectors": np.asarray([r.residual_vector for r in rekordy], dtype=np_dtype)
        }
        rowna_dlugosc = True
    else:
        # różne wymiary (np. kilka modeli w jednym grafie) — każdy osobno
        wektory = {f"v{i}": np.asarray(r.residual_vector, dtype=np_dtype)
                   for i, r in enumerate(rekordy)}
        rowna_dlugosc = False

    meta = {
        "version": _WERSJA,
        "uniform": rowna_dlugosc,
        "dtype": dtype,
        "records": [
            {
                "node_name": r.node_name, "layer": r.layer, "component": r.component,
                "features": r.features, "step_index": r.step_index,
                "hook_key": r.hook_key, "metadata": r.metadata,
            }
            for r in rekordy
        ],
    }
    np.savez_compressed(path, meta=np.array(json.dumps(meta)), **wektory)
    return path if path.suffix else path.with_suffix(".npz")


def load_activations(path: Sciezka) -> ActivationStore:
    """Wczytuje magazyn zapisany przez `save_activations`."""
    path = Path(path)
    if not path.exists() and path.with_suffix(".npz").exists():
        path = path.with_suffix(".npz")
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        if meta.get("version") != _WERSJA:
            raise ValueError(
                f"plik w wersji {meta.get('version')}, a ten kod czyta {_WERSJA}"
            )
        opisy = meta["records"]
        if meta["uniform"]:
            wek = z["vectors"]
            kolejne = [wek[i] for i in range(len(opisy))]
        else:
            kolejne = [z[f"v{i}"] for i in range(len(opisy))]

    store = ActivationStore()
    for opis, v in zip(opisy, kolejne):
        store.add(ActivationRecord(
            node_name=opis["node_name"], layer=opis["layer"],
            component=opis["component"], residual_vector=[float(x) for x in v],
            features=dict(opis["features"]), step_index=opis["step_index"],
            hook_key=opis["hook_key"], metadata=dict(opis["metadata"]),
        ))
    return store


# --- sondy i SAE ------------------------------------------------------------
# Dziś `LinearProbe`, `LinearSAE` i `DifferenceInMeansProbe` żyją wyłącznie
# w pamięci: wytrenujesz sondę na klastrze i nie przeniesiesz jej nigdzie.

_TYPY = {
    "LinearProbe": LinearProbe,
    "LinearSAE": LinearSAE,
    "DifferenceInMeansProbe": DifferenceInMeansProbe,
}


def save_analyzer(analyzer: Any, path: Sciezka) -> Path:
    """Zapisuje wytrenowaną sondę lub SAE do JSON-a.

    Obsługuje analizatory z rdzenia, których stan to zwykłe słowniki. Moduł
    torcha (np. własny `TopKSAE`) zapisz jego `state_dict`, to nie jest to samo.
    """
    nazwa = type(analyzer).__name__
    if nazwa not in _TYPY:
        raise TypeError(
            f"nie umiem zapisać {nazwa}; obsługiwane: {sorted(_TYPY)}. "
            "Dla modułu torcha użyj torch.save(model.state_dict(), ...)"
        )
    if nazwa == "LinearProbe":
        stan = {"weights": analyzer.weights, "biases": analyzer.biases}
    elif nazwa == "LinearSAE":
        stan = {"feature_directions": analyzer.feature_directions,
                "biases": analyzer.biases, "top_k": analyzer.top_k}
    else:
        stan = {"directions": analyzer.directions, "midpoints": analyzer.midpoints}

    path = Path(path)
    path.write_text(json.dumps({"version": _WERSJA, "type": nazwa, "state": stan}),
                    encoding="utf-8")
    return path


def load_analyzer(path: Sciezka) -> Any:
    """Odtwarza analizator zapisany przez `save_analyzer`."""
    dane = json.loads(Path(path).read_text(encoding="utf-8"))
    if dane.get("version") != _WERSJA:
        raise ValueError(f"plik w wersji {dane.get('version')}, a ten kod czyta {_WERSJA}")
    nazwa, stan = dane["type"], dane["state"]
    if nazwa == "LinearProbe":
        return LinearProbe(weights=stan["weights"], biases=stan["biases"])
    if nazwa == "LinearSAE":
        return LinearSAE(feature_directions=stan["feature_directions"],
                         biases=stan["biases"], top_k=stan["top_k"])
    if nazwa == "DifferenceInMeansProbe":
        probe = DifferenceInMeansProbe()
        probe.directions = {k: list(v) for k, v in stan["directions"].items()}
        probe.midpoints = {k: list(v) for k, v in stan["midpoints"].items()}
        return probe
    raise TypeError(f"nieznany typ analizatora: {nazwa}")


# --- cały stan przebiegu ----------------------------------------------------
# Same aktywacje nie wystarczą: `maxi.rundiff` porównuje przebiegi po **śladzie**
# (który węzeł, w jakiej kolejności, co zwrócił, dokąd zrouterował). Bez śladu
# analiza offline nie obejmowałaby akurat tego modułu, więc obietnica "zbierz
# raz, analizuj wiele razy" byłaby nieprawdziwa tam, gdzie najbardziej boli.


def save_state(state: MIState, path: Sciezka) -> Path:
    """Zapisuje cały przebieg: dane, metryki, ślad i aktywacje.

    `data` bywa dowolnym obiektem aplikacji, więc zapisywane są tylko te klucze,
    które dają się zserializować; pominięte wymienia `data_skipped`, żeby brak
    był widoczny, a nie cichy.
    """
    path = Path(path)
    dane, pominiete = {}, []
    for k, v in state.data.items():
        try:
            json.dumps(v)
            dane[k] = v
        except (TypeError, ValueError):
            pominiete.append(k)

    katalog = path.parent
    katalog.mkdir(parents=True, exist_ok=True)
    sciezka_akt = path.with_suffix(".activations.npz")
    if state.activations.records:
        save_activations(state.activations, sciezka_akt)

    path.write_text(json.dumps({
        "version": _WERSJA,
        "data": dane,
        "data_skipped": pominiete,
        "messages": state.messages,
        "metrics": state.metrics,
        "trace": [s.to_dict() for s in state.trace],
        "activations_file": sciezka_akt.name if state.activations.records else None,
    }), encoding="utf-8")
    return path


def load_state(path: Sciezka) -> MIState:
    """Odtwarza przebieg zapisany przez `save_state`."""
    path = Path(path)
    d = json.loads(path.read_text(encoding="utf-8"))
    if d.get("version") != _WERSJA:
        raise ValueError(f"plik w wersji {d.get('version')}, a ten kod czyta {_WERSJA}")

    aktywacje = ActivationStore()
    if d.get("activations_file"):
        aktywacje = load_activations(path.parent / d["activations_file"])

    return MIState(
        data=dict(d["data"]),
        messages=[dict(m) for m in d.get("messages", [])],
        activations=aktywacje,
        metrics=dict(d.get("metrics", {})),
        trace=[
            StepRecord(
                step_index=s["step_index"], node_name=s["node_name"], role=s["role"],
                output_key=s["output_key"], output_text=s["output_text"],
                hooks_captured=list(s.get("hooks_captured", [])),
                interventions_applied=list(s.get("interventions_applied", [])),
                routed_to=list(s.get("routed_to", [])),
            )
            for s in d.get("trace", [])
        ],
    )
