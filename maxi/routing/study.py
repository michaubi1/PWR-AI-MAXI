"""`Study` — przebieg pomiarowy: uczy routery i ocenia je na rotacji podziałów.

Nazwa jest celowo inna niż `CausalExperiment` z rdzenia MAXI, bo to co innego:
`CausalExperiment` przemiata interwencje nad **jednym** przebiegiem grafu,
`Study` **uczy** politykę i ocenia ją na podziale zadań. Rdzeń MAXI nie ma
pojęcia uczenia — ta klasa je wnosi.

Zgodnie z zasadą „graf opisuje system, pętla pomiarowa go nie przechodzi",
`Study` liczy wektorowo i nie woła `MIGraph.invoke`. Od oceny samego grafu jest
`maxi.graphs.evaluate_graph`, a test zgodności obu dróg — `tests/test_zgodnosc.py`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .baselines import honest_oracle, naive_oracle
from .probes import collapse, reputation
from .results import Results, task_weights
from .routers import DomainTable, SingleBest

BASELINES = {"single_best": SingleBest, "domain_table": DomainTable}


def stratified_folds(res: Results, folds: int, seed: int = 0) -> list[np.ndarray]:
    """Rotacja `folds`-krotna, warstwowana po dziedzinach."""
    rng = np.random.default_rng(seed)
    chunks: list[list[np.ndarray]] = [[] for _ in range(folds)]
    for d in range(len(res.domains)):
        idx = np.where(res.task_domain == d)[0]
        rng.shuffle(idx)
        for f, part in enumerate(np.array_split(idx, folds)):
            chunks[f].append(part)
    return [np.concatenate(c) for c in chunks]


def value_of(res: Results, picks: np.ndarray, test: np.ndarray,
             w: np.ndarray | None = None) -> float:
    """Wartość polityki: ważona średnia kompetencji wybranego agenta na teście."""
    test = np.asarray(test)
    p = np.full(test.size, 1.0 / test.size) if w is None else np.asarray(w, dtype=float)[test]
    p = p / p.sum()
    return float((res.c[picks, test] * p).sum())


@dataclass
class Study:
    """Deklaratywny opis przebiegu pomiarowego.

        Study(results=synthetic(common=0.8), router=[...], seeds=5).run()

    Zwraca tabelę: system × (wartość ± odchylenie, sondy). Routery stochastyczne
    (mające atrybut `seed`) powtarzane są na `seeds` ziarnach.
    """
    results: Results
    router: object = None
    baselines: list[str] = field(default_factory=lambda: ["single_best", "domain_table"])
    probes: list[str] = field(default_factory=lambda: ["collapse", "reputation"])
    oracles: list[str] = field(default_factory=lambda: ["honest_oracle"])
    weights: object = "tasks"
    seeds: int = 3
    folds: int = 5
    fold_seed: int = 0

    def _routers(self) -> list:
        r = self.router
        if r is None:
            return []
        return list(r) if isinstance(r, (list, tuple)) else [r]

    def run_records(self) -> list[dict]:
        res = self.results
        w = task_weights(res, self.weights)
        folds = stratified_folds(res, self.folds, self.fold_seed)
        all_idx = np.arange(res.N)

        systems: list[tuple[str, object]] = [(b, BASELINES[b]()) for b in self.baselines
                                             if b in BASELINES]
        systems += [(getattr(r, "name", type(r).__name__), r) for r in self._routers()]

        acc: dict[str, list[dict]] = {}
        for f, test in enumerate(folds):
            train = np.setdiff1d(all_idx, test, assume_unique=False)
            for label, router in systems:
                n_seeds = self.seeds if hasattr(router, "seed") else 1
                for s in range(n_seeds):
                    if hasattr(router, "seed"):
                        router.seed = s
                    router.fit(res, train, w)
                    picks = np.asarray(router.choose(test))
                    rec: dict = {"wartosc": value_of(res, picks, test, w)}
                    if "collapse" in self.probes:
                        rec |= collapse(picks, res.A, np.asarray(w)[test])
                    if "reputation" in self.probes:
                        rec |= {k: v for k, v in reputation(router, test, w).items()
                                if v is not None}
                    acc.setdefault(label, []).append(rec)

            for o in self.oracles:
                fn = {"honest_oracle": honest_oracle, "naive_oracle": naive_oracle}[o]
                v = fn(res, test, w)
                if v is not None:
                    acc.setdefault(o, []).append({"wartosc": v})

        out: list[dict] = []
        for label, recs in acc.items():
            row: dict = {"system": label, "n": len(recs)}
            keys = {k for r in recs for k in r}
            for k in sorted(keys):
                vals = [r[k] for r in recs if k in r]
                row[k] = float(np.mean(vals))
                if k == "wartosc":
                    row["odchylenie"] = float(np.std(vals))
            out.append(row)
        return out

    def run(self):
        recs = self.run_records()
        try:
            import pandas as pd
        except ImportError:
            return recs
        cols = ["system", "wartosc", "odchylenie", "udzial_faworyta", "udzial_pary",
                "efektywnych_agentow", "udzial_reputacji", "stale_neurony", "n"]
        df = pd.DataFrame(recs)
        return df[[c for c in cols if c in df.columns]].sort_values(
            "wartosc", ascending=False).reset_index(drop=True)
