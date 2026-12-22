"""Zmierzone wyniki agentów i generator syntetyczny.

`Results` to jedyne wejście danych do całej warstwy routingu: macierz
`R[agent, zadanie, próba] ∈ {0,1}` plus cechy zadań. Prawdziwe pomiary wpina się
budując ten obiekt z czegokolwiek; biblioteka nie zakłada żadnego formatu na dysku.

Generator `synthetic()` jest po to, żeby wszystko dało się uruchomić i przetestować
bez ani jednego pomiaru — i żeby zjawiska, dla których ta biblioteka powstała
(kolaps polityki, wspólna składowa wejścia), dały się wywołać parametrem.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Results:
    agents: list[str]
    domains: list[str]
    task_domain: np.ndarray           # (N,) indeks dziedziny każdego zadania
    R: np.ndarray                     # (A, N, S) wyniki w {0,1}, NaN = brak pomiaru
    features: np.ndarray              # (N, F) cechy zadania = wejście routera
    texts: np.ndarray | None = None   # (A, N, S) odpowiedzi, jeśli są; inaczej zaślepka
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        A, N, _ = self.R.shape
        if len(self.agents) != A:
            raise ValueError(f"agents={len(self.agents)} ≠ R.shape[0]={A}")
        if self.features.shape[0] != N:
            raise ValueError(f"features={self.features.shape[0]} wierszy ≠ zadań={N}")
        if self.task_domain.shape[0] != N:
            raise ValueError(f"task_domain={self.task_domain.shape[0]} ≠ zadań={N}")

    @property
    def A(self) -> int: return self.R.shape[0]

    @property
    def N(self) -> int: return self.R.shape[1]

    @property
    def S(self) -> int: return self.R.shape[2]

    @property
    def c(self) -> np.ndarray:
        """Kompetencja c[agent, zadanie] — średnia po próbach."""
        return np.nan_to_num(np.nanmean(self.R, axis=2))

    def text(self, a: int, i: int, s: int) -> str:
        if self.texts is not None:
            return str(self.texts[a, i, s])
        ok = self.R[a, i, s]
        return f"[{self.agents[a]}|zad{i}|próba{s}|{'ok' if ok == 1 else 'źle'}]"

    def domain_of(self, i: int) -> str:
        return self.domains[int(self.task_domain[i])]


def task_weights(res: Results, weights) -> np.ndarray:
    """Rozkład napływu zadań — używany spójnie do oceny i do losowania w treningu.

    "tasks"   — każde zadanie równie częste
    "domains" — każda dziedzina równie częsta (zadania w niej po równo)
    {dziedzina: waga} — własne wagi dziedzin, normalizowane do 1
    """
    N = res.N
    if weights == "tasks":
        return np.full(N, 1.0 / N)
    if weights == "domains":
        w = np.zeros(N)
        for d in range(len(res.domains)):
            m = res.task_domain == d
            if m.sum():
                w[m] = 1.0 / (len(res.domains) * m.sum())
        return w / w.sum()
    if isinstance(weights, dict):
        w = np.zeros(N)
        for d, name in enumerate(res.domains):
            m = res.task_domain == d
            if m.sum():
                w[m] = float(weights.get(name, 0.0)) / m.sum()
        if w.sum() <= 0:
            raise ValueError("wagi dziedzin sumują się do zera")
        return w / w.sum()
    raise ValueError('weights: "tasks" | "domains" | {dziedzina: waga}')


def prepare(X: np.ndarray, train: np.ndarray, center: bool | float) -> np.ndarray:
    """Centrowanie wejścia routera: odjęcie ułamka `center` średniej z treningu.

    UWAGA: to jest **przesunięcie** o stały wektor (x − c·m), a nie usunięcie rzutu
    na kierunek m. Te operacje pokrywają się tylko wtedy, gdy ⟨x,m⟩/‖m‖² ≈ 1 dla
    wszystkich zadań, co na ogół nie zachodzi. Wariant z rzutem to
    `InterventionSpec(op="project_out")` z rdzenia MAXI.
    """
    c = float(center)
    if c == 0.0:
        return X
    return X - c * X[train].mean(axis=0, keepdims=True)


def common_component(X: np.ndarray) -> float:
    """Średni kosinus wektora zadania do wektora średniego — 'ile wspólnej składowej'."""
    m = X.mean(axis=0)
    nm = np.linalg.norm(m)
    if nm < 1e-12:
        return 0.0
    nx = np.linalg.norm(X, axis=1)
    nx = np.where(nx < 1e-12, 1.0, nx)
    return float(np.mean(X @ m / (nx * nm)))


def synthetic(n_agents: int = 8, n_domains: int = 7, n_tasks: int = 900,
              n_samples: int = 4, gap: float = 0.15, base: float = 0.40,
              generalist: bool = True, generalist_edge: float | None = None,
              dim: int = 32, common: float = 0.0, noise: float = 0.35,
              skew: float = 0.0, task_spread: float = 0.0, task_signal: float = 0.0,
              signal_dim: int = 8, seed: int = 0) -> Results:
    """Syntetyczna populacja o znanych kompetencjach.

    `generalist=True` buduje pułapkę: agent 0 jest wszędzie lepszy od bazy o
    `generalist_edge`, ale nigdzie nie dorównuje specjaliście. Wtedy agent najlepszy
    *marginalnie* nie jest najlepszy *nigdzie* — i polityka ma się na co zapaść.

    `common ∈ [0,1]` steruje wspólną składową cech: 0 = cechy czysto zadaniowe,
    1 = wszystkie zadania niemal współliniowe. `common_component(res.features)`
    zwraca zmierzony kosinus do średniej.

    `skew > 0` czyni dziedziny geometrycznie nierówno licznymi.

    Dwa parametry dotyczą **sygnału ponad dziedzinę** — czyli pytania, czy routing
    per zadanie ma w ogóle co eksploatować:

      `task_spread`  — ile kompetencja odchyla się od średniej dziedzinowej na
                       poszczególnych zadaniach. Przy 0 „najlepszy na zadanie" jest
                       tożsamy z „najlepszym w dziedzinie" i tabelka jest optymalna;
                       wtedy wyrocznia uczciwa nie może pobić tabelki, a wyrocznia
                       naiwna zawyża o sam szum próbkowania.
      `task_signal`  — jaka część tego odchylenia jest widoczna w cechach zadania.
                       Przy 0 sygnał istnieje, ale reprezentacja go nie koduje —
                       żaden router go nie wyciągnie, choć wyrocznia pokaże sufit.
    """
    rng = np.random.default_rng(seed)
    if generalist_edge is None:
        generalist_edge = 0.5 * gap

    # --- kompetencje -------------------------------------------------------
    comp = np.full((n_agents, n_domains), base, dtype=float)
    names: list[str] = []
    first_spec = 0
    if generalist:
        comp[0, :] = base + generalist_edge
        names.append("generalista")
        first_spec = 1
    for a in range(first_spec, n_agents):
        comp[a, (a - first_spec) % n_domains] = base + gap
        names.append(f"spec{a - first_spec}")

    # --- przydział zadań do dziedzin --------------------------------------
    if skew > 0:
        p = np.exp(-skew * np.arange(n_domains))
        p /= p.sum()
    else:
        p = np.full(n_domains, 1.0 / n_domains)
    task_domain = rng.choice(n_domains, size=n_tasks, p=p)

    # --- wyniki ------------------------------------------------------------
    P = comp[:, task_domain]                                   # (A, N)
    dev = np.zeros_like(P)
    if task_spread > 0:
        dev = task_spread * rng.normal(size=P.shape)
        dev -= dev.mean(axis=0, keepdims=True)                 # odchylenie, nie trudność
        P = np.clip(P + dev, 0.02, 0.98)
    R = (rng.random((n_agents, n_tasks, n_samples)) < P[:, :, None]).astype(float)

    # --- cechy zadań --------------------------------------------------------
    centroids = rng.normal(size=(n_domains, dim))
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    X = centroids[task_domain] + noise * rng.normal(size=(n_tasks, dim))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    if task_signal > 0 and task_spread > 0:
        # kilka wymiarów niosących rzut odchylenia kompetencji — „kto tu wygra"
        W = rng.normal(size=(n_agents, signal_dim))
        sig = dev.T @ W
        sig /= (np.linalg.norm(sig, axis=1, keepdims=True) + 1e-12)
        szum = rng.normal(size=(n_tasks, signal_dim))
        szum /= (np.linalg.norm(szum, axis=1, keepdims=True) + 1e-12)
        X = np.hstack([X, task_signal * sig + (1.0 - task_signal) * szum])
        X /= np.linalg.norm(X, axis=1, keepdims=True)

    if common > 0:
        shared = rng.normal(size=X.shape[1])
        shared /= np.linalg.norm(shared)
        X = (1.0 - common) * X + common * shared
        X /= np.linalg.norm(X, axis=1, keepdims=True)

    return Results(
        agents=names,
        domains=[f"dom{d}" for d in range(n_domains)],
        task_domain=task_domain,
        R=R,
        features=X.astype(np.float32),
        meta={"competence": comp, "competence_task": P, "gap": gap, "base": base,
              "generalist_edge": generalist_edge if generalist else None,
              "common": common, "skew": skew, "task_spread": task_spread,
              "task_signal": task_signal, "seed": seed,
              "cos_to_mean": common_component(X)},
    )
