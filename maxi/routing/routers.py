"""Routery — polityki wyboru agenta.

Wspólny interfejs: `fit(res, train, w=None, X=None)` i `choose(test, X=None)`
zwracające indeksy agentów. W grafie router jest **krawędzią warunkową**, a `fit`
dzieje się poza grafem (rdzeń MAXI nie zna pojęcia uczenia).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..policy import AgentPolicyMLP, GRPOConfig, fit_grpo
from .results import Results, prepare, task_weights


def _weights(res: Results, w, train: np.ndarray) -> np.ndarray:
    """Rozkład napływu zawężony do części treningowej, znormalizowany."""
    if w is None:
        w = np.full(res.N, 1.0 / res.N)
    p = np.asarray(w, dtype=float)[train]
    s = p.sum()
    return p / s if s > 0 else np.full(train.size, 1.0 / train.size)


@dataclass
class SingleBest:
    """Jeden agent na wszystko — ten najlepszy marginalnie. Punkt odniesienia,
    który bywa trudny do pobicia i który jest dokładnie celem kolapsu."""
    best: int = -1

    @property
    def name(self) -> str: return "single_best"

    def fit(self, res: Results, train, w=None, X=None) -> "SingleBest":
        p = _weights(res, w, train)
        self.best = int(np.argmax(res.c[:, train] @ p))
        return self

    def choose(self, test, X=None) -> np.ndarray:
        return np.full(np.asarray(test).size, self.best, dtype=int)


@dataclass
class DomainTable:
    """Tabelka dziedzina → najlepszy w niej agent. Mocny punkt odniesienia:
    jeśli router go nie bije, routing per zadanie nic nie wnosi."""
    table: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    _dom: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))

    @property
    def name(self) -> str: return "domain_table"

    def fit(self, res: Results, train, w=None, X=None) -> "DomainTable":
        train = np.asarray(train)
        c, fallback = res.c, int(np.argmax(res.c[:, train].mean(axis=1)))
        self.table = np.full(len(res.domains), fallback, dtype=int)
        for d in range(len(res.domains)):
            m = train[res.task_domain[train] == d]
            if m.size:
                self.table[d] = int(np.argmax(c[:, m].mean(axis=1)))
        self._dom = res.task_domain
        return self

    def choose(self, test, X=None) -> np.ndarray:
        return self.table[self._dom[np.asarray(test)]]


@dataclass
class KNNRouter:
    """k najbliższych zadań treningowych, wybór agenta najlepszego w tym sąsiedztwie.
    Bez uczenia parametrycznego — mierzy, ile informacji niosą same cechy."""
    k: int = 20
    center: bool | float = False
    _X: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    _train: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    _c: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))

    @property
    def name(self) -> str:
        return f"knn{self.k}" + ("" if not float(self.center) else f"[c={float(self.center):g}]")

    def fit(self, res: Results, train, w=None, X=None) -> "KNNRouter":
        self._train = np.asarray(train)
        self._X = prepare(res.features if X is None else X, self._train, self.center)
        self._c = res.c
        return self

    def choose(self, test, X=None) -> np.ndarray:
        test = np.asarray(test)
        Xtr, Xte = self._X[self._train], self._X[test]
        # kwadrat odległości euklidesowej bez pętli
        d = (Xte ** 2).sum(1)[:, None] - 2 * Xte @ Xtr.T + (Xtr ** 2).sum(1)[None, :]
        k = min(self.k, Xtr.shape[0])
        nn = np.argpartition(d, k - 1, axis=1)[:, :k]
        return np.array([int(np.argmax(self._c[:, self._train[row]].mean(axis=1)))
                         for row in nn], dtype=int)


@dataclass
class PolicyRouter:
    """Router MLP uczony polityką (GRPO) albo nadzorowanie — ta sama sieć w obu.

    `center` to suwak wspólnej składowej wejścia (0 = surowe, 1 = pełne centrowanie).
    Sondy reputacji i stałych neuronów działają tylko dla tego routera (atrybut `policy`).
    """
    method: str = "grpo"
    center: bool | float = False
    hidden: int = 32
    episodes: int = 400
    batch: int = 64
    k: int = 8
    lr: float = 3e-3
    norm: str = "global"
    seed: int = 0
    policy: AgentPolicyMLP | None = None
    _X: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))

    @property
    def name(self) -> str:
        tag = self.method if self.norm == "global" else f"{self.method}+{self.norm}"
        return tag + ("" if not float(self.center) else f"[c={float(self.center):g}]")

    def fit(self, res: Results, train, w=None, X=None) -> "PolicyRouter":
        import torch
        train = np.asarray(train)
        Xf = prepare(res.features if X is None else X, train, self.center)
        self._X = torch.from_numpy(np.asarray(Xf, dtype=np.float32))
        self.policy = AgentPolicyMLP(self._X.shape[1], res.A, self.hidden, self.seed)

        if self.method == "grpo":
            cfg = GRPOConfig(episodes=self.episodes, batch=self.batch, k=self.k,
                             lr=self.lr, norm=self.norm)
            fit_grpo(self.policy, self._X, res.R, train,
                     _weights(res, w, train), cfg, self.seed)
        elif self.method in ("supervised", "supervised_best"):
            self._fit_supervised(res, train, _weights(res, w, train))
        else:
            raise ValueError('method: "grpo" | "supervised" | "supervised_best"')
        return self

    def _fit_supervised(self, res: Results, train: np.ndarray, p: np.ndarray,
                        epochs: int = 300) -> None:
        """supervised      — BCE na skuteczności każdego agenta (uczy też trudności),
        supervised_best — entropia krzyżowa do 'kto najlepszy' (remisy po równo)."""
        import torch
        xb = self._X[train]
        c = torch.from_numpy(res.c[:, train].T.astype(np.float32))        # (n, A)
        pw = torch.from_numpy((p / p.max()).astype(np.float32))[:, None]
        opt = torch.optim.Adam(self.policy.parameters(), lr=self.lr)
        for _ in range(epochs):
            z = self.policy.logits(xb)
            if self.method == "supervised":
                loss = (torch.nn.functional.binary_cross_entropy_with_logits(
                    z, c, reduction="none") * pw).mean()
            else:
                top = (c == c.max(dim=1, keepdim=True).values).float()
                loss = -((top / top.sum(1, keepdim=True)) *
                         torch.log_softmax(z, dim=-1) * pw).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    def choose(self, test, X=None) -> np.ndarray:
        import torch
        with torch.no_grad():
            return self.policy.logits(self._X[np.asarray(test)]).argmax(dim=-1).cpu().numpy()
