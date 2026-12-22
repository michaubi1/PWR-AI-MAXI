"""Polityka wyboru agenta (MLP) i uczenie GRPO dla bandyty kontekstowego.

Świadomie **nowa, minimalna implementacja**, a nie kopia z `orchestrator_grpo`:
tamten kod jest przedmiotem osobnej analizy teoretycznej i ma pozostać jedynym
źródłem dla niej. Tutaj chodzi o to, żeby biblioteka stała sama.

Model: stan = cechy zadania, akcja = wybór jednego z A agentów, nagroda binarna,
brak przejść stanu. Baza przewagi liczona w grupie K prób na to samo zadanie.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EPS = 1e-8


def _torch():
    import torch
    return torch


class AgentPolicyMLP:
    """Dwie warstwy ukryte tanh, wyjście = logit na agenta.

    Ostatnia warstwa startuje z zer, więc polityka rusza **dokładnie jednostajna**.
    Bez tego część przebiegów zaczyna z losowym faworytem i obraz kolapsu się myli.
    """

    def __init__(self, n_features: int, n_agents: int, hidden: int = 32,
                 seed: int | None = None) -> None:
        torch = _torch()
        if seed is not None:
            torch.manual_seed(seed)
        self.n_agents = n_agents
        self.net = torch.nn.Sequential(
            torch.nn.Linear(n_features, hidden), torch.nn.Tanh(),
            torch.nn.Linear(hidden, hidden), torch.nn.Tanh(),
            torch.nn.Linear(hidden, n_agents),
        )
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)

    def logits(self, X):
        return self.net(X)

    def hidden(self, X):
        """Aktywacje ostatniej warstwy ukrytej — wejście sondy stałych neuronów."""
        torch = _torch()
        with torch.no_grad():
            h = X
            for layer in list(self.net)[:-1]:
                h = layer(h)
        return h

    def probs(self, X) -> np.ndarray:
        torch = _torch()
        with torch.no_grad():
            return torch.softmax(self.net(X), dim=-1).cpu().numpy()

    def act(self, X, k: int = 1) -> np.ndarray:
        """k próbek akcji na każdy stan — to jest 'grupa' w GRPO."""
        torch = _torch()
        with torch.no_grad():
            dist = torch.distributions.Categorical(logits=self.net(X))
            return dist.sample((k,)).T.cpu().numpy()      # (batch, k)

    def parameters(self):
        return self.net.parameters()


@dataclass
class GRPOConfig:
    episodes: int = 400
    batch: int = 64           # zadań na epizod
    k: int = 8                # rolloutów na zadanie (grupa)
    lr: float = 3e-3
    norm: str = "global"      # "global" = baza grupowa | "per_agent" = własna średnia agenta
    momentum: float = 0.05    # wygładzanie średnich per agent
    debias: bool = True       # korekta obciążenia rozgrzewki (jak w Adamie)


class _RunningStats:
    """Średnia i odchylenie nagrody osobno dla każdego agenta.

    Startuje od zera, więc bez korekty obciążenia pierwsze ~1/momentum kroków
    daje przewagi niewycentrowane. `debias=True` nakłada wagę 1/k w tym oknie.
    """

    def __init__(self, n_agents: int, momentum: float, debias: bool) -> None:
        self.mean = np.zeros(n_agents)
        self.var = np.ones(n_agents)
        self.count = np.zeros(n_agents, dtype=np.int64)
        self.momentum, self.debias = momentum, debias

    def update(self, actions: np.ndarray, rewards: np.ndarray) -> None:
        for a in np.unique(actions):
            r = rewards[actions == a]
            self.count[a] += r.size
            w = (1.0 / self.count[a]) if (self.debias and self.count[a] < 1 / self.momentum) \
                else self.momentum
            d = r.mean() - self.mean[a]
            self.mean[a] += w * d
            self.var[a] += w * (r.var() + d * d - self.var[a])

    def normalize(self, actions: np.ndarray, rewards: np.ndarray) -> np.ndarray:
        sd = np.sqrt(np.maximum(self.var[actions], 0.0))
        return (rewards - self.mean[actions]) / (sd + EPS)


def advantages(rewards: np.ndarray, actions: np.ndarray, cfg: GRPOConfig,
               stats: _RunningStats | None = None) -> np.ndarray:
    """Przewagi z grupy. `rewards`, `actions`: (batch, k)."""
    if cfg.norm == "global":
        mu = rewards.mean(axis=1, keepdims=True)
        sd = rewards.std(axis=1, keepdims=True)
        return (rewards - mu) / (sd + EPS)
    if cfg.norm == "per_agent":
        assert stats is not None
        flat_a, flat_r = actions.ravel(), rewards.ravel()
        stats.update(flat_a, flat_r)
        return stats.normalize(flat_a, flat_r).reshape(rewards.shape)
    raise ValueError(f"GRPOConfig.norm: 'global' | 'per_agent' (było: {cfg.norm!r})")


def fit_grpo(policy: AgentPolicyMLP, X, R: np.ndarray, train: np.ndarray,
             p_train: np.ndarray, cfg: GRPOConfig, seed: int = 0) -> AgentPolicyMLP:
    """Uczy politykę na zadaniach `train`, losowanych z rozkładu napływu `p_train`.

    `R` — zmierzone wyniki (A, N, S); nagroda to jedna losowa próbka wybranego agenta.
    """
    torch = _torch()
    rng = np.random.default_rng(1000 + seed)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    stats = _RunningStats(policy.n_agents, cfg.momentum, cfg.debias) \
        if cfg.norm == "per_agent" else None
    n_samples = R.shape[2]

    for _ in range(cfg.episodes):
        idx = rng.choice(train, cfg.batch, p=p_train)
        xb = X[idx]
        acts = policy.act(xb, cfg.k)                                   # (B, k)
        smp = rng.integers(0, n_samples, size=acts.shape)
        r = np.nan_to_num(R[acts, idx[:, None], smp]).astype(np.float64)

        adv = advantages(r, acts, cfg, stats)
        logits = policy.logits(xb)                                     # (B, A)
        logp = torch.log_softmax(logits, dim=-1)
        logp_a = torch.gather(logp, 1, torch.from_numpy(acts).long())   # (B, k)
        loss = -(torch.from_numpy(adv).float() * logp_a).mean()

        opt.zero_grad()
        loss.backward()
        opt.step()
    return policy
