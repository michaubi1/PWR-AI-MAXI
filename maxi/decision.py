"""Decision value of a measurement: is a finding detectable, or also actionable?

Mechanistic interpretability usually asks whether a representation *exists*
(probe AUROC, SAE latent separation). A multi-agent system additionally has to
ask whether knowing it *changes what you do*. These are different questions and
they can disagree sharply: a feature can be near-perfectly detectable while
conditioning on it buys exactly nothing, because one fixed action is already
best everywhere.

This module answers the second question from the table any intervention sweep
already produces: score per (action, input family).

    V*       best action chosen per family      -- the conditional ceiling
    V_const  best single action for everything  -- the unconditional ceiling
    margin   V* - V_const                       -- what conditioning is worth

`margin == 0` means no decision rule over these families can beat one fixed
action, however well the family is detected.

A second reading comes from the two-way decomposition

    score[a, f] = mu + main_action[a] + main_family[f] + interaction[a, f]

`main_action` is how good an action is on average; `interaction` is how much
that changes per family. An intervention whose variance is almost all
`main_action` is a level shift: it moves behaviour the same way everywhere and
is equivalent to a constant bias. One with large `interaction` is conditional:
it does different work on different inputs.

Both quantities are maxima of noisy estimates, so both are biased upward on
small samples. `margin_null` gives the distribution of `margin` under the null
of no interaction, so a reported margin can be compared against what noise
alone produces. Use it; a raw margin on a few dozen examples per cell means
little on its own.

Granularity caveat: `margin` is defined *relative to the families you declare*.
Coarser families are a worse observation of the task and can only lower it
(a margin of zero over two coarse families does not show there is nothing to
condition on, only that there is nothing at that resolution). Families and
their weights are therefore required arguments, never inferred.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "SweepTable",
    "PairedSweep",
    "Ceilings",
    "paired_sweep_from_records",
    "ReferenceLevels",
    "Decomposition",
    "MarginNull",
    "sweep_table_from_records",
]


@dataclass(frozen=True)
class ReferenceLevels:
    """Conditional and unconditional ceilings, and the gap between them."""

    v_star: float
    v_const: float
    margin: float
    best_constant: str
    best_per_family: Dict[str, str]

    def captured(self, score: float) -> float:
        """Fraction of the conditional headroom above the best constant.

        1.0 means the score reaches V*; 0.0 means it only matches V_const.
        Undefined (nan) when margin == 0, which is the honest answer: with no
        headroom there is no fraction of it to capture.
        """
        if self.margin <= 0:
            return float("nan")
        return (score - self.v_const) / self.margin

    def __str__(self) -> str:
        return (
            f"V* = {self.v_star:.4f} (per family: "
            + ", ".join(f"{f}->{a}" for f, a in self.best_per_family.items())
            + f")\nV_const = {self.v_const:.4f} (always {self.best_constant})"
            f"\nmargin = {self.margin:.4f}"
        )


@dataclass(frozen=True)
class Decomposition:
    """Two-way split of a sweep table into main effects and interaction."""

    mu: float
    main_action: np.ndarray          # [A]
    main_family: np.ndarray          # [F]
    interaction: np.ndarray          # [A, F]
    var_action: float
    var_interaction: float

    @property
    def beta(self) -> float:
        """Share of action-related variance that is conditional, in [0, 1].

        0 = pure level shift (same effect everywhere); 1 = purely conditional.
        """
        total = self.var_action + self.var_interaction
        return float(self.var_interaction / total) if total > 0 else 0.0


@dataclass(frozen=True)
class MarginNull:
    """Margins produced by noise alone, under the null of no interaction."""

    observed: float
    null_margins: np.ndarray
    n_resamples: int

    @property
    def null_mean(self) -> float:
        return float(self.null_margins.mean())

    @property
    def null_q95(self) -> float:
        return float(np.quantile(self.null_margins, 0.95))

    @property
    def p_value(self) -> float:
        """Fraction of null resamples reaching the observed margin."""
        n = len(self.null_margins)
        return float(((self.null_margins >= self.observed).sum() + 1) / (n + 1))

    def __str__(self) -> str:
        return (
            f"margin = {self.observed:.4f};  noise alone gives "
            f"{self.null_mean:.4f} on average, {self.null_q95:.4f} at q95"
            f"  (p = {self.p_value:.3f}, {self.n_resamples} resamples)"
        )


class SweepTable:
    """Scores of each action on each input family, plus the family weights.

    `scores[a, f]` is the mean score of action a on family f. `counts[a, f]`,
    when given, is how many examples that mean is over; it is required for
    `margin_null` and ignored otherwise.
    """

    def __init__(
        self,
        scores: np.ndarray,
        actions: Sequence[str],
        families: Sequence[str],
        weights: Optional[Sequence[float]] = None,
        counts: Optional[np.ndarray] = None,
        per_example: Optional[Dict[Tuple[int, int], np.ndarray]] = None,
    ) -> None:
        scores = np.asarray(scores, dtype=float)
        if scores.ndim != 2:
            raise ValueError(f"scores must be 2-D [actions, families], got {scores.shape}")
        if len(actions) != scores.shape[0] or len(families) != scores.shape[1]:
            raise ValueError(
                f"scores {scores.shape} does not match {len(actions)} actions "
                f"x {len(families)} families"
            )
        if weights is None:
            weights = np.full(scores.shape[1], 1.0 / scores.shape[1])
        weights = np.asarray(weights, dtype=float)
        if weights.shape != (scores.shape[1],):
            raise ValueError("weights must have one entry per family")
        if not np.isclose(weights.sum(), 1.0):
            raise ValueError(f"family weights must sum to 1, got {weights.sum():.6f}")
        if np.any(weights < 0):
            raise ValueError("family weights must be non-negative")

        self.scores = scores
        self.actions = tuple(actions)
        self.families = tuple(families)
        self.weights = weights
        self.counts = None if counts is None else np.asarray(counts, dtype=float)
        self.per_example = per_example

    # ---- the two readings -------------------------------------------------

    def mean_scores(self) -> np.ndarray:
        """Weighted mean score of each action over families. [A]"""
        return self.scores @ self.weights

    def reference_levels(self) -> ReferenceLevels:
        v_star = float(self.weights @ self.scores.max(axis=0))
        means = self.mean_scores()
        i_const = int(means.argmax())
        return ReferenceLevels(
            v_star=v_star,
            v_const=float(means[i_const]),
            margin=v_star - float(means[i_const]),
            best_constant=self.actions[i_const],
            best_per_family={
                f: self.actions[int(self.scores[:, j].argmax())]
                for j, f in enumerate(self.families)
            },
        )

    def decompose(self) -> Decomposition:
        mu = float(self.weights @ self.scores.mean(axis=0))
        main_action = self.mean_scores() - mu
        main_family = self.scores.mean(axis=0) - mu
        interaction = self.scores - mu - main_action[:, None] - main_family[None, :]
        return Decomposition(
            mu=mu,
            main_action=main_action,
            main_family=main_family,
            interaction=interaction,
            var_action=float((main_action ** 2).mean()),
            var_interaction=float((self.weights[None, :] * interaction ** 2).sum(axis=1).mean()),
        )

    # ---- how much of this is noise ---------------------------------------

    def margin_null(self, n_resamples: int = 2000, seed: int = 0) -> MarginNull:
        """Margin under the null of no interaction, by parametric resampling.

        The null keeps each action's mean level and each family's difficulty
        but removes any action-by-family interaction, then redraws cell means
        with the sampling noise implied by `counts`. Requires `counts`, and
        either `per_example` scores or an assumption that cell scores are
        bounded in [0, 1] (binomial noise), which is the usual case for
        accuracy- and rubric-style metrics.
        """
        if self.counts is None:
            raise ValueError(
                "margin_null needs counts: how many examples each cell mean is over"
            )
        rng = np.random.default_rng(seed)
        dec = self.decompose()
        # null table: main effects only, interaction removed
        null_scores = dec.mu + dec.main_action[:, None] + dec.main_family[None, :]
        null_scores = np.clip(null_scores, 0.0, 1.0)

        if self.per_example is not None:
            sd = np.zeros_like(self.scores)
            for (a, f), vals in self.per_example.items():
                sd[a, f] = np.std(vals, ddof=1) if len(vals) > 1 else 0.0
            se = np.divide(sd, np.sqrt(np.maximum(self.counts, 1)))
        else:
            se = np.sqrt(null_scores * (1 - null_scores) / np.maximum(self.counts, 1))

        margins = np.empty(n_resamples)
        for b in range(n_resamples):
            draw = null_scores + rng.normal(0.0, np.maximum(se, 1e-12))
            v_star = float(self.weights @ draw.max(axis=0))
            v_const = float((draw @ self.weights).max())
            margins[b] = v_star - v_const
        return MarginNull(
            observed=self.reference_levels().margin,
            null_margins=margins,
            n_resamples=n_resamples,
        )

    # ---- putting it together ---------------------------------------------

    def report(
        self,
        auroc: Optional[float] = None,
        n_resamples: int = 2000,
        seed: int = 0,
    ) -> str:
        """Detectability next to actionability, with the null for comparison."""
        ref = self.reference_levels()
        dec = self.decompose()
        lines = [str(ref), f"beta = {dec.beta:.3f} (share of action variance that is conditional)"]

        null: Optional[MarginNull] = None
        if self.counts is not None:
            null = self.margin_null(n_resamples=n_resamples, seed=seed)
            lines.append(str(null))

        if ref.margin <= 0:
            claim = "no decision rule over these families beats one fixed action"
        elif null is not None and null.p_value > 0.05:
            claim = (
                "margin is within what noise alone produces -- not evidence "
                "that conditioning helps"
            )
        elif dec.beta < 0.1:
            claim = "mostly a level shift; conditioning adds little"
        else:
            claim = "conditioning is worth something beyond any fixed action"
        lines.append(f"verdict: {claim}")

        if auroc is not None:
            lines.append(
                f"detectable: AUROC = {auroc:.3f}   |   actionable: margin = {ref.margin:.4f}"
            )
            if auroc > 0.75 and ref.margin <= 1e-9:
                lines.append(
                    "  -> detectable but not actionable: the feature is there, "
                    "acting on it changes nothing at this granularity"
                )
        lines.append(
            f"granularity: {len(self.families)} famil"
            + ("y" if len(self.families) == 1 else "ies")
            + " -- a coarser split can only lower the margin"
        )
        return "\n".join(lines)


def sweep_table_from_records(
    records: Sequence[Any],
    action_of: Callable[[Any], str],
    family_of: Callable[[Any], str],
    score_of: Callable[[Any], float],
    weights: Optional[Dict[str, float]] = None,
    keep_per_example: bool = True,
) -> SweepTable:
    """Build a table from flat per-example records.

    By default family weights come from how often each family occurs in the
    records, which is right when the records are a sample of the deployment
    mix and wrong when families were sampled deliberately (a balanced probe
    set, say) -- pass `weights` explicitly in that case.
    """
    buckets: Dict[Tuple[str, str], list] = {}
    for r in records:
        buckets.setdefault((action_of(r), family_of(r)), []).append(float(score_of(r)))
    actions = sorted({a for a, _ in buckets})
    families = sorted({f for _, f in buckets})
    missing = [
        (a, f) for a in actions for f in families if (a, f) not in buckets
    ]
    if missing:
        raise ValueError(
            f"every action needs a score on every family; missing {missing[:5]}"
            + (" ..." if len(missing) > 5 else "")
        )

    scores = np.zeros((len(actions), len(families)))
    counts = np.zeros((len(actions), len(families)))
    per_example: Dict[Tuple[int, int], np.ndarray] = {}
    for i, a in enumerate(actions):
        for j, f in enumerate(families):
            vals = np.asarray(buckets[(a, f)], dtype=float)
            scores[i, j] = vals.mean()
            counts[i, j] = len(vals)
            if keep_per_example:
                per_example[(i, j)] = vals

    if weights is None:
        # family share of the records, taken from any one action's counts
        share = counts[0] / counts[0].sum()
        w = share
    else:
        w = np.array([weights[f] for f in families], dtype=float)
        w = w / w.sum()
    return SweepTable(
        scores=scores,
        actions=actions,
        families=families,
        weights=w,
        counts=counts,
        per_example=per_example if keep_per_example else None,
    )


# --------------------------------------------------------------------------
# Instance-level ceiling
# --------------------------------------------------------------------------
#
# `margin` answers "what is conditioning on the declared families worth". It
# cannot distinguish two very different situations that both give zero:
#
#   (a) one action really is best on every input, or
#   (b) the best action varies per input, but the declared families do not
#       separate those inputs -- the families are too coarse to see it.
#
# Telling these apart needs the score of every action on the *same* example,
# which a sweep already produces but an aggregated table throws away.


@dataclass(frozen=True)
class Ceilings:
    """Three reference levels at different observational resolutions.

    v_const      best single action, knowing nothing about the input
    v_family     best action per declared family
    v_instance   best action per example -- an upper bound, NOT a target

    `v_instance` is what an observer who already knew the outcome would get.
    No rule predicting from features can reach it, and with a noisy metric it
    is also biased upward, because picking the per-example maximum picks up
    measurement noise. It is useful only as a ceiling: the gap between
    `v_family` and `v_instance` is how much a *finer* observation could still
    be worth, which is the question `margin` alone cannot answer.
    """

    v_const: float
    v_family: float
    v_instance: float
    best_constant: str

    @property
    def family_margin(self) -> float:
        """Worth of conditioning on the declared families. Attainable."""
        return self.v_family - self.v_const

    @property
    def resolution_gap(self) -> float:
        """Worth that a finer observation could still unlock. Upper bound."""
        return self.v_instance - self.v_family

    def __str__(self) -> str:
        return (
            f"v_const    = {self.v_const:.4f}  (always {self.best_constant})\n"
            f"v_family   = {self.v_family:.4f}  (+{self.family_margin:.4f} from the "
            f"declared families -- attainable)\n"
            f"v_instance = {self.v_instance:.4f}  (+{self.resolution_gap:.4f} from a "
            f"finer observation -- upper bound, not a target)"
        )


class PairedSweep:
    """A sweep that kept which example each score belongs to.

    `scores[a, n]` is action a's score on example n; `family[n]` names the
    family of example n. Every action must have been measured on every example.
    """

    def __init__(
        self,
        scores: np.ndarray,
        actions: Sequence[str],
        example_families: Sequence[str],
        families: Optional[Sequence[str]] = None,
        weights: Optional[Dict[str, float]] = None,
    ) -> None:
        scores = np.asarray(scores, dtype=float)
        if scores.ndim != 2:
            raise ValueError("scores must be 2-D [actions, examples]")
        if len(actions) != scores.shape[0]:
            raise ValueError("one row per action")
        if len(example_families) != scores.shape[1]:
            raise ValueError("one family label per example")
        self.scores = scores
        self.actions = tuple(actions)
        self.example_families = np.asarray(example_families)
        self.families = tuple(families) if families else tuple(sorted(set(example_families)))
        self._weights = weights

    def table(self) -> SweepTable:
        """Aggregate to the (action, family) table."""
        cols, counts = [], []
        for f in self.families:
            m = self.example_families == f
            cols.append(self.scores[:, m].mean(axis=1))
            counts.append(np.full(len(self.actions), float(m.sum())))
        scores = np.stack(cols, axis=1)
        counts_arr = np.stack(counts, axis=1)
        if self._weights is None:
            n = counts_arr[0]
            w = n / n.sum()
        else:
            w = np.array([self._weights[f] for f in self.families], dtype=float)
            w = w / w.sum()
        per_example = {
            (i, j): self.scores[i, self.example_families == f]
            for i in range(len(self.actions))
            for j, f in enumerate(self.families)
        }
        return SweepTable(scores, self.actions, self.families, weights=w,
                          counts=counts_arr, per_example=per_example)

    def ceilings(self) -> Ceilings:
        t = self.table()
        ref = t.reference_levels()
        # per-example maximum, averaged with the same family weights as the table
        best_per_example = self.scores.max(axis=0)
        v_inst = 0.0
        for j, f in enumerate(self.families):
            m = self.example_families == f
            v_inst += float(t.weights[j]) * float(best_per_example[m].mean())
        return Ceilings(
            v_const=ref.v_const,
            v_family=ref.v_star,
            v_instance=v_inst,
            best_constant=ref.best_constant,
        )

    def diagnosis(self, material: float = 0.01) -> str:
        """Which situation a zero family margin is: nothing to gain, or too coarse.

        `material` is the smallest gap worth calling a gap, on the score scale.
        An absolute floor is needed because a vanishing resolution gap still
        beats a zero family margin by any relative test -- a handful of examples
        preferring another action would otherwise be reported as evidence that
        the families are too coarse. The default of 0.01 suits scores in [0, 1];
        raise it for a noisy metric, since the instance ceiling is biased upward.
        """
        c = self.ceilings()
        lines = [str(c)]
        if c.family_margin > material:
            lines.append("verdict: the declared families are worth conditioning on")
            if c.resolution_gap > material:
                lines.append(
                    f"  (and a finer observation could be worth up to "
                    f"{c.resolution_gap:.4f} more)"
                )
        elif c.resolution_gap <= material:
            lines.append(
                f"verdict: nothing to offer here -- no action beats the best "
                f"constant by more than {material:g} at any resolution, whether "
                "per family or per example"
            )
        else:
            lines.append(
                "verdict: one action is best on every declared family, yet the "
                "best action does vary per example -- the families are too coarse "
                "to see it. A zero margin here is about resolution, not about "
                "there being nothing to condition on."
            )
        return "\n".join(lines)


def paired_sweep_from_records(
    records: Sequence[Any],
    action_of: Callable[[Any], str],
    family_of: Callable[[Any], str],
    example_of: Callable[[Any], Any],
    score_of: Callable[[Any], float],
    weights: Optional[Dict[str, float]] = None,
) -> PairedSweep:
    """Build a paired sweep from flat records that identify their example."""
    by_action: Dict[str, Dict[Any, float]] = {}
    fam_of_ex: Dict[Any, str] = {}
    for r in records:
        a, ex = action_of(r), example_of(r)
        by_action.setdefault(a, {})[ex] = float(score_of(r))
        f = family_of(r)
        if fam_of_ex.setdefault(ex, f) != f:
            raise ValueError(f"example {ex!r} appears under two families")
    actions = sorted(by_action)
    examples = sorted(set.intersection(*(set(d) for d in by_action.values())), key=repr)
    dropped = len(fam_of_ex) - len(examples)
    if dropped:
        raise ValueError(
            f"{dropped} example(s) are missing a score for some action; "
            "instance-level ceilings need every action measured on every example"
        )
    scores = np.array([[by_action[a][ex] for ex in examples] for a in actions])
    return PairedSweep(
        scores=scores,
        actions=actions,
        example_families=[fam_of_ex[ex] for ex in examples],
        weights=weights,
    )
