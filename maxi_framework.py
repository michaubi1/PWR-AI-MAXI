"""
MAXI — Multi-Agent Mechanistic Interpretability Framework.

Domain-agnostic core framework for mechanistic analysis of multi-agent LLM systems
modeled as directed graphs (DAGs, conditional routers, and bounded critic loops).

Core capabilities:
  1. Generic MI state (`MIState`), multi-layer/component `HookSpec`, and general
     causal `InterventionSpec` (steering, ablation, orthogonal projection removal,
     cross-node activation patching, feature clamping).
  2. Pluggable feature analyzers (`LinearSAE`, `LinearProbe`, `DifferenceInMeansProbe`)
     operating on collected residual/component activations.
  3. Model backends (`MockModelBackend` for zero-GPU prototyping and
     `HuggingFaceHookBackend` for PyTorch/Transformers models).
  4. Flexible multi-agent graph engine (`MIGraph`) supporting linear chains,
     skip connections, conditional routing, fan-out/fan-in, and bounded loops.
  5. Experiment & analysis utilities (`FeatureFlowAnalyzer`, `CausalExperiment`,
     `alpha_sweep`, `node_localization_sweep`, and JSON export for the MAXI HTML workbench).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Literal,
    Optional,
    Protocol,
    Sequence,
    Tuple,
)
import json
import math


# ============================================================================
# 1. Core Mechanistic Interpretability Primitives
# ============================================================================

ComponentName = Literal["resid_post", "resid_pre", "attn_out", "mlp_out"]
TokenPosition = Literal["last_prompt", "mean_prompt", "last_generated"]
InterventionOp = Literal["add", "ablate", "project_out", "patch_from", "clamp"]
TokenScope = Literal["prefill_last", "all_steps"]


@dataclass(frozen=True)
class HookSpec:
    """Declarative specification of where to extract activations in a graph node."""
    layer: int
    component: ComponentName = "resid_post"
    token_position: TokenPosition = "last_prompt"
    name: Optional[str] = None

    @property
    def key(self) -> str:
        return self.name or f"L{self.layer}.{self.component}"


@dataclass
class InterventionSpec:
    """
    Causal intervention injected into a target agent node during execution.

    Supported operations (`op`):
      - "add"         : v' = v + alpha * direction
      - "ablate"      : v' = (1 - alpha) * v  (full zero-ablation when alpha=1.0)
      - "project_out" : v' = v - alpha * (<v, d> / ||d||^2) * d
      - "patch_from"  : v' = (1 - alpha) * v + alpha * v_source
                        (reads v_source from `source_node` in current or reference trace)
      - "clamp"       : sets projection along unit(direction) to `alpha`
    """
    target_node: str
    layer: int
    op: InterventionOp = "add"
    component: ComponentName = "resid_post"
    direction: Optional[List[float]] = None
    alpha: float = 1.0
    source_node: Optional[str] = None
    source_layer: Optional[int] = None
    source_component: ComponentName = "resid_post"
    token_scope: TokenScope = "prefill_last"
    label: str = ""

    def describe(self) -> str:
        if self.label:
            return self.label
        if self.op == "patch_from":
            src = self.source_node or "ref"
            return f"patch({src}→{self.target_node}, α={self.alpha:.2f})"
        return f"{self.op}(L{self.layer}.{self.component}, α={self.alpha:.2f})"

    def apply_to_vector(
        self,
        vector: Sequence[float],
        source_vector: Optional[Sequence[float]] = None,
    ) -> List[float]:
        """Pure-Python vector math shared by mock backends and offline analysis."""
        v = list(vector)

        if self.op == "add":
            if self.direction is None:
                raise ValueError("InterventionSpec(op='add') requires `direction`.")
            return [x + self.alpha * d for x, d in zip(v, self.direction)]

        if self.op == "ablate":
            scale = 1.0 - self.alpha
            return [x * scale for x in v]

        if self.op == "project_out":
            if self.direction is None:
                raise ValueError("InterventionSpec(op='project_out') requires `direction`.")
            norm_sq = sum(d * d for d in self.direction)
            if norm_sq < 1e-12:
                return v
            dot = sum(x * d for x, d in zip(v, self.direction))
            coeff = self.alpha * (dot / norm_sq)
            return [x - coeff * d for x, d in zip(v, self.direction)]

        if self.op == "patch_from":
            if source_vector is None:
                raise ValueError(
                    f"InterventionSpec(op='patch_from') on '{self.target_node}' "
                    f"could not resolve source activation from '{self.source_node}'."
                )
            return [
                (1.0 - self.alpha) * x + self.alpha * s
                for x, s in zip(v, source_vector)
            ]

        if self.op == "clamp":
            if self.direction is None:
                raise ValueError("InterventionSpec(op='clamp') requires `direction`.")
            norm = math.sqrt(sum(d * d for d in self.direction))
            if norm < 1e-12:
                return v
            unit = [d / norm for d in self.direction]
            current_proj = sum(x * u for x, u in zip(v, unit))
            delta = self.alpha - current_proj
            return [x + delta * u for x, u in zip(v, unit)]

        raise ValueError(f"Unsupported intervention op: {self.op}")


@dataclass
class ActivationRecord:
    """Captured activation tensor (vector) and derived features for a node execution."""
    node_name: str
    layer: int
    component: str
    residual_vector: List[float]
    features: Dict[str, float] = field(default_factory=dict)
    step_index: int = 0
    hook_key: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.hook_key:
            self.hook_key = f"L{self.layer}.{self.component}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_name": self.node_name,
            "step_index": self.step_index,
            "layer": self.layer,
            "component": self.component,
            "hook_key": self.hook_key,
            "residual_vector": [round(x, 4) for x in self.residual_vector],
            "features": {k: round(v, 4) for k, v in self.features.items()},
            "metadata": self.metadata,
        }


class ActivationStore:
    """
    Structured activation cache supporting multi-layer, multi-component,
    and multi-step (looping) agent trajectories.
    """
    def __init__(self, records: Optional[List[ActivationRecord]] = None) -> None:
        self._records: List[ActivationRecord] = list(records or [])

    def add(self, record: ActivationRecord) -> None:
        self._records.append(record)

    def extend(self, records: Iterable[ActivationRecord]) -> None:
        self._records.extend(records)

    @property
    def records(self) -> List[ActivationRecord]:
        return list(self._records)

    def all_for_node(self, node_name: str) -> List[ActivationRecord]:
        return [r for r in self._records if r.node_name == node_name]

    def get(
        self,
        node_name: str,
        layer: Optional[int] = None,
        component: Optional[str] = None,
    ) -> Optional[ActivationRecord]:
        """Returns the latest matching ActivationRecord for a node."""
        matches = [
            r for r in self._records
            if r.node_name == node_name
            and (layer is None or r.layer == layer)
            and (component is None or r.component == component)
        ]
        return matches[-1] if matches else None

    def feature_value(
        self,
        node_name: str,
        feature_name: str,
        layer: Optional[int] = None,
        component: Optional[str] = None,
        default: float = 0.0,
    ) -> float:
        rec = self.get(node_name, layer=layer, component=component)
        if rec is None:
            return default
        return rec.features.get(feature_name, default)

    def copy(self) -> ActivationStore:
        return ActivationStore(list(self._records))

    def to_dict(self) -> Dict[str, List[Dict[str, Any]]]:
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for rec in self._records:
            grouped.setdefault(rec.node_name, []).append(rec.to_dict())
        return grouped


@dataclass
class StepRecord:
    """Audit record for one node execution inside `MIGraph`."""
    step_index: int
    node_name: str
    role: str
    output_key: Optional[str]
    output_text: str
    hooks_captured: List[str] = field(default_factory=list)
    interventions_applied: List[str] = field(default_factory=list)
    routed_to: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_index": self.step_index,
            "node_name": self.node_name,
            "role": self.role,
            "output_key": self.output_key,
            "output_text": self.output_text,
            "hooks_captured": self.hooks_captured,
            "interventions_applied": self.interventions_applied,
            "routed_to": self.routed_to,
        }


@dataclass
class MIState:
    """
    Domain-agnostic runtime state flowing through `MIGraph`.
    Separates arbitrary application payload (`data`, `messages`) from
    mechanistic instrumentation (`activations`, `metrics`, `trace`).
    """
    data: Dict[str, Any] = field(default_factory=dict)
    messages: List[Dict[str, str]] = field(default_factory=list)
    activations: ActivationStore = field(default_factory=ActivationStore)
    metrics: Dict[str, float] = field(default_factory=dict)
    trace: List[StepRecord] = field(default_factory=list)

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self.data[key] = value

    def copy(self) -> MIState:
        return MIState(
            data=dict(self.data),
            messages=[dict(m) for m in self.messages],
            activations=self.activations.copy(),
            metrics=dict(self.metrics),
            trace=list(self.trace),
        )


# ============================================================================
# 2. Pluggable Feature Analyzers (SAE, Linear Probes, Difference-in-Means)
# ============================================================================

class FeatureAnalyzer(Protocol):
    """Maps a raw residual/component vector to interpretable scalar features."""
    def encode(self, vector: Sequence[float]) -> Dict[str, float]:
        ...


class LinearSAE:
    """
    Lightweight Sparse Autoencoder abstraction (ReLU + optional Top-K sparsity).
    In production, wrap a trained PyTorch `nn.Module` implementing `encode`.
    """
    def __init__(
        self,
        feature_directions: Dict[str, List[float]],
        biases: Optional[Dict[str, float]] = None,
        top_k: Optional[int] = None,
    ) -> None:
        self.feature_directions = feature_directions
        self.biases = biases or {}
        self.top_k = top_k

    def encode(self, vector: Sequence[float]) -> Dict[str, float]:
        raw: Dict[str, float] = {}
        for name, direction in self.feature_directions.items():
            dot = sum(a * b for a, b in zip(vector, direction)) + self.biases.get(name, 0.0)
            raw[name] = max(0.0, dot)

        if self.top_k is not None and self.top_k < len(raw):
            top_keys = set(
                k for k, _ in sorted(raw.items(), key=lambda kv: kv[1], reverse=True)[: self.top_k]
            )
            raw = {k: (v if k in top_keys else 0.0) for k, v in raw.items()}

        return {k: round(v, 4) for k, v in raw.items()}

    def direction(self, feature_name: str) -> List[float]:
        return list(self.feature_directions[feature_name])


class LinearProbe:
    """Logistic linear probe mapping activations to calibrated [0, 1] concept scores."""
    def __init__(
        self,
        weights: Dict[str, List[float]],
        biases: Optional[Dict[str, float]] = None,
    ) -> None:
        self.weights = weights
        self.biases = biases or {}

    def encode(self, vector: Sequence[float]) -> Dict[str, float]:
        scores: Dict[str, float] = {}
        for name, w in self.weights.items():
            logit = sum(a * b for a, b in zip(vector, w)) + self.biases.get(name, 0.0)
            logit = max(-30.0, min(30.0, logit))
            scores[name] = round(1.0 / (1.0 + math.exp(-logit)), 4)
        return scores


class DifferenceInMeansProbe:
    """
    Learns concept directions directly from contrast pairs of collected activations
    (e.g. answerable vs unanswerable, truthful vs sycophantic, clean vs injected).
    """
    def __init__(self) -> None:
        self.directions: Dict[str, List[float]] = {}
        self.midpoints: Dict[str, List[float]] = {}

    def fit(
        self,
        concept_name: str,
        positive_vectors: Sequence[Sequence[float]],
        negative_vectors: Sequence[Sequence[float]],
    ) -> List[float]:
        if not positive_vectors or not negative_vectors:
            raise ValueError("Both positive_vectors and negative_vectors must be non-empty.")
        dim = len(positive_vectors[0])
        mean_pos = [
            sum(v[i] for v in positive_vectors) / len(positive_vectors) for i in range(dim)
        ]
        mean_neg = [
            sum(v[i] for v in negative_vectors) / len(negative_vectors) for i in range(dim)
        ]
        diff = [p - n for p, n in zip(mean_pos, mean_neg)]
        norm = math.sqrt(sum(x * x for x in diff)) or 1.0
        unit = [x / norm for x in diff]
        self.directions[concept_name] = unit
        self.midpoints[concept_name] = [(p + n) / 2.0 for p, n in zip(mean_pos, mean_neg)]
        return unit

    def encode(self, vector: Sequence[float]) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for name, d in self.directions.items():
            mid = self.midpoints[name]
            centered = [x - m for x, m in zip(vector, mid)]
            out[name] = round(sum(c * di for c, di in zip(centered, d)), 4)
        return out


class CompositeAnalyzer:
    """Combines multiple analyzers (e.g. an SAE + linear probes) into one feature dict."""
    def __init__(self, analyzers: Sequence[FeatureAnalyzer]) -> None:
        self.analyzers = list(analyzers)

    def encode(self, vector: Sequence[float]) -> Dict[str, float]:
        merged: Dict[str, float] = {}
        for analyzer in self.analyzers:
            merged.update(analyzer.encode(vector))
        return merged


# ============================================================================
# 3. Model Backends (Protocol, Configurable Mock, HuggingFace PyTorch Hooks)
# ============================================================================

class ModelBackend(Protocol):
    def generate_with_hooks(
        self,
        node_name: str,
        prompt: str,
        hooks: Sequence[HookSpec],
        interventions: Sequence[InterventionSpec],
        state: MIState,
        reference_activations: Optional[ActivationStore] = None,
    ) -> Tuple[str, List[ActivationRecord]]:
        ...


@dataclass
class MockNodeProfile:
    """
    Scenario-supplied behavioral and representational profile for one mock agent node.
    Keeps `MockModelBackend` 100% generic across arbitrary multi-agent scenarios.
    """
    base_vector: List[float]
    response_fn: Callable[[str, Dict[str, float], MIState], str]
    layer_vectors: Dict[int, List[float]] = field(default_factory=dict)
    dynamic_vector_fn: Optional[Callable[[MIState, int], List[float]]] = None

    def vector_for(self, state: MIState, layer: int) -> List[float]:
        if self.dynamic_vector_fn is not None:
            return list(self.dynamic_vector_fn(state, layer))
        if layer in self.layer_vectors:
            return list(self.layer_vectors[layer])
        return list(self.base_vector)


def _resolve_patch_source(
    intervention: InterventionSpec,
    state: MIState,
    reference_activations: Optional[ActivationStore],
) -> Optional[List[float]]:
    if not intervention.source_node:
        return None
    # Prefer current run's activations (cross-node patching within same DAG run),
    # falling back to reference_activations (cross-run patching, e.g. clean -> corrupted).
    rec = state.activations.get(
        intervention.source_node,
        layer=intervention.source_layer,
        component=intervention.source_component,
    )
    if rec is None and reference_activations is not None:
        rec = reference_activations.get(
            intervention.source_node,
            layer=intervention.source_layer,
            component=intervention.source_component,
        )
    return list(rec.residual_vector) if rec is not None else None


class MockModelBackend:
    """
    Zero-GPU, domain-agnostic mock backend driven entirely by `MockNodeProfile`s
    and any `FeatureAnalyzer` (e.g. `LinearSAE`, `LinearProbe`).
    """
    def __init__(
        self,
        analyzer: FeatureAnalyzer,
        node_profiles: Dict[str, MockNodeProfile],
        default_dim: int = 3,
    ) -> None:
        self.analyzer = analyzer
        self.node_profiles = node_profiles
        self.default_dim = default_dim

    def generate_with_hooks(
        self,
        node_name: str,
        prompt: str,
        hooks: Sequence[HookSpec],
        interventions: Sequence[InterventionSpec],
        state: MIState,
        reference_activations: Optional[ActivationStore] = None,
    ) -> Tuple[str, List[ActivationRecord]]:
        profile = self.node_profiles.get(node_name)
        node_interventions = [iv for iv in interventions if iv.target_node == node_name]

        # Determine all layers involved (hooks + interventions)
        active_hooks = list(hooks)
        target_layers = sorted(
            set([h.layer for h in active_hooks] + [iv.layer for iv in node_interventions])
        )
        if not target_layers:
            target_layers = [0]

        vectors_by_key: Dict[Tuple[int, str], List[float]] = {}
        for layer in target_layers:
            base = (
                profile.vector_for(state, layer)
                if profile is not None
                else [0.0] * self.default_dim
            )
            vectors_by_key[(layer, "resid_post")] = list(base)

        # Apply interventions in order
        for iv in node_interventions:
            key = (iv.layer, iv.component)
            if key not in vectors_by_key:
                base = (
                    profile.vector_for(state, iv.layer)
                    if profile is not None
                    else [0.0] * self.default_dim
                )
                vectors_by_key[key] = list(base)
            src_vec = (
                _resolve_patch_source(iv, state, reference_activations)
                if iv.op == "patch_from"
                else None
            )
            vectors_by_key[key] = iv.apply_to_vector(vectors_by_key[key], src_vec)

        # Collect hooked activation records
        records: List[ActivationRecord] = []
        primary_features: Dict[str, float] = {}
        for hook in active_hooks:
            key = (hook.layer, hook.component)
            if key not in vectors_by_key:
                base = (
                    profile.vector_for(state, hook.layer)
                    if profile is not None
                    else [0.0] * self.default_dim
                )
                vectors_by_key[key] = list(base)
            vec = vectors_by_key[key]
            feats = self.analyzer.encode(vec)
            primary_features = feats
            records.append(
                ActivationRecord(
                    node_name=node_name,
                    layer=hook.layer,
                    component=hook.component,
                    residual_vector=vec,
                    features=feats,
                    hook_key=hook.key,
                )
            )

        # If no hook was registered, still compute features on the last intervened/base vector
        if not primary_features:
            last_vec = next(reversed(vectors_by_key.values()))
            primary_features = self.analyzer.encode(last_vec)

        text = (
            profile.response_fn(prompt, primary_features, state)
            if profile is not None
            else ""
        )
        return text, records


class HuggingFaceHookBackend:
    """
    Production PyTorch/HuggingFace backend using `register_forward_hook` /
    `register_forward_pre_hook`.

    Fixes common pitfalls of naive single-hook prototypes:
      - Supports multiple simultaneous hooks AND interventions on DIFFERENT layers.
      - Supports component routing (`resid_post`, `resid_pre`, `attn_out`, `mlp_out`).
      - Distinguishes `prefill_last` vs `all_steps` during autoregressive generation.
      - Auto-detects transformer block containers (Llama/Gemma/Qwen/Mistral, GPT-2, GPT-NeoX).
    """
    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        analyzer: Optional[FeatureAnalyzer] = None,
        layer_accessor: Optional[Callable[[Any, int], Any]] = None,
        generation_kwargs: Optional[Dict[str, Any]] = None,
        use_chat_template: bool = True,
        system_prompts: Optional[Dict[str, str]] = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.analyzer = analyzer
        self.layer_accessor = layer_accessor
        self.use_chat_template = use_chat_template
        self.system_prompts = system_prompts or {}
        self.generation_kwargs = generation_kwargs or {
            "max_new_tokens": 128,
            "do_sample": False,
        }

    def _format_prompt(self, node_name: str, prompt: Any) -> str:
        """Applies the model's chat template for Instruct models when available."""
        if not self.use_chat_template or not hasattr(self.tokenizer, "apply_chat_template"):
            return str(prompt)
        if isinstance(prompt, list):
            messages = prompt
        else:
            messages = []
            sys_msg = self.system_prompts.get(node_name)
            if sys_msg:
                messages.append({"role": "system", "content": sys_msg})
            messages.append({"role": "user", "content": str(prompt)})
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            return str(prompt)

    def _get_layer_module(self, layer_idx: int) -> Any:
        if self.layer_accessor is not None:
            return self.layer_accessor(self.model, layer_idx)
        # Llama, Gemma, Qwen, Mistral
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return self.model.model.layers[layer_idx]
        # GPT-2, GPT-J
        if hasattr(self.model, "transformer") and hasattr(self.model.transformer, "h"):
            return self.model.transformer.h[layer_idx]
        # GPT-NeoX / Pythia
        if hasattr(self.model, "gpt_neox") and hasattr(self.model.gpt_neox, "layers"):
            return self.model.gpt_neox.layers[layer_idx]
        raise AttributeError(
            "Could not auto-detect transformer layers. Provide a custom `layer_accessor`."
        )

    def _get_component_module(self, layer_idx: int, component: str) -> Tuple[Any, bool]:
        """Returns `(module, use_pre_hook)`."""
        layer_mod = self._get_layer_module(layer_idx)
        if component == "resid_post":
            return layer_mod, False
        if component == "resid_pre":
            return layer_mod, True
        if component == "attn_out":
            for attr in ("self_attn", "attn", "attention"):
                if hasattr(layer_mod, attr):
                    return getattr(layer_mod, attr), False
        if component == "mlp_out":
            for attr in ("mlp", "feed_forward", "ffn"):
                if hasattr(layer_mod, attr):
                    return getattr(layer_mod, attr), False
        raise AttributeError(
            f"Layer {layer_idx} does not expose component '{component}'."
        )

    def generate_with_hooks(
        self,
        node_name: str,
        prompt: str,
        hooks: Sequence[HookSpec],
        interventions: Sequence[InterventionSpec],
        state: MIState,
        reference_activations: Optional[ActivationStore] = None,
    ) -> Tuple[str, List[ActivationRecord]]:
        import torch  # Local import keeps zero-GPU mock mode PyTorch-free

        node_interventions = [iv for iv in interventions if iv.target_node == node_name]
        captured: Dict[str, List[float]] = {}
        handles = []

        # Group hooks and interventions by (layer, component)
        sites: Dict[Tuple[int, str], Dict[str, Any]] = {}
        for h in hooks:
            sites.setdefault((h.layer, h.component), {"hooks": [], "ivs": []})["hooks"].append(h)
        for iv in node_interventions:
            sites.setdefault((iv.layer, iv.component), {"hooks": [], "ivs": []})["ivs"].append(iv)

        def _apply_tensor_intervention(hidden: Any, iv: InterventionSpec) -> Any:
            target = hidden[:, -1, :]
            if iv.op == "add" and iv.direction is not None:
                d = torch.tensor(iv.direction, device=hidden.device, dtype=hidden.dtype)
                target = target + iv.alpha * d
            elif iv.op == "ablate":
                target = target * (1.0 - iv.alpha)
            elif iv.op == "project_out" and iv.direction is not None:
                d = torch.tensor(iv.direction, device=hidden.device, dtype=hidden.dtype)
                denom = torch.dot(d, d).clamp_min(1e-12)
                proj = (target @ d) / denom
                target = target - iv.alpha * proj.unsqueeze(-1) * d
            elif iv.op == "patch_from":
                src_vec = _resolve_patch_source(iv, state, reference_activations)
                if src_vec is not None:
                    s = torch.tensor(src_vec, device=hidden.device, dtype=hidden.dtype)
                    target = (1.0 - iv.alpha) * target + iv.alpha * s
            elif iv.op == "clamp" and iv.direction is not None:
                d = torch.tensor(iv.direction, device=hidden.device, dtype=hidden.dtype)
                u = d / d.norm().clamp_min(1e-12)
                proj = target @ u
                target = target + (iv.alpha - proj).unsqueeze(-1) * u
            hidden = hidden.clone()
            hidden[:, -1, :] = target
            return hidden

        for (layer_idx, comp), spec in sites.items():
            module, is_pre = self._get_component_module(layer_idx, comp)
            site_hooks: List[HookSpec] = spec["hooks"]
            site_ivs: List[InterventionSpec] = spec["ivs"]
            call_counter = {"n": 0}

            def _process_hidden(
                hidden: Any,
                _hooks: List[HookSpec] = site_hooks,
                _ivs: List[InterventionSpec] = site_ivs,
                _ctr: Dict[str, int] = call_counter,
            ) -> Any:
                step = _ctr["n"]
                _ctr["n"] += 1

                for iv in _ivs:
                    if iv.token_scope == "all_steps" or step == 0:
                        hidden = _apply_tensor_intervention(hidden, iv)

                for h in _hooks:
                    if h.token_position == "last_prompt" and step == 0:
                        captured[h.key] = hidden[0, -1, :].detach().float().cpu().tolist()
                    elif h.token_position == "mean_prompt" and step == 0:
                        captured[h.key] = hidden[0].mean(dim=0).detach().float().cpu().tolist()
                    elif h.token_position == "last_generated":
                        captured[h.key] = hidden[0, -1, :].detach().float().cpu().tolist()

                return hidden

            if is_pre:
                def _pre_hook(_mod: Any, inputs: Any, _fn: Any = _process_hidden) -> Any:
                    h_in = inputs[0]
                    h_out = _fn(h_in)
                    return (h_out, *inputs[1:])

                handles.append(module.register_forward_pre_hook(_pre_hook))
            else:
                def _fwd_hook(_mod: Any, _inp: Any, output: Any, _fn: Any = _process_hidden) -> Any:
                    h_in = output[0] if isinstance(output, tuple) else output
                    h_out = _fn(h_in)
                    return (h_out, *output[1:]) if isinstance(output, tuple) else h_out

                handles.append(module.register_forward_hook(_fwd_hook))

        try:
            formatted = self._format_prompt(node_name, prompt)
            inputs = self.tokenizer(formatted, return_tensors="pt").to(self.model.device)
            gen_kwargs = dict(self.generation_kwargs)
            if "pad_token_id" not in gen_kwargs and self.tokenizer.eos_token_id is not None:
                gen_kwargs["pad_token_id"] = self.tokenizer.eos_token_id
            with torch.no_grad():
                out_ids = self.model.generate(**inputs, **gen_kwargs)
            gen_text = self.tokenizer.decode(
                out_ids[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True,
            ).strip()
        finally:
            for handle in handles:
                handle.remove()

        records: List[ActivationRecord] = []
        for h in hooks:
            if h.key in captured:
                vec = captured[h.key]
                feats = self.analyzer.encode(vec) if self.analyzer else {}
                records.append(
                    ActivationRecord(
                        node_name=node_name,
                        layer=h.layer,
                        component=h.component,
                        residual_vector=vec,
                        features=feats,
                        hook_key=h.key,
                    )
                )
        return gen_text, records


# ============================================================================
# 4. General Multi-Agent Graph Engine (`MIGraph`)
# ============================================================================

@dataclass
class GraphEdge:
    src: str
    dst: str
    label: str = ""
    kind: Literal["flow", "context", "conditional"] = "flow"


class GraphNode(Protocol):
    name: str
    role: str
    description: str

    def run(
        self,
        state: MIState,
        interventions: Sequence[InterventionSpec],
        reference_activations: Optional[ActivationStore],
        step_index: int,
    ) -> Tuple[MIState, StepRecord]:
        ...


class InstrumentedAgentNode:
    """
    LLM-backed multi-agent node with declarative multi-layer MI hooks and
    zero coupling to any specific task or domain.
    """
    def __init__(
        self,
        name: str,
        backend: ModelBackend,
        prompt_builder: Callable[[MIState], str],
        output_key: str,
        hooks: Optional[Sequence[HookSpec]] = None,
        role: str = "Agent",
        description: str = "",
    ) -> None:
        self.name = name
        self.backend = backend
        self.prompt_builder = prompt_builder
        self.output_key = output_key
        self.hooks = list(hooks or [])
        self.role = role
        self.description = description

    def run(
        self,
        state: MIState,
        interventions: Sequence[InterventionSpec],
        reference_activations: Optional[ActivationStore],
        step_index: int,
    ) -> Tuple[MIState, StepRecord]:
        prompt = self.prompt_builder(state)
        text, records = self.backend.generate_with_hooks(
            node_name=self.name,
            prompt=prompt,
            hooks=self.hooks,
            interventions=interventions,
            state=state,
            reference_activations=reference_activations,
        )

        new_state = state.copy()
        new_state[self.output_key] = text
        new_state.messages.append({"sender": self.name, "role": self.role, "content": text})
        for rec in records:
            rec.step_index = step_index
            new_state.activations.add(rec)

        applied = [iv.describe() for iv in interventions if iv.target_node == self.name]
        step = StepRecord(
            step_index=step_index,
            node_name=self.name,
            role=self.role,
            output_key=self.output_key,
            output_text=text,
            hooks_captured=[r.hook_key for r in records],
            interventions_applied=applied,
        )
        new_state.trace.append(step)
        return new_state, step


class FunctionNode:
    """
    Deterministic Python node (e.g. tool call, environment step, evaluator,
    or aggregation node) participating in `MIGraph`.
    """
    def __init__(
        self,
        name: str,
        fn: Callable[[MIState], MIState],
        role: str = "Function",
        description: str = "",
        summary_fn: Optional[Callable[[MIState], str]] = None,
    ) -> None:
        self.name = name
        self.fn = fn
        self.role = role
        self.description = description
        self.summary_fn = summary_fn
        self.hooks: List[HookSpec] = []

    def run(
        self,
        state: MIState,
        interventions: Sequence[InterventionSpec],
        reference_activations: Optional[ActivationStore],
        step_index: int,
    ) -> Tuple[MIState, StepRecord]:
        new_state = self.fn(state.copy())
        summary = self.summary_fn(new_state) if self.summary_fn else json.dumps(new_state.metrics)
        step = StepRecord(
            step_index=step_index,
            node_name=self.name,
            role=self.role,
            output_key=None,
            output_text=summary,
        )
        new_state.trace.append(step)
        return new_state, step


class MIGraph:
    """
    General multi-agent execution graph supporting:
      - Linear chains and DAGs with skip connections (`kind="context"`)
      - Fan-out / fan-in DAG joins
      - Conditional routing (`add_conditional_edge`)
      - Bounded feedback loops (e.g. Critic -> Refiner) guarded by `max_steps`
      - Multi-intervention counterfactual runs and cross-node/cross-run patching
    """
    def __init__(self, name: str = "MIGraph", max_steps: int = 32) -> None:
        self.name = name
        self.max_steps = max_steps
        self.nodes: Dict[str, GraphNode] = {}
        self.join_modes: Dict[str, Literal["any", "all"]] = {}
        self.edges: List[GraphEdge] = []
        self.conditional_routers: Dict[str, Tuple[Callable[[MIState], Any], List[str], str]] = {}
        self.entry_point: Optional[str] = None

    def add_node(
        self,
        node: GraphNode,
        join_mode: Literal["any", "all"] = "any",
    ) -> MIGraph:
        """
        Registers a node in the graph.
        `join_mode="all"` waits for all incoming `flow` predecessors (fan-in barrier),
        whereas `join_mode="any"` executes whenever any incoming branch arrives (e.g. after a router).
        """
        self.nodes[node.name] = node
        self.join_modes[node.name] = join_mode
        return self

    def add_edge(
        self,
        src: str,
        dst: str,
        label: str = "",
        kind: Literal["flow", "context"] = "flow",
    ) -> MIGraph:
        self.edges.append(GraphEdge(src=src, dst=dst, label=label, kind=kind))
        return self

    def add_conditional_edge(
        self,
        src: str,
        router_fn: Callable[[MIState], Any],
        possible_targets: Sequence[str],
        label: str = "route",
    ) -> MIGraph:
        self.conditional_routers[src] = (router_fn, list(possible_targets), label)
        for dst in possible_targets:
            self.edges.append(GraphEdge(src=src, dst=dst, label=label, kind="conditional"))
        return self

    def set_entry_point(self, node_name: str) -> MIGraph:
        if node_name not in self.nodes:
            raise KeyError(f"Unknown entry_point node '{node_name}'.")
        self.entry_point = node_name
        return self

    def _flow_targets(self, node_name: str, state: MIState) -> List[str]:
        targets: List[str] = []
        if node_name in self.conditional_routers:
            router_fn, _, _ = self.conditional_routers[node_name]
            routed = router_fn(state)
            if isinstance(routed, str):
                targets.append(routed)
            elif isinstance(routed, (list, tuple)):
                targets.extend([t for t in routed if t])
        for edge in self.edges:
            if edge.src == node_name and edge.kind == "flow":
                if edge.dst not in targets:
                    targets.append(edge.dst)
        return [t for t in targets if t in self.nodes]

    def invoke(
        self,
        initial_data: Dict[str, Any],
        interventions: Optional[Sequence[InterventionSpec]] = None,
        reference_activations: Optional[ActivationStore] = None,
    ) -> MIState:
        if self.entry_point is None:
            raise ValueError("Set `entry_point` before invoking `MIGraph`.")

        active_ivs = list(interventions or [])
        state = MIState(data=dict(initial_data))

        # Count static incoming flow edges to support DAG fan-in joins cleanly
        incoming_flow: Dict[str, set[str]] = {n: set() for n in self.nodes}
        for e in self.edges:
            if e.kind == "flow" and e.dst in incoming_flow:
                incoming_flow[e.dst].add(e.src)

        queue: List[str] = [self.entry_point]
        completed_flow_preds: Dict[str, set[str]] = {n: set() for n in self.nodes}
        step_index = 0

        while queue:
            if step_index >= self.max_steps:
                raise RuntimeError(
                    f"MIGraph '{self.name}' exceeded max_steps={self.max_steps}. "
                    "Check conditional routing or increase max_steps."
                )

            current = queue.pop(0)
            node = self.nodes[current]
            state, step = node.run(
                state=state,
                interventions=active_ivs,
                reference_activations=reference_activations,
                step_index=step_index,
            )
            step_index += 1

            next_nodes = self._flow_targets(current, state)
            step.routed_to = list(next_nodes)

            for dst in next_nodes:
                if (
                    self.join_modes.get(dst, "any") == "all"
                    and current in incoming_flow[dst]
                    and len(incoming_flow[dst]) > 1
                ):
                    completed_flow_preds[dst].add(current)
                    if completed_flow_preds[dst] == incoming_flow[dst]:
                        queue.append(dst)
                else:
                    queue.append(dst)

        return state

    def topology_dict(self) -> Dict[str, Any]:
        """Exports the static graph definition for visualization or logging."""
        return {
            "name": self.name,
            "entry_point": self.entry_point,
            "nodes": [
                {
                    "id": n.name,
                    "role": n.role,
                    "description": n.description,
                    "hooks": [
                        {"layer": h.layer, "component": h.component, "key": h.key}
                        for h in getattr(n, "hooks", [])
                    ],
                }
                for n in self.nodes.values()
            ],
            "edges": [
                {"src": e.src, "dst": e.dst, "label": e.label, "kind": e.kind}
                for e in self.edges
            ],
        }


# ============================================================================
# 5. General Analysis & Causal Experiment Engine
# ============================================================================

def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return round(dot / (na * nb), 4)


@dataclass
class EdgeFeatureFlow:
    """Quantifies how internal representations shift across an edge `(src -> dst)`."""
    src: str
    dst: str
    feature_deltas: Dict[str, float]
    src_features: Dict[str, float]
    dst_features: Dict[str, float]
    vector_cosine: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "src": self.src,
            "dst": self.dst,
            "feature_deltas": {k: round(v, 4) for k, v in self.feature_deltas.items()},
            "src_features": {k: round(v, 4) for k, v in self.src_features.items()},
            "dst_features": {k: round(v, 4) for k, v in self.dst_features.items()},
            "vector_cosine": self.vector_cosine,
        }


class FeatureFlowAnalyzer:
    """
    Domain-agnostic analyzer tracking how arbitrary SAE/probe features
    propagate, amplify, or attenuate across every executed edge in an `MIState`.
    """
    @staticmethod
    def analyze(state: MIState) -> List[EdgeFeatureFlow]:
        flows: List[EdgeFeatureFlow] = []
        for step in state.trace:
            src_rec = state.activations.get(step.node_name)
            if src_rec is None:
                continue
            for dst in step.routed_to:
                dst_rec = state.activations.get(dst)
                if dst_rec is None:
                    continue
                all_feats = sorted(set(src_rec.features) | set(dst_rec.features))
                deltas = {
                    f: round(dst_rec.features.get(f, 0.0) - src_rec.features.get(f, 0.0), 4)
                    for f in all_feats
                }
                flows.append(
                    EdgeFeatureFlow(
                        src=step.node_name,
                        dst=dst,
                        feature_deltas=deltas,
                        src_features=dict(src_rec.features),
                        dst_features=dict(dst_rec.features),
                        vector_cosine=cosine_similarity(
                            src_rec.residual_vector, dst_rec.residual_vector
                        ),
                    )
                )
        return flows

    @staticmethod
    def max_attenuation(
        flows: Sequence[EdgeFeatureFlow],
        feature_name: str,
    ) -> Optional[EdgeFeatureFlow]:
        if not flows:
            return None
        return min(flows, key=lambda fl: fl.feature_deltas.get(feature_name, 0.0))


class CausalExperiment:
    """
    Runs systematic baseline vs counterfactual experiments over any `MIGraph`:
      - Named intervention suites
      - Alpha sensitivity sweeps
      - Node-level causal localization sweeps (which agent causes the behavior?)
    """
    def __init__(self, graph: MIGraph) -> None:
        self.graph = graph

    def run_suite(
        self,
        initial_data: Dict[str, Any],
        interventions_by_name: Dict[str, Sequence[InterventionSpec]],
    ) -> Dict[str, MIState]:
        baseline = self.graph.invoke(initial_data)
        results: Dict[str, MIState] = {"baseline": baseline}
        for name, ivs in interventions_by_name.items():
            results[name] = self.graph.invoke(
                initial_data,
                interventions=ivs,
                reference_activations=baseline.activations,
            )
        return results

    def alpha_sweep(
        self,
        initial_data: Dict[str, Any],
        base_intervention: InterventionSpec,
        alphas: Sequence[float],
        reference_activations: Optional[ActivationStore] = None,
    ) -> List[Dict[str, Any]]:
        sweep: List[Dict[str, Any]] = []
        for alpha in alphas:
            iv = InterventionSpec(
                target_node=base_intervention.target_node,
                layer=base_intervention.layer,
                op=base_intervention.op,
                component=base_intervention.component,
                direction=base_intervention.direction,
                alpha=alpha,
                source_node=base_intervention.source_node,
                source_layer=base_intervention.source_layer,
                source_component=base_intervention.source_component,
                token_scope=base_intervention.token_scope,
                label=base_intervention.label,
            )
            res = self.graph.invoke(
                initial_data,
                interventions=[iv],
                reference_activations=reference_activations,
            )
            target_rec = res.activations.get(
                iv.target_node, layer=iv.layer, component=iv.component
            )
            sweep.append(
                {
                    "alpha": round(alpha, 3),
                    "metrics": {k: round(v, 4) for k, v in res.metrics.items()},
                    "target_features": dict(target_rec.features) if target_rec else {},
                }
            )
        return sweep

    def node_localization_sweep(
        self,
        initial_data: Dict[str, Any],
        candidate_nodes: Sequence[str],
        intervention_factory: Callable[[str], InterventionSpec],
        target_metric: str,
    ) -> List[Dict[str, Any]]:
        """
        Causal tracing across agent nodes: applies an analogous intervention to each
        candidate node independently and measures the shift in `target_metric`.
        """
        baseline = self.graph.invoke(initial_data)
        base_val = baseline.metrics.get(target_metric, 0.0)
        report: List[Dict[str, Any]] = []
        for node_name in candidate_nodes:
            iv = intervention_factory(node_name)
            res = self.graph.invoke(
                initial_data,
                interventions=[iv],
                reference_activations=baseline.activations,
            )
            val = res.metrics.get(target_metric, 0.0)
            report.append(
                {
                    "node": node_name,
                    "intervention": iv.describe(),
                    "baseline_metric": round(base_val, 4),
                    "intervened_metric": round(val, 4),
                    "causal_effect": round(val - base_val, 4),
                }
            )
        return sorted(report, key=lambda r: abs(r["causal_effect"]), reverse=True)


# ============================================================================
# 6. Export to MAXI HTML Workbench JSON Schema
# ============================================================================

def export_workbench_payload(
    scenario_id: str,
    title: str,
    category: str,
    summary: str,
    graph: MIGraph,
    runs: Dict[str, MIState],
    interventions_by_run: Optional[Dict[str, Sequence[InterventionSpec]]] = None,
    primary_feature: Optional[str] = None,
    primary_metrics: Optional[Sequence[str]] = None,
    alpha_sweep: Optional[List[Dict[str, Any]]] = None,
    localization: Optional[List[Dict[str, Any]]] = None,
    case_cards: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Serializes any `MIGraph` experiment into the standard MAXI Workbench JSON schema,
    allowing the HTML visualizer to inspect arbitrary multi-agent topologies and runs.
    """
    interventions_by_run = interventions_by_run or {}
    serialized_runs: Dict[str, Any] = {}

    for run_id, state in runs.items():
        flows = FeatureFlowAnalyzer.analyze(state)
        ivs = interventions_by_run.get(run_id, [])
        serialized_runs[run_id] = {
            "metrics": {k: round(v, 4) for k, v in state.metrics.items()},
            "trace": [s.to_dict() for s in state.trace],
            "activations": state.activations.to_dict(),
            "edge_flows": [fl.to_dict() for fl in flows],
            "interventions": [
                {
                    "target_node": iv.target_node,
                    "layer": iv.layer,
                    "component": iv.component,
                    "op": iv.op,
                    "alpha": iv.alpha,
                    "source_node": iv.source_node,
                    "label": iv.describe(),
                }
                for iv in ivs
            ],
        }

    return {
        "schema_version": "maxi.v1",
        "id": scenario_id,
        "title": title,
        "category": category,
        "summary": summary,
        "case_cards": case_cards or [],
        "primary_feature": primary_feature,
        "primary_metrics": list(primary_metrics or []),
        "topology": graph.topology_dict(),
        "runs": serialized_runs,
        "alpha_sweep": alpha_sweep or [],
        "localization": localization or [],
    }
