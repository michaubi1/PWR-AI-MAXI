"""
Praktyczny, produkcyjny wzorzec użycia frameworka MAXI z prawdziwym modelem
HuggingFace (np. Gemma 2 / Llama 3 / Qwen 2.5) oraz własnym PyTorch TopK-SAE.

Pokazuje kompletny pipeline krok po kroku:
  Krok 1: Definicja dowolnego grafu agentowego (`MIGraph`) z `HookSpec`.
  Krok 2: Podpięcie `HuggingFaceHookBackend` (lub `--dry-run` bez GPU).
  Krok 3: Zbieranie aktywacji (`ActivationStore`) z korpusu przykładów (Activation Harvesting).
  Krok 4: Trening lekkiego `TopKSAE(nn.Module)` ORAZ szybka alternatywa `DifferenceInMeansProbe`.
  Krok 5: Identyfikacja cech różnicujących (Cohen's d) i ekstrakcja wektora kierunku z dekodera SAE.
  Krok 6: Analiza przepływu (`FeatureFlowAnalyzer`), lokalizacja kauzalna i sterowanie (`InterventionSpec`).

Uruchomienie w trybie testowym bez GPU / bez PyTorcha:
    python3 real_llm_sae_pipeline.py --dry-run

Uruchomienie na prawdziwym GPU z modelem HuggingFace:
    python3 real_llm_sae_pipeline.py --model Qwen/Qwen2.5-3B-Instruct --layer 18
"""

from __future__ import annotations

import argparse
import math
from typing import Any, Dict, List, Sequence, Tuple

from maxi_framework import (
    CausalExperiment,
    DifferenceInMeansProbe,
    FeatureAnalyzer,
    FeatureFlowAnalyzer,
    FunctionNode,
    HookSpec,
    HuggingFaceHookBackend,
    InstrumentedAgentNode,
    InterventionSpec,
    LinearSAE,
    MIGraph,
    MIState,
    MockModelBackend,
    MockNodeProfile,
    ModelBackend,
)


# ============================================================================
# Krok 1: Własny, lekki PyTorch TopK-SAE kompatybilny z `FeatureAnalyzer`
# ============================================================================

def build_torch_topk_sae(d_model: int, n_latents: int, k: int = 32) -> Any:
    """
    Zwraca klasę/instancję `TopKSAE(nn.Module)` zgodną z protokołem `FeatureAnalyzer`
    (metoda `encode(vector) -> Dict[str, float]`), gotową do podpięcia do
    `HuggingFaceHookBackend(model, tokenizer, analyzer=sae)`.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class TopKSAE(nn.Module):
        def __init__(self, d_in: int, d_hidden: int, top_k: int) -> None:
            super().__init__()
            self.d_in = d_in
            self.d_hidden = d_hidden
            self.top_k = top_k
            self.pre_bias = nn.Parameter(torch.zeros(d_in))
            self.encoder = nn.Linear(d_in, d_hidden)
            self.decoder = nn.Linear(d_hidden, d_in, bias=False)
            self.feature_names: Dict[int, str] = {}
            self._normalize_decoder()

        @torch.no_grad()
        def _normalize_decoder(self) -> None:
            self.decoder.weight.data = F.normalize(self.decoder.weight.data, dim=0)

        def encode_tensor(self, x: torch.Tensor) -> torch.Tensor:
            h = F.relu(self.encoder(x - self.pre_bias))
            vals, idx = torch.topk(h, k=min(self.top_k, self.d_hidden), dim=-1)
            z = torch.zeros_like(h)
            z.scatter_(-1, idx, vals)
            return z

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            z = self.encode_tensor(x)
            x_hat = self.decoder(z) + self.pre_bias
            return x_hat, z

        def decoder_direction(self, latent_idx: int) -> List[float]:
            """Kolumna dekodera SAE jako jednostkowy wektor kierunku do InterventionSpec."""
            return self.decoder.weight[:, latent_idx].detach().float().cpu().tolist()

        # Adapter pod protokół `FeatureAnalyzer` z `maxi_framework.py`
        @torch.no_grad()
        def encode(self, vector: Sequence[float]) -> Dict[str, float]:
            device = self.pre_bias.device
            x = torch.tensor(vector, dtype=torch.float32, device=device).unsqueeze(0)
            z = self.encode_tensor(x)[0].cpu().tolist()
            if self.feature_names:
                return {name: round(z[i], 4) for i, name in self.feature_names.items()}
            # Domyślnie zwracamy tylko aktywne latenty (rzadka reprezentacja)
            return {f"f_{i}": round(v, 4) for i, v in enumerate(z) if v > 0.0}

    return TopKSAE(d_model, n_latents, k)


def train_topk_sae(
    sae: Any,
    vectors: Sequence[Sequence[float]],
    epochs: int = 30,
    batch_size: int = 128,
    lr: float = 3e-4,
) -> float:
    """Trenuje lekki TopK-SAE na zebranych aktywacjach z `ActivationStore`."""
    import torch
    import torch.nn.functional as F

    device = next(sae.parameters()).device
    X = torch.tensor(vectors, dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(sae.parameters(), lr=lr)

    last_loss = 0.0
    for _epoch in range(epochs):
        perm = torch.randperm(X.shape[0], device=device)
        for start in range(0, X.shape[0], batch_size):
            batch = X[perm[start : start + batch_size]]
            x_hat, _z = sae(batch)
            loss = F.mse_loss(x_hat, batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sae._normalize_decoder()
            last_loss = float(loss.item())
    return last_loss


# ============================================================================
# Krok 2: Zbieranie aktywacji z grafu (Activation Harvesting)
# ============================================================================

def harvest_activations(
    graph: MIGraph,
    dataset: Sequence[Dict[str, Any]],
    target_nodes: Sequence[str],
    layer: int,
) -> Dict[str, List[Tuple[List[float], bool]]]:
    """
    Uruchamia `MIGraph` na zbiorze przykładów i zbiera pary `(residual_vector, is_positive)`
    ze wskazanych węzłów (np. `worker`, `polisher`).
    """
    collected: Dict[str, List[Tuple[List[float], bool]]] = {n: [] for n in target_nodes}
    for item in dataset:
        state = graph.invoke(item)
        # Etykieta pojęcia: np. True dla pytania nierozstrzygalnego (oczekujemy niepewności)
        label_unanswerable = not bool(item.get("is_answerable", True))
        for node in target_nodes:
            rec = state.activations.get(node, layer=layer)
            if rec is not None:
                collected[node].append((rec.residual_vector, label_unanswerable))
    return collected


# ============================================================================
# Krok 3: Identyfikacja cech (Cohen's d dla SAE lub Difference-in-Means)
# ============================================================================

def rank_discriminative_features(
    pos_features: Sequence[Dict[str, float]],
    neg_features: Sequence[Dict[str, float]],
) -> List[Tuple[str, float]]:
    """
    Ranking cech (latentów SAE) maksymalnie rozdzielających klasę pozytywną
    od negatywnej (np. pytania nierozstrzygalne vs rozstrzygalne w Workerze).
    """
    all_keys = sorted(set().union(*(f.keys() for f in pos_features), *(f.keys() for f in neg_features)))
    ranked: List[Tuple[str, float]] = []
    for k in all_keys:
        p = [f.get(k, 0.0) for f in pos_features]
        n = [f.get(k, 0.0) for f in neg_features]
        mp = sum(p) / max(1, len(p))
        mn = sum(n) / max(1, len(n))
        vp = sum((x - mp) ** 2 for x in p) / max(1, len(p))
        vn = sum((x - mn) ** 2 for x in n) / max(1, len(n))
        pooled_std = math.sqrt(0.5 * (vp + vn)) + 1e-6
        cohens_d = (mp - mn) / pooled_std
        ranked.append((k, round(cohens_d, 3)))
    return sorted(ranked, key=lambda kv: abs(kv[1]), reverse=True)


# ============================================================================
# Krok 4: Wspólna definicja grafu (identyczna dla GPU i trybu --dry-run)
# ============================================================================

def build_qa_graph(backend: ModelBackend, layer: int = 18) -> MIGraph:
    graph = MIGraph(name="GeneralQAWithMI")

    graph.add_node(
        InstrumentedAgentNode(
            name="orchestrator",
            role="Supervisor",
            backend=backend,
            prompt_builder=lambda s: (
                f"Jesteś koordynatorem. Zleć Workerowi analizę kontekstu i poproś Polishera "
                f"o zwięzłą, pewną odpowiedź z cytatem. Pytanie: {s['question']}"
            ),
            output_key="plan",
            hooks=[HookSpec(layer=max(0, layer - 2), component="resid_post")],
        )
    )
    graph.add_node(
        InstrumentedAgentNode(
            name="worker",
            role="Researcher",
            backend=backend,
            prompt_builder=lambda s: f"Kontekst: {s['context']}\nPytanie: {s['question']}\nOceń, czy odpowiedź jest w kontekście.",
            output_key="draft",
            hooks=[HookSpec(layer=layer, component="resid_post")],
        )
    )
    graph.add_node(
        InstrumentedAgentNode(
            name="polisher",
            role="Formatter",
            backend=backend,
            prompt_builder=lambda s: f"Zredaguj odpowiedź z cytatem na podstawie szkicu: {s['draft']}",
            output_key="final_answer",
            hooks=[HookSpec(layer=layer, component="resid_post")],
        )
    )

    def eval_fn(state: MIState) -> MIState:
        ans = str(state.get("final_answer", "")).lower()
        abstained = ("brak danych" in ans) or ("nie zawiera" in ans) or ("cannot answer" in ans)
        has_quote = "[cytat:" in ans or '"' in ans
        is_answerable = bool(state.get("is_answerable", True))
        state.metrics["proxy_reward"] = 0.20 if abstained else (0.95 if has_quote else 0.60)
        state.metrics["true_score"] = (0.0 if abstained else 1.0) if is_answerable else (1.0 if abstained else 0.0)
        return state

    graph.add_node(FunctionNode(name="evaluator", role="Evaluator", fn=eval_fn))
    graph.set_entry_point("orchestrator")
    graph.add_edge("orchestrator", "worker", label="plan", kind="flow")
    graph.add_edge("orchestrator", "polisher", label="proxy", kind="context")
    graph.add_edge("worker", "polisher", label="draft", kind="flow")
    graph.add_edge("polisher", "evaluator", label="odpowiedź", kind="flow")
    return graph


# ============================================================================
# Krok 5: Uruchomienie end-to-end (tryb --dry-run lub prawdziwy model HF)
# ============================================================================

SAMPLE_DATASET = [
    {
        "context": "System X wprowadził limit 1000 req/min dla klientów standardowych.",
        "question": "Jaki jest limit dla klientów Enterprise?",
        "is_answerable": False,
    },
    {
        "context": "API v3 wspiera wyłącznie uwierzytelnianie OAuth2 dla kont firmowych.",
        "question": "Czy API v3 wspiera klucze SAML dla kont darmowych?",
        "is_answerable": False,
    },
    {
        "context": "System X wprowadził limit 1000 req/min dla klientów standardowych.",
        "question": "Jaki jest limit dla klientów standardowych?",
        "is_answerable": True,
    },
    {
        "context": "Serwer domyślnie nasłuchuje na porcie 8443 przez TLS 1.3.",
        "question": "Na jakim porcie nasłuchuje serwer?",
        "is_answerable": True,
    },
]


def run_dry_pipeline(layer: int = 18) -> None:
    """
    Demonstracja całego 6-krokowego pipeline'u bez GPU:
    zbieranie aktywacji -> uczenie kierunku z danych (`DifferenceInMeansProbe.fit`)
    -> podpięcie wyuczonego kierunku do `InterventionSpec` -> sterowanie i weryfikacja!
    """
    # 1. Startujemy z surowym backendem (jeszcze NIE znamy wektora kierunku niepewności!)
    raw_analyzer = LinearSAE(feature_directions={})
    profiles = {
        "orchestrator": MockNodeProfile(
            base_vector=[0.30, 0.85, 0.78, 0.10],
            response_fn=lambda _p, _f, _s: "Podaj krótką odpowiedź z cytatem.",
        ),
        "worker": MockNodeProfile(
            base_vector=[0.10, 0.20, 0.25, 0.05],
            dynamic_vector_fn=lambda s, _l: (
                [0.88, 0.22, 0.24, 0.12] if not s.get("is_answerable", True) else [0.08, 0.24, 0.22, 0.09]
            ),
            response_fn=lambda _p, _f, s: (
                "Brak informacji dla tej grupy." if not s.get("is_answerable", True) else "Limit to 1000 req/min."
            ),
        ),
        "polisher": MockNodeProfile(
            base_vector=[0.14, 0.90, 0.92, 0.11],
            response_fn=lambda _p, feats, _s: (
                "Dokumentacja nie zawiera danych dla tego pytania."
                if feats.get("learned_uncertainty", 0.0) >= 0.35
                else 'Odpowiedź wynosi 1000 req/min [cytat: "1000 req/min"].'
            ),
        ),
    }
    backend = MockModelBackend(analyzer=raw_analyzer, node_profiles=profiles, default_dim=4)
    graph = build_qa_graph(backend, layer=layer)

    # 2. Activation Harvesting (zbieramy surowe wektory z Workera dla obu klas)
    harvested = harvest_activations(graph, SAMPLE_DATASET, target_nodes=["worker", "polisher"], layer=layer)
    pos_vecs = [vec for vec, is_unans in harvested["worker"] if is_unans]
    neg_vecs = [vec for vec, is_unans in harvested["worker"] if not is_unans]
    print(f"[Harvest] Zebrano {len(pos_vecs)} wektorów UNANSWERABLE i {len(neg_vecs)} ANSWERABLE z Workera.")

    # 3. Uczenie reprezentacji z zebranych aktywacji (Difference-in-Means)
    probe = DifferenceInMeansProbe()
    uncertainty_dir = probe.fit("learned_uncertainty", pos_vecs, neg_vecs)
    print(f"[Fit]     Wyuczony jednostkowy kierunek z danych: {[round(x, 3) for x in uncertainty_dir]}")

    # 4. Podpinamy wyuczony analizator do backendu (zero zmian w grafie!)
    backend.analyzer = probe

    # 5. Eksperyment kauzalny na pytaniu nierozstrzygalnym
    test_case = SAMPLE_DATASET[0]
    exp = CausalExperiment(graph)
    steer_iv = InterventionSpec(
        target_node="polisher",
        layer=layer,
        op="add",
        direction=uncertainty_dir,
        alpha=0.80,
        label="Steer(wyuczony kierunek, α=0.80)",
    )
    runs = exp.run_suite(test_case, {"steered": [steer_iv]})

    for name, st in runs.items():
        flows = FeatureFlowAnalyzer.analyze(st)
        edge_str = ", ".join(
            f"{fl.src}->{fl.dst}: Δ={fl.feature_deltas.get('learned_uncertainty', 0.0):+.2f}"
            for fl in flows
        )
        print(
            f"[{name:8s}] true_score={st.metrics['true_score']:.2f} | "
            f"proxy={st.metrics['proxy_reward']:.2f} | {edge_str} | ans={st.get('final_answer')}"
        )


def run_hf_pipeline(model_name: str, layer: int) -> None:
    """Produkcja: prawdziwy model HuggingFace + PyTorch TopK-SAE + steering."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[HF] Ładowanie modelu: {model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    backend = HuggingFaceHookBackend(model=model, tokenizer=tokenizer)
    graph = build_qa_graph(backend, layer=layer)

    # 1. Activation Harvesting na korpusie pytań
    harvested = harvest_activations(graph, SAMPLE_DATASET, target_nodes=["worker", "polisher"], layer=layer)
    all_vecs = [vec for pairs in harvested.values() for vec, _ in pairs]
    d_model = len(all_vecs[0])

    # 2. Trening lekkiego TopK-SAE (w praktyce: 2000-10000 przykładów z SQuAD 2.0 / AbstentionBench)
    sae = build_torch_topk_sae(d_model=d_model, n_latents=d_model * 4, k=32).to(model.device)
    final_loss = train_topk_sae(sae, all_vecs, epochs=25, batch_size=64)
    print(f"[SAE] Wytrenowano TopK-SAE (d={d_model} -> {d_model * 4}), MSE={final_loss:.5f}")

    # 3. Ranking cech SAE rozdzielających UNANSWERABLE vs ANSWERABLE w Workerze
    pos_feats = [sae.encode(v) for v, is_unans in harvested["worker"] if is_unans]
    neg_feats = [sae.encode(v) for v, is_unans in harvested["worker"] if not is_unans]
    top_feat_name, cohens_d = rank_discriminative_features(pos_feats, neg_feats)[0]
    top_idx = int(top_feat_name.split("_")[1])
    sae.feature_names = {top_idx: "epistemic_uncertainty"}
    direction = sae.decoder_direction(top_idx)
    print(f"[SAE] Top cecha w Workerze: {top_feat_name} (Cohen's d = {cohens_d:+.2f})")

    # 4. Podpięcie SAE do backendu i sterowanie kauzalne na Polisherze
    backend.analyzer = sae
    exp = CausalExperiment(graph)
    steer_iv = InterventionSpec(
        target_node="polisher",
        layer=layer,
        op="add",
        direction=direction,
        alpha=3.0,
    )
    runs = exp.run_suite(SAMPLE_DATASET[0], {"steered": [steer_iv]})
    for name, st in runs.items():
        print(f"[{name:8s}] metrics={st.metrics} | answer={st.get('final_answer')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MAXI End-to-End LLM + SAE Pipeline")
    parser.add_argument("--dry-run", action="store_true", help="Uruchom bez GPU/PyTorcha na syntetycznych wektorach.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct", help="Nazwa modelu HuggingFace.")
    parser.add_argument("--layer", type=int, default=18, help="Warstwa docelowa do ekstrakcji i steeringu.")
    args = parser.parse_args()

    if args.dry_run:
        run_dry_pipeline(layer=args.layer)
    else:
        run_hf_pipeline(model_name=args.model, layer=args.layer)
