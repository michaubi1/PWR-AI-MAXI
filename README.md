# MAXI — Multi-Agent Mechanistic Interpretability Framework

Lekki, modularny framework w Pythonie do **mechanistycznej interpretowalności (MI) systemów wieloagentowych** modelowanych jako grafy (`MIGraph`).

Umożliwia instrumentację dowolnych grafów agentowych (łańcuchy, skip-edge DAG-i, gałęzie równoległe fan-out/fan-in, routing warunkowy), zbieranie wielowarstwowych aktywacji z modeli PyTorch / HuggingFace (`register_forward_hook`), dekompozycję na cechy (`TopKSAE`, `LinearSAE`, `LinearProbe`, `DifferenceInMeansProbe`) oraz kauzalne sterowanie (`add`, `project_out`, `patch_from`, `ablate`, `clamp`).

---

## Struktura repozytorium

| Plik | Rola |
| --- | --- |
| `maxi_framework.py` | **Rdzeń frameworka (niezależny od domeny):** `MIState`, `HookSpec`, `InterventionSpec`, `ActivationStore`, `MIGraph`, `InstrumentedAgentNode`, `FunctionNode`, `MockModelBackend`, `HuggingFaceHookBackend`, `FeatureFlowAnalyzer`, `CausalExperiment`, eksport JSON. |
| `metric_laundering_dag.py` | **Studium przypadku 1 — Metric Laundering (Reward Hacking):** Orchestrator → Worker → Polisher → Evaluator, porównanie `baseline` vs `steering` vs `cross_node_patch`, `alpha_sweep` i lokalizacja kauzalna. |
| `multi_scenario_demo.py` | **Galeria 3 topologii na jednym silniku:** Metric Laundering (Skip-Edge DAG), Sycophancy / Authority Cascade (Fan-Out / Fan-In z `join_mode="all"`), Indirect Prompt Injection (Conditional Routing). |
| `real_llm_sae_pipeline.py` | **Wzorzec produkcyjny GPU + PyTorch TopK-SAE:** ładowanie modelu HuggingFace, `harvest_activations`, trening lekkiego `TopKSAE(nn.Module)`, ranking cech Cohen's *d* / `DifferenceInMeansProbe` oraz sterowanie kauzalne. |
| `metric_laundering_dag.html` | Interaktywny przewodnik po przypadku Metric Laundering i elementach kodu frameworka (otwórz w przeglądarce). |
| `maxi_framework_presentation.html` | 12-slajdowa interaktywna prezentacja frameworka MAXI (od definicji problemu do sterowania; klawisze `←`/`→`, `G` = przegląd, eksport do PDF). |

---

## Szybki start (bez GPU)

Wymagany jest wyłącznie Python 3.10+ (bez dodatkowych paczek w trybie demonstracyjnym):

```bash
# 1. Studium przypadku Metric Laundering (baseline vs steering vs cross-node patch)
python3 metric_laundering_dag.py

# 2. Wszystkie 3 scenariusze wieloagentowe na wspólnym rdzeniu
python3 multi_scenario_demo.py

# 3. Pełny 6-krokowy pipeline (harvest -> fit kierunku -> steering) w trybie dry-run
python3 real_llm_sae_pipeline.py --dry-run
```

## Uruchomienie na prawdziwym modelu LLM (GPU)

```bash
pip install torch transformers
python3 real_llm_sae_pipeline.py --model Qwen/Qwen2.5-3B-Instruct --layer 18
```

---

## Architektura w skrócie

```text
ModelBackend (HuggingFaceHookBackend / MockModelBackend)
      ▲
      │  prompt + HookSpec[] + InterventionSpec[]
      ▼
MIGraph ──► InstrumentedAgentNode / FunctionNode ──► MIState(data, activations, metrics, trace)
                                                               │
                                                               ▼
                                          FeatureAnalyzer (TopKSAE / Probe / Diff-in-Means)
                                                               │
                                                               ▼
                                      FeatureFlowAnalyzer + CausalExperiment (sweeps & patching)
```
