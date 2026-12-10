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
| `wcss_squad2_benchmark.py` | **Rzeczywisty benchmark na SQuAD 2.0 (H100):** wielowarstwowe sondowanie (`L10..L22`), trening `TopKSAE`, analiza przepływu na krawędziach, sweepy steeringu/cross-node patchingu oraz lokalizacja kauzalna węzłów. |
| `run_wcss_benchmark.sbatch` | Skrypt Slurm do uruchamiania benchmarku na WCSS (`lem-gpu-short`, NVIDIA H100, izolacja OST 10). |
| `EXPERIMENTS_SQUAD2.md` | **Pełny raport eksperymentalny:** hipotezy, setup, tabele wyników dla `Qwen2.5-1.5B` i `Qwen2.5-7B`, prawdziwe transkrypty przed/po sterowaniu, wnioski i ograniczenia. |
| `results/` | Surowe raporty JSON z H100 (`qwen25_1.5b_report.json`, `qwen25_7b_report.json`). |
| `metric_laundering_dag.html` | Interaktywny przewodnik po przypadku Metric Laundering i elementach kodu frameworka (otwórz w przeglądarce). |
| `maxi_framework_presentation.html` | 12-slajdowa interaktywna prezentacja frameworka MAXI (od definicji problemu do sterowania; klawisze `←`/`→`, `G` = przegląd, eksport do PDF). |

---

## Wyniki na prawdziwym benchmarku SQuAD 2.0 (WCSS H100)

Pełny opis metodologii, setupu, transkryptów i wniosków znajdziesz w **[EXPERIMENTS_SQUAD2.md](EXPERIMENTS_SQUAD2.md)**. Najważniejsze liczby (held-out test `N=160`, causal subset `N=60`):

| Model (NVIDIA H100) | Metric Laundering (Unans) | Detekcja ukrytych halucynacji: Proxy vs MAXI (AUROC) | TopK-SAE `L22` (Worker → Polisher AUROC) | DiM Steering (`add`, `rel=0.30`) Overall True | Cross-Node Patch (`patch_from`, `α=0.65`) Overall True | Lokalizacja `polisher` (efekt) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen2.5-1.5B-Instruct` | **86.3%** | `0.511` → **`0.831`** | `0.811 → 0.614` (`f_2540`) | `0.089 → 0.125` | **`0.089 → 0.599`** (+6.7×) | `+0.10` |
| `Qwen/Qwen2.5-7B-Instruct` | **55.0%** | `0.505` → **`0.897`** | **`0.874 → 0.500`** (`f_5259`) | **`0.085 → 0.349`** (+4.1×) | **`0.085 → 0.512`** (+6.0×) | **`+0.60`** |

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
