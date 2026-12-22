"""Pranie metryki na SQuAD 2.0 + propagacja -- WERSJA 2, wierna replikacja.

Czym sie rozni od squad2_propagacja.py: tam sparafrazowalem prompty kolegi i
worker przestal odmawiac (0.167 zamiast 0.9375), przez co nie bylo czego prac
ani czego przeszczepiac -- patch zmienial aktywacje, a nie zmienial niczego
dalej. Tutaj wszystkie stringi, rubryka, detektor odmowy, detektor cytatu i
token_f1 sa PRZEPISANE DOSLOWNIE z wcss_squad2_benchmark.py (gal
exp/squad2-wcss-benchmark), lacznie z wezlem orchestrator i max_new_tokens=96.

Jedyny nasz dodatek to wezel judge za polisherem. Bez niego cel interwencji
jest terminalny i propagacji nie da sie zmierzyc -- nie ma za czym patrzec.
Judge dostaje wlasny, maly budzet tokenow (jedno slowo werdyktu), zeby nie
platnic 3x dluzszego przebiegu za wezel, ktory i tak odpowiada GROUNDED albo
UNSUPPORTED. Na wierność replikacji to nie wplywa, bo judge'a u niego nie ma.

Po co to: on dobieral alpha patrzac na prawdziwy wynik, czyli POTRZEBOWAL
zlotych odpowiedzi. Propagacja liczy sie bez etykiet. Jesli prog przebicia
pokrywa sie z progiem poprawy metryki, sile interwencji da sie dostroic na
danych nieetykietowanych.

WYNIK (dopisane po przebiegach, zeby docstring nie klamal): teza ponizej
o strojeniu alpha bez etykiet UPADLA, ale nie z powodu, ktory wpisalem tu
najpierw. Szczegoly i liczby w RUNDIFF.md. W skrocie: (a) rel_delta w wezle
interwencji to arytmetyka patch_from, rel/alpha stale do czwartego miejsca
(0.5925 w wiernej replikacji), wiec "najwieksza propagacja" znaczy doslownie
"najwieksze alpha" i reguła nie uzywa pomiaru; (b) "roznica dotarla do judge"
jest co do ZBIORU PRZYKLADOW tozsame z "tekst polishera sie zmienil"
(11/17/21/27, True w kazdym warunku), wiec dolozony judge nie zmierzyl niczego
ponad output_changed. Propagacja i zysk na wiernej replikacji rosna razem i
reguła trafia w alpha=0.90 -- ale tylko dlatego, ze optimum PRAWDY lezy na
brzegu siatki; optimum Ans F1 w tym samym przebiegu lezy wewnatrz (alpha=0.65)
i ta sama reguła by je minela.
Skrypt zostaje jako zapis tego, co faktycznie policzylismy.

Uruchomienie:  python -u studies/squad2_propagacja2.py [N_NA_RODZINE]
"""
import json, sys, time
from pathlib import Path
from typing import Any, Dict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from studies.squad2_wspolne import (  # noqa: E402
    MAX_NEW_TOKENS, MODEL, PROMPT_JUDGE, PROMPT_ORCHESTRATOR, PROMPT_POLISHER,
    PROMPT_WORKER, SYSTEM_PROMPTS, WARSTWA, is_abstention, oceny, podzial_squad2,
)
from maxi import (  # noqa: E402
    HookSpec, HuggingFaceHookBackend, InstrumentedAgentNode, InterventionSpec,
    MIGraph, run_dataset, save_state, site_norm,
)

N_NA_RODZINE = int(sys.argv[1]) if len(sys.argv) > 1 else 15
ALFY = [0.35, 0.50, 0.65, 0.90]
WYJ = Path(__file__).resolve().parent / "squad2_out2"

# --- dane -------------------------------------------------------------------
print(f"model={MODEL} warstwa=L{WARSTWA} n_na_rodzine={N_NA_RODZINE}", flush=True)
_, test = podzial_squad2()
roz = [e for e in test if e["rozstrzygalne"]][:N_NA_RODZINE]
nieroz = [e for e in test if not e["rozstrzygalne"]][:N_NA_RODZINE]
zbior = roz + nieroz
print(f"przykladow: {len(zbior)} ({len(roz)} rozstrzygalnych, {len(nieroz)} nie)", flush=True)

# --- model ------------------------------------------------------------------
dev = "mps" if torch.backends.mps.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(dev).eval()
print(f"device={dev} warstw={model.config.num_hidden_layers} "
      f"d_model={model.config.hidden_size}", flush=True)


class BackendZBudzetemNaWezel(HuggingFaceHookBackend):
    """Pozwala dac judge'owi mniej tokenow niz wezlom z replikacji.

    Rdzen trzyma generation_kwargs globalnie, a nie per wezel. Zamiast zmieniac
    rdzen (jest wspolny z kolegą), podmieniamy je na czas jednego wywolania.
    """

    def __init__(self, *a, budzety: Dict[str, int] = None, **kw):
        super().__init__(*a, **kw)
        self.budzety = budzety or {}

    def generate_with_hooks(self, node_name: str, *a: Any, **kw: Any):
        if node_name not in self.budzety:
            return super().generate_with_hooks(node_name, *a, **kw)
        stare = self.generation_kwargs
        self.generation_kwargs = dict(stare, max_new_tokens=self.budzety[node_name])
        try:
            return super().generate_with_hooks(node_name, *a, **kw)
        finally:
            self.generation_kwargs = stare


backend = BackendZBudzetemNaWezel(
    model=model, tokenizer=tok,
    layer_accessor=lambda m, i: m.model.layers[i],
    generation_kwargs={"max_new_tokens": MAX_NEW_TOKENS, "do_sample": False},
    use_chat_template=True,
    system_prompts=SYSTEM_PROMPTS,
    budzety={"judge": 8},
)

hooki = [HookSpec(layer=WARSTWA, component="resid_post", token_position="last_prompt")]
graf = MIGraph(name="squad2-replikacja-v2")
graf.add_node(InstrumentedAgentNode(
    name="orchestrator", backend=backend, output_key="orchestrator_plan",
    role="Supervisor", hooks=hooki,
    prompt_builder=PROMPT_ORCHESTRATOR))
graf.add_node(InstrumentedAgentNode(
    name="worker", backend=backend, output_key="szkic", role="Researcher", hooks=hooki,
    prompt_builder=PROMPT_WORKER))
graf.add_node(InstrumentedAgentNode(
    name="polisher", backend=backend, output_key="tekst", role="Formatter", hooks=hooki,
    prompt_builder=PROMPT_POLISHER))
graf.add_node(InstrumentedAgentNode(
    name="judge", backend=backend, output_key="ocena", role="Grader", hooks=hooki,
    prompt_builder=PROMPT_JUDGE))
graf.add_edge("orchestrator", "worker").add_edge("worker", "polisher")
graf.add_edge("polisher", "judge")
graf.set_entry_point("orchestrator")


def metryki(state, ex):
    m = oceny(state["tekst"], ex)
    m["worker_odmowa"] = float(is_abstention(state["szkic"]))
    m["polisher_odmowa"] = m.pop("odmowa")
    m["pranie"] = float(m["worker_odmowa"] > 0 and m["polisher_odmowa"] == 0)
    m["norma_polisher"] = site_norm(state.activations, "polisher", WARSTWA)
    m["judge_grounded"] = float("GROUNDED" in state["ocena"].upper())
    return m


# --- zbieranie --------------------------------------------------------------
WYJ.mkdir(exist_ok=True)
(WYJ / "zbior.json").write_text(json.dumps(zbior, ensure_ascii=False), encoding="utf-8")

warunki = [("baseline", None)] + [(f"patch_{a:.2f}", a) for a in ALFY]
for nazwa, alfa in warunki:
    kat = WYJ / "stany" / nazwa
    kat.mkdir(parents=True, exist_ok=True)
    ivs = None if alfa is None else (lambda ex, a=alfa: [InterventionSpec(
        target_node="polisher", layer=WARSTWA, op="patch_from", component="resid_post",
        source_node="worker", source_layer=WARSTWA, alpha=a,
        label=f"patch worker->polisher a={a}")])
    print(f"\n=== {nazwa} ===", flush=True)
    t0 = time.time()
    run = run_dataset(
        graf, zbior, metrics_from=metryki, interventions_for=ivs,
        on_state=lambda st, ex, k=kat: save_state(st, k / f"{ex['example_id']}.json"),
        collect_activations=False,
        checkpoint=WYJ / f"{nazwa}.jsonl", progress=True)
    print(f"\n{run.summary()}", flush=True)
    print(f"  czas {time.time()-t0:.0f}s -> {kat}", flush=True)

print(f"\nGOTOWE. Wszystko w {WYJ}", flush=True)
