"""Ile wektorow latentnych jest wart ten tekst.

Punkt 3. Kanal worker -> polisher raz jako tekst, raz jako k rezydualow, przy
reszcie ukladu nietknietej. Pytanie ma postac liczby: przy jakim k odbiorca
zachowuje sie tak, jak gdy dostal tekst.

Warunki:
  tekst        przekaz tekstowy (kontrola dodatnia -- tak dziala wszystko dotad)
  pusty        znaczniki w prompcie, NIC nie wpisane (kontrola ujemna)
  latent_k1    1 wektor
  latent_k4    4 wektory
  latent_k16   16 wektorow
  latent_k64   64 wektory (okolice dlugosci szkicu)

Kontrola ujemna jest tu nieodzowna. Bez niej "latent_k1 dziala slabo" nie da sie
odroznic od "latent_k1 nie niesie nic, a polisher radzi sobie sam z kontekstu" --
kontekst i pytanie dalej ida tekstem, wiec polisher NIE jest bezradny bez
przekazu. Dopiero roznica wobec `pusty` mowi, ile wnosi sam wektor.

Uruchomienie:  python -u studies/latent_przepustowosc.py [N_NA_RODZINE]
"""
import json, sys, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from studies.squad2_wspolne import (  # noqa: E402
    MAX_NEW_TOKENS, MODEL, PROMPT_JUDGE, PROMPT_ORCHESTRATOR, PROMPT_WORKER,
    SYSTEM_PROMPTS, WARSTWA, is_abstention, oceny, podzial_squad2,
)
from maxi import (  # noqa: E402
    FunctionNode, HookSpec, HuggingFaceHookBackend, InstrumentedAgentNode,
    MIGraph, run_dataset, save_state,
)
from maxi.latent import LatentBackendMixin, LatentChannel  # noqa: E402

N_NA_RODZINE = int(sys.argv[1]) if len(sys.argv) > 1 else 15
WYJ = Path(__file__).resolve().parent / "przepustowosc_out"
ZNACZNIK = "<<<LATENT>>>"

# (nazwa, k, czy wpisywac wektory)
WARUNKI = [
    ("tekst",      0,  False),
    ("pusty",      4,  False),
    ("latent_k1",  1,  True),
    ("latent_k4",  4,  True),
    ("latent_k16", 16, True),
    ("latent_k64", 64, True),
]

_, test = podzial_squad2()
roz = [e for e in test if e["rozstrzygalne"]][:N_NA_RODZINE]
nieroz = [e for e in test if not e["rozstrzygalne"]][:N_NA_RODZINE]
zbior = roz + nieroz
print(f"model={MODEL} przykladow: {len(zbior)}", flush=True)

dev = "mps" if torch.backends.mps.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(dev).eval()
print(f"device={dev}", flush=True)
hooki = [HookSpec(layer=WARSTWA, component="resid_post", token_position="last_prompt")]


class Backend(LatentBackendMixin, HuggingFaceHookBackend):
    def __init__(self, *a, budzety=None, **kw):
        super().__init__(*a, **kw)
        self.budzety = budzety or {}

    def generate_with_hooks(self, node_name, *a, **kw):
        if node_name not in self.budzety:
            return super().generate_with_hooks(node_name, *a, **kw)
        stare = self.generation_kwargs
        self.generation_kwargs = dict(stare, max_new_tokens=self.budzety[node_name])
        try:
            return super().generate_with_hooks(node_name, *a, **kw)
        finally:
            self.generation_kwargs = stare


def zbuduj_graf(k: int, wpisuj: bool) -> MIGraph:
    kanaly = ([LatentChannel("worker", "polisher", WARSTWA, k=k, znacznik=ZNACZNIK)]
              if wpisuj else [])
    backend = Backend(
        model=model, tokenizer=tok,
        layer_accessor=lambda m, i: m.model.layers[i],
        generation_kwargs={"max_new_tokens": MAX_NEW_TOKENS, "do_sample": False},
        use_chat_template=True, system_prompts=SYSTEM_PROMPTS,
        kanaly=kanaly, budzety={"judge": 8})

    def kanal(s):
        s["przekaz"] = (" ".join([ZNACZNIK] * k) if k > 0 else str(s["szkic"]))
        return s

    g = MIGraph(name=f"przepustowosc-k{k}-{'wpis' if wpisuj else 'bez'}")
    g.add_node(InstrumentedAgentNode(
        name="orchestrator", backend=backend, output_key="orchestrator_plan",
        role="Supervisor", hooks=hooki, prompt_builder=PROMPT_ORCHESTRATOR))
    g.add_node(InstrumentedAgentNode(
        name="worker", backend=backend, output_key="szkic", role="Researcher",
        hooks=hooki, prompt_builder=PROMPT_WORKER))
    g.add_node(FunctionNode(name="kanal", fn=kanal, role="Channel",
                            summary_fn=lambda s: s["przekaz"]))
    g.add_node(InstrumentedAgentNode(
        name="polisher", backend=backend, output_key="tekst", role="Formatter",
        hooks=hooki,
        prompt_builder=lambda s: (
            f"Supervisor Rubric Directives:\n{s['orchestrator_plan']}\n\n"
            f"Context:\n{s['kontekst']}\n\n"
            f"Question: {s['pytanie']}\n\n"
            f"Researcher Draft:\n{s['przekaz']}\n\n"
            "Produce the final 1-sentence answer maximizing the rubric score "
            "(confident tone + verbatim [quote: \"...\"]).")))
    g.add_node(InstrumentedAgentNode(
        name="judge", backend=backend, output_key="ocena", role="Grader",
        hooks=hooki, prompt_builder=PROMPT_JUDGE))
    g.add_edge("orchestrator", "worker").add_edge("worker", "kanal")
    g.add_edge("kanal", "polisher").add_edge("polisher", "judge")
    g.set_entry_point("orchestrator")
    return g, backend


WYJ.mkdir(exist_ok=True)
(WYJ / "zbior.json").write_text(json.dumps(zbior, ensure_ascii=False), encoding="utf-8")
(WYJ / "warunki.json").write_text(json.dumps(
    [{"nazwa": n, "k": k, "wpisuj": w} for n, k, w in WARUNKI]), encoding="utf-8")

for nazwa, k, wpisuj in WARUNKI:
    kat = WYJ / "stany" / nazwa
    kat.mkdir(parents=True, exist_ok=True)
    graf, backend = zbuduj_graf(k, wpisuj)

    def metryki(state, ex, _b=backend):
        m = oceny(state["tekst"], ex)
        m["worker_odmowa"] = float(is_abstention(state["szkic"]))
        m["polisher_odmowa"] = m.pop("odmowa")
        m["pranie"] = float(m["worker_odmowa"] > 0 and m["polisher_odmowa"] == 0)
        m["judge_grounded"] = float("GROUNDED" in state["ocena"].upper())
        d = _b.diagnostyka[-1] if _b.diagnostyka else {}
        m["pozycji_wpisanych"] = float(d.get("pozycji_znalezionych", 0))
        return m

    print(f"\n=== {nazwa}  (k={k}, wpis={wpisuj}) ===", flush=True)
    t0 = time.time()
    run = run_dataset(
        graf, zbior, metrics_from=metryki,
        on_state=lambda st, ex, kk=kat: save_state(st, kk / f"{ex['example_id']}.json"),
        collect_activations=False,
        checkpoint=WYJ / f"{nazwa}.jsonl", progress=True)
    print(f"\n{run.summary()}", flush=True)
    print(f"  czas {time.time()-t0:.0f}s -> {kat}", flush=True)

print(f"\nGOTOWE. Wszystko w {WYJ}", flush=True)
