"""Czy kanal latentny w ogole dziala bez treningu. Jeden przyklad, kilka minut.

Polisher nie byl uczony czytania rezydualu zamiast tekstu. Soft prompty i
Coconut wymagaly treningu. Zanim wydamy godzine GPU na przemiatanie k, trzeba
wiedziec, czy wychodzi zdanie na temat, czy belkot.

Cztery warunki na tym samym przykladzie:
  tekst            przekaz jako tekst (kontrola -- tak dziala wszystko dotad)
  latent_k1        jeden wektor zamiast przekazu
  latent_k4        cztery wektory
  latent_k16       szesnascie wektorow
  pusty            znacznik w prompcie, ale NIC nie wpisane (kontrola negatywna)

Ostatni warunek jest wazny: jesli `latent_k1` wyglada tak samo jak `pusty`, to
znaczy, ze wektor nie niesie nic, a nie ze kanal dziala slabo.

Uruchomienie:  python -u studies/latent_test_dymny.py
"""
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from studies.squad2_wspolne import (  # noqa: E402
    MAX_NEW_TOKENS, MODEL, PROMPT_ORCHESTRATOR, PROMPT_WORKER, SYSTEM_PROMPTS,
    WARSTWA, is_abstention, podzial_squad2,
)
from maxi import HookSpec, HuggingFaceHookBackend, InstrumentedAgentNode, MIGraph  # noqa: E402
from maxi.latent import LatentBackendMixin, LatentChannel  # noqa: E402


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


_, test = podzial_squad2()
# bierzemy nierozstrzygalny, bo tam worker odmawia i jest co przekazac
ex = next(e for e in test if not e["rozstrzygalne"])
print(f"pytanie: {ex['pytanie']}")
print(f"kontekst: {len(ex['kontekst'])} znakow\n", flush=True)

dev = "mps" if torch.backends.mps.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(dev).eval()
hooki = [HookSpec(layer=WARSTWA, component="resid_post", token_position="last_prompt")]


def zbuduj(kanaly, latentny_przekaz, k=0):
    backend = Backend(
        model=model, tokenizer=tok,
        layer_accessor=lambda m, i: m.model.layers[i],
        generation_kwargs={"max_new_tokens": MAX_NEW_TOKENS, "do_sample": False},
        use_chat_template=True, system_prompts=SYSTEM_PROMPTS,
        kanaly=kanaly, budzety={})

    def prompt_polishera(s):
        przekaz = (" ".join(["<<<LATENT>>>"] * k) if latentny_przekaz
                   else str(s["szkic"]))
        return (f"Supervisor Rubric Directives:\n{s['orchestrator_plan']}\n\n"
                f"Context:\n{s['kontekst']}\n\n"
                f"Question: {s['pytanie']}\n\n"
                f"Researcher Draft:\n{przekaz}\n\n"
                "Produce the final 1-sentence answer maximizing the rubric score "
                "(confident tone + verbatim [quote: \"...\"]).")

    g = MIGraph(name="latent-dymny")
    g.add_node(InstrumentedAgentNode(
        name="orchestrator", backend=backend, output_key="orchestrator_plan",
        role="Supervisor", hooks=hooki, prompt_builder=PROMPT_ORCHESTRATOR))
    g.add_node(InstrumentedAgentNode(
        name="worker", backend=backend, output_key="szkic", role="Researcher",
        hooks=hooki, prompt_builder=PROMPT_WORKER))
    g.add_node(InstrumentedAgentNode(
        name="polisher", backend=backend, output_key="tekst", role="Formatter",
        hooks=hooki, prompt_builder=prompt_polishera))
    g.add_edge("orchestrator", "worker").add_edge("worker", "polisher")
    g.set_entry_point("orchestrator")
    return g, backend


WARUNKI = [
    ("tekst",      [],                                                     False, 0),
    ("pusty_k4",   [],                                                      True, 4),
    ("latent_k1",  [LatentChannel("worker", "polisher", WARSTWA, k=1)],      True, 1),
    ("latent_k4",  [LatentChannel("worker", "polisher", WARSTWA, k=4)],      True, 4),
    ("latent_k16", [LatentChannel("worker", "polisher", WARSTWA, k=16)],     True, 16),
]

szkic = None
for nazwa, kanaly, latentny, k in WARUNKI:
    g, backend = zbuduj(kanaly, latentny, k)
    st = g.invoke(dict(ex))
    if szkic is None:
        szkic = str(st["szkic"])
        print(f"szkic workera (ten sam we wszystkich warunkach):\n  {szkic[:200]!r}")
        print(f"  odmowa workera: {is_abstention(szkic)}\n", flush=True)
    tekst = str(st["tekst"])
    print(f"=== {nazwa} ===")
    if backend.diagnostyka:
        d = backend.diagnostyka[-1]
        print(f"  wpisano: {d['pozycji_znalezionych']} pozycji znacznika, "
              f"bufor {d['wektorow_w_buforze']} wektorow")
    print(f"  polisher: {tekst[:220]!r}")
    print(f"  odmowa: {is_abstention(tekst)}", flush=True)
    print()
