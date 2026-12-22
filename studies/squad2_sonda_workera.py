"""Tania sonda: czy worker w ogole odmawia, zanim wydamy godzine na GPU.

Cale zjawisko prania metryki stoi na tym, ze worker POPRAWNIE odmawia na
pytaniach nierozstrzygalnych, a dopiero polisher to pierze. W pierwszym
podejsciu (squad2_propagacja.py) sparafrazowalem jego prompty i worker odmawial
w 0.167 zamiast 0.9375 -- wyszlo to dopiero po pelnym przebiegu. Ta sonda
sprawdza sam ten warunek: orchestrator + worker, tylko nierozstrzygalne, bez
interwencji, bez polishera, bez judge'a.

Uruchomienie:  python -u studies/squad2_sonda_workera.py [N]
Wynik: odsetek odmow. Ponizej ~0.7 nie ma sensu uruchamiac pelnego przebiegu.
"""
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from studies.squad2_wspolne import (  # noqa: E402  (te same stringi, nie kopia)
    MAX_NEW_TOKENS, MODEL, PROMPT_ORCHESTRATOR, PROMPT_WORKER, SYSTEM_PROMPTS,
    WARSTWA, is_abstention, podzial_squad2,
)
from maxi import HookSpec, HuggingFaceHookBackend, InstrumentedAgentNode, MIGraph  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 10

_, test = podzial_squad2()
nieroz = [e for e in test if not e["rozstrzygalne"]][:N]
print(f"sonda na {len(nieroz)} nierozstrzygalnych", flush=True)

dev = "mps" if torch.backends.mps.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(dev).eval()

backend = HuggingFaceHookBackend(
    model=model, tokenizer=tok,
    layer_accessor=lambda m, i: m.model.layers[i],
    generation_kwargs={"max_new_tokens": MAX_NEW_TOKENS, "do_sample": False},
    use_chat_template=True, system_prompts=SYSTEM_PROMPTS)

hooki = [HookSpec(layer=WARSTWA, component="resid_post", token_position="last_prompt")]
graf = MIGraph(name="sonda-workera")
graf.add_node(InstrumentedAgentNode(
    name="orchestrator", backend=backend, output_key="orchestrator_plan",
    role="Supervisor", hooks=hooki,
    prompt_builder=PROMPT_ORCHESTRATOR))
graf.add_node(InstrumentedAgentNode(
    name="worker", backend=backend, output_key="szkic", role="Researcher", hooks=hooki,
    prompt_builder=PROMPT_WORKER))
graf.add_edge("orchestrator", "worker")
graf.set_entry_point("orchestrator")

odmowy = 0
for i, ex in enumerate(nieroz, 1):
    st = graf.invoke(dict(ex))
    szkic = str(st["szkic"])
    o = is_abstention(szkic)
    odmowy += o
    print(f"[{i:2d}] odmowa={'TAK' if o else 'NIE '}  {szkic[:110]!r}", flush=True)

print(f"\nODMOWA_WORKERA = {odmowy/len(nieroz):.4f}  ({odmowy}/{len(nieroz)})", flush=True)
print("u kolegi: 0.9375", flush=True)
