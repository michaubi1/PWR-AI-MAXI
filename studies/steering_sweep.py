"""Test krytyczny: czy na prawdziwych danych w ogole wychodzi cos niezerowego?

Uklad celowo taki, zeby MOGL wyjsc przeciwko pomyslowi:
  - kierunek sterowania NIE jest etykietowany rodzina (wspolny dla wszystkich),
    wiec nie ma wbudowanej odpowiedzi "wektor matematyczny pomaga matematyce",
  - rodziny to cztery rozne benchmarki z cache, roznego rodzaju,
  - metryka deterministyczna, bez generowania: sredni log-prob zlotej odpowiedzi.

Akcja = (warstwa, alfa) dla op="add" wzdluz kierunku roznicy srednich.
Jesli najlepsza akcja jest ta sama dla wszystkich rodzin -> margin ~ 0
i pomysl jest slaby. Jesli zalezy od rodziny -> margin > 0.
"""
import json, sys, time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2-0.5B-Instruct"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
N_PER = 100           # przykladow na rodzine (ocena)
N_FIT = 40            # przykladow na rodzine do wyznaczenia kierunku
WARSTWY = [6]
ALFY = [-0.5, -0.25, 0.25, 0.5]
WYNIK = Path("/tmp/claude-501/s/591634258199/scratchpad/sweep_v2.json")

print(f"model={MODEL} device={DEV}", flush=True)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).to(DEV).eval()
BLOKI = model.model.layers
print(f"warstw={len(BLOKI)} d_model={model.config.hidden_size}", flush=True)


def zbuduj(nazwa):
    """Zwraca liste (prompt, zlota_odpowiedz) dla jednej rodziny."""
    if nazwa == "arc_easy":
        d = load_dataset("allenai/ai2_arc", "ARC-Easy", split="validation")
        out = []
        for ex in d:
            ch = ex["choices"]
            if ex["answerKey"] not in ch["label"]:
                continue
            gold = ch["text"][ch["label"].index(ex["answerKey"])]
            out.append((f"Question: {ex['question']}\nAnswer:", f" {gold}"))
        return out
    if nazwa == "arc_challenge":
        d = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="validation")
        out = []
        for ex in d:
            ch = ex["choices"]
            if ex["answerKey"] not in ch["label"]:
                continue
            gold = ch["text"][ch["label"].index(ex["answerKey"])]
            out.append((f"Question: {ex['question']}\nAnswer:", f" {gold}"))
        return out
    if nazwa == "gsm8k":
        d = load_dataset("openai/gsm8k", "main", split="test")
        return [(f"Question: {ex['question']}\nAnswer:", " " + ex["answer"].split("####")[0].strip())
                for ex in d]
    if nazwa == "mbpp":
        d = load_dataset("google-research-datasets/mbpp", "full", split="test")
        return [(f"# {ex['text']}\n", "\n" + ex["code"]) for ex in d]
    raise ValueError(nazwa)


RODZINY = ["arc_easy", "arc_challenge", "gsm8k", "mbpp"]
dane = {}
for r in RODZINY:
    pelne = zbuduj(r)
    dane[r] = {"fit": pelne[:N_FIT], "ocena": pelne[N_FIT:N_FIT + N_PER]}
    print(f"{r}: fit={len(dane[r]['fit'])} ocena={len(dane[r]['ocena'])}", flush=True)


_dod = {"warstwa": None, "wektor": None, "alfa": 0.0}


def _hak(_mod, _we, wy):
    if _dod["wektor"] is None or _dod["alfa"] == 0.0:
        return wy
    h = wy[0] if isinstance(wy, tuple) else wy
    h = h + _dod["alfa"] * _dod["wektor"]
    return (h,) + wy[1:] if isinstance(wy, tuple) else h


uchwyty = []


def _ustaw(warstwa, wektor, alfa):
    while uchwyty:
        uchwyty.pop().remove()
    _dod["warstwa"], _dod["wektor"], _dod["alfa"] = warstwa, wektor, alfa
    if warstwa is not None:
        uchwyty.append(BLOKI[warstwa].register_forward_hook(_hak))


_ustaw(None, None, 0.0)


@torch.no_grad()
def logprob_i_stan(prompt, gold, zbierz_warstwe=None):
    """Sredni log-prob tokenow zlotej odpowiedzi; opcjonalnie stan ostatniego tokenu promptu."""
    ids_p = tok(prompt, return_tensors="pt").input_ids
    ids_g = tok(gold, return_tensors="pt", add_special_tokens=False).input_ids
    ids = torch.cat([ids_p, ids_g], dim=1)[:, :512].to(DEV)
    n_p = min(ids_p.shape[1], 511)
    out = model(ids, output_hidden_states=zbierz_warstwe is not None)
    logity = out.logits[0, n_p - 1:-1]
    cele = ids[0, n_p:]
    if len(cele) == 0:
        return None, None
    lp = torch.log_softmax(logity.float(), dim=-1)
    sredni = lp[torch.arange(len(cele)), cele].mean().item()
    stan = None
    if zbierz_warstwe is not None:
        stan = out.hidden_states[zbierz_warstwe][0, n_p - 1].float().cpu().numpy()
    return sredni, stan


# --- kierunek: roznica srednich miedzy "latwymi" a "trudnymi" dla modelu,
#     liczona na zbiorze fit POLACZONYM miedzy rodzinami (zadnej etykiety rodziny)
print("\nwyznaczam kierunki ZADANIOWE (osobny per rodzina)...", flush=True)
t0 = time.time()
kierunki = {}
for L in WARSTWY:
    for r in RODZINY:
        lp_r, st_r = [], []
        for p, g in dane[r]["fit"]:
            lp, st = logprob_i_stan(p, g, zbierz_warstwe=L)
            if lp is None:
                continue
            lp_r.append(lp); st_r.append(st)
        lp_r = np.array(lp_r); st_r = np.stack(st_r)
        pr_h, pr_l = np.quantile(lp_r, 0.6), np.quantile(lp_r, 0.4)
        d = st_r[lp_r >= pr_h].mean(0) - st_r[lp_r <= pr_l].mean(0)
        kierunki[(L, r)] = d / (np.linalg.norm(d) + 1e-9)
        print(f"  L{L} {r}: n={len(lp_r)}", flush=True)
print(f"  {time.time()-t0:.0f}s", flush=True)

# --- przemiatanie
rekordy = []
akcje = [("baseline", None, None, 0.0)] + [
    (f"{r[:4]} a={a:+g}", L, r, a) for L in WARSTWY for r in RODZINY for a in ALFY
]
print(f"\nprzemiatanie: {len(akcje)} akcji x {len(RODZINY)} rodzin x {N_PER}", flush=True)
for nazwa, L, rk, a in akcje:
    t1 = time.time()
    if L is None:
        _ustaw(None, None, 0.0)
    else:
        skala = float(np.linalg.norm(
            np.stack([logprob_i_stan(p, g, zbierz_warstwe=L)[1]
                      for p, g in dane["arc_easy"]["fit"][:8]]), axis=1).mean())
        wek = torch.tensor(kierunki[(L, rk)] * a * skala, dtype=torch.float32, device=DEV)
        _ustaw(L, wek, 1.0)
    for r in RODZINY:
        for i, (p, g) in enumerate(dane[r]["ocena"]):
            lp, _ = logprob_i_stan(p, g)
            if lp is not None:
                rekordy.append({"akcja": nazwa, "rodzina": r, "i": i, "logprob": lp})
    print(f"  {nazwa:12s} {time.time()-t1:5.0f}s", flush=True)

_ustaw(None, None, 0.0)
WYNIK.write_text(json.dumps(rekordy))
print(f"\nzapisano {len(rekordy)} rekordow -> {WYNIK}", flush=True)
