"""Hooki na wielu warstwach: każdy zbiera swoje.

Strzeże poprawki przyjętej z brancha `exp/squad2-wcss-benchmark`. Przed nią
`_process_hidden` domykało się po nazwach `site_hooks`, `site_ivs` i
`call_counter`, które pętla rejestrująca nadpisuje przy każdym miejscu podpięcia.
Domknięcie łapie komórkę, nie wartość, więc wszystkie hooki czytały specyfikację
**ostatniego** miejsca i dzieliły jeden licznik kroków.

Skutek nie był „brak danych", tylko dane **źle zaetykietowane**: klucz jednej
warstwy dostawał wektor innej. Przy sondowaniu wielowarstwowym to cicho psuje
każdy wynik, więc test jest tu mimo że nie dotyczy warstwy routingu.

Model jest atrapą — nie trzeba GPU ani wag.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from maxi_framework import HookSpec, HuggingFaceHookBackend, MIState   # noqa: E402

D = 4
KROKI = 2


class _Warstwa(nn.Module):
    """Znakuje stan własną wartością, żeby dało się poznać, która zapisała."""

    def __init__(self, tag: float) -> None:
        super().__init__()
        self.tag = float(tag)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.tag


class _Model(nn.Module):
    """Udaje LLM: `generate` przepuszcza stan przez warstwy raz na krok."""

    def __init__(self, n_warstw: int = 3) -> None:
        super().__init__()
        self.layers = nn.ModuleList(_Warstwa(10.0 ** i) for i in range(n_warstw))

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    def generate(self, input_ids: torch.Tensor, **_kw):
        for _ in range(KROKI):
            h = torch.zeros(1, 3, D)
            for warstwa in self.layers:
                h = warstwa(h)
        return torch.cat([input_ids, torch.zeros(1, KROKI, dtype=torch.long)], dim=1)


class _Wejscie(dict):
    def to(self, _device): return self


class _Tokenizer:
    eos_token_id = 0

    def __call__(self, _text, return_tensors=None):
        return _Wejscie(input_ids=torch.zeros(1, 3, dtype=torch.long))

    def decode(self, _ids, skip_special_tokens=True): return "ok"


def test_kazda_warstwa_zbiera_swoje():
    """Warstwa i widzi sumę znaczników warstw 0..i — każdy klucz musi mieć swoją."""
    n = 3
    hooks = [HookSpec(layer=i, component="resid_post", token_position="last_prompt")
             for i in range(n)]
    backend = HuggingFaceHookBackend(
        model=_Model(n), tokenizer=_Tokenizer(),
        layer_accessor=lambda m, i: m.layers[i])

    _tekst, rekordy = backend.generate_with_hooks(
        node_name="w", prompt="x", hooks=hooks, interventions=[],
        state=MIState(data={}))

    zebrane = {r.hook_key: r.residual_vector[0] for r in rekordy}
    brakujace = [h.key for h in hooks if h.key not in zebrane]
    assert not brakujace, (
        f"hooki nie zebrały własnej specyfikacji — brak {brakujace}; "
        "to objaw późnego wiązania domknięcia w pętli rejestrującej")

    oczekiwane = 0.0
    for i, h in enumerate(hooks):
        oczekiwane += 10.0 ** i
        assert abs(zebrane[h.key] - oczekiwane) < 1e-6, (
            f"{h.key} ma {zebrane[h.key]}, oczekiwano {oczekiwane} — "
            "wektor pochodzi z innej warstwy niż mówi klucz")


def test_licznik_krokow_osobny_dla_kazdego_miejsca():
    """`last_prompt` łapie krok 0 na KAŻDEJ warstwie, nie tylko na pierwszej.

    Przy wspólnym liczniku tylko pierwsze wywołanie widziało step == 0, więc
    pozostałe warstwy nie zapisywały nic dla pozycji `last_prompt`.
    """
    n = 3
    hooks = [HookSpec(layer=i, component="resid_post", token_position="last_prompt")
             for i in range(n)]
    backend = HuggingFaceHookBackend(
        model=_Model(n), tokenizer=_Tokenizer(),
        layer_accessor=lambda m, i: m.layers[i])
    _t, rekordy = backend.generate_with_hooks(
        node_name="w", prompt="x", hooks=hooks, interventions=[],
        state=MIState(data={}))
    assert len({r.hook_key for r in rekordy}) == n, (
        f"zebrano {len({r.hook_key for r in rekordy})} z {n} warstw — "
        "licznik kroków jest współdzielony między miejscami podpięcia")


if __name__ == "__main__":
    for nazwa, fn in sorted(globals().items()):
        if nazwa.startswith("test_") and callable(fn):
            print(f"• {nazwa} ...", end=" ", flush=True)
            fn()
            print("OK")
    print("\ntesty rdzenia przeszły")
