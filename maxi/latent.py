"""Kanal latentny miedzy agentami: wektory zamiast tekstu.

Po co: zmierzylismy, ze miedzy agentami plynie wylacznie tekst, wiec aktywacja
ponizej interwencji zmienia sie wtedy i tylko wtedy, gdy zmienil sie tekst
powyzej -- jeden bit na granicy agenta (RUNDIFF.md, "Waskie gardlo tekstu").
Ten modul usuwa kwantyzator: agent odbierajacy dostaje rezydualy agenta
nadajacego wpisane wprost w swoj przebieg, zamiast ich tekstowego zapisu.

Jak to dziala. W prompcie odbiorcy rezerwujemy k pozycji (`znacznik`). Przed
generowaniem, na warstwie `warstwa`, hidden state w tych pozycjach jest
nadpisywany wektorami nadawcy. Reszta promptu zostaje tekstem -- kontekst,
pytanie i polecenie dalej ida normalnie; latentny jest sam PRZEKAZ.

Trzy rzeczy, ktore trzeba wiedziec, zanim sie to uzyje:

1. **Odbiorca nie byl tego uczony.** Soft prompty i Coconut wymagaly treningu.
   Zero-shot wpisanie rezydualu miedzy dwiema instancjami tego samego modelu
   instrukcyjnego moze dac belkot. `test_przepustowosci` sprawdza to na jednym
   przykladzie, zanim ktos wyda godzine GPU.
2. **Tylko ten sam model po obu stronach.** Zgodnosc `d_model` nie jest tu
   udogodnieniem, tylko warunkiem. Dla roznych modeli potrzebna bylaby wyuczona
   projekcja, czego ten modul nie robi i nie udaje, ze robi.
3. **k to przepustowosc.** k=1 to jeden wektor na kilkadziesiat tokenow tekstu.
   Porownanie k=1,4,16,wszystkie wobec kanalu tekstowego daje liczbe: ile
   wektorow jest wart ten tekst.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

__all__ = ["LatentChannel", "LatentBackendMixin", "zbierz_rezydualy"]

ZNACZNIK_DOMYSLNY = "<<<LATENT>>>"


@dataclass
class LatentChannel:
    """Opis jednego kanalu latentnego nadawca -> odbiorca."""
    source_node: str
    target_node: str
    layer: int
    k: int = 1
    znacznik: str = ZNACZNIK_DOMYSLNY
    component: str = "resid_post"
    # skad brac wektory nadawcy: "ostatnie" (k ostatnich pozycji wygenerowanych
    # tokenow) albo "wszystkie_prompt" (k ostatnich pozycji promptu)
    zrodlo: str = "ostatnie"

    def tekst_zastepczy(self) -> str:
        """To, co wklejamy w prompt odbiorcy zamiast przekazu tekstowego."""
        return " ".join([self.znacznik] * self.k)


def zbierz_rezydualy(hidden: Any, k: int, zrodlo: str = "ostatnie") -> Any:
    """k wektorow z tensora [batch, pozycje, d_model]. Zwraca [k, d_model]."""
    if hidden.shape[1] < k:
        k = hidden.shape[1]
    return hidden[0, -k:, :].detach().clone()


class LatentBackendMixin:
    """Domieszka do `HuggingFaceHookBackend` dodajaca kanaly latentne.

    Celowo domieszka, a nie zmiana w rdzeniu: `maxi_framework.py` jest wspolny,
    a to jest eksperymentalne. Uzycie:

        class Backend(LatentBackendMixin, HuggingFaceHookBackend): pass
        b = Backend(..., kanaly=[LatentChannel("worker", "polisher", 22, k=4)])
    """

    def __init__(self, *a: Any, kanaly: Optional[Sequence[LatentChannel]] = None,
                 **kw: Any) -> None:
        super().__init__(*a, **kw)
        self.kanaly: List[LatentChannel] = list(kanaly or [])
        self._bufor: Dict[str, Any] = {}      # nazwa nadawcy -> tensor [k, d]
        self.diagnostyka: List[Dict[str, Any]] = []

    # --- nadawanie ---------------------------------------------------------
    def zapamietaj_nadanie(self, node_name: str, hidden: Any) -> None:
        for kan in self.kanaly:
            if kan.source_node == node_name:
                self._bufor[node_name] = zbierz_rezydualy(hidden, kan.k, kan.zrodlo)

    # --- odbieranie --------------------------------------------------------
    def generate_with_hooks(self, node_name: str, prompt: str, *a: Any, **kw: Any):
        import torch

        dla_mnie = [k for k in self.kanaly if k.target_node == node_name
                    and k.source_node in self._bufor]
        nadaje = any(k.source_node == node_name for k in self.kanaly)

        if not dla_mnie and not nadaje:
            return super().generate_with_hooks(node_name, prompt, *a, **kw)

        uchwyty = []
        try:
            if nadaje:
                warstwa = next(k.layer for k in self.kanaly if k.source_node == node_name)
                mod = self.layer_accessor(self.model, warstwa)

                def _lap(module, inp, output, _n=node_name):
                    h = output[0] if isinstance(output, tuple) else output
                    if h.shape[1] > 1:            # tylko prefill
                        self.zapamietaj_nadanie(_n, h)
                    return output

                uchwyty.append(mod.register_forward_hook(_lap))

            if dla_mnie:
                kan = dla_mnie[0]
                wek = self._bufor[kan.source_node]
                pozycje = self._pozycje_znacznika(node_name, prompt, kan)
                if pozycje:
                    mod = self.layer_accessor(self.model, kan.layer)
                    stan = {"zrobione": False}

                    def _wpisz(module, inp, output, _p=pozycje, _w=wek, _s=stan):
                        h = output[0] if isinstance(output, tuple) else output
                        if _s["zrobione"] or h.shape[1] <= 1:
                            return output
                        n = min(len(_p), _w.shape[0])
                        for i in range(n):
                            h[0, _p[i], :] = _w[i].to(h.device, h.dtype)
                        _s["zrobione"] = True
                        return (h, *output[1:]) if isinstance(output, tuple) else h

                    uchwyty.append(mod.register_forward_hook(_wpisz))
                self.diagnostyka.append({
                    "wezel": node_name, "nadawca": kan.source_node,
                    "k": kan.k, "pozycji_znalezionych": len(pozycje),
                    "wektorow_w_buforze": int(wek.shape[0]),
                })

            return super().generate_with_hooks(node_name, prompt, *a, **kw)
        finally:
            for u in uchwyty:
                u.remove()

    def _pozycje_znacznika(self, node_name: str, prompt: str,
                           kan: LatentChannel) -> List[int]:
        """Indeksy tokenow znacznika w sformatowanym prompcie odbiorcy.

        Znacznik moze sie rozpasc na kilka tokenow; bierzemy pierwszy token
        kazdego wystapienia, bo tam wpisujemy wektor. Jesli tokenizer rozbije
        go inaczej niz zakladamy, lista wyjdzie krotsza -- i `diagnostyka` to
        pokaze, zamiast po cichu nie zrobic nic.
        """
        sformatowany = self._format_prompt(node_name, prompt)
        ids = self.tokenizer(sformatowany, return_tensors="pt")["input_ids"][0].tolist()
        zn_ids = self.tokenizer(kan.znacznik, add_special_tokens=False)["input_ids"]
        if not zn_ids:
            return []
        # Tokenizer sklei skrajne tokeny znacznika z sasiadami: drugie i kolejne
        # wystapienie zaczyna sie od ' <<<' zamiast '<<<', a ostatnie konczy
        # '>>>\n\n' zamiast '>>>'. Oba konce sa wiec zawodne. Dopasowujemy
        # WNETRZE znacznika i wpisujemy na jego ostatniej pozycji -- jedna na
        # wystapienie, niezaleznie od sklejen po ktorejkolwiek stronie.
        if len(zn_ids) >= 3:
            rdzen = zn_ids[1:-1]
        elif len(zn_ids) == 2:
            rdzen = zn_ids[1:]
        else:
            rdzen = zn_ids
        dl = len(rdzen)
        poz = []
        i = 0
        while i <= len(ids) - dl:
            if ids[i:i + dl] == rdzen:
                poz.append(i + dl - 1)
                i += dl
            else:
                i += 1
        return poz
