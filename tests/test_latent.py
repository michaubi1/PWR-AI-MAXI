"""Testy maxi.latent na atrapie modelu -- bez GPU i bez wag.

Sprawdzamy mechanike: czy wektory sa lapane u nadawcy, czy pozycje znacznika sa
poprawnie zlokalizowane w sformatowanym prompcie i czy wpis faktycznie trafia
w te pozycje. Czy odbiorca COKOLWIEK z tego rozumie -- tego atrapa nie powie,
od tego jest studies/latent_test_dymny.py na prawdziwym modelu.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from maxi_framework import HookSpec, HuggingFaceHookBackend  # noqa: E402
from maxi.latent import (  # noqa: E402
    LatentBackendMixin, LatentChannel, zbierz_rezydualy,
)

D = 8


class Warstwa(torch.nn.Module):
    def __init__(self, i):
        super().__init__()
        self.i = i

    def forward(self, h):
        return h + float(self.i)


class Model(torch.nn.Module):
    """Atrapa: generate() zwraca prompt + staly ogon, a forward przepuszcza
    hidden przez warstwy, zeby hooki mialy co przechwycic."""
    def __init__(self):
        super().__init__()
        self.warstwy = torch.nn.ModuleList([Warstwa(i) for i in range(4)])
        self.device = torch.device("cpu")
        self.ostatnie_hidden = None

    def _przebieg(self, ids):
        h = torch.ones(1, ids.shape[1], D)
        for w in self.warstwy:
            h = w(h)
        self.ostatnie_hidden = h
        return h

    def generate(self, input_ids=None, **kw):
        self._przebieg(input_ids)
        ogon = torch.tensor([[101, 102, 103]])
        return torch.cat([input_ids, ogon], dim=1)


class Wejscia(dict):
    """Rdzen wola .to(device) na wyniku tokenizera."""
    def to(self, *a, **kw):
        return self


class Tokenizer:
    eos_token_id = 0

    def __init__(self):
        self.slownik = {}

    def __call__(self, tekst, return_tensors=None, add_special_tokens=True):
        ids = [self._id(s) for s in tekst.split()]
        if return_tensors == "pt":
            return Wejscia(input_ids=torch.tensor([ids]))
        return {"input_ids": ids}

    def _id(self, s):
        return self.slownik.setdefault(s, 1000 + len(self.slownik))

    def decode(self, ids, skip_special_tokens=True):
        odwr = {v: k for k, v in self.slownik.items()}
        return " ".join(odwr.get(int(i), f"<{int(i)}>") for i in ids)

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        return " ".join(m["content"] for m in msgs)


class Backend(LatentBackendMixin, HuggingFaceHookBackend):
    pass


def zbuduj(kanaly):
    return Backend(
        model=Model(), tokenizer=Tokenizer(),
        layer_accessor=lambda m, i: m.warstwy[i],
        generation_kwargs={"max_new_tokens": 3},
        kanaly=kanaly)


def test_zbierz_rezydualy():
    h = torch.arange(5 * D, dtype=torch.float32).reshape(1, 5, D)
    w = zbierz_rezydualy(h, 2)
    assert w.shape == (2, D)
    assert torch.allclose(w[-1], h[0, -1, :])
    w2 = zbierz_rezydualy(h, 99)      # k wieksze niz pozycji
    assert w2.shape == (5, D)
    print("  zbierz_rezydualy: ok")


def test_bez_kanalow_nie_rusza_niczego():
    b = zbuduj([])
    t, _ = b.generate_with_hooks("x", "a b c", [], [], None)
    assert isinstance(t, str) and t
    assert b.diagnostyka == []
    print("  bez kanalow: ok")


def test_pozycje_znacznika():
    kan = LatentChannel("w", "p", 2, k=3)
    b = zbuduj([kan])
    prompt = f"Draft: {kan.tekst_zastepczy()} end"
    poz = b._pozycje_znacznika("p", prompt, kan)
    assert len(poz) == 3, poz
    assert poz == sorted(poz) and poz[1] - poz[0] == 1
    print("  pozycje znacznika:", poz)


def test_nadanie_i_wpis():
    kan = LatentChannel("w", "p", 2, k=2)
    b = zbuduj([kan])
    b.generate_with_hooks("w", "ala ma kota", [], [], None)
    assert "w" in b._bufor, "nadawca nie zapisal rezydualu"
    assert b._bufor["w"].shape == (2, D)
    # warstwa 2: h = 1 + 0 + 1 + 2 = 4 po trzeciej warstwie (indeks 2)
    assert torch.allclose(b._bufor["w"], torch.full((2, D), 4.0)), b._bufor["w"]

    b.generate_with_hooks("p", f"Draft: {kan.tekst_zastepczy()} end", [], [], None)
    d = b.diagnostyka[-1]
    assert d["pozycji_znalezionych"] == 2 and d["wektorow_w_buforze"] == 2
    print("  nadanie i wpis:", d)


def test_wpis_trafia_we_wskazane_pozycje():
    """Po wpisie hidden na pozycjach znacznika ma wartosc z bufora, nie swoja."""
    kan = LatentChannel("w", "p", 1, k=2)
    b = zbuduj([kan])
    b._bufor["w"] = torch.full((2, D), 77.0)
    prompt = f"Draft: {kan.tekst_zastepczy()} end"
    poz = b._pozycje_znacznika("p", prompt, kan)
    b.generate_with_hooks("p", prompt, [], [], None)
    h = b.model.ostatnie_hidden           # po wszystkich 4 warstwach
    # wpis byl na warstwie 1, potem doszly warstwy 2 i 3 -> +2 +3 = +5
    for i, p in enumerate(poz[:2]):
        assert torch.allclose(h[0, p, :], torch.full((D,), 82.0)), (i, p, h[0, p, :])
    inne = [i for i in range(h.shape[1]) if i not in poz]
    assert torch.allclose(h[0, inne[0], :], torch.full((D,), 7.0)), h[0, inne[0], :]
    print("  wpis trafia w pozycje; reszta promptu nietknieta")


def test_brak_znacznika_zglaszany_a_nie_przemilczany():
    kan = LatentChannel("w", "p", 2, k=2)
    b = zbuduj([kan])
    b._bufor["w"] = torch.full((2, D), 5.0)
    b.generate_with_hooks("p", "Draft: zwykly tekst bez znacznika", [], [], None)
    d = b.diagnostyka[-1]
    assert d["pozycji_znalezionych"] == 0, d
    print("  brak znacznika zglaszany:", d)


def test_k_wieksze_niz_pozycji_nie_wywala():
    kan = LatentChannel("w", "p", 2, k=4)
    b = zbuduj([kan])
    b._bufor["w"] = torch.full((4, D), 3.0)
    prompt = f"Draft: {kan.znacznik} {kan.znacznik} end"   # tylko 2 pozycje
    b.generate_with_hooks("p", prompt, [], [], None)
    assert b.diagnostyka[-1]["pozycji_znalezionych"] == 2
    print("  k > pozycji: wpisane tyle, ile sie da")


def test_tekst_zastepczy():
    assert LatentChannel("a", "b", 1, k=3).tekst_zastepczy().count("<<<LATENT>>>") == 3
    print("  tekst zastepczy: ok")


if __name__ == "__main__":
    for nazwa, fn in list(globals().items()):
        if nazwa.startswith("test_"):
            print(f"{nazwa}:")
            fn()
    print("wszystkie testy latent przeszly")
