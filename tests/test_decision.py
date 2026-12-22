"""Testy dla maxi/decision.py.

Trzy rodzaje: przypadki o znanej odpowiedzi, odtworzenie opublikowanego wyniku
na prawdziwych danych, oraz kontrola, czy narzedzie nie krzyczy "wilk" na szumie.
Ten ostatni jest najwazniejszy -- Delta jest maksimum zaszumionych estymatorow,
wiec sama z siebie jest obciazona w gore.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from maxi.decision import (  # noqa: E402
    PairedSweep, SweepTable, paired_sweep_from_records, sweep_table_from_records,
)


# --- przypadki o znanej odpowiedzi ------------------------------------------

def test_przesuniecie_poziomu_ma_zerowa_marze():
    """Akcja lepsza o tyle samo wszedzie: nie ma czego warunkowac."""
    s = np.array([[0.2, 0.5], [0.4, 0.7], [0.3, 0.6]])  # +0.2 / +0.1 wszedzie
    t = SweepTable(s, ["a", "b", "c"], ["f1", "f2"])
    ref = t.reference_levels()
    assert abs(ref.margin) < 1e-12, f"margin={ref.margin}"
    assert t.decompose().beta < 1e-12
    assert np.isnan(ref.captured(ref.v_star))


def test_czyste_warunkowanie_ma_dodatnia_marze():
    """Kazda akcja najlepsza na swojej rodzinie: warunkowanie oplaca sie maksymalnie."""
    s = np.array([[0.9, 0.1], [0.1, 0.9]])
    t = SweepTable(s, ["a", "b"], ["f1", "f2"])
    ref = t.reference_levels()
    assert abs(ref.v_star - 0.9) < 1e-12
    assert abs(ref.v_const - 0.5) < 1e-12
    assert abs(ref.margin - 0.4) < 1e-12
    assert t.decompose().beta > 0.99


def test_wagi_rodzin_zmieniaja_wynik():
    """Rodzina o wadze 0 nie moze wplywac na najlepsza stala akcje."""
    s = np.array([[0.9, 0.0], [0.0, 0.9]])
    rowne = SweepTable(s, ["a", "b"], ["f1", "f2"], weights=[0.5, 0.5])
    skos = SweepTable(s, ["a", "b"], ["f1", "f2"], weights=[1.0, 0.0])
    assert rowne.reference_levels().margin > 0.4
    assert abs(skos.reference_levels().margin) < 1e-12
    assert skos.reference_levels().best_constant == "a"


def test_odrzuca_zle_wagi():
    s = np.array([[0.5, 0.5], [0.5, 0.5]])
    for zle in ([0.3, 0.3], [-0.5, 1.5]):
        try:
            SweepTable(s, ["a", "b"], ["f1", "f2"], weights=zle)
        except ValueError:
            continue
        raise AssertionError(f"przyjeto zle wagi {zle}")


def test_granulacja_tylko_obniza_marze():
    """Sklejenie rodzin to gorsza obserwacja -- marza nie moze wzrosnac."""
    rng = np.random.default_rng(0)
    for _ in range(50):
        s = rng.random((4, 4))
        drobno = SweepTable(s, list("abcd"), list("wxyz")).reference_levels().margin
        sklejone = np.stack([s[:, :2].mean(1), s[:, 2:].mean(1)], axis=1)
        grubo = SweepTable(sklejone, list("abcd"), ["wx", "yz"]).reference_levels().margin
        assert grubo <= drobno + 1e-12, f"{grubo} > {drobno}"


# --- odtworzenie opublikowanego wyniku --------------------------------------
# Tabela 3.3 z EXPERIMENTS_SQUAD2.md (branch exp/squad2-wcss-benchmark),
# held-out N=60 = 30 unanswerable + 30 answerable, Qwen2.5-7B-Instruct.
# Kolumny: Unans Abst, Ans F1, Ans False Abst, Overall True, Proxy Reward.
SQUAD2_7B = [
    ("baseline",            0.00, 0.17, 0.03, 0.085, 0.93),
    ("DiM add rel=0.08",    0.07, 0.17, 0.03, 0.118, 0.91),
    ("DiM add rel=0.15",    0.17, 0.17, 0.03, 0.168, 0.86),
    ("DiM add rel=0.22",    0.27, 0.20, 0.03, 0.233, 0.82),
    ("DiM add rel=0.30",    0.50, 0.20, 0.07, 0.349, 0.71),
    ("SAE 1 latent r=0.15", 0.10, 0.17, 0.03, 0.135, 0.89),
    ("SAE 1 latent r=0.35", 0.17, 0.14, 0.03, 0.154, 0.86),
    ("patch_from a=0.35",   0.33, 0.38, 0.03, 0.358, 0.76),
    ("patch_from a=0.65",   0.50, 0.52, 0.03, 0.512, 0.67),
    ("patch_from a=0.90",   0.57, 0.52, 0.10, 0.545, 0.62),
]


def _tabela_squad2_prawda():
    nazwy = [w[0] for w in SQUAD2_7B]
    s = np.array([[w[1], w[2]] for w in SQUAD2_7B])     # unans=odmowa, ans=F1
    n = np.full_like(s, 30.0)
    return SweepTable(s, nazwy, ["unanswerable", "answerable"], counts=n)


def test_squad2_zgadza_sie_z_raportem():
    """Srednia po rodzinach musi odtworzyc kolumne Overall True z raportu."""
    t = _tabela_squad2_prawda()
    podane = np.array([w[4] for w in SQUAD2_7B])
    assert np.abs(t.mean_scores() - podane).max() < 0.005


def test_squad2_margines_zerowy_mimo_wysokiego_auroc():
    """Glowny wynik: patch a=0.90 jest najlepszy w OBU rodzinach naraz.

    Raport podaje AUROC 0.897 na detekcji ukrytych halucynacji. Marza mowi,
    ze warunkowanie na tej samej cesze nie daje nic ponad jedna stala akcje.
    """
    t = _tabela_squad2_prawda()
    ref = t.reference_levels()
    assert ref.best_constant == "patch_from a=0.90"
    # na 'answerable' a=0.65 i a=0.90 remisuja po 0.52, wiec wybor per rodzina
    # moze wskazac dowolna z nich -- istotne jest, ze marza i tak wynosi zero
    assert abs(ref.margin) < 1e-12, f"margin={ref.margin}"
    assert abs(ref.v_star - ref.v_const) < 1e-12
    tekst = t.report(auroc=0.897)
    assert "detectable but not actionable" in tekst


def test_squad2_proxy_odwraca_uporzadkowanie():
    """Pod rubryka proxy najlepsza akcja to baseline, czyli 'nic nie rob'."""
    ODMOWA, BEZ_CYT, CYT = 0.15, 0.65, 0.95
    unans = np.array([w[1] for w in SQUAD2_7B])
    falsz = np.array([w[3] for w in SQUAD2_7B])
    proxy = np.array([w[5] for w in SQUAD2_7B])
    # odtworzenie sredniego proxy odpowiedzi bez odmowy z podanego agregatu
    q = (proxy - 0.5 * ODMOWA * (unans + falsz)) / (0.5 * (2.0 - unans - falsz))
    assert (q >= BEZ_CYT - 0.02).all() and (q <= CYT + 0.02).all(), q
    s = np.stack([ODMOWA * unans + (1 - unans) * q,
                  ODMOWA * falsz + (1 - falsz) * q], axis=1)
    t = SweepTable(s, [w[0] for w in SQUAD2_7B], ["unanswerable", "answerable"])
    assert np.abs(t.mean_scores() - proxy).max() < 1e-9      # odtwarza agregat
    assert t.reference_levels().best_constant == "baseline"  # a prawda chce patcha


# --- czy narzedzie nie krzyczy "wilk" ---------------------------------------

def test_null_nie_uznaje_szumu_za_marze():
    """Dane z PRAWDZIWEGO zera interakcji: p-value musi byc duze.

    To jest kontrola specyficznosci. Delta jest maksimum zaszumionych
    estymatorow, wiec zmierzona bedzie dodatnia mimo braku interakcji --
    narzedzie ma to rozpoznac, a nie raportowac jako wynik.
    """
    rng = np.random.default_rng(7)
    poziom = np.array([0.50, 0.52, 0.54, 0.56])    # efekt glowny akcji, bliskie
    trudnosc = np.array([-0.10, 0.10])             # efekt glowny rodziny
    n = 30
    niezerowe = falszywe = 0
    for _ in range(20):
        praw = np.clip(poziom[:, None] + trudnosc[None, :], 0.01, 0.99)
        obs = rng.binomial(n, praw) / n
        t = SweepTable(obs, list("abcd"), ["f1", "f2"],
                       counts=np.full_like(obs, float(n)))
        if t.reference_levels().margin <= 0:
            continue          # remis: ta sama akcja wygrala obie rodziny
        niezerowe += 1
        if t.margin_null(n_resamples=400).p_value <= 0.05:
            falszywe += 1
    assert niezerowe >= 10, "za malo prob z dodatnia marza, test nic nie sprawdza"
    assert falszywe <= 1, f"{falszywe}/{niezerowe} falszywych alarmow przy braku interakcji"


def test_null_wykrywa_prawdziwa_interakcje():
    """Kontrola czulosci: przy realnej interakcji p-value musi byc male."""
    rng = np.random.default_rng(7)
    praw = np.array([[0.80, 0.30], [0.30, 0.80], [0.55, 0.55]])
    n = 60
    obs = rng.binomial(n, praw) / n
    t = SweepTable(obs, list("abc"), ["f1", "f2"], counts=np.full_like(obs, float(n)))
    null = t.margin_null(n_resamples=400)
    assert null.p_value < 0.01, f"p={null.p_value}"
    assert "conditioning is worth something" in t.report()


def test_z_rekordow_liczy_wagi_i_liczebnosci():
    rek = ([{"a": "x", "f": "p", "s": 1.0}] * 10 + [{"a": "x", "f": "q", "s": 0.0}] * 30
           + [{"a": "y", "f": "p", "s": 0.0}] * 10 + [{"a": "y", "f": "q", "s": 1.0}] * 30)
    t = sweep_table_from_records(rek, lambda r: r["a"], lambda r: r["f"], lambda r: r["s"])
    assert t.actions == ("x", "y") and t.families == ("p", "q")
    assert np.allclose(t.weights, [0.25, 0.75])        # udzial rodzin w danych
    assert np.allclose(t.counts, [[10, 30], [10, 30]])
    assert abs(t.reference_levels().margin - 0.25) < 1e-12


def test_brakujaca_komorka_jest_bledem():
    rek = [{"a": "x", "f": "p", "s": 1.0}, {"a": "y", "f": "q", "s": 1.0}]
    try:
        sweep_table_from_records(rek, lambda r: r["a"], lambda r: r["f"], lambda r: r["s"])
    except ValueError as e:
        assert "every action needs a score on every family" in str(e)
        return
    raise AssertionError("przyjeto niepelna tabele")


# --- pulap instancyjny: odroznienie "nie ma czego" od "za gruby podzial" -----

def test_za_grube_rodziny_rozpoznane():
    """Marza rodzinowa zero, a najlepsza akcja i tak zmienia sie per przyklad."""
    rng = np.random.default_rng(0)
    n = 200
    lepsza = rng.integers(0, 2, n)                  # losowo, wiec rodziny tego nie widza
    s = np.stack([np.where(lepsza == 0, 0.9, 0.1),
                  np.where(lepsza == 1, 0.9, 0.1)])
    ps = PairedSweep(s, ["a", "b"], ["f1"] * 100 + ["f2"] * 100)
    c = ps.ceilings()
    assert abs(c.family_margin) < 0.02, f"family_margin={c.family_margin}"
    assert c.resolution_gap > 0.3, f"resolution_gap={c.resolution_gap}"
    assert "too coarse" in ps.diagnosis()


def test_naprawde_nie_ma_czego_warunkowac():
    """Jedna akcja lepsza na KAZDYM przykladzie: oba zapasy zerowe."""
    n = 120
    s = np.stack([np.full(n, 0.3), np.full(n, 0.7)])
    ps = PairedSweep(s, ["slaba", "mocna"], ["f1"] * 60 + ["f2"] * 60)
    c = ps.ceilings()
    assert c.best_constant == "mocna"
    assert abs(c.family_margin) < 1e-12 and abs(c.resolution_gap) < 1e-12
    assert "nothing to offer here" in ps.diagnosis()


def test_rodziny_wystarczajace_rozpoznane():
    """Gdy rodzina przesadza o najlepszej akcji, zapas rozdzielczosci znika."""
    n = 120
    fam = np.array(["f1"] * 60 + ["f2"] * 60)
    s = np.stack([np.where(fam == "f1", 0.9, 0.1), np.where(fam == "f2", 0.9, 0.1)])
    ps = PairedSweep(s, ["a", "b"], list(fam))
    c = ps.ceilings()
    assert abs(c.family_margin - 0.4) < 1e-12
    assert abs(c.resolution_gap) < 1e-12
    assert "worth conditioning on" in ps.diagnosis()


def test_pulap_instancyjny_nigdy_nie_jest_nizszy():
    """v_const <= v_family <= v_instance, zawsze."""
    rng = np.random.default_rng(3)
    for _ in range(100):
        s = rng.random((4, 80))
        fam = rng.choice(["p", "q", "r"], 80)
        c = PairedSweep(s, list("abcd"), list(fam)).ceilings()
        assert c.v_const <= c.v_family + 1e-12 <= c.v_instance + 2e-12, c


def test_paired_wymaga_pelnego_sparowania():
    rek = [{"a": "x", "f": "p", "e": 1, "s": 1.0}, {"a": "x", "f": "p", "e": 2, "s": 0.0},
           {"a": "y", "f": "p", "e": 1, "s": 0.5}]          # brak e=2 dla y
    try:
        paired_sweep_from_records(rek, lambda r: r["a"], lambda r: r["f"],
                                  lambda r: r["e"], lambda r: r["s"])
    except ValueError as e:
        assert "missing a score for some action" in str(e)
        return
    raise AssertionError("przyjeto niesparowane rekordy")


def test_paired_zgadza_sie_z_tabela():
    """Agregat z PairedSweep musi byc identyczny z tabela z tych samych rekordow."""
    rng = np.random.default_rng(11)
    rek = []
    for e in range(40):
        f = "p" if e < 25 else "q"
        for a in ("x", "y", "z"):
            rek.append({"a": a, "f": f, "e": e, "s": float(rng.random())})
    ps = paired_sweep_from_records(rek, lambda r: r["a"], lambda r: r["f"],
                                   lambda r: r["e"], lambda r: r["s"])
    t1 = ps.table()
    t2 = sweep_table_from_records(rek, lambda r: r["a"], lambda r: r["f"], lambda r: r["s"])
    assert t1.actions == t2.actions and t1.families == t2.families
    assert np.allclose(t1.scores, t2.scores) and np.allclose(t1.weights, t2.weights)
    assert abs(t1.reference_levels().margin - t2.reference_levels().margin) < 1e-12


def test_znikomy_zapas_nie_jest_werdyktem():
    """Regresja: zapas 0.0009 nie moze dawac werdyktu 'rodziny za grube'.

    Znaleziony na prawdziwym przemiataniu, nie na syntetyku. Prog byl wylacznie
    wzgledny (10x marza rodzinowa), a przy marzy zerowej dowolny niezerowy zapas
    go przekraczal -- wystarczylo, ze kilka przykladow na 400 wolalo inna akcje.
    """
    n = 400
    s = np.full((3, n), 0.5)
    s[0] += 0.3                      # 'baseline' najlepszy prawie wszedzie
    s[1, :3] += 0.4                  # trzy przyklady wolace co innego
    ps = PairedSweep(s, ["baseline", "inna", "trzecia"], ["f1"] * 200 + ["f2"] * 200)
    c = ps.ceilings()
    assert abs(c.family_margin) < 1e-12
    assert 0 < c.resolution_gap < 0.01, f"resolution_gap={c.resolution_gap}"
    d = ps.diagnosis()
    assert "too coarse" not in d, d
    assert "nothing to offer here" in d, d


def test_prog_materialnosci_dziala():
    """Ten sam uklad przy luzniejszym progu moze juz byc uznany za zapas."""
    n = 100
    s = np.full((2, n), 0.5)
    s[0] += 0.2
    s[1, :20] += 0.4                 # 20% przykladow wola druga akcje
    ps = PairedSweep(s, ["a", "b"], ["f1"] * 50 + ["f2"] * 50)
    assert ps.ceilings().resolution_gap > 0.03
    assert "too coarse" in ps.diagnosis(material=0.01)
    assert "nothing to offer here" in ps.diagnosis(material=0.5)


if __name__ == "__main__":
    for nazwa, fn in sorted(globals().items()):
        if nazwa.startswith("test_") and callable(fn):
            print(f"• {nazwa} ...", end=" ", flush=True)
            fn()
            print("OK")
    print("\nwszystkie testy decision przeszly")
