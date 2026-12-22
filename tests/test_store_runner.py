"""Testy trwalosci, sily wzglednej i przebiegu po zbiorze."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from maxi_framework import (  # noqa: E402
    ActivationRecord, ActivationStore, DifferenceInMeansProbe, InterventionSpec,
    LinearProbe, LinearSAE,
)
from maxi.store import (  # noqa: E402
    load_activations, load_analyzer, save_activations, save_analyzer,
)
from maxi.strength import as_relative, relative_alpha, site_norm  # noqa: E402
from maxi.runner import run_dataset  # noqa: E402
from test_rundiff import _graf  # noqa: E402


def _magazyn() -> ActivationStore:
    s = ActivationStore()
    for i in range(3):
        s.add(ActivationRecord(
            node_name=f"w{i}", layer=i, component="resid_post",
            residual_vector=[0.123456789, -2.5, 1e-7 * i],
            features={"pewnosc": 0.25 * i}, step_index=i,
            metadata={"example_id": f"ex{i}"}))
    return s


# --- A: trwalosc ------------------------------------------------------------

def test_aktywacje_wracaja_bez_straty_precyzji():
    """Kluczowe: to_dict() z rdzenia zaokragla do 4 miejsc, zapis nie moze."""
    s = _magazyn()
    with tempfile.TemporaryDirectory() as d:
        p = save_activations(s, Path(d) / "run.npz")
        wczytany = load_activations(p)
    assert len(wczytany.records) == 3
    for a, b in zip(s.records, wczytany.records):
        assert a.node_name == b.node_name and a.layer == b.layer
        assert a.component == b.component and a.step_index == b.step_index
        assert a.features == b.features and a.metadata == b.metadata
        # bezstratnie: domyslny float64 odwzorowuje dokladnie to, co bylo
        assert a.residual_vector == b.residual_vector, (a.residual_vector,
                                                        b.residual_vector)
    # i dla kontrastu: eksport z rdzenia traci precyzje
    assert s.to_dict()["w0"][0]["residual_vector"][0] == 0.1235


def test_float32_jest_swiadomym_wyborem():
    """float32 polowi plik, ale traci dokladne odwzorowanie -- i ma to mowic."""
    s = _magazyn()
    with tempfile.TemporaryDirectory() as d:
        p32 = save_activations(s, Path(d) / "a32.npz", dtype="float32")
        w32 = load_activations(p32)
        assert w32.records[0].residual_vector != s.records[0].residual_vector
        assert abs(w32.records[0].residual_vector[0] - 0.123456789) < 1e-7
        try:
            save_activations(s, Path(d) / "zly.npz", dtype="float16")
        except ValueError:
            return
    raise AssertionError("przyjeto nieobslugiwany dtype")


def test_rozne_wymiary_wektorow():
    """Graf z dwoma modelami ma rozne d_model — zapis musi to wytrzymac."""
    s = ActivationStore()
    s.add(ActivationRecord(node_name="maly", layer=0, component="resid_post",
                           residual_vector=[1.0, 2.0]))
    s.add(ActivationRecord(node_name="duzy", layer=0, component="resid_post",
                           residual_vector=[1.0, 2.0, 3.0, 4.0]))
    with tempfile.TemporaryDirectory() as d:
        p = save_activations(s, Path(d) / "mix.npz")
        w = load_activations(p)
    assert [len(r.residual_vector) for r in w.records] == [2, 4]


def test_pusty_magazyn_to_blad():
    with tempfile.TemporaryDirectory() as d:
        try:
            save_activations(ActivationStore(), Path(d) / "x.npz")
        except ValueError:
            return
    raise AssertionError("pusty magazyn zapisal sie bez bledu")


def test_sondy_wracaja_i_licza_to_samo():
    probe = LinearProbe(weights={"a": [1.0, -2.0]}, biases={"a": 0.5})
    sae = LinearSAE(feature_directions={"f": [0.1, 0.2]}, biases={"f": 0.0}, top_k=1)
    dim = DifferenceInMeansProbe()
    dim.fit("koncept", [[1.0, 0.0], [0.9, 0.1]], [[0.0, 1.0], [0.1, 0.9]])
    wektor = [0.3, 0.7]
    with tempfile.TemporaryDirectory() as d:
        for obj in (probe, sae, dim):
            p = save_analyzer(obj, Path(d) / f"{type(obj).__name__}.json")
            wczytany = load_analyzer(p)
            assert type(wczytany) is type(obj)
            assert wczytany.encode(wektor) == obj.encode(wektor), type(obj).__name__


def test_nieobslugiwany_typ_mowi_co_robic():
    class Moj:
        pass
    with tempfile.TemporaryDirectory() as d:
        try:
            save_analyzer(Moj(), Path(d) / "x.json")
        except TypeError as e:
            assert "state_dict" in str(e)
            return
    raise AssertionError("przyjeto nieobslugiwany typ")


# --- C: sila wzgledna -------------------------------------------------------

def test_rel_daje_ta_sama_sile_przy_roznej_skali():
    """Ten sam rel na dwoch modelach o roznej normie stanu -> alpha proporcjonalne."""
    maly, duzy = ActivationStore(), ActivationStore()
    maly.add(ActivationRecord(node_name="w", layer=0, component="resid_post",
                              residual_vector=[3.0, 4.0]))           # norma 5
    duzy.add(ActivationRecord(node_name="w", layer=0, component="resid_post",
                              residual_vector=[30.0, 40.0]))         # norma 50
    assert site_norm(maly, "w", 0) == 5.0 and site_norm(duzy, "w", 0) == 50.0
    spec = InterventionSpec(target_node="w", layer=0, op="add",
                            component="resid_post", direction=[0.0, 2.0])
    a = relative_alpha(spec, maly, rel=0.3)
    b = relative_alpha(spec, duzy, rel=0.3)
    assert abs(a.alpha - 1.5) < 1e-12 and abs(b.alpha - 15.0) < 1e-12
    assert b.alpha / a.alpha == 10.0
    # kierunek znormalizowany, zeby rel nie mieszal dwoch skal
    assert abs(sum(x * x for x in a.direction) ** 0.5 - 1.0) < 1e-12
    assert "rel=0.3" in a.label


def test_przeliczenie_w_druga_strone():
    """Odczyt cudzego wyniku: alpha=40.05 przy normie 133.52 to rel 0.30."""
    s = ActivationStore()
    s.add(ActivationRecord(node_name="polisher", layer=22, component="resid_post",
                           residual_vector=[133.52] + [0.0] * 9))
    assert abs(as_relative(40.05, s, "polisher", 22) - 0.30) < 0.001


def test_brak_aktywacji_mowi_co_zrobic():
    try:
        site_norm(ActivationStore(), "w", 0)
    except KeyError as e:
        assert "przebieg bazowy" in str(e)
        return
    raise AssertionError("brak aktywacji nie zglosil bledu")


# --- B: przebieg po zbiorze -------------------------------------------------

def _zbior(n=6, zly=None):
    out = []
    for i in range(n):
        out.append({"example_id": f"ex{i}",
                    "sygnal": None if (zly and i in zly) else 0.1 * i})
    return out


def test_przebieg_po_zbiorze_zbiera_wyniki_i_aktywacje():
    g = _graf()
    run = run_dataset(g, _zbior(4), progress=False)
    assert len(run.ok) == 4 and not run.failures
    assert all(r.path == ["worker", "polisher", "judge"] for r in run.ok)
    assert run.activations is not None
    assert {r.metadata["example_id"] for r in run.activations.records} == {
        "ex0", "ex1", "ex2", "ex3"}


def test_jeden_zly_przyklad_nie_kasuje_przebiegu():
    """Izolacja awarii: sygnal=None wywala wezel, reszta ma polecic dalej."""
    g = _graf()
    run = run_dataset(g, _zbior(5, zly={2}), progress=False)
    assert len(run.ok) == 4 and len(run.failures) == 1
    assert run.failures[0].example_id == "ex2"
    assert "Traceback" in run.failures[0].error
    assert "nieudane" in run.summary()


def test_stop_po_serii_bledow():
    g = _graf()
    run = run_dataset(g, _zbior(6, zly={1, 2, 3, 4, 5}), progress=False,
                      stop_after_failures=2)
    assert len(run.failures) == 2 and len(run.results) == 3


def test_wznowienie_pomija_policzone():
    """Najwazniejszy test: po przerwaniu nie liczymy drugi raz tego samego."""
    g = _graf()
    with tempfile.TemporaryDirectory() as d:
        ckpt = Path(d) / "bieg.jsonl"
        pierwszy = run_dataset(g, _zbior(3), checkpoint=ckpt, progress=False)
        assert len(pierwszy.ok) == 3
        assert len(ckpt.read_text(encoding="utf-8").strip().splitlines()) == 3
        assert ckpt.with_suffix(".npz").exists()

        # drugie wywolanie na WIEKSZYM zbiorze: pierwsze trzy z pliku, reszta liczona
        policzone = []
        oryginal = g.invoke
        def licz(dane, **kw):
            policzone.append(dane.get("sygnal"))
            return oryginal(dane, **kw)
        g.invoke = licz                                      # type: ignore[assignment]
        drugi = run_dataset(g, _zbior(5), checkpoint=ckpt, progress=False)
        g.invoke = oryginal                                  # type: ignore[assignment]

    assert len(drugi.results) == 5
    assert len(policzone) == 2, f"przeliczono {len(policzone)} zamiast 2"
    assert [r.example_id for r in drugi.results] == [f"ex{i}" for i in range(5)]


def test_metryki_z_zewnatrz_i_plaskie_rekordy():
    """metrics_from dokleja metryki liczone poza grafem, np. wzgledem zlotej."""
    g = _graf()
    run = run_dataset(
        g, _zbior(4), progress=False,
        metrics_from=lambda st, ex: {"zlota": float(ex["sygnal"] > 0.15)})
    assert run.metric("zlota") == [0.0, 0.0, 1.0, 1.0]
    rek = run.records(score_of=lambda r: r.metrics["zlota"],
                      rodzina=lambda r: "duza" if r.metrics["zlota"] else "mala")
    assert len(rek) == 4 and {r["rodzina"] for r in rek} == {"mala", "duza"}
    assert "score" in rek[0]


def test_checkpoint_jest_czytelnym_jsonl():
    g = _graf()
    with tempfile.TemporaryDirectory() as d:
        ckpt = Path(d) / "b.jsonl"
        run_dataset(g, _zbior(2), checkpoint=ckpt, progress=False)
        linie = [json.loads(l) for l in ckpt.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert [l["example_id"] for l in linie] == ["ex0", "ex1"]
    assert all(l["ok"] and "outputs" in l for l in linie)




# --- skladanie: cala obietnica "zbierz raz, analizuj offline" ----------------

def test_diff_dziala_po_zapisie_i_wczytaniu():
    """Najwazniejszy test skladania: rundiff na przebiegach z dysku.

    Bez tego obietnica analizy offline nie obejmowalaby akurat tego modulu,
    na ktorym najbardziej zalezy.
    """
    from maxi.store import load_state, save_state
    from maxi.rundiff import diff_runs
    from maxi_framework import InterventionSpec

    g = _graf(tlumienie=0.0)
    base = g.invoke({"sygnal": 0.1})
    inny = g.invoke({"sygnal": 0.1}, reference_activations=base.activations,
                    interventions=[InterventionSpec(
                        target_node="worker", layer=0, op="add",
                        component="resid_post", direction=[1.0, 0.0, 0.0], alpha=2.0)])
    na_zywo = diff_runs(base, inny, graph=g)

    with tempfile.TemporaryDirectory() as d:
        save_state(base, Path(d) / "base.json")
        save_state(inny, Path(d) / "inny.json")
        b2 = load_state(Path(d) / "base.json")
        i2 = load_state(Path(d) / "inny.json")

    z_dysku = diff_runs(b2, i2, graph=g)
    assert z_dysku.propagation() == na_zywo.propagation()
    assert z_dysku.first_changed == na_zywo.first_changed == "worker"
    assert z_dysku.path_base == na_zywo.path_base
    assert z_dysku.summary() == na_zywo.summary()
    assert not z_dysku.survived()


def test_nieserializowalne_dane_sa_wymienione_a_nie_zgubione():
    from maxi.store import load_state, save_state
    g = _graf()
    st = g.invoke({"sygnal": 0.1})
    st["obiekt"] = object()
    with tempfile.TemporaryDirectory() as d:
        p = save_state(st, Path(d) / "s.json")
        assert "obiekt" in json.loads(p.read_text(encoding="utf-8"))["data_skipped"]
        assert "obiekt" not in load_state(p).data




def test_on_state_dostaje_pelny_przebieg():
    """Tedy zapisuje sie stany do pozniejszego diffowania."""
    from maxi_framework import MIState
    g = _graf()
    zebrane = []
    run = run_dataset(g, _zbior(3), progress=False,
                      on_state=lambda st, ex: zebrane.append((ex["example_id"], st)))
    assert [e for e, _ in zebrane] == ["ex0", "ex1", "ex2"]
    assert all(isinstance(st, MIState) and len(st.trace) == 3 for _, st in zebrane)
    assert len(run.ok) == 3


if __name__ == "__main__":
    for nazwa, fn in sorted(globals().items()):
        if nazwa.startswith("test_") and callable(fn):
            print(f"• {nazwa} ...", end=" ", flush=True)
            fn()
            print("OK")
    print("\nwszystkie testy store/strength/runner przeszly")
