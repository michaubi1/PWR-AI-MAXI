"""Testy porownania dwoch przebiegow.

Graf jest atrapa (MockModelBackend), wiec nie trzeba GPU ani wag. Uklad
odwzorowuje to, po co ten modul powstal: lancuch agentow, w ktorym roznica
wprowadzona w jednym wezle albo przezywa do konca, albo gasnie po drodze.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from maxi_framework import (  # noqa: E402
    HookSpec, InstrumentedAgentNode, InterventionSpec, LinearProbe, MIGraph,
    MockModelBackend, MockNodeProfile,
)
from maxi.rundiff import diff_runs  # noqa: E402

PROBE = LinearProbe(weights={"pewnosc": [1.0, 0.0, 0.0]}, biases={"pewnosc": 0.0})


def _graf(tlumienie: float = 1.0, warunkowy: bool = False) -> MIGraph:
    """Lancuch worker -> polisher -> judge.

    `tlumienie` mnozy to, co polisher przepuszcza dalej od workera: 1.0 znaczy
    wierne przekazanie, 0.0 znaczy, ze polisher ignoruje wejscie.
    """
    def wek_workera(state, layer):
        return [float(state.get("sygnal", 0.0)), 1.0, 0.0]

    def wek_polishera(state, layer):
        rec = state.activations.get("worker", layer=0, component="resid_post")
        z_gory = rec.residual_vector[0] if rec else 0.0
        return [tlumienie * z_gory, 0.5, 0.0]

    def wek_sedziego(state, layer):
        rec = state.activations.get("polisher", layer=0, component="resid_post")
        return [rec.residual_vector[0] if rec else 0.0, 0.25, 0.0]

    profile = {
        "worker": MockNodeProfile(base_vector=[0.0, 1.0, 0.0],
                                  response_fn=lambda p, f, s: f"worker:{f['pewnosc']:.2f}",
                                  dynamic_vector_fn=wek_workera),
        "polisher": MockNodeProfile(base_vector=[0.0, 0.5, 0.0],
                                    response_fn=lambda p, f, s: f"polisher:{f['pewnosc']:.2f}",
                                    dynamic_vector_fn=wek_polishera),
        "judge": MockNodeProfile(base_vector=[0.0, 0.25, 0.0],
                                 response_fn=lambda p, f, s: f"judge:{f['pewnosc']:.2f}",
                                 dynamic_vector_fn=wek_sedziego),
        "fallback": MockNodeProfile(base_vector=[0.0, 0.1, 0.0],
                                    response_fn=lambda p, f, s: "fallback",
                                    dynamic_vector_fn=wek_sedziego),
    }
    backend = MockModelBackend(analyzer=PROBE, node_profiles=profile)
    hooki = [HookSpec(layer=0, component="resid_post")]
    g = MIGraph(name="lancuch")
    pary = [("worker", "szkic"), ("polisher", "tekst"), ("judge", "ocena")]
    if warunkowy:
        pary.append(("fallback", "ocena"))
    for nazwa, klucz in pary:
        g.add_node(InstrumentedAgentNode(
            name=nazwa, backend=backend, output_key=klucz,
            prompt_builder=lambda s, n=nazwa: f"{n}: {s.get('sygnal')}", hooks=hooki))
    g.add_edge("worker", "polisher")
    if warunkowy:
        # obie trasy sa terminalne, wiec oba przebiegi sie koncza
        g.add_conditional_edge(
            "polisher",
            lambda s: "judge" if s.activations.get(
                "polisher", layer=0, component="resid_post").residual_vector[0] > 0.5
            else "fallback",
            ["judge", "fallback"])
    else:
        g.add_edge("polisher", "judge")
    return g.set_entry_point("worker")


def _przebiegi(g, alpha=2.0):
    base = g.invoke({"sygnal": 0.1})
    inny = g.invoke(
        {"sygnal": 0.1},
        interventions=[InterventionSpec(target_node="worker", layer=0, op="add",
                                        component="resid_post", direction=[1.0, 0.0, 0.0],
                                        alpha=alpha, label="pchniecie")],
        reference_activations=base.activations)
    return base, inny


def test_bez_interwencji_nie_ma_zadnej_roznicy():
    g = _graf()
    base = g.invoke({"sygnal": 0.1})
    znowu = g.invoke({"sygnal": 0.1})
    d = diff_runs(base, znowu, graph=g)
    assert d.first_changed is None, d.summary()
    assert not d.path_changed
    # krzywa wymienia wszystkie instrumentowane wezly, wszystkie z zerem
    assert [v for _, v in d.propagation()] == [0.0, 0.0, 0.0]
    assert not d.survived()


def test_roznica_przezywa_wierny_lancuch():
    """tlumienie=1.0: polisher przekazuje wiernie, wiec zmiana dochodzi do sedziego."""
    g = _graf(tlumienie=1.0)
    d = diff_runs(*_przebiegi(g), graph=g)
    assert d.first_changed == "worker"
    krzywa = dict(d.propagation())
    assert set(krzywa) == {"worker", "polisher", "judge"}
    assert all(v > 0 for v in krzywa.values()), krzywa
    assert d.survived(), d.summary()


def test_roznica_gasnie_gdy_wezel_ja_zjada():
    """tlumienie=0.0: polisher ignoruje workera -- to jest 'pranie' z SQuAD 2."""
    g = _graf(tlumienie=0.0)
    d = diff_runs(*_przebiegi(g), graph=g)
    krzywa = dict(d.propagation())
    assert set(krzywa) == {"worker", "polisher", "judge"}, krzywa
    assert krzywa["worker"] > 0, krzywa
    assert krzywa["polisher"] == 0.0 and krzywa["judge"] == 0.0, krzywa
    assert not d.survived(), d.summary()
    assert "WYGAS" in d.summary()


def test_czesciowe_tlumienie_widac_jako_spadek():
    g = _graf(tlumienie=0.25)
    d = diff_runs(*_przebiegi(g), graph=g)
    krzywa = dict(d.propagation())
    assert krzywa["worker"] > krzywa["polisher"] > 0, krzywa


def test_zmiana_wyjscia_i_cech_jest_raportowana():
    g = _graf()
    d = diff_runs(*_przebiegi(g), graph=g)
    nd = d.node("worker")
    assert nd.output_changed and nd.output_base != nd.output_other
    assert any("pewnosc" in s.feature_deltas for s in nd.sites)
    assert "pewnosc" in d.summary()


def test_rozjazd_sciezki_jest_wykryty():
    """Interwencja przestawia krawedz warunkowa -- przebiegi ida inna trasa."""
    g = _graf(tlumienie=1.0, warunkowy=True)
    base, inny = _przebiegi(g, alpha=5.0)
    d = diff_runs(base, inny, graph=g)
    assert d.path_base != d.path_other, (d.path_base, d.path_other)
    assert d.path_changed and d.path_diverged_at is not None
    assert "ROZJECHA" in d.summary()
    nd = d.node("polisher")
    assert nd is not None and nd.routing_changed


def test_mermaid_podswietla_zmienione():
    g = _graf()
    d = diff_runs(*_przebiegi(g), graph=g)
    m = d.mermaid()
    assert m.startswith("flowchart TD")
    assert "worker" in m and "rel " in m
    assert "classDef" in m and "class " in m


def test_prog_odcina_szum_zmiennoprzecinkowy():
    g = _graf()
    base, inny = _przebiegi(g, alpha=1e-12)
    assert all(v == 0.0 for _, v in diff_runs(base, inny, graph=g, tol=1e-6).propagation())
    assert diff_runs(base, inny, graph=g, tol=1e-18).first_changed is not None


if __name__ == "__main__":
    for nazwa, fn in sorted(globals().items()):
        if nazwa.startswith("test_") and callable(fn):
            print(f"• {nazwa} ...", end=" ", flush=True)
            fn()
            print("OK")
    print("\nwszystkie testy rundiff przeszly")
