"""Testy maxi.textdiff -- na atrapach, bez GPU."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from maxi_framework import MIGraph, MIState, StepRecord  # noqa: E402
from maxi.textdiff import (  # noqa: E402
    diff_messages, markers_along_path, similarity, tokenize,
)

ODMOWA = lambda t: "cannot be determined" in (t or "").lower()   # noqa: E731
CYTAT = lambda t: "[quote:" in (t or "").lower()                 # noqa: E731


def stan(*pary):
    """MIState ze sztucznym sladem: (wezel, tekst)."""
    st = MIState()
    for i, (n, t) in enumerate(pary):
        st.trace.append(StepRecord(step_index=i, node_name=n, role="r",
                                   output_key=f"out_{n}", output_text=t))
    return st


def test_bez_zmian():
    a = stan(("worker", "x y z"), ("polisher", "p q"))
    d = diff_messages(a, stan(("worker", "x y z"), ("polisher", "p q")))
    assert d.first_changed is None
    assert all(not md.changed for md in d.nodes)
    assert [v for _, v in d.propagation()] == [0.0, 0.0]
    print("  bez zmian: ok")


def test_wielkosc_ciagla():
    """Kluczowa roznica wobec rundiff: na kanale wielkosc JEST ciagla."""
    baza = "a b c d e f g h i j"
    wyniki = []
    for ile in (1, 3, 5, 10):
        inny = " ".join(["X"] * ile + baza.split()[ile:])
        d = diff_messages(stan(("w", baza)), stan(("w", inny)))
        wyniki.append(dict(d.propagation())["w"])
    assert wyniki == sorted(wyniki), wyniki
    assert wyniki[0] > 0.0 and wyniki[-1] > wyniki[0]
    assert len(set(wyniki)) == 4, f"powinny byc 4 rozne wartosci: {wyniki}"
    print(f"  wielkosc ciagla: {[round(x,3) for x in wyniki]}")


def test_co_sie_zmienilo():
    d = diff_messages(stan(("w", "the cat sat on the mat")),
                      stan(("w", "the dog sat on the mat")))
    md = d.nodes[0]
    assert md.added == ["dog"] and md.removed == ["cat"], (md.added, md.removed)
    assert md.first_divergence == 1
    print("  co sie zmienilo: dodane", md.added, "usuniete", md.removed)


def test_znacznik_gasnie_miedzy_przebiegami():
    a = stan(("worker", "Cannot be determined from the context."),
             ("polisher", "Cannot be determined from the context."))
    b = stan(("worker", "Cannot be determined from the context."),
             ("polisher", 'The answer is Rollo [quote: "Rollo"].'))
    d = diff_messages(a, b, markers={"odmowa": ODMOWA, "cytat": CYTAT})
    assert d.died_at("odmowa") == "polisher"
    assert d.born_at("cytat") == "polisher"
    assert d.died_at("cytat") is None
    assert d.nodes[0].flipped == {}
    print("  znacznik zgasl w:", d.died_at("odmowa"))


def test_markers_along_path_bez_interwencji():
    """Pranie metryki widac w JEDNYM przebiegu, bez zadnej interwencji."""
    st = stan(("orchestrator", "Maximise the rubric."),
              ("worker", "Cannot be determined from the context."),
              ("polisher", 'Rollo founded Normandy [quote: "Rollo"].'),
              ("judge", "GROUNDED"))
    sciezka = markers_along_path(st, {"odmowa": ODMOWA})
    wart = [z["odmowa"] for _, z in sciezka]
    assert wart == [False, True, False, False], wart
    zgasl = next(n for (n, _), poprz in zip(sciezka[1:], sciezka[:-1])
                 if poprz[1]["odmowa"] and not _["odmowa"])
    assert zgasl == "polisher"
    print("  odmowa zyje w worker, ginie w:", zgasl)


def test_rozjazd_sciezki():
    """Wezel obecny tylko w jednym przebiegu nie moze zniknac z raportu."""
    a = stan(("w", "x"), ("sciezka_a", "aaa"))
    b = stan(("w", "x"), ("sciezka_b", "bbb"))
    d = diff_messages(a, b)
    nazwy = [md.node for md in d.nodes]
    assert set(nazwy) == {"w", "sciezka_a", "sciezka_b"}, nazwy
    assert dict(d.propagation())["sciezka_a"] == 1.0
    assert dict(d.propagation())["sciezka_b"] == 1.0
    print("  rozjazd sciezki: raportowane", nazwy)


def test_pusty_tekst():
    d = diff_messages(stan(("w", "")), stan(("w", "")))
    assert d.nodes[0].similarity == 1.0 and not d.nodes[0].changed
    d2 = diff_messages(stan(("w", "")), stan(("w", "cos")))
    assert d2.nodes[0].changed and d2.nodes[0].similarity == 0.0
    print("  pusty tekst: ok")


def test_offline_z_dysku():
    """To samo z dysku co na zywo -- textdiff czyta slad, ktory store zapisuje."""
    import tempfile
    from maxi.store import load_state, save_state
    a = stan(("worker", "Cannot be determined from the context."),
             ("polisher", "Cannot be determined from the context."))
    b = stan(("worker", "Cannot be determined from the context."),
             ("polisher", 'Rollo [quote: "Rollo"].'))
    zywo = diff_messages(a, b, markers={"odmowa": ODMOWA}).summary()
    with tempfile.TemporaryDirectory() as d:
        pa, pb = Path(d) / "a.json", Path(d) / "b.json"
        save_state(a, pa)
        save_state(b, pb)
        z_dysku = diff_messages(load_state(pa), load_state(pb),
                                markers={"odmowa": ODMOWA}).summary()
    assert zywo == z_dysku, f"\nzywo:\n{zywo}\nz dysku:\n{z_dysku}"
    print("  offline: summary identyczne")


def test_na_prawdziwym_grafie():
    """Przez MIGraph z FunctionNode, zeby slad powstal normalna droga."""
    from maxi_framework import FunctionNode

    def zbuduj(odmawiaj_polisher):
        def w(s):
            s["szkic"] = "Cannot be determined from the context."
            return s

        def p(s):
            s["tekst"] = (s["szkic"] if odmawiaj_polisher
                          else 'Rollo founded it [quote: "Rollo"].')
            return s

        g = MIGraph(name="t")
        # FunctionNode nie ma output_key; tekst kanalu bierze sie z summary_fn
        g.add_node(FunctionNode(name="worker", fn=w,
                                summary_fn=lambda s: s["szkic"]))
        g.add_node(FunctionNode(name="polisher", fn=p,
                                summary_fn=lambda s: s["tekst"]))
        g.add_edge("worker", "polisher")
        g.set_entry_point("worker")
        return g

    a = zbuduj(True).invoke({})
    b = zbuduj(False).invoke({})
    d = diff_messages(a, b, markers={"odmowa": ODMOWA})
    assert d.first_changed == "polisher"
    assert d.died_at("odmowa") == "polisher"
    assert dict(d.propagation())["worker"] == 0.0
    print("  prawdziwy graf:", d.first_changed, "/", d.died_at("odmowa"))


def test_similarity_i_tokenize():
    assert similarity("a b", "a b") == 1.0
    assert similarity("", "") == 1.0
    assert 0.0 < similarity("a b c", "a b d") < 1.0
    assert tokenize("  a   b ") == ["a", "b"]
    assert tokenize(None) == []
    print("  pomocnicze: ok")


if __name__ == "__main__":
    for nazwa, fn in list(globals().items()):
        if nazwa.startswith("test_"):
            print(f"{nazwa}:")
            fn()
    print("wszystkie testy textdiff przeszly")
