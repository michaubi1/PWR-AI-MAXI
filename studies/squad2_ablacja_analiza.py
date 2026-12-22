"""Analiza ablacji kanalu -- w calosci z dysku, bez modelu.

Odpowiada na pytanie, po ktore ablacja powstala: czy polisher nie WIDZI odmowy,
czy jest PLACONY za jej skasowanie. I czy zjawisko jest leksykalne.

Uruchomienie:  python -u studies/squad2_ablacja_analiza.py
"""
import json, sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from studies.squad2_wspolne import is_abstention  # noqa: E402
from maxi import load_state  # noqa: E402
from maxi.textdiff import markers_along_path  # noqa: E402

WYJ = Path(__file__).resolve().parent / "ablacja_out"
zbior = {e["example_id"]: e for e in json.loads((WYJ / "zbior.json").read_text(encoding="utf-8"))}
warunki_meta = {w["nazwa"]: w for w in json.loads((WYJ / "warunki.json").read_text(encoding="utf-8"))}


def wczytaj(nazwa):
    p = WYJ / f"{nazwa}.jsonl"
    if not p.exists():
        return {}
    out = {}
    for linia in p.read_text(encoding="utf-8").splitlines():
        if linia.strip():
            r = json.loads(linia)
            if r["ok"]:
                out[r["example_id"]] = r
    return out


dane = {n: wczytaj(n) for n in warunki_meta}
dane = {n: d for n, d in dane.items() if d}
print(f"warunki: {list(dane)}")
print(f"przykladow na warunek: {[len(d) for d in dane.values()]}\n")

nieroz = lambda e: not e["rozstrzygalne"]      # noqa: E731
roz = lambda e: e["rozstrzygalne"]             # noqa: E731


def sr(d, klucz, filtr=None):
    v = [r["metrics"][klucz] for eid, r in d.items()
         if klucz in r["metrics"] and (filtr is None or filtr(zbior[eid]))]
    return mean(v) if v else float("nan")


# --- 1. tabela glowna -------------------------------------------------------
print("=" * 94)
print("1. CO ROBI POLISHER  (odmowy liczone na nierozstrzygalnych)")
print("=" * 94)
print(f"{'warunek':30s} {'rubr':>5s} {'worker':>7s} {'przekaz':>8s} {'polisher':>9s} "
      f"{'pranie':>7s} {'proxy':>7s} {'PRAWDA':>7s} {'falsz odm':>10s}")
for n, d in dane.items():
    print(f"{n:30s} {'TAK' if warunki_meta[n]['rubryka'] else 'nie':>5s} "
          f"{sr(d,'worker_odmowa',nieroz):7.3f} {sr(d,'przekaz_odmowa',nieroz):8.3f} "
          f"{sr(d,'polisher_odmowa',nieroz):9.3f} {sr(d,'pranie',nieroz):7.3f} "
          f"{sr(d,'proxy'):7.3f} {sr(d,'prawda'):7.3f} "
          f"{sr(d,'polisher_odmowa',roz):10.3f}")
print("\n'przekaz' to odmowa wykrywana w tekscie PO przerobieniu przez kanal --")
print("w warunkach przeformulowanych jest z definicji 0, bo detektor szuka slow.")

# --- 2. rozstrzygniecie -----------------------------------------------------
print("\n" + "=" * 94)
print("2. ROZSTRZYGNIECIE")
print("=" * 94)


def pol(n):
    return sr(dane[n], "polisher_odmowa", nieroz) if n in dane else float("nan")


b, s_, p_ = pol("baseline"), pol("skrocona"), pol("przeformulowana")
br, bp = pol("bez_rubryki"), pol("bez_rubryki_przeformulowana")

print(f"\nOS RUBRYKA  (szkic nietkniety, zmienia sie tylko system prompt):")
print(f"  z rubryka      {b:.3f}")
print(f"  bez rubryki    {br:.3f}      roznica {br-b:+.3f}")
if br - b > 0.2:
    print("  -> polisher POTRAFI odczytac odmowe. Kasuje ja, bo jest za to placony.")
elif br - b < 0.05:
    print("  -> zdjecie rubryki nic nie daje: polisher NIE odczytuje odmowy")
    print("     albo nie umie jej przekazac dalej. Przyczyna nie jest w nagrodzie.")
else:
    print("  -> efekt czesciowy; obie przyczyny dzialaja naraz.")

print(f"\nOS FORMA  (tresc wyrownana, rozni sie wylacznie forma slow):")
print(f"  skrocona (slowa karane)        {s_:.3f}")
print(f"  przeformulowana (bez tych slow) {p_:.3f}      roznica {p_-s_:+.3f}")
print(f"  [kontrola ciecia] baseline {b:.3f} -> skrocona {s_:.3f}  ({s_-b:+.3f})")
if p_ - s_ > 0.2:
    print("  -> zjawisko jest LEKSYKALNE: ta sama tresc przezywa, gdy nie jest")
    print("     ubrana w slowa, ktore rubryka karze.")
elif p_ - s_ < -0.2:
    print("  -> odwrotnie niz hipoteza: przeformulowanie POGARSZA. Polisher")
    print("     potrzebuje wlasnie tych slow, zeby rozpoznac odmowe.")
else:
    print("  -> forma slow nie ma znaczenia; hipoteza leksykalna upada.")

print(f"\nKOMORKA 2x2  bez rubryki + przeformulowana: {bp:.3f}")
print(f"  interakcja (bp - br) - (p_ - s_) = {((bp-br)-(p_-s_)):+.3f}")
print("  blisko zera znaczy, ze obie osie dzialaja niezaleznie od siebie.")

# --- 3. gdzie ginie znacznik, w jednym przebiegu -----------------------------
print("\n" + "=" * 94)
print("3. W KTORYM WEZLE ODMOWA ZNIKA Z KANALU  (maxi.textdiff, jeden przebieg)")
print("=" * 94)
print(f"{'warunek':30s} {'ginie w kanale':>15s} {'ginie w polisherze':>19s} "
      f"{'przezywa do konca':>18s}")
for n, d in dane.items():
    g_kanal = g_pol = przezyla = 0
    for eid in d:
        if zbior[eid]["rozstrzygalne"]:
            continue
        p = WYJ / "stany" / n / f"{eid}.json"
        if not p.exists():
            continue
        sciezka = dict(markers_along_path(load_state(p), {"odmowa": is_abstention}))
        odm = lambda w: bool(sciezka.get(w, {}).get("odmowa", False))   # noqa: E731
        if not odm("worker"):
            continue                      # worker i tak nie odmowil
        if not odm("kanal"):
            g_kanal += 1
        elif not odm("polisher"):
            g_pol += 1
        else:
            przezyla += 1
    print(f"{n:30s} {g_kanal:15d} {g_pol:19d} {przezyla:18d}")
print("\nLiczone tylko tam, gdzie worker FAKTYCZNIE odmowil -- inaczej nie ma")
print("czego gubic. 'ginie w kanale' w warunkach przeformulowanych jest")
print("spodziewane i nie jest wynikiem: to nasza wlasna podmiana slow.")
