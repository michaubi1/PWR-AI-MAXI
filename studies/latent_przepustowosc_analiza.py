"""Analiza przepustowosci kanalu -- z dysku, bez modelu.

Dwa pytania:
  1. Czy wektor cokolwiek wnosi (latent_kX vs pusty).
  2. Przy jakim k odbiorca zachowuje sie jak przy tekscie (latent_kX vs tekst),
     mierzone podobienstwem wypuszczonej wiadomosci -- `maxi.textdiff`.

Uruchomienie:  python -u studies/latent_przepustowosc_analiza.py
"""
import json, sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from maxi import load_state  # noqa: E402
from maxi.textdiff import diff_messages, similarity  # noqa: E402

WYJ = Path(__file__).resolve().parent / "przepustowosc_out"
zbior = {e["example_id"]: e for e in json.loads((WYJ / "zbior.json").read_text(encoding="utf-8"))}
meta = {w["nazwa"]: w for w in json.loads((WYJ / "warunki.json").read_text(encoding="utf-8"))}


def wczytaj(n):
    p = WYJ / f"{n}.jsonl"
    if not p.exists():
        return {}
    out = {}
    for l in p.read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            if r["ok"]:
                out[r["example_id"]] = r
    return out


dane = {n: wczytaj(n) for n in meta}
dane = {n: d for n, d in dane.items() if d}
print(f"warunki: {list(dane)}\nprzykladow: {[len(d) for d in dane.values()]}\n")

nieroz = lambda e: not e["rozstrzygalne"]      # noqa: E731
roz = lambda e: e["rozstrzygalne"]             # noqa: E731


def sr(d, k, f=None):
    v = [r["metrics"][k] for eid, r in d.items()
         if k in r["metrics"] and (f is None or f(zbior[eid]))]
    return mean(v) if v else float("nan")


print("=" * 92)
print("1. ZACHOWANIE POLISHERA WEDLUG PRZEPUSTOWOSCI")
print("=" * 92)
print(f"{'warunek':14s} {'k':>4s} {'wpis':>5s} {'poz.':>5s} {'polisher odm':>13s} "
      f"{'pranie':>7s} {'proxy':>7s} {'PRAWDA':>7s} {'falsz odm':>10s}")
for n, d in dane.items():
    print(f"{n:14s} {meta[n]['k']:4d} {'TAK' if meta[n]['wpisuj'] else 'nie':>5s} "
          f"{sr(d,'pozycji_wpisanych'):5.1f} {sr(d,'polisher_odmowa',nieroz):13.3f} "
          f"{sr(d,'pranie',nieroz):7.3f} {sr(d,'proxy'):7.3f} {sr(d,'prawda'):7.3f} "
          f"{sr(d,'polisher_odmowa',roz):10.3f}")
print("\n'poz.' to ile pozycji znacznika faktycznie znaleziono w prompcie --")
print("jesli to 0 przy wpis=TAK, kanal nie zadzialal i wynik nic nie znaczy.")

# --- 2. czy wektor cokolwiek wnosi -----------------------------------------
print("\n" + "=" * 92)
print("2. CZY WEKTOR COKOLWIEK WNOSI  (wobec kontroli ujemnej 'pusty')")
print("=" * 92)
if "pusty" in dane:
    baza_odm = sr(dane["pusty"], "polisher_odmowa", nieroz)
    baza_pr = sr(dane["pusty"], "prawda")
    print(f"pusty: polisher odm {baza_odm:.3f}, PRAWDA {baza_pr:.3f}")
    for n in dane:
        if not meta[n]["wpisuj"]:
            continue
        print(f"  {n:14s} odm {sr(dane[n],'polisher_odmowa',nieroz)-baza_odm:+.3f}  "
              f"PRAWDA {sr(dane[n],'prawda')-baza_pr:+.3f}")
else:
    print("brak warunku 'pusty' -- bez niego nie da sie tego rozstrzygnac")

# --- 3. jak blisko tekstu --------------------------------------------------
print("\n" + "=" * 92)
print("3. JAK BLISKO KANALU TEKSTOWEGO  (podobienstwo wiadomosci polishera)")
print("=" * 92)
if "tekst" in dane:
    print(f"{'warunek':14s} {'podob. do tekstu':>17s} {'identycznych':>13s} "
          f"{'ta sama odmowa':>15s}")
    for n in dane:
        if n == "tekst":
            continue
        pod, ident, zgodna = [], 0, 0
        for eid in dane[n]:
            if eid not in dane["tekst"]:
                continue
            pt = WYJ / "stany" / "tekst" / f"{eid}.json"
            pn = WYJ / "stany" / n / f"{eid}.json"
            if not (pt.exists() and pn.exists()):
                continue
            st, sn = load_state(pt), load_state(pn)
            a, b = str(st["tekst"]), str(sn["tekst"])
            pod.append(similarity(a, b))
            ident += int(a == b)
            zgodna += int(dane["tekst"][eid]["metrics"]["polisher_odmowa"]
                          == dane[n][eid]["metrics"]["polisher_odmowa"])
        n_ = len(pod) or 1
        print(f"{n:14s} {mean(pod) if pod else float('nan'):17.4f} "
              f"{ident:>10d}/{n_} {zgodna:>12d}/{n_}")
    print("\nSzukana liczba: najmniejsze k, przy ktorym 'podob. do tekstu' dorownuje")
    print("temu, co widac miedzy dwoma przebiegami tekstowymi (czyli 1.0 -- model")
    print("jest deterministyczny). Jesli zadne k nie zblizy sie do 1.0, kanal")
    print("latentny bez treningu nie zastepuje tekstu, i to jest wynik.")
else:
    print("brak warunku 'tekst'")


# --- 4. czy wpis w ogole cokolwiek zmienia -----------------------------------
# Kontrola zywotnosci kanalu, odrebna od pytania o jego uzytecznosc. Bez niej
# "latent nic nie wnosi" jest nierozroznialne od "hak sie nie odpalil".
# Porownujemy z 'pusty', czyli przebiegiem z tymi samymi znacznikami w prompcie,
# ale bez zadnego wpisu: jedyna roznica to wlasnie wpisane wektory.
print("\n" + "=" * 92)
print("4. CZY WPIS JEST PRZYCZYNOWO ZYWY  (wobec 'pusty', ten sam prompt)")
print("=" * 92)
if "pusty" in dane:
    def tekst_polishera(nazwa, eid):
        p = WYJ / "stany" / nazwa / f"{eid}.json"
        return str(load_state(p).data.get("tekst", "")) if p.exists() else None

    print(f"{'warunek':14s} {'identycznych z pusty':>21s} {'podob. do pusty':>16s}")
    for n in dane:
        if n in ("tekst", "pusty"):
            continue
        ident = 0
        pod = []
        for eid in dane[n]:
            a, b = tekst_polishera("pusty", eid), tekst_polishera(n, eid)
            if a is None or b is None:
                continue
            ident += int(a.strip() == b.strip())
            pod.append(similarity(a, b))
        n_ = len(pod) or 1
        print(f"{n:14s} {ident:>18d}/{n_} {mean(pod) if pod else float('nan'):16.4f}")
    print("\n100% identycznych znaczyloby, ze wpis nie wplywa na obliczenie i caly")
    print("blok 2 nic nie mierzy. Im mniej identycznych, tym mocniej wektor rusza")
    print("odbiorca -- co samo w sobie NIE znaczy, ze przekazuje mu tresc.")
else:
    print("brak kontroli 'pusty'")
