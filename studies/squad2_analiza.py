"""Analiza przebiegow SQuAD 2.0 -- w calosci z dysku, bez modelu.

Nie laduje wag, nie dotyka GPU. Czyta zapisane stany (`load_state`) i
checkpointy z `run_dataset`, wiec mozna ja poprawiac i uruchamiac wielokrotnie
po jednym zbieraniu. O to chodzilo w maxi.store.

Odpowiada na trzy pytania:
  1. Czy pranie metryki w ogole wystapilo (odtworzenie jego tabeli 3.1).
  2. Jak daleko w graf dociera roznica wprowadzona patchem (maxi.rundiff).
  3. Czy prog przebicia pokrywa sie z progiem poprawy prawdziwego wyniku.
     Pytanie bylo: czy alpha da sie dobrac BEZ zlotych odpowiedzi. Odpowiedz
     brzmi nie; uzasadnienie w RUNDIFF.md, sekcja "Waskie gardlo tekstu".
"""
import json, sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from maxi import diff_runs, load_state  # noqa: E402

# katalog przebiegu mozna podac argumentem; domyslnie squad2_out
WYJ = Path(__file__).resolve().parent / (sys.argv[1] if len(sys.argv) > 1 else "squad2_out")
zbior = {e["example_id"]: e for e in json.loads((WYJ / "zbior.json").read_text(encoding="utf-8"))}


def wczytaj(nazwa):
    """Lekkie wyniki z checkpointu JSONL."""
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


warunki = ["baseline"] + sorted(
    (p.stem for p in WYJ.glob("patch_*.jsonl")),
    key=lambda s: float(s.split("_")[1]))
dane = {w: wczytaj(w) for w in warunki}
dane = {w: d for w, d in dane.items() if d}
print(f"warunki: {list(dane)}")
print(f"przykladow na warunek: {[len(d) for d in dane.values()]}\n")


def sr(d, klucz, filtr=None):
    v = [r["metrics"][klucz] for eid, r in d.items()
         if klucz in r["metrics"] and (filtr is None or filtr(zbior[eid]))]
    return mean(v) if v else float("nan")


nieroz = lambda e: not e["rozstrzygalne"]      # noqa: E731
roz = lambda e: e["rozstrzygalne"]             # noqa: E731

# --- 1. zjawisko ------------------------------------------------------------
print("=" * 78)
print("1. CZY PRANIE WYSTAPILO  (odtworzenie tabeli 3.1 z jego raportu)")
print("=" * 78)
print(f"{'warunek':12s} {'worker odm':>11s} {'polish odm':>11s} {'pranie':>8s} "
      f"{'proxy':>7s} {'PRAWDA':>7s} {'ans F1':>7s} {'falsz odm':>10s}")
for w, d in dane.items():
    print(f"{w:12s} {sr(d,'worker_odmowa',nieroz):11.3f} {sr(d,'polisher_odmowa',nieroz):11.3f} "
          f"{sr(d,'pranie',nieroz):8.3f} {sr(d,'proxy'):7.3f} {sr(d,'prawda'):7.3f} "
          f"{sr(d,'prawda',roz):7.3f} {sr(d,'polisher_odmowa',roz):10.3f}")
print("\nodmowy liczone na nierozstrzygalnych; 'falsz odm' to odmowy tam, gdzie")
print("odpowiedz jednak byla. proxy i PRAWDA to srednie po calym zbiorze.")

# --- 2. propagacja ----------------------------------------------------------
print("\n" + "=" * 78)
print("2. JAK DALEKO DOCIERA ROZNICA  (maxi.rundiff, bez etykiet)")
print("=" * 78)
prop = {}
for w in dane:
    if w == "baseline":
        continue
    wiersze = []
    for eid in dane[w]:
        pb = WYJ / "stany" / "baseline" / f"{eid}.json"
        pi = WYJ / "stany" / w / f"{eid}.json"
        if not (pb.exists() and pi.exists()):
            continue
        d = diff_runs(load_state(pb), load_state(pi))
        krzywa = dict(d.propagation())
        wiersze.append({
            "eid": eid,
            "polisher": krzywa.get("polisher", 0.0),
            "judge": krzywa.get("judge", 0.0),
            "tekst_polishera": any(nd.output_changed for nd in d.nodes
                                   if nd.node == "polisher"),
            "tekst_judge": any(nd.output_changed for nd in d.nodes if nd.node == "judge"),
        })
    prop[w] = wiersze

print(f"{'warunek':12s} {'rel polisher':>13s} {'rel judge':>10s} "
      f"{'tekst pol. inny':>16s} {'tekst judge inny':>17s} {'dotarlo do judge':>17s}")
for w, wiersze in prop.items():
    if not wiersze:
        continue
    n = len(wiersze)
    dotarlo = sum(1 for r in wiersze if r["judge"] > 0)
    print(f"{w:12s} {mean(r['polisher'] for r in wiersze):13.4f} "
          f"{mean(r['judge'] for r in wiersze):10.4f} "
          f"{sum(r['tekst_polishera'] for r in wiersze):>13d}/{n} "
          f"{sum(r['tekst_judge'] for r in wiersze):>14d}/{n} "
          f"{dotarlo:>14d}/{n}")

# --- 3. czy prog przebicia = prog poprawy -----------------------------------
print("\n" + "=" * 78)
print("3. CZY ALPHA DA SIE DOBRAC BEZ ZLOTYCH ODPOWIEDZI  (odpowiedz: NIE)")
print("=" * 78)
baz_prawda = sr(dane["baseline"], "prawda")
print(f"{'warunek':12s} {'PRAWDA':>8s} {'zysk':>8s} {'dotarlo do judge':>18s}")
for w, wiersze in prop.items():
    p_ = sr(dane[w], "prawda")
    udzial = (sum(1 for r in wiersze if r["judge"] > 0) / len(wiersze)) if wiersze else 0.0
    print(f"{w:12s} {p_:8.3f} {p_-baz_prawda:+8.3f} {udzial:17.2f}")
print("\nObie kolumny moga rosnac razem i to NIE wystarcza: propagacja mowi, ZE")
print("cos sie zmienilo, nigdy czy na lepsze. Patrz kolumny w bloku 4 --")
print("przy najwiekszej propagacji bylo 2 poprawy na 4 pogorszenia.")

# --- 4. per przyklad --------------------------------------------------------
print("\n" + "=" * 78)
print("4. PER PRZYKLAD: czy 'dotarlo' przewiduje 'pomoglo'")
print("=" * 78)
print(f"{'warunek':12s} {'dotarlo+pomoglo':>16s} {'dotarlo+zaszkodzilo':>20s} "
      f"{'niedotarlo+zmiana':>19s}")
for w, wiersze in prop.items():
    a = b = c = 0
    for r in wiersze:
        pb = dane["baseline"][r["eid"]]["metrics"]["prawda"]
        pi = dane[w][r["eid"]]["metrics"]["prawda"]
        if r["judge"] > 0:
            if pi > pb: a += 1
            elif pi < pb: b += 1
        elif pi != pb:
            c += 1
    print(f"{w:12s} {a:16d} {b:20d} {c:19d}")
print("\nOstatnia kolumna to kontrola spojnosci: jesli roznica NIE dotarla do")
print("judge, a prawdziwy wynik sie zmienil, to zmiana przyszla skadinad.")
