"""Analiza przemiatania: czy na prawdziwych danych marza jest niezerowa?"""
import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/Users/piotr/Documents/Studia/PNW/PWR-AI-MAXI")
from maxi.decision import sweep_table_from_records

rek = json.loads(Path("/tmp/claude-501/s/591634258199/scratchpad/sweep_v2.json").read_text())
print(f"rekordow: {len(rek)}")

# metryka: sredni log-prob zlotej odpowiedzi. Przeskalowanie do [0,1] w obrebie
# rodziny, bo rodziny maja ROZNE skale log-probow (kod vs nauki scisle) i bez
# tego efekt glowny rodziny zdominowalby wszystko. Monotoniczne, wiec
# uporzadkowanie akcji wewnatrz rodziny zostaje nietkniete.
for r in rek:
    r["f"] = r["rodzina"]
lo, hi = {}, {}
for f in {r["f"] for r in rek}:
    v = [x["logprob"] for x in rek if x["f"] == f]
    lo[f], hi[f] = min(v), max(v)
for r in rek:
    r["s"] = (r["logprob"] - lo[r["f"]]) / (hi[r["f"]] - lo[r["f"]] + 1e-12)

t = sweep_table_from_records(rek, lambda r: r["akcja"], lambda r: r["f"], lambda r: r["s"])

print(f"\n{'akcja':14s}" + "".join(f"{f:>16s}" for f in t.families))
for i, a in enumerate(t.actions):
    print(f"{a:14s}" + "".join(f"{t.scores[i,j]:16.4f}" for j in range(len(t.families))))

print("\n" + "=" * 70)
print(t.report())
print("=" * 70)

dec = t.decompose()
print(f"\nefekt glowny akcji (poziom):")
for a, v in sorted(zip(t.actions, dec.main_action), key=lambda x: -x[1]):
    print(f"  {a:14s} {v:+.4f}")
print(f"\nnajwieksze interakcje akcja x rodzina:")
idx = np.dstack(np.unravel_index(np.argsort(-np.abs(dec.interaction), axis=None),
                                 dec.interaction.shape))[0][:6]
for i, j in idx:
    print(f"  {t.actions[i]:14s} x {t.families[j]:14s} {dec.interaction[i,j]:+.4f}")

# surowe log-proby, zeby bylo widac czy sterowanie w ogole cos zrobilo
print("\nsurowy sredni log-prob (bez przeskalowania):")
print(f"{'akcja':14s}" + "".join(f"{f:>16s}" for f in t.families))
for a in t.actions:
    row = ""
    for f in t.families:
        v = [x["logprob"] for x in rek if x["akcja"] == a and x["f"] == f]
        row += f"{np.mean(v):16.3f}"
    print(f"{a:14s}{row}")

# --- czesc instancyjna: czy zero na rodzinach to brak czego, czy za gruby podzial
from maxi.decision import paired_sweep_from_records

ps = paired_sweep_from_records(
    rek, lambda r: r["akcja"], lambda r: r["f"],
    lambda r: (r["rodzina"], r["i"]), lambda r: r["s"])
print("\n" + "=" * 70)
print("PULAPY PRZY ROZNEJ ROZDZIELCZOSCI OBSERWACJI")
print("=" * 70)
print(ps.diagnosis())

# ile razy ktora akcja jest najlepsza per przyklad -- czy to realna zmiennosc
naj = ps.scores.argmax(axis=0)
import collections
print("\njak czesto dana akcja jest najlepsza na pojedynczym przykladzie:")
for i, n in collections.Counter(naj).most_common():
    print(f"  {ps.actions[i]:14s} {n:4d}/{len(naj)}")
