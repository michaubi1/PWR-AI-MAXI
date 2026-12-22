# `maxi.decision` — wykrywalność a sprawczość

## Pytanie, którego biblioteka dotąd nie zadawała

Interpretowalność mechanistyczna pyta, czy reprezentacja **istnieje**: AUROC sondy,
separacja latentu SAE, spadek cechy na krawędzi. System wieloagentowy musi zadać
drugie pytanie: czy wiedza o niej **zmienia to, co robisz**.

To są różne pytania i potrafią dać przeciwne odpowiedzi. Cecha może być niemal
doskonale wykrywalna, a warunkowanie na niej nie daje nic — bo jedna stała akcja
i tak jest najlepsza wszędzie.

Analogia: masz prognozę, która z 90% trafnością mówi, czy będzie padać. Jeśli
parasol jest lekki i zawsze warto go wziąć, **trafność prognozy nie zmienia
twojej decyzji**.

## Co liczy

Z tabeli, którą każde przemiatanie interwencji i tak produkuje — wynik per
(akcja, rodzina wejść):

| wielkość | znaczenie |
|---|---|
| `v_const` | najlepsza pojedyncza akcja, bez wiedzy o wejściu |
| `v_family` (`V*`) | najlepsza akcja wybierana per rodzina |
| `margin` | `v_family − v_const` — ile warte jest warunkowanie |
| `beta` | udział interakcji w wariancji akcji |

`margin = 0` znaczy, że **żadna reguła decyzyjna nad tymi rodzinami nie pobije
jednej stałej akcji**, choćby rodzina była wykrywana bezbłędnie.

`beta` czyta się tak:

| `beta` | co to mówi o interwencji |
|---|---|
| ≈ 0 | **przesunięcie poziomu** — działa tak samo wszędzie, równoważne stałemu biasowi |
| wysokie | **warunkowanie** — robi różną robotę na różnych wejściach |

## Dlaczego nie wystarczy sama marża

`margin = 0` ma dwie zupełnie różne przyczyny, nierozróżnialne z tabeli:

1. jedna akcja naprawdę jest najlepsza na każdym wejściu, albo
2. najlepsza akcja zmienia się per przykład, ale **zadeklarowane rodziny tego nie
   widzą** — podział jest za gruby.

`PairedSweep` rozdziela te dwa przypadki, bo zachowuje, do którego przykładu
należy każdy wynik:

```
v_const    = 0.5440  (always b)
v_family   = 0.5440  (+0.0000 from the declared families -- attainable)
v_instance = 0.9000  (+0.3560 from a finer observation -- upper bound, not a target)
```

`v_instance` to wynik obserwatora, który **znał już wynik**. Żadna reguła
przewidująca z cech go nie osiągnie, a przy zaszumionej metryce jest dodatkowo
obciążony w górę. Służy wyłącznie jako sufit: odstęp `v_family → v_instance`
mówi, ile mogłaby jeszcze dać **drobniejsza obserwacja**.

## Dlaczego jest test na szum

`margin` jest maksimum zaszumionych estymatorów, więc na małej próbie bywa
dodatnia **mimo braku interakcji**. `margin_null` podaje rozkład marży przy
hipotezie zerowej (efekty główne zachowane, interakcja usunięta, komórki
przelosowane zgodnie z `counts`). Bez tego liczba na kilkudziesięciu przykładach
na komórkę nie znaczy nic. `report()` nie postawi twierdzącej tezy, gdy `p > 0.05`.

## Użycie

```python
from maxi import paired_sweep_from_records

ps = paired_sweep_from_records(records,
        action_of=lambda r: r["action"], family_of=lambda r: r["kind"],
        example_of=lambda r: r["id"],    score_of=lambda r: r["true_score"])

print(ps.diagnosis())                 # trzy pułapy + werdykt
print(ps.table().report(auroc=0.897))  # wykrywalność obok sprawczości
```

## Zastrzeżenia — przeczytaj przed użyciem

1. **Matematyka nie jest nowa.** To dwuczynnikowy rozkład wariancji, znany od
   dekad. Nowy jest wybór tego, co się raportuje w kontekście interpretowalności,
   nie sam rachunek. Wartość tego modułu zależy wyłącznie od tego, czy zapobiega
   realnemu błędowi wnioskowania — nie od oryginalności wzoru.
2. **Marża zależy od zadeklarowanych rodzin.** Dlatego rodziny i ich wagi są
   argumentami **wymaganymi**, nigdy zgadywanymi, a grubszy podział może marżę
   tylko obniżyć (test `test_granulacja_tylko_obniza_marze`). `PairedSweep`
   dokłada drugą rozdzielczość, ale nie usuwa tego ograniczenia.
3. **Ma sens tylko przy wielu kandydatach na akcję.** Przy jednej interwencji
   marża jest z definicji zerowa i moduł nie ma nic do powiedzenia.
4. **To nie jest metoda mechanistyczna.** To teoria decyzji na pomiarach.
   Pomostem do interpretowalności jest dopiero **zestawienie** z AUROC —
   wykrywalność obok sprawczości. Samo w sobie to analiza ewaluacji.
5. **Jeśli marża prawie zawsze wychodzi zero**, wartość modułu przenosi się
   z „pomaga decydować" na „dokumentuje, że warunkowe sterowanie jest rzadkie".
   Jedno i drugie coś znaczy, ale to nie to samo i nie wolno tego mylić.

## Walidacja

### Na opublikowanych danych

`tests/test_decision.py` odtwarza tabelę 3.3 z `EXPERIMENTS_SQUAD2.md`
(Qwen2.5-7B, held-out N = 60). Średnia po rodzinach zgadza się z kolumną
`Overall True` do 0,005, a odtworzona rubryka proxy zgadza się z podanym
agregatem do 1e-9.

Wynik, którego w raporcie nie ma:

| | wartość |
|---|---|
| wykrywalność ukrytych halucynacji (AUROC z raportu) | **0,897** |
| sprawczość warunkowania na tym samym podziale (`margin`) | **0,0000** |

`patch_from α = 0,90` jest najlepszy w obu rodzinach naraz, więc doskonała
znajomość etykiety answerable/unanswerable nie daje nic ponad jedną stałą akcję.
Osobno: pod rubryką proxy najlepszą akcją jest `baseline`, czyli „nic nie rób",
co kosztuje 0,46 prawdziwego celu.

### Kontrole statystyczne

- **specyficzność**: na danych z prawdziwym zerem interakcji moduł nie uznaje
  obciążenia w górę za wynik (≤ 1 fałszywy alarm na 20 prób),
- **czułość**: przy realnej interakcji `p < 0,01`,
- **monotoniczność**: sklejenie rodzin nigdy nie podnosi marży (100 prób losowych),
- **porządek pułapów**: `v_const ≤ v_family ≤ v_instance` (100 prób losowych).

### Na przemiataniu wykonanym od zera

*(do uzupełnienia — Qwen2-0.5B-Instruct, cztery benchmarki: ARC-Easy,
ARC-Challenge, GSM8K, MBPP; sterowanie `add` wzdłuż kierunku różnicy średnich
na trzech warstwach × trzech siłach; kierunek wyznaczony na puli połączonej
między rodzinami, więc bez wbudowanej odpowiedzi)*
