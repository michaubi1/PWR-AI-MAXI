# `maxi.rundiff` — co interwencja zrobiła systemowi

## Oś, której brakowało

Rdzeń ma `FeatureFlowAnalyzer`. Porównuje **różne węzły w jednym przebiegu**:
to samo miejsce u Workera kontra u Polishera. To jest jedna oś.

Brakowało osi prostopadłej: **ten sam węzeł w dwóch przebiegach**. Odpalasz graf
dwa razy — raz czysto, raz z interwencją — i pytasz, gdzie te dwa przebiegi się
rozjechały i jak daleko to poszło.

## Do czego to służy, a do czego nie

To jest **diagnostyka**, nie przyrząd pomiarowy. Odpowiada na pytanie „gdzie się
rozjechało", tak jak `git diff` odpowiada na „co się zmieniło" — i tak samo nie
mówi, czy zmiana jest dobra.

Zanim zaczniesz z tego wyciągać wnioski, przeczytaj sekcję
[Wąskie gardło tekstu](#wąskie-gardło-tekstu). Jest tam wynik, który ogranicza
sensowne zastosowania tego modułu mocniej, niż wygląda na pierwszy rzut oka, i
który dotyczy każdego systemu wieloagentowego przekazującego tekst, nie tylko
tego repo.

## Trzy rzeczy, których nie widać inaczej

**Rozjazd ścieżki.** Interwencja może przestawić krawędź warunkową i wtedy oba
przebiegi idą inną trasą. Porównywanie wyjść węzeł po węźle przestaje mieć sens,
bo to już inny eksperyment — i `summary()` mówi to wprost, zamiast podać liczby,
które wyglądają sensownie.

**Pierwszy węzeł, który się zmienił.** Gdzie różnica weszła do systemu.

**Przeżycie różnicy.** Czy w kolejnych węzłach różnica w ogóle jest, czy gaśnie.
Zwróć uwagę, że to pytanie zero-jedynkowe — dlaczego, niżej.

## Jak to wygląda

```python
base = graph.invoke(dane)
inny = graph.invoke(dane, interventions=[iv], reference_activations=base.activations)

d = diff_runs(base, inny, graph=graph)
print(d.summary())
print(d.mermaid())
```

Łańcuch, który przekazuje wiernie:

```
propagacja (słupek = względna, obok bezwzględna ‖Δ‖):
  worker             rel  1.9901  abs  2.0000  ██████
  polisher           rel  3.9223  abs  2.0000  █████████████
  judge              rel  7.4278  abs  2.0000  ████████████████████████
  -> różnica PRZEŻYŁA do końca grafu
```

Ten sam łańcuch, gdy środkowy węzeł ignoruje wejście:

```
propagacja (słupek = względna, obok bezwzględna ‖Δ‖):
  worker             rel  1.9901  abs  2.0000  ████████████████████████
  polisher           rel  0.0000  abs  0.0000  
  judge              rel  0.0000  abs  0.0000  
  -> różnica WYGASŁA do końca grafu
```

## Wąskie gardło tekstu

To najważniejsza sekcja w tym pliku i wyszła z nieudanego eksperymentu, nie
z projektu modułu.

Agenci w grafie komunikują się **tekstem**. Tekst jest jedynym kanałem między
nimi. Stąd wniosek, który brzmi banalnie, a wywraca interpretację krzywej
propagacji:

> Poniżej węzła interwencji aktywacja zmienia się **wtedy i tylko wtedy**, gdy
> zmienił się tekst przekazany z góry. Jeżeli agent powyżej wypluł ten sam
> ciąg znaków, agent poniżej dostaje identyczny prompt i jego aktywacja jest
> co do bitu ta sama.

Czyli `rel_delta` w węźle poniżej interwencji nie niesie **żadnej** informacji
ponad jeden bit: „tekst powyżej się zmienił, tak/nie". Ten bit odczytasz
bezpośrednio z `output_changed`, bez instrumentowania czegokolwiek.

Pomiar na prawdziwym modelu (Qwen2.5-1.5B-Instruct, SQuAD 2.0, N=30, wierna
replikacja układu z `exp/squad2-wcss-benchmark`, pranie metryki 0.733 w baseline,
`patch_from` Worker L22 → Polisher L22, za Polisherem dołożony węzeł Judge):

```
warunek       tekst polishera   judge rel>0   ten sam zbiór przykładów?
patch_0.35                 11            11                       True
patch_0.50                 17            17                       True
patch_0.65                 21            21                       True
patch_0.90                 27            27                       True
```

Nie tylko te same liczby — **ten sam zbiór przykładów**, w każdym z czterech
warunków. Węzeł Judge został dołożony właśnie po to, żeby mierzyć propagację, i
nie zmierzył niczego, czego nie dawało `output_changed` na Polisherze.

Niezależne potwierdzenie na Qwen2-0.5B: przy α = 0.65 i α = 0.90 delta Judge'a
była **identyczna**, mimo że aktywacja Polishera różniła się o jedną trzecią —
bo Polisher w obu przypadkach wypluł to samo zdanie. Ciągła zmiana reprezentacji,
dyskretna zmiana tekstu, a dalej płynie już tylko tekst.

**Wniosek praktyczny.** Narzędzia mechanistycznej interpretowalności działają
wewnątrz modelu, gdzie kanałem jest wektor. Na granicy agent → agent kanał się
kwantyzuje. Diffowanie aktywacji **za** interwencją jest tam niewłaściwym
przyrządem; właściwym jest diffowanie kanału tekstowego. Krzywa propagacji ma
więc sens jako odczyt „dokąd doszło", a nie jako wielkość ciągła, którą można
różniczkować po sile interwencji.

## `rel_delta` w samym węźle interwencji to arytmetyka

Druga rzecz, która wygląda na pomiar, a nim nie jest. `patch_from` to
`v' = (1−α)·v + α·v_src`, więc w węźle, w który uderza interwencja:

```
rel_delta = α · ‖v_src − v‖ / ‖v‖
```

Jest liniowe w α z definicji. Na prawdziwym przebiegu, do czwartego miejsca:

```
 alpha   rel_polisher   rel/alpha
  0.35         0.2074      0.5925
  0.50         0.2963      0.5925
  0.65         0.3852      0.5925
  0.90         0.5333      0.5925
```

Stała zależy od układu (`‖v_src − v‖ / ‖v‖`), nie od α. W słabszym przebiegu
wyszło 0.4869, tu 0.5925 — i w obu wypadkach **stałe do czwartego miejsca**.

Dla `add` jest tak samo (`α·‖d‖/‖v‖`). Ta kolumna nie mówi nic poza samym α i nie
nadaje się do niczego, co próbowałoby α z niej wywnioskować — byłoby to błędne
koło. Informacyjna jest dopiero kolumna **za** węzłem interwencji, i tam
obowiązuje ograniczenie z sekcji wyżej.

## Dwie decyzje projektowe, które wyszły dopiero z testów

**Krzywa wymienia każdy instrumentowany węzeł, także te bez różnicy — jako 0.0.**
Pierwsza wersja je odfiltrowywała, bo nie miały już żadnych różniących się
miejsc. Przez to przypadek „węzeł zjadł różnicę" był **niewidoczny**: wyglądał
jak brak pomiaru, a nie jak wynik. A to jest dokładnie ten przypadek, po który
cały moduł powstał.

**Obok zmiany względnej raportowana jest bezwzględna.** W przykładzie wyżej
`rel` rośnie 1,99 → 3,92 → 7,43 i wygląda to na narastanie różnicy. `abs` stoi
na 2,0000 przez cały łańcuch — rośnie tylko iloraz, bo kolejne węzły mają
mniejszą normę stanu. Bez drugiej kolumny każdy przeczytałby to odwrotnie.

## Działa offline

`diff_runs` czyta ślad przebiegu, nie tylko aktywacje, więc `maxi.store` zapisuje
jedno i drugie:

```python
save_state(base, "base.json")        # na klastrze
save_state(inny, "inny.json")
# ---- granica maszyny ----
d = diff_runs(load_state("base.json"), load_state("inny.json"), graph=g)
```

Test porównuje `summary()` liczone na żywo i z dysku — muszą być identyczne.
To nie jest wygoda: oba ograniczenia opisane wyżej znalazły się przez ponowną
analizę zapisanych przebiegów, bez dotykania GPU.

## Czego ten moduł nie robi

Nie mówi, czy zmiana jest **istotna** ani czy **warto** ją wprowadzać — podaje,
co się stało i gdzie. Próg `tol` odcina tylko szum arytmetyki
zmiennoprzecinkowej, nie szum statystyczny. `survived()` używa umownego progu
(10% szczytu) i jest do odczytu, nie do twierdzeń — krzywa z `propagation()`
pokazuje wszystko, czego próg nie pokaże.

Osobno, i mocniej: **nie da się z tego zrobić doboru siły interwencji bez
etykiet.** Kuszące jest rozumowanie „weźmy α, przy którym różnica dociera
najdalej w graf" — nie wymaga złotych odpowiedzi, więc wygląda jak darmowy
obiad. Nie jest, i powód jest arytmetyczny, nie empiryczny.

Skoro `rel_delta` w węźle interwencji to `α · ‖v_src − v‖ / ‖v‖` (sekcja wyżej,
`rel/α` stałe do czwartego miejsca w dwóch niezależnych przebiegach), to „α
z największą propagacją" znaczy **dosłownie** „największe α z siatki". Reguła nie
używa pomiaru. Jest więc skuteczna dokładnie wtedy, gdy optimum leży na brzegu
siatki, i nie ma w niej żadnego mechanizmu znalezienia optimum wewnętrznego.

Na pełnej replikacji (Qwen2.5-1.5B, SQuAD 2.0, N=30, pranie 0.733 w baseline)
propagacja i zysk rzeczywiście rosną razem:

```
warunek      PRAWDA    zysk   dotarło do judge   Ans F1
baseline      0.309       --               --     0.485
α=0.35        0.309  +0.000             0.37      0.485
α=0.50        0.309  +0.000             0.57      0.485
α=0.65        0.471  +0.162             0.70      0.541   <- szczyt Ans F1
α=0.90        0.579  +0.270             0.90      0.424
```

Reguła „największa propagacja" wskazuje tu α = 0.90 i wobec `PRAWDA` trafia —
bo optimum `PRAWDA` leży na końcu siatki. W tym samym przebiegu optimum
`Ans F1` leży **wewnątrz**, przy α = 0.65, i ta sama reguła by je minęła. Zmiana
celu z `PRAWDA` na `Ans F1` nie zmienia ani jednej liczby po stronie propagacji,
a zmienia odpowiedź — co jest najkrótszym dowodem, że propagacja o celu nic nie
wie.

Jeżeli potrzebujesz wiedzieć, czy zmiana pomaga, potrzebujesz miary tego, co
uznajesz za pomoc — i żadna ilość pomiarów aktywacji tego nie zastąpi.

## Przypis: skąd wzięły się liczby w tym pliku

Pierwsza wersja tych sekcji opierała się na przebiegu, w którym zjawisko nie
zostało odtworzone (worker odmawiał w 0.267 zamiast ~0.90, bo dobór przykładów
brał pierwsze N w kolejności zbioru — trzy konteksty z jednego artykułu, połowa
dłuższa niż filtr 1400 znaków z oryginalnego układu). Twierdziłem wtedy, że
sygnał propagacji „pchnąłby w gorsze α"; na poprawnym przebiegu to okazało się
nieprawdą i jest tu sprostowane. Obie tezy strukturalne — arytmetyczność
`rel_delta` i tożsamość „dotarło do judge" z „tekst się zmienił" — przeżyły
poprawkę i są teraz zmierzone na 11, 17, 21 i 27 przypadkach zamiast na 2, 2, 2
i 7.
