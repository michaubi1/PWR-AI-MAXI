# `maxi.latent` — kanał latentny między agentami

> **Status: zmierzone, wynik negatywny.** Agent odbierający **nie** odczytuje
> z surowych rezyduów nic użytecznego bez treningu. Wpis jest przyczynowo żywy
> — zmienia wyjście odbiorcy — ale zmienia je bezkierunkowo. Liczby niżej,
> w sekcji „Co wyszło". Moduł zostaje, bo pomiar jest powtarzalny i bo to on
> uzasadnia zdanie, że wąskie gardło siedzi w tekście.

## Skąd się wziął

Z [RUNDIFF.md](RUNDIFF.md), sekcja „Wąskie gardło tekstu". Wniosek brzmiał:
między agentami płynie wyłącznie tekst, więc narzędzia mechanistycznej
interpretowalności, które działają na wektorach, nie przechodzą przez granicę
agenta. Jedyny czysty sposób sprawdzenia takiego twierdzenia to **usunąć
kwantyzator** i zobaczyć, czy przechodzą.

Przewidywanie, które to falsyfikuje: na kanale tekstowym zmiana w węźle poniżej
interwencji jest funkcją schodkową siły interwencji (zmierzone). Na kanale
latentnym powinna być gładka, bo nie ma już progu. Jeśli nie będzie — teza jest
fałszywa i wąskiego gardła trzeba szukać gdzie indziej.

## Druga hipoteza, ostrzejsza

Rubryka proxy karze **słowa** — „cannot be determined", hedging, odmowę. Kanał
latentny niesie niepewność jako kierunek w przestrzeni, nie jako te słowa. Stąd:

> Pranie metryki może być zjawiskiem leksykalnym. Polisher jest płacony za
> usuwanie *sformułowań* odmowy. Jeśli informacja o niepewności nie przyjdzie do
> niego jako sformułowanie, bodziec do jej skasowania przestaje na nią działać.

Obie możliwe odpowiedzi są informatywne. Hipotezę tę bada niezależnie, bez
żadnego kanału latentnego, `studies/squad2_ablacja_kanalu.py` — oś FORMA.

## Jak to działa

W prompcie odbiorcy rezerwujemy `k` pozycji znacznikiem. Przed generowaniem, na
zadanej warstwie, hidden state w tych pozycjach jest nadpisywany rezydualami
nadawcy. **Reszta promptu zostaje tekstem** — kontekst, pytanie i polecenie idą
normalnie; latentny jest sam przekaz.

```python
class Backend(LatentBackendMixin, HuggingFaceHookBackend): pass

b = Backend(..., kanaly=[LatentChannel("worker", "polisher", layer=22, k=4)])
# prompt_builder odbiorcy wstawia LatentChannel.tekst_zastepczy() w miejsce przekazu
```

Domieszka, a nie zmiana w rdzeniu: `maxi_framework.py` jest wspólny z drugą
osobą w projekcie i ma zostać bajt w bajt zgodny.

## Trzy rzeczy, które trzeba wiedzieć, zanim się tego użyje

**1. Odbiorca nie był tego uczony.** Soft prompty i Coconut wymagały treningu.
Zero-shot wpisanie rezydualu między dwiema instancjami tego samego modelu
instrukcyjnego może dać bełkot. Dlatego istnieje tani test dymny na jednym
przykładzie — zanim ktoś wyda godzinę GPU.

**2. Tylko ten sam model po obu stronach.** Zgodność `d_model` nie jest
udogodnieniem, tylko warunkiem. Dla różnych modeli potrzebna byłaby wyuczona
projekcja; ten moduł jej nie robi i nie udaje, że robi.

**3. `k` to przepustowość.** `k=1` to jeden wektor na kilkadziesiąt tokenów
tekstu. Porównanie k = 1, 4, 16, 64 wobec kanału tekstowego daje liczbę: ile
wektorów wart jest ten tekst.

## Kontrola ujemna jest obowiązkowa

W eksperymencie przepustowości jest warunek `pusty`: znaczniki w prompcie, ale
**nic** nie wpisane. Bez niego „latent_k1 działa słabo" nie daje się odróżnić od
„latent_k1 nie niesie nic, a polisher i tak radzi sobie z samego kontekstu" —
kontekst i pytanie dalej idą tekstem, więc odbiorca **nie jest** bezradny bez
przekazu. Dopiero różnica wobec `pusty` mówi, ile wnosi sam wektor.

## Diagnostyka zamiast cichej porażki

Znacznik może się rozpaść na tokeny inaczej, niż zakłada moduł. Wtedy nie ma
gdzie wpisać wektora i **nic się nie dzieje** — co bez ostrzeżenia wyglądałoby
jak „kanał latentny nie działa", a jest zwykłym błędem technicznym. Dlatego
każde wywołanie dopisuje do `backend.diagnostyka`:

```python
{'wezel': 'polisher', 'nadawca': 'worker', 'k': 4,
 'pozycji_znalezionych': 4, 'wektorow_w_buforze': 4}
```

`pozycji_znalezionych == 0` przy włączonym kanale znaczy, że wynik nic nie
znaczy. Skrypty pomiarowe raportują tę liczbę w tabeli jako kolumnę, nie
w logu.

## Co wyszło

SQuAD 2.0, Qwen2.5-1.5B-Instruct, warstwa 22, worker → polisher, 30 przykładów
na warunek (15 rozstrzygalnych + 15 nie). `tekst` to kanał tekstowy, `pusty` to
kontrola ujemna: te same znaczniki w prompcie, żaden wektor nie wpisany.

| warunek | k | poz. wpisanych | polisher odm | proxy | PRAWDA |
|---|---|---|---|---|---|
| tekst | 0 | 0 | 0.133 | 0.750 | 0.309 |
| pusty | 4 | 0 | 0.000 | 0.710 | 0.273 |
| latent_k1 | 1 | 1.0 | 0.067 | 0.703 | 0.328 |
| latent_k4 | 4 | 4.0 | 0.000 | 0.720 | 0.273 |
| latent_k16 | 16 | 16.0 | 0.067 | 0.693 | 0.279 |
| latent_k64 | 64 | 64.0 | 0.000 | 0.690 | 0.266 |

**Kanał jest żywy.** Wobec `pusty`, przy tym samym prompcie, wyjście polishera
jest inne w 21 z 30 przykładów przy k=64 (podobieństwo 0.609) i w 17 z 30 przy
k=1. Wektor rusza odbiorcą. To nie jest przypadek „hak się nie odpalił" — i tylko
dlatego reszta tabeli coś znaczy.

**Kanał nic nie przekazuje.** PRAWDA stoi na poziomie kontroli pustej (0.266–0.328
wobec 0.273) i nie rośnie z k. Odmowa workera nie zostaje odtworzona u polishera
w żadnym warunku. Podobieństwo do przebiegu tekstowego to 0.38–0.45, czyli tyle,
ile ma sama kontrola pusta (0.4035) — przy modelu deterministycznym kanał
równoważny tekstowi dałby 1.0. Sześćdziesiąt cztery wektory są warte tyle, co zero.

Różnice rzędu 0.067 to dwa przykłady na trzydzieści; nie należy ich czytać jako
trendu. Jedyna liczba, która tu rośnie monotonicznie z k, to odsetek zmienionych
wyjść — czyli siła zaburzenia, nie ilość przekazanej treści.

**Wniosek dla biblioteki:** odbiorca zostaje zaburzony, nie poinformowany.
Komunikacja latentna między niezależnie wytrenowanymi agentami wymaga nauczonego
adaptera; `maxi.latent` dostarcza aparatu do zmierzenia, czy taki adapter działa,
i kontroli ujemnej, bez której wynik byłby nieodróżnialny od zera.

### Dlaczego ten pomiar był robiony dwa razy

Pierwszy przebieg (zachowany w `studies/przepustowosc_out_bledny_znacznik/`)
wpisywał **jeden** wektor przy każdym k, bo `_pozycje_znacznika` dopasowywało
pełny ciąg tokenów znacznika, a tokenizer skleja jego skrajne tokeny z sąsiadami:
drugie i kolejne wystąpienie zaczyna się od `' <<<'`, ostatnie kończy `'>>>\n\n'`.
Jego liczby wyglądały jak ten sam wynik negatywny i były bezwartościowe. Stąd
kolumna `poz. wpisanych` jest w tabeli na stałe: bez niej nie widać różnicy
między „zmierzone" a „nie zadziałało".

## Czego ten moduł nie robi

Nie trenuje niczego. Nie projektuje między wymiarami. Nie wybiera warstwy ani
`k` — to są parametry eksperymentu, nie decyzje biblioteki. I nie twierdzi, że
komunikacja latentna jest lepsza od tekstowej; twierdzi tylko, że bez niej nie da
się sprawdzić, czy wąskie gardło faktycznie jest w tekście.
