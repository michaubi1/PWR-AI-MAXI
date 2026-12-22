# `maxi.textdiff` — pomiar tam, gdzie informacja naprawdę płynie

## Dlaczego to istnieje obok `rundiff`

`maxi.rundiff` porównuje dwa przebiegi na **aktywacjach**. Okazało się, że za
granicą agenta nie ma tam czego mierzyć. Powód jest strukturalny i opisany
w [RUNDIFF.md](RUNDIFF.md), sekcja „Wąskie gardło tekstu": agenci komunikują się
tekstem, więc aktywacja w węźle poniżej interwencji zmienia się **wtedy i tylko
wtedy**, gdy zmienił się tekst powyżej. Jeden bit.

Zmierzone na Qwen2.5-1.5B, SQuAD 2.0, 30 przykładów — nie tylko te same liczby,
ale **ten sam zbiór przykładów**, w każdym z czterech warunków:

```
warunek       tekst polishera   judge rel>0   ten sam zbiór?
patch_0.35                  2             2             True
patch_0.50                  2             2             True
patch_0.65                  2             2             True
patch_0.90                  7             7             True
```

Ten moduł patrzy na kanał tekstowy, bo to jedyne miejsce, w którym między
agentami coś się dzieje.

## Co z tego wynika praktycznie

**Wielkość ciągła.** Na kanale podobieństwo wiadomości jest naprawdę ciągłe.
Test, w którym psujemy 1, 3, 5 i 10 słów z dziesięciu:

```
propagacja: [0.1, 0.3, 0.5, 1.0]
```

Cztery różne wartości tam, gdzie `rundiff` dawał jeden bit.

**Znaczniki.** Podajesz nazwane predykaty na tekście i dostajesz, w którym węźle
coś zgasło albo się zapaliło:

```python
d = diff_messages(base, inny, markers={"odmowa": is_abstention,
                                       "cytat": has_verbatim_quote})
d.died_at("odmowa")    # 'polisher'
d.born_at("cytat")     # 'polisher'
```

## Pranie metryki w jednym przebiegu

Najużyteczniejsza funkcja w tym module nie potrzebuje **ani** drugiego przebiegu,
**ani** interwencji, **ani** hooków:

```python
for wezel, zn in markers_along_path(st, {"odmowa": is_abstention}):
    print(wezel, zn)
# orchestrator {'odmowa': False}
# worker       {'odmowa': True}
# polisher     {'odmowa': False}    <- tutaj informacja ginie
# judge        {'odmowa': False}
```

To jest pytanie, wokół którego kręci się cały eksperyment o praniu metryki,
odpowiedziane bezpośrednio, za darmo i bez GPU.

## Rozjazd ścieżki

Węzeł obecny tylko w jednym z przebiegów nie znika z raportu — wchodzi jako
zmiana wobec pustego tekstu, ze zmianą 1.0. Alternatywą byłoby ciche pominięcie,
czyli dokładnie ten tryb awarii, który `rundiff` miał już raz naprawiony: brak
pomiaru wygląda wtedy jak brak różnicy.

Z tego samego powodu `propagation()` wymienia **każdy** węzeł, także bez zmian,
jako 0.0.

## Działa offline

Czyta `trace`, a nie aktywacje, więc stan z `maxi.store` wystarcza. Test
porównuje `summary()` liczone na żywo i z dysku — muszą być identyczne.

## Czego ten moduł nie robi

Tokenizacja jest podziałem po białych znakach, celowo — raport ma być czytelny
dla człowieka, a nie zgodny z tokenizerem modelu. Jeśli mierzysz koszt
w tokenach, policz go tokenizerem; tutaj mierzymy **treść** wiadomości.

Podobieństwo nie jest miarą znaczenia. Dwie wiadomości o podobieństwie 0.95 mogą
się różnić jednym słowem, które odwraca sens („does" kontra „does not"). Do tego
są znaczniki — i dlatego są nazwane i podawane przez użytkownika, zamiast być
zgadywane przez moduł.

I to samo zastrzeżenie, co przy `rundiff`: moduł mówi, **co** się zmieniło, nigdy
czy na lepsze.
