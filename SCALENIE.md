# Branch `scalenie-grafmas`

Dokłada do MAXI warstwę **routingu**: router jako uczona krawędź warunkowa grafu,
przebieg pomiarowy, punkty odniesienia i sondy mechanistyczne polityki.

**Samo scalenie nie dotyka rdzenia** — warstwa routingu to nowy kod obok
`maxi_framework.py`, a jedyne niedopasowanie kontraktu (`FunctionNode` zwraca słownik,
`MIGraph` oczekuje `MIState`) pochłania adapter `as_function_node` po nowej stronie.

Rdzeń ma natomiast **jedną zmianę osobnym commitem**: jest teraz co do bajtu równy
wersji z `origin/exp/squad2-wcss-benchmark` (`git diff origin/exp/squad2-wcss-benchmark
-- maxi_framework.py` jest pusty). Powód i zakres — niżej, „Poprawka rdzenia".

Trzy skrypty przypadków (`metric_laundering_dag.py`, `multi_scenario_demo.py`,
`real_llm_sae_pipeline.py --dry-run`) działają po tej zmianie jak wcześniej.

Branch dowozi przede wszystkim **infrastrukturę**. Doszły też pomiary, w katalogu
`studies/`, i wraz z nimi dwa twierdzenia o zjawiskach — oba **negatywne** i oba
opisane tam, gdzie obowiązują:

* propagacji różnicy **nie da się** użyć do doboru siły interwencji bez etykiet
  ([RUNDIFF.md](RUNDIFF.md), „Czego ten moduł nie robi"),
* za granicą agenta diffowanie aktywacji niesie **jeden bit**, bo kanałem jest
  dyskretny tekst ([RUNDIFF.md](RUNDIFF.md), „Wąskie gardło tekstu").

Pierwsze z nich obaliło tezę, pod którą `maxi.rundiff` powstał. Drugie wskazało,
co zbudować zamiast — stąd `maxi.textdiff` i `maxi.latent`. Żadne twierdzenie
pozytywne o zjawiskach tu nie pada.

## Co doszło

```
maxi/
  __init__.py        publiczne API (rdzeń MAXI + dołożone)
  rundiff.py         porównanie dwóch przebiegów na aktywacjach — patrz RUNDIFF.md
  textdiff.py        porównanie przebiegów na kanale tekstowym — patrz TEXTDIFF.md
  latent.py          kanał latentny między agentami, eksperymentalny — patrz LATENT.md
  decision.py        wartość decyzyjna pomiaru — patrz DECISION.md
  store.py           zapis i odczyt aktywacji oraz sond (rdzeń nie umie wczytywać)
  runner.py          przebieg na zbiorze: izolacja awarii, wznawianie
  strength.py        siła interwencji jako ułamek normy stanu
  policy.py          polityka MLP + GRPO dla bandyty kontekstowego
  backends.py        ReplayBackend — zmierzone wyniki jako trzeci ModelBackend
  adapters.py        as_function_node — jedyna niezgodność kontraktu węzła
  graphs.py          mermaid(), to_langgraph(), fit_graph()
  routing/
    results.py       Results + generator syntetyczny
    routers.py       SingleBest, DomainTable, KNNRouter, PolicyRouter
    baselines.py     honest_oracle (wybór i ocena z rozłącznych prób), naive_oracle
    probes.py        collapse, reputation (udział ū, stałe neurony)
    nodes.py         Route, Grade, follow_choice
    graphs.py        Star(), evaluate_graph()
    study.py         Study — uczenie i ocena, ścieżka wektorowa
tests/test_zgodnosc.py
```

## Zworka

Tryb powtórki to **trzeci `ModelBackend`** obok `MockModelBackend` i
`HuggingFaceHookBackend`. `InstrumentedAgentNode` nie wie, czy pod spodem jest model,
atrapa, czy zapisany pomiar — i dlatego trening polityki nad zmierzonymi agentami
jest tani.

## Trzy drogi wykonania i zasada

| droga | do czego | szybkość |
|---|---|---|
| `Study` (wektorowa) | pomiar: rotacja podziałów, ziarna, siatki | szybka |
| `MIGraph.invoke` | opis systemu, instrumentacja, interwencje kauzalne | wolna |
| `to_langgraph().compile()` | tryb na żywo | wolna |

> **Graf opisuje system. Pętla pomiarowa go nie przechodzi.**

Powód jest mierzalny: `invoke` buduje `StepRecord` i kopię `MIState` na każdym węźle,
więc przepuszczenie setek zadań × ziaren × konfiguracji byłoby o rzędy wielkości
wolniejsze. Dlatego **musi** istnieć test, że drogi się nie rozjechały —
`tests/test_zgodnosc.py::test_trzy_sciezki` sprawdza, że wszystkie trzy wybierają
identycznych agentów.

## Czego świadomie nie scalono

- **Danych i wyników.** Żadnych zmierzonych macierzy ani przebiegów. Prawdziwe pomiary
  wpina się budując `Results(...)` z czegokolwiek; `synthetic()` jest po to, żeby
  warstwa dała się przetestować bez ani jednego pomiaru.
- **Wstrzykiwania `sys.path`** do sąsiednich repozytoriów. Branch stoi sam.
- **Trzech studiów przypadku MAXI.** Metric laundering, sycophancy i prompt injection
  to behawioralne awarie potoku, nie awarie dynamiki uczenia polityki. Zostają tam,
  gdzie były.

## Generator

`synthetic()` buduje populację o znanych kompetencjach i cechy zadań. Parametry, które
sterują tym, co warstwa w ogóle potrafi wyrazić:

```python
synthetic(common=0.8)        # wspólna składowa wejścia (kosinus zadań do średniej)
synthetic(task_spread=0.12,  # czy kompetencja odchyla się od średniej dziedzinowej
          task_signal=0.9)   # czy cechy zadania kodują to odchylenie
```

Przy `task_spread=0` „najlepszy na zadanie" jest tożsamy z „najlepszym w dziedzinie".
Przy `task_signal=0` odchylenie istnieje, ale reprezentacja go nie koduje. Oba skrajne
przypadki są potrzebne jako kontrola — bez nich nie wiadomo, czy brak zysku z routingu
bierze się z metody, czy z tego, że nie było czego routować.

`common_component(res.features)` zwraca zmierzony kosinus do wektora średniego.

## Jak sprawdzić, że działa

```bash
python -u tests/test_zgodnosc.py     # warstwa routingu
python -u tests/test_rdzen_hooki.py  # rdzeń: hooki na wielu warstwach
```

Pięć testów integracyjnych: trzy drogi wykonania, krawędzie warunkowe w `mermaid`,
zworka `ReplayBackend`, `Study` zwracające tabelę, `fit_graph` dosięgające routera
przez adapter. Testy nie twierdzą nic o wartościach.

`test_rdzen_hooki.py` strzeże poprawki opisanej niżej. Model jest atrapą — nie trzeba
GPU ani wag.

## Poprawka rdzenia

`maxi_framework.py` wzięty w całości z `origin/exp/squad2-wcss-benchmark`, zamiast
przepisywania poprawki ręcznie — żeby nie powstał trzeci wariant rdzenia i żeby nasz
rdzeń był identyczny z tym, na którym szedł eksperyment SQuAD 2.

Wchodzą trzy rzeczy, z czego **jedna jest naprawą cichego błędu**:

1. **Późne wiązanie domknięcia w `HuggingFaceHookBackend`** (to jest ta naprawa).
   `_process_hidden` domykało się po nazwach `site_hooks`, `site_ivs` i `call_counter`,
   które pętla rejestrująca nadpisuje przy każdym kolejnym miejscu podpięcia. Domknięcie
   łapie komórkę, nie wartość, więc **wszystkie** hooki czytały specyfikację ostatniego
   miejsca i dzieliły jeden licznik kroków. Poprawka wiąże je argumentami domyślnymi
   (`_hooks=site_hooks, _ivs=site_ivs, _ctr=call_counter`).

   Skutek nie był „brak danych", tylko dane **źle zaetykietowane**. Na atrapie modelu
   z trzema warstwami, gdzie warstwa *i* dokłada 10^*i*:

   | klucz | przed | po | oczekiwane |
   |---|---|---|---|
   | `L0.resid_post` | *brak* | 1.0 | 1.0 |
   | `L1.resid_post` | 1.0 | 11.0 | 11.0 |

   Czyli `L1` dostawało wektor warstwy 0 pod swoim kluczem. Przy jednym hooku błąd się
   nie ujawnia — i stąd przeszedł przez eksperyment SQuAD 2, który podpinał jedno
   miejsce. Ujawnia się przy pierwszym sondowaniu wielowarstwowym, cicho psując wynik.

2. **Szablon czatu**: parametry `use_chat_template` i `system_prompts` plus
   `_format_prompt()`, który woła `tokenizer.apply_chat_template(...,
   add_generation_prompt=True)`. Bez tego model instrukcyjny dostaje goły tekst.

3. **Drobiazgi generacji**: domyślenie `pad_token_id` i `.strip()` na zdekodowanym
   wyjściu.

Zmiana jest osobnym commitem i nie dotyka niczego w `maxi/`.

## Zastrzeżenia, o których trzeba pamiętać

1. **GRPO w `policy.py` to nowa, minimalna implementacja**, nie kopia z innego repo.
   To świadomy koszt tego, żeby branch stał sam i żeby nie istniały dwie rozjeżdżające
   się kopie tego samego algorytmu — ale liczby z niego nie są porównywalne
   z przebiegami innych implementacji.
2. **Definicje sond zapisane od nowa.** `udzial_reputacji` to rozkład logitów na część
   niezależną od zadania (ū) i zależną (Ã), liczony po wycentrowaniu logitów w obrębie
   zadania. Spójne wewnętrznie, nieporównywalne z innymi definicjami.
3. **`honest_oracle` ma tu konkretną definicję**: wybór agenta z jednej połowy prób,
   ocena na drugiej. Przy małej liczbie prób na zadanie wybór jest zdominowany przez
   szum i wyrocznia potrafi wypaść poniżej prostszych odniesień — to własność
   definicji, nie błąd. `naive_oracle` (wybór i ocena z tych samych prób) jest
   w bibliotece wyłącznie po to, żeby dało się pokazać, o ile zawyża.
4. **`langgraph` jest pakietem przestrzeni nazw** — `import langgraph` może wyglądać
   na nieobecny (`__file__ is None`), a mimo to `from langgraph.graph import StateGraph`
   działa. Sprawdzaj tym drugim.
5. **`to_langgraph()` zwraca pełny stan z każdego węzła**, nie częściową aktualizację:
   `StateGraph(dict)` bez schematu `TypedDict` zastępuje stan zamiast go scalać
   i klucze ustawione wcześniej wypadają (graf wywala się na `KeyError`). Gdyby ktoś
   dodał schemat, pełny stan nadal działa.

## Do decyzji

- `Study` vs `CausalExperiment` — nazwy celowo rozdzielone, bo to co innego: pierwsza
  **uczy** politykę, druga przemiata interwencje nad jednym przebiegiem. Rdzeń MAXI nie
  zna pojęcia uczenia w ogóle i to jest główna różnica między warstwami.
- Czy `center` zostaje osobnym parametrem routera, czy przechodzi na
  `InterventionSpec(op="add", direction=m, alpha=-c)` z rdzenia. Uwaga: centrowanie to
  **przesunięcie** o stały wektor, nie `project_out` — te operacje pokrywają się tylko
  wtedy, gdy ⟨x,m⟩/‖m‖² ≈ 1 dla wszystkich zadań.
