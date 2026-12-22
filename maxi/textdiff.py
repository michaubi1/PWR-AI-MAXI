"""Porownanie dwoch przebiegow na KANALE TEKSTOWYM, nie na aktywacjach.

Po co to istnieje obok `maxi.rundiff`: w systemie wieloagentowym agenci
komunikuja sie tekstem i tekst jest jedynym kanalem miedzy nimi. Dlatego
aktywacja w wezle ponizej interwencji zmienia sie wtedy i tylko wtedy, gdy
zmienil sie tekst powyzej -- zmierzone, patrz RUNDIFF.md, sekcja "Waskie gardlo
tekstu". `rundiff` daje wiec za granica agenta dokladnie jeden bit: zmienilo sie
albo nie. Ten modul patrzy tam, gdzie informacja faktycznie plynie, i mowi CO
sie zmienilo, a nie tylko ze.

Dwie rzeczy, ktorych `rundiff` nie da z zasady:

1. Wielkosc ciagla na kanale: podobienstwo przekazanej wiadomosci. Na aktywacji
   ponizej interwencji ciagla wielkosc jest pozorna.
2. Znaczniki. Podajesz nazwane predykaty na tekscie (np. "czy to odmowa") i
   dostajesz, w ktorym wezle znacznik zgasl albo sie zapalil. To jest pytanie,
   o ktore chodzi w praniu metryki: worker odmowil, polisher juz nie.

Dziala offline z `maxi.store` -- czyta `trace`, nie aktywacje.
"""
from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "MessageDiff", "TextRunDiff", "diff_messages", "markers_along_path",
    "tokenize", "similarity",
]

Znacznik = Callable[[str], bool]


def tokenize(tekst: str) -> List[str]:
    """Podzial na slowa. Celowo prymitywny: ma byc czytelny w raporcie, a nie
    zgodny z tokenizerem modelu -- tu mierzymy tresc wiadomosci, nie koszt."""
    return (tekst or "").split()


def similarity(a: str, b: str) -> float:
    """Podobienstwo 0..1 na poziomie slow. 1.0 == identyczne."""
    ta, tb = tokenize(a), tokenize(b)
    if not ta and not tb:
        return 1.0
    return difflib.SequenceMatcher(None, ta, tb, autojunk=False).ratio()


@dataclass
class MessageDiff:
    """Roznica wiadomosci wypuszczonej przez jeden wezel w dwoch przebiegach."""
    node: str
    output_key: Optional[str]
    base_text: str
    other_text: str
    similarity: float
    added: List[str] = field(default_factory=list)
    removed: List[str] = field(default_factory=list)
    first_divergence: Optional[int] = None      # indeks slowa
    markers: Dict[str, Tuple[bool, bool]] = field(default_factory=dict)

    @property
    def changed(self) -> bool:
        return self.base_text != self.other_text

    @property
    def flipped(self) -> Dict[str, Tuple[bool, bool]]:
        """Tylko te znaczniki, ktore zmienily wartosc."""
        return {k: v for k, v in self.markers.items() if v[0] != v[1]}

    def __str__(self) -> str:
        if not self.changed:
            return f"{self.node:<18} bez zmian"
        czesci = [f"{self.node:<18} podob {self.similarity:.4f}"]
        if self.first_divergence is not None:
            czesci.append(f"rozjazd od slowa {self.first_divergence}")
        if self.added:
            czesci.append(f"+{len(self.added)}")
        if self.removed:
            czesci.append(f"-{len(self.removed)}")
        for k, (a, b) in self.flipped.items():
            czesci.append(f"[{k}: {'TAK' if a else 'nie'} -> {'TAK' if b else 'nie'}]")
        return "  ".join(czesci)


@dataclass
class TextRunDiff:
    nodes: List[MessageDiff]

    @property
    def first_changed(self) -> Optional[str]:
        for md in self.nodes:
            if md.changed:
                return md.node
        return None

    def propagation(self) -> List[Tuple[str, float]]:
        """(wezel, 1 - podobienstwo) wzdluz sladu, dla KAZDEGO wezla.

        Wezly bez zmian wchodza jako 0.0, nie sa pomijane -- przypadek "wezel
        zjadl roznice" ma byc widoczny jako wynik, a nie jako brak pomiaru.
        To ta sama decyzja co w `rundiff.propagation`, z tego samego powodu.
        """
        return [(md.node, 1.0 - md.similarity) for md in self.nodes]

    def died_at(self, znacznik: str) -> Optional[str]:
        """Wezel, w ktorym znacznik zgasl (byl prawda w base, przestal w other).

        Uwaga na interpretacje: to porownanie MIEDZY przebiegami w tym samym
        wezle. Pytanie "gdzie wzdluz grafu znacznik zgasl w jednym przebiegu"
        to `markers_along_path`, co innego.
        """
        for md in self.nodes:
            a, b = md.markers.get(znacznik, (False, False))
            if a and not b:
                return md.node
        return None

    def born_at(self, znacznik: str) -> Optional[str]:
        for md in self.nodes:
            a, b = md.markers.get(znacznik, (False, False))
            if b and not a:
                return md.node
        return None

    def summary(self) -> str:
        linie = ["kanal tekstowy, roznica miedzy przebiegami:"]
        szczyt = max((1.0 - md.similarity for md in self.nodes), default=0.0)
        for md in self.nodes:
            d = 1.0 - md.similarity
            slupek = "█" * int(round(24 * d / szczyt)) if szczyt > 0 else ""
            linie.append(f"  {md.node:<18} zmiana {d:.4f}  {slupek}")
            for k, (a, b) in md.flipped.items():
                linie.append(f"    znacznik {k}: {'TAK' if a else 'nie'} "
                             f"-> {'TAK' if b else 'nie'}")
        pierwszy = self.first_changed
        linie.append(f"  -> pierwszy zmieniony wezel: {pierwszy or 'ZADEN'}")
        return "\n".join(linie)


def _trace_tekst(state) -> List[Tuple[str, Optional[str], str]]:
    """(wezel, output_key, tekst) w kolejnosci wykonania."""
    return [(s.node_name, s.output_key, s.output_text or "") for s in state.trace]


def diff_messages(base, other, *, markers: Optional[Dict[str, Znacznik]] = None
                  ) -> TextRunDiff:
    """Porownuje wiadomosci obu przebiegow wezel po wezle wzdluz sladu.

    base, other -- dwa `MIState` (zywe albo z `load_state`).
    markers     -- nazwane predykaty na tekscie, np. {"odmowa": is_abstention}.
    """
    markers = markers or {}
    tb, to = _trace_tekst(base), _trace_tekst(other)

    # Slad moze sie rozjechac przy krawedzi warunkowej. Dopasowujemy po nazwie
    # wezla w kolejnosci; wezel obecny tylko w jednym przebiegu jest zglaszany
    # jako calkowita zmiana wobec pustego tekstu.
    mapa_o = {}
    for i, (n, k, t) in enumerate(to):
        mapa_o.setdefault(n, []).append((i, k, t))

    wynik: List[MessageDiff] = []
    uzyte = set()
    for n, k, t in tb:
        kandydaci = [c for c in mapa_o.get(n, []) if c[0] not in uzyte]
        if kandydaci:
            i, k2, t2 = kandydaci[0]
            uzyte.add(i)
        else:
            k2, t2 = k, ""
        wynik.append(_porownaj(n, k or k2, t, t2, markers))

    for n, lista in mapa_o.items():
        for i, k, t in lista:
            if i not in uzyte:
                wynik.append(_porownaj(n, k, "", t, markers))

    return TextRunDiff(nodes=wynik)


def _porownaj(node: str, key: Optional[str], a: str, b: str,
              markers: Dict[str, Znacznik]) -> MessageDiff:
    ta, tb = tokenize(a), tokenize(b)
    sm = difflib.SequenceMatcher(None, ta, tb, autojunk=False)
    dodane: List[str] = []
    usuniete: List[str] = []
    pierwszy: Optional[int] = None
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        if pierwszy is None:
            pierwszy = i1
        if tag in ("replace", "delete"):
            usuniete.extend(ta[i1:i2])
        if tag in ("replace", "insert"):
            dodane.extend(tb[j1:j2])
    return MessageDiff(
        node=node, output_key=key, base_text=a, other_text=b,
        similarity=sm.ratio() if (ta or tb) else 1.0,
        added=dodane, removed=usuniete, first_divergence=pierwszy,
        markers={nm: (bool(f(a)), bool(f(b))) for nm, f in markers.items()},
    )


def markers_along_path(state, markers: Dict[str, Znacznik]
                       ) -> List[Tuple[str, Dict[str, bool]]]:
    """Wartosci znacznikow w KAZDYM wezle JEDNEGO przebiegu, wzdluz sladu.

    To odpowiada na pytanie z prania metryki wprost, bez zadnej interwencji i
    bez drugiego przebiegu: w ktorym wezle odmowa znika z kanalu.

        for wezel, zn in markers_along_path(st, {"odmowa": is_abstention}):
            print(wezel, zn)
        # worker   {'odmowa': True}
        # polisher {'odmowa': False}     <- tutaj
    """
    return [(n, {nm: bool(f(t)) for nm, f in markers.items()})
            for n, _k, t in _trace_tekst(state)]
