"""Orthographic atoms and legality for abugida scripts beyond Khmer.

Experiment 2b asks whether the illegal-fragment problem documented for Khmer is
a property of Khmer or a property of *deploying subword models on abugidas*.
This module therefore generalises the two pieces of the Khmer analysis that are
script-specific -- the atom (the smallest renderable unit) and the legality
predicate -- so that exactly the same measurement can be run on Thai, Lao,
Myanmar, Devanagari and Tibetan.

Atoms
-----
For every script except Khmer the atom is the Unicode UAX #29 extended
grapheme cluster, taken from the ``regex`` implementation of #29 (which
includes GB9c, the Indic conjunct rule).  The Khmer profile delegates to
:mod:`khmertok.orthography` so that the cross-script table and the main results
cannot drift apart.

Legality
--------
Two tiers, both structural:

``ORPHAN_MARK_LEAD`` / ``ORPHAN_LINKER_LEAD``
    the fragment begins with a combining mark or with a virama-class linker.
    Such a fragment cannot be rendered on its own in any of these scripts: the
    base it belongs to is in the previous token.  This is the conservative
    reading of "illegal" and is what ``orphan_only=True`` reports.

``DANGLING_LINKER`` / ``LINKER_NON_BASE`` / ``DOUBLE_LINKER``
    the fragment ends with, or misuses, a linker that subscripts a *following*
    base (Khmer coeng U+17D2, Myanmar virama U+1039, Devanagari virama
    U+094D).  The orthographic unit is broken across the token boundary; the
    result is still renderable for Indic scripts -- as a half letter -- but it
    is not a well-formed standalone unit.

Thai, Lao and Tibetan have no forward-linking sign at all (Thai U+0E3A PHINTHU
and Lao U+0EBA PALI VIRAMA cancel the *preceding* consonant, so they are
marks, not linkers); for those scripts every illegal fragment is an orphan
mark and the two tiers coincide.
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field

import regex as _regex

from . import orthography as O
from .orthography import Tier, Violation

_GRAPHEME = _regex.compile(r"\X")

#: Code points whose name marks them as subscripting a *following* base.
LINKERS = {
    "Khmr": frozenset({0x17D2}),                 # KHMER SIGN COENG
    "Thai": frozenset(),                         # U+0E3A phinthu is a mark
    "Laoo": frozenset(),                         # U+0EBA pali virama ditto
    "Mymr": frozenset({0x1039}),                 # MYANMAR SIGN VIRAMA
    "Deva": frozenset({0x094D}),                 # DEVANAGARI SIGN VIRAMA
    "Tibt": frozenset(),                         # tsheg-delimited, no virama
}

#: Unicode blocks covered by each profile.
BLOCKS = {
    "Khmr": ((0x1780, 0x1800),),
    "Thai": ((0x0E00, 0x0E80),),
    "Laoo": ((0x0E80, 0x0F00),),
    "Mymr": ((0x1000, 0x10A0), (0xAA60, 0xAA80)),
    "Deva": ((0x0900, 0x0980), (0xA8E0, 0xA900)),
    "Tibt": ((0x0F00, 0x1000),),
}

_BASE_CATEGORIES = frozenset({"Lo", "Nd", "No"})
_MARK_CATEGORIES = frozenset({"Mn", "Mc", "Me"})

#: Codes that make a fragment unrenderable in isolation, whatever the script.
ORPHAN_CODES = O.ORPHAN_CODES


def _inventory(blocks: tuple[tuple[int, int], ...]
               ) -> tuple[frozenset[int], frozenset[int]]:
    """(bases, marks) derived from Unicode general categories in ``blocks``."""
    bases: set[int] = set()
    marks: set[int] = set()
    for lo, hi in blocks:
        for cp in range(lo, hi):
            ch = chr(cp)
            try:
                cat = unicodedata.category(ch)
                unicodedata.name(ch)
            except ValueError:
                continue
            if cat in _BASE_CATEGORIES:
                bases.add(cp)
            elif cat in _MARK_CATEGORIES:
                marks.add(cp)
    return frozenset(bases), frozenset(marks)


@dataclass(frozen=True)
class ScriptProfile:
    """Atom segmentation and legality for one script."""
    script: str                                    # ISO 15924
    name: str
    blocks: tuple[tuple[int, int], ...]
    bases: frozenset[int] = field(init=False)
    marks: frozenset[int] = field(init=False)
    linkers: frozenset[int] = field(init=False)

    def __post_init__(self) -> None:
        bases, marks = _inventory(self.blocks)
        object.__setattr__(self, "bases", bases)
        object.__setattr__(self, "marks", marks | LINKERS[self.script])
        object.__setattr__(self, "linkers", LINKERS[self.script])

    # -- duck-typed to khmertok.orthography so one accumulator serves all ----
    def is_script_char(self, cp: int) -> bool:
        return any(lo <= cp < hi for lo, hi in self.blocks)

    def contains_script(self, text: str) -> bool:
        return any(self.is_script_char(ord(c)) for c in text)

    def script_char_count(self, text: str) -> int:
        return sum(1 for c in text if self.is_script_char(ord(c)))

    def atom_spans(self, text: str,
                   granularity: str = "grapheme") -> list[tuple[int, int]]:
        if self.script == "Khmr":
            return O.atom_spans(text, granularity)
        return self._rejoin_leads([(m.start(), m.end())
                                   for m in _GRAPHEME.finditer(text)], text)

    def raw_grapheme_spans(self, text: str) -> list[tuple[int, int]]:
        """UAX #29 extended grapheme clusters, without the lead-rejoin fix.

        ``atom_spans`` repairs Unicode's under-grouping; this returns exactly
        what ``\\X`` produces, so the audit can report how much of a script's
        illegality belongs to the standard rather than to any tokenizer.
        """
        if self.script == "Khmr":
            return O.atom_spans(text, "grapheme")
        return [(m.start(), m.end()) for m in _GRAPHEME.finditer(text)]

    def repaired_atom_spans(self, text: str,
                            granularity: str = "grapheme"
                            ) -> list[tuple[int, int]]:
        """Atom spans in which every atom is a legal fragment.

        This is the unit CA-BPE merges over.  Khmer web text contains misplaced
        coeng, which UAX #29 turns into an unrenderable dangling-coeng cluster,
        so the Khmer path repairs it; the other scripts need no repair because
        ``_rejoin_leads`` already guarantees legality there.
        """
        if self.script == "Khmr":
            return O.repair_atoms(text, granularity)
        return self.atom_spans(text, granularity)

    def _rejoin_leads(self, spans: list[tuple[int, int]],
                      text: str) -> list[tuple[int, int]]:
        """Merge every cluster that begins with a combining mark into its base.

        UAX #29 rule GB9a joins a base with following ``SpacingMark``
        characters, but Unicode assigns ``GCB=Other`` to Myanmar U+102B, U+102C
        and U+1038, so ``\\X`` breaks *before* them: 18.8 % of the clusters in
        the released Myanmar corpus begin with a mark and would be illegal
        before any tokenizer touched them (``uax29_caveat.my`` in
        ``results/cross_script.json``).  The atom is therefore defined as the
        shortest UAX #29-consistent unit that satisfies the legality predicate
        -- the same relation the Khmer coeng repair has to ``\\X``.
        """
        out: list[tuple[int, int]] = []
        for a, b in spans:
            prev = out[-1] if out else None
            if (prev is not None and ord(text[a]) in self.marks
                    and prev[1] == a and text[prev[0]:a].strip()):
                out[-1] = (prev[0], b)
            else:
                out.append((a, b))
        return out

    def violations(self, fragment: str,
                   tier2: bool = False) -> list[Violation]:
        """Tier-1 structural violations of ``fragment`` as a standalone token."""
        if not fragment:
            return []
        if self.script == "Khmr":
            return O.violations(fragment, tier2=tier2)
        cps = [ord(c) for c in fragment]
        out: list[Violation] = []
        if cps[0] in self.linkers:
            out.append(Violation(
                Tier.HARD, "ORPHAN_LINKER_LEAD", 0,
                f"fragment begins with linker U+{cps[0]:04X}; the base it "
                f"subscribes to lies in an earlier token"))
        elif cps[0] in self.marks:
            out.append(Violation(
                Tier.HARD, "ORPHAN_MARK_LEAD", 0,
                f"fragment begins with combining mark U+{cps[0]:04X} that has "
                f"no base inside this token"))
        if cps[-1] in self.linkers:
            out.append(Violation(
                Tier.HARD, "DANGLING_LINKER", len(cps) - 1,
                f"fragment ends with linker U+{cps[-1]:04X}; the subscript "
                f"base lies in a later token"))
        for i, cp in enumerate(cps):
            if cp not in self.linkers or i + 1 >= len(cps):
                continue
            nxt = cps[i + 1]
            if nxt in self.linkers:
                out.append(Violation(
                    Tier.HARD, "DOUBLE_LINKER", i,
                    f"two consecutive linkers U+{cp:04X}"))
            elif nxt not in self.bases:
                out.append(Violation(
                    Tier.HARD, "LINKER_NON_BASE", i,
                    f"linker U+{cp:04X} followed by U+{nxt:04X}, which cannot "
                    f"be subscripted"))
        return out

    def is_legal_fragment(self, fragment: str, orphan_only: bool = False,
                          tier2: bool = False) -> bool:
        vs = self.violations(fragment, tier2=tier2)
        if orphan_only:
            vs = [v for v in vs if v.code in ORPHAN_CODES]
        return not vs

    def violation_codes(self, fragment: str,
                        orphan_only: bool = False) -> list[str]:
        vs = self.violations(fragment)
        if orphan_only:
            vs = [v for v in vs if v.code in ORPHAN_CODES]
        return sorted({v.code for v in vs})


def _profile(script: str, name: str) -> ScriptProfile:
    return ScriptProfile(script=script, name=name, blocks=BLOCKS[script])


#: Khmer plus the five scripts audited in Experiment 2b, keyed by language.
PROFILES: dict[str, ScriptProfile] = {
    "km": _profile("Khmr", "Khmer"),
    "th": _profile("Thai", "Thai"),
    "lo": _profile("Laoo", "Lao"),
    "my": _profile("Mymr", "Myanmar"),
    "hi": _profile("Deva", "Devanagari"),
    "bo": _profile("Tibt", "Tibetan"),
}

SCRIPT_OF = {lang: p.script for lang, p in PROFILES.items()}


def profile(lang: str) -> ScriptProfile:
    return PROFILES[lang]
