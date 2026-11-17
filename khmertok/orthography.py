"""Khmer orthography: Unicode character classes, orthographic atoms, and legality.

Granularities
-------------
``G-atom`` (grapheme atom)
    The minimal code-point sequence that must stay together to remain
    *renderable*: a base, its coeng stack and its dependent marks.  Equivalent
    to a Unicode UAX #29 extended grapheme cluster, including the Unicode 15.1
    conjunct rule GB9c which bonds ``COENG + consonant`` only when the coeng
    directly follows a base consonant.

``S-atom`` (syllable atom)
    The traditional Khmer orthographic syllable: a G-atom plus any trailing
    full-size consonants that act as a coda.

Why UAX #29 is not enough for Khmer
-----------------------------------
Khmer digital text very often places ``COENG`` *after* a dependent vowel
instead of immediately after the base consonant, e.g. ``ខែ្មរ`` for the correct
``ខ្មែរ``.  Because the coeng no longer directly follows a base, GB9c does not
fire and UAX #29 ends the grapheme cluster at the coeng, emitting ``ខែ្`` -- a
fragment that ends in a dangling coeng and cannot be rendered on its own.
:func:`repair_atoms` fixes this; :func:`fix_misplaced_coeng` repairs the text.

Legality tiers
--------------
Tier 1 (``HARD``) violations make a fragment unrenderable in isolation: an
orphan coeng, an orphan dependent mark, a dangling coeng, a doubled coeng.
Tier 2 (``SOFT``) violations are canonical-order problems a reader still parses.
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from enum import Enum

# --------------------------------------------------------------------------
# Unicode inventory for the Khmer block (U+1780..U+17FF)
# --------------------------------------------------------------------------
COENG = 0x17D2
ZWSP = 0x200B
ZWNJ = 0x200C
ZWJ = 0x200D

CONSONANTS = frozenset(range(0x1780, 0x17A3))           # ក .. អ
INDEPENDENT_VOWELS = frozenset(range(0x17A3, 0x17B4))   # ឣ .. ឳ
INHERENT_VOWELS = frozenset(range(0x17B4, 0x17B6))      # ឴ ឵ (deprecated)
DEPENDENT_VOWELS = frozenset(range(0x17B6, 0x17C6))     # ា .. ៅ
SIGNS = frozenset(range(0x17C6, 0x17D2)) | {0x17D3}     # ំ .. ៑, ៓
KHMER_PUNCT = frozenset(range(0x17D4, 0x17DC))          # ។ .. ៛
AVAKRAHASANYA = 0x17DC
ATTHACAN = 0x17DD
KHMER_DIGITS = frozenset(range(0x17E0, 0x17EA))         # ០ .. ៩

KHMER_BLOCK = frozenset(range(0x1780, 0x1800))

#: Marks that may only appear *after* a base inside the same atom.
TAIL_MARKS = frozenset(INHERENT_VOWELS | DEPENDENT_VOWELS | SIGNS | {ATTHACAN})

#: Code points that can serve as the base (nucleus) of an atom.
BASES = frozenset(CONSONANTS | INDEPENDENT_VOWELS | KHMER_DIGITS | {AVAKRAHASANYA})

#: Characters that delimit a Khmer run without belonging to any atom.
DELIMITERS = frozenset(
    {" ", "\t", "\n", "\r", "\u00a0", chr(ZWSP), chr(ZWNJ), chr(ZWJ)}
    | {chr(c) for c in KHMER_PUNCT}
)

#: Generic combining classes; UAX #29 rules GB9 / GB9a forbid a break before
#: them regardless of script, so they always attach to the preceding base.
_COMBINING_CATEGORIES = frozenset({"Mn", "Me", "Mc"})

# Canonical ordering of dependent marks following a base.  Almost every Khmer
# mark has ccc=0, so Unicode canonical ordering does NOT reorder them; the
# order present in the text is meaningful and must be checked explicitly.
MARK_ORDER: dict[int, int] = {
    0x17C9: 10,   # MUUSIKATOAN     ៉
    0x17CA: 10,   # TRIISAP         ៊
    0x17CC: 20,   # ROBAT           ៌
    0x17CD: 20,   # TOANDAKHIAT     ៍
    0x17CE: 20,   # KAKABAT         ៎
    0x17CF: 20,   # AHSDA           ៏
    0x17D0: 20,   # SAMYOK SANNYA   ័
    0x17D1: 20,   # VIRIAM          ៑
    0x17D3: 20,   # BATHAMASAT      ៓
}
for _cp in DEPENDENT_VOWELS:
    MARK_ORDER.setdefault(_cp, 30)
MARK_ORDER.setdefault(0x17C6, 40)   # NIKAHIT          ំ
MARK_ORDER.setdefault(0x17C7, 50)   # REAHMUK          ះ
MARK_ORDER.setdefault(0x17C8, 50)   # YUUKALEAPINTU    ៈ
MARK_ORDER.setdefault(0x17CB, 60)   # BANTOC           ់


class Tier(str, Enum):
    HARD = "hard"
    SOFT = "soft"


@dataclass(frozen=True)
class Violation:
    tier: Tier
    code: str
    position: int
    detail: str


#: Codes that make a fragment unrenderable in isolation, i.e. its base is in
#: another token.  ``ORPHAN_LINKER_LEAD`` is emitted by the generic profiles in
#: :mod:`khmertok.abugida`; Khmer itself reports ``ORPHAN_COENG_LEAD``.
ORPHAN_CODES = frozenset({"ORPHAN_COENG_LEAD", "ORPHAN_MARK_LEAD",
                          "ORPHAN_LINKER_LEAD"})


# --------------------------------------------------------------------------
# Character predicates
# --------------------------------------------------------------------------
def is_khmer(cp: int) -> bool:
    return cp in KHMER_BLOCK


def is_base(cp: int) -> bool:
    return cp in BASES


def is_tail(cp: int) -> bool:
    """A Khmer combining mark requiring a preceding base inside the atom."""
    return cp == COENG or cp in TAIL_MARKS


def is_combining(ch: str) -> bool:
    return unicodedata.category(ch) in _COMBINING_CATEGORIES


def is_delimiter(ch: str) -> bool:
    return ch in DELIMITERS


def contains_khmer(text: str) -> bool:
    return any(is_khmer(ord(c)) for c in text)


def khmer_char_count(text: str) -> int:
    return sum(1 for c in text if is_khmer(ord(c)))


# Script-neutral aliases.  ``khmertok.metrics`` scores any script profile from
# ``khmertok.abugida`` through the same accumulator, and a profile exposes
# ``contains_script`` / ``script_char_count``; the Khmer module answers to the
# same names so that it can be used as the default without branching.
contains_script = contains_khmer
script_char_count = khmer_char_count


# --------------------------------------------------------------------------
# Atom segmentation
# --------------------------------------------------------------------------
def _g_atom_end(text: str, start: int) -> int:
    """End index (exclusive) of the G-atom that begins at ``start``.

    Faithful to UAX #29 for Khmer: a ``COENG`` never starts a new atom (GB9),
    but it only bonds to the consonant that follows it when it directly follows
    a base consonant (GB9c, Unicode 15.1 Indic Conjunct Break).
    """
    n = len(text)
    i = start + 1                                   # consume the base
    while i < n:
        cp = ord(text[i])
        if cp == COENG:
            prev = ord(text[i - 1])
            linker_active = is_base(prev)           # GB9c condition
            if linker_active and i + 1 < n and is_base(ord(text[i + 1])):
                i += 2                              # coeng + subscript base
                continue
            return i + 1                            # atom ends after the coeng
        if is_tail(cp) or is_combining(text[i]):
            i += 1
            continue
        break
    return i


def g_atoms(text: str) -> list[tuple[int, int]]:
    """Segment ``text`` into grapheme atoms as ``(start, end)`` spans.

    The spans tile the input exactly: concatenating them reproduces ``text``.
    """
    spans: list[tuple[int, int]] = []
    i, n = 0, len(text)
    while i < n:
        if is_base(ord(text[i])):
            end = _g_atom_end(text, i)
        elif is_combining(text[i]) and spans:
            # generic combining mark with no base of its own: attach backwards
            s, _ = spans.pop()
            end = _g_atom_end(text, s)
            spans.append((s, max(end, i + 1)))
            i = max(end, i + 1)
            continue
        else:
            end = i + 1
        spans.append((i, end))
        i = end
    return spans


def _is_coda(text: str, i: int) -> bool:
    """True when the consonant at ``i`` closes a syllable rather than opening one.

    A consonant opens a new syllable when it carries a nucleus of its own, i.e.
    when it is followed by a coeng (starting a subscript stack) or by a
    dependent mark.
    """
    n = len(text)
    if i >= n or ord(text[i]) not in CONSONANTS:
        return False
    j = i + 1
    if j >= n:
        return True
    nxt = ord(text[j])
    return not (nxt == COENG or is_tail(nxt))


def s_atoms(text: str) -> list[tuple[int, int]]:
    """Segment ``text`` into syllable atoms (G-atom plus trailing codas)."""
    spans: list[tuple[int, int]] = []
    i, n = 0, len(text)
    while i < n:
        if not is_base(ord(text[i])):
            end = i + 1
            spans.append((i, end))
            i = end
            continue
        end = _g_atom_end(text, i)
        while end < n and _is_coda(text, end):
            end += 1
        spans.append((i, end))
        i = end
    return spans


def atom_spans(text: str, granularity: str = "grapheme") -> list[tuple[int, int]]:
    return g_atoms(text) if granularity == "grapheme" else s_atoms(text)


def segment_atoms(text: str, granularity: str = "grapheme") -> list[str]:
    return [text[a:b] for a, b in atom_spans(text, granularity)]


# --------------------------------------------------------------------------
# Repair: guarantee every emitted atom is Tier-1 legal
# --------------------------------------------------------------------------
def repair_atoms(text: str, granularity: str = "grapheme") -> list[tuple[int, int]]:
    """Atom spans in which no atom has a dangling coeng or a leading orphan mark.

    UAX #29 emits ``ខែ្`` for the common misspelling ``ខែ្មរ``; that fragment
    ends in a dangling coeng and cannot be rendered alone.  We merge it forward
    with the following atom(s) until the result is legal, which is the Khmer
    analogue of the ``fixToken`` repair proposed for Indic scripts.
    """
    spans = atom_spans(text, granularity)
    out: list[tuple[int, int]] = []
    for s, e in spans:
        if out:
            ps, pe = out[-1]
            prev_fragment = text[ps:pe]
            needs_merge = (
                prev_fragment.endswith(chr(COENG))
                or (text[s:e] and ord(text[s]) in TAIL_MARKS)
                or (text[s:e] and ord(text[s]) == COENG)
            )
            if needs_merge:
                out[-1] = (ps, e)
                continue
        out.append((s, e))
    return out


def repair_segment(text: str, granularity: str = "grapheme") -> list[str]:
    return [text[a:b] for a, b in repair_atoms(text, granularity)]


def fix_misplaced_coeng(text: str) -> tuple[str, int]:
    """Repair ``base vowel* COENG consonant`` -> ``base COENG consonant vowel*``.

    Returns the repaired text and the number of repairs applied.  This is the
    dominant orthographic corruption in Khmer web text and is invisible to
    UAX #29, which instead emits an unrenderable dangling-coeng grapheme.

    The repair only fires when the base found by walking back over the
    intervening marks is a *primary* base, i.e. one that is not itself
    subscripted.  Otherwise the coeng is treated as spurious noise rather than
    misplaced, and the text is left untouched: e.g. ``ឆ្នាំ្កក្រោយ`` is a stray
    coeng before the next word ``ក្រោយ``, not a mis-ordered ``ឆ្នាំ``.
    """
    cps = list(text)
    n = len(cps)
    fixes = 0
    i = 0
    while i < n:
        if ord(cps[i]) == COENG and i > 0:
            # walk back over the marks that sit between the base and the coeng
            j = i - 1
            marks_start = i
            crossed_coeng = False
            while j >= 0 and (ord(cps[j]) in TAIL_MARKS or ord(cps[j]) == COENG):
                crossed_coeng = crossed_coeng or ord(cps[j]) == COENG
                marks_start = j
                j -= 1
            primary_base = (
                j >= 0
                and is_base(ord(cps[j]))
                and not crossed_coeng
                and not (j > 0 and ord(cps[j - 1]) == COENG)
            )
            if primary_base and marks_start < i and i + 1 < n and is_base(ord(cps[i + 1])):
                marks = cps[marks_start:i]
                sub = [cps[i], cps[i + 1]]
                cps[marks_start:i + 2] = sub + marks
                fixes += 1
                i = marks_start + len(sub) + len(marks)
                continue
        i += 1
    return "".join(cps), fixes


def count_misplaced_coeng(text: str) -> int:
    _, k = fix_misplaced_coeng(text)
    return k


# --------------------------------------------------------------------------
# Legality
# --------------------------------------------------------------------------
def violations(fragment: str, tier2: bool = True) -> list[Violation]:
    """Orthographic violations of ``fragment`` viewed as a standalone token."""
    out: list[Violation] = []
    if not fragment:
        return out

    cps = [ord(c) for c in fragment]

    # --- Tier 1: structural -------------------------------------------------
    if cps[0] == COENG:
        out.append(Violation(Tier.HARD, "ORPHAN_COENG_LEAD", 0,
                             "fragment begins with U+17D2 COENG; the base it "
                             "subscribes to lies in an earlier token"))
    elif cps[0] in TAIL_MARKS:
        out.append(Violation(Tier.HARD, "ORPHAN_MARK_LEAD", 0,
                             f"fragment begins with combining mark U+{cps[0]:04X} "
                             f"that has no base inside this token"))
    if cps[-1] == COENG:
        out.append(Violation(Tier.HARD, "DANGLING_COENG", len(cps) - 1,
                             "fragment ends with U+17D2 COENG; the subscript "
                             "consonant lies in a later token"))
    for i, cp in enumerate(cps):
        if cp != COENG:
            continue
        if i + 1 >= len(cps):
            continue
        nxt = cps[i + 1]
        if nxt == COENG:
            out.append(Violation(Tier.HARD, "DOUBLE_COENG", i,
                                 "two consecutive U+17D2 COENG signs"))
        elif not is_base(nxt):
            out.append(Violation(Tier.HARD, "COENG_NON_BASE", i,
                                 f"U+17D2 followed by U+{nxt:04X}, which cannot "
                                 f"be subscripted"))
    if not tier2:
        return out

    # --- Tier 2: canonical mark order --------------------------------------
    i, n = 0, len(cps)
    while i < n:
        if is_base(cps[i]):
            j = i + 1
            keys: list[int] = []
            while j < n and not is_base(cps[j]):
                if cps[j] == COENG:
                    j += 2
                    continue
                keys.append(MARK_ORDER.get(cps[j], 25))
                j += 1
            if sum(1 for k in keys if k == 30) > 1:
                out.append(Violation(Tier.SOFT, "MULTIPLE_PRIMARY_VOWELS", i,
                                     "atom carries more than one primary "
                                     "dependent vowel"))
            if keys != sorted(keys):
                out.append(Violation(Tier.SOFT, "NON_CANONICAL_MARK_ORDER", i,
                                     f"mark order {keys} is not canonical"))
            i = j
        else:
            i += 1
    return out


def is_legal_fragment(fragment: str, tier2: bool = False) -> bool:
    return not violations(fragment, tier2=tier2)


# --------------------------------------------------------------------------
# Normalisation
# --------------------------------------------------------------------------
INVISIBLE = frozenset({ZWSP, ZWNJ, ZWJ, 0x200E, 0x200F, 0xFEFF})


def strip_invisible(text: str) -> str:
    return "".join(c for c in text if ord(c) not in INVISIBLE)


def canonicalize(text: str, repair: bool = True) -> str:
    """Stable pre-tokenisation normalisation for Khmer text.

    Applies NFC, drops zero-width characters, and (by default) repairs
    misplaced coeng signs so that downstream atom segmentation is meaningful.
    """
    text = unicodedata.normalize("NFC", text)
    text = strip_invisible(text)
    if repair:
        text, _ = fix_misplaced_coeng(text)
    return text
