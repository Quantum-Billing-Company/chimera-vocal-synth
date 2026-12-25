"""Shared by train.py and export.py: the character set and the diacritic classes.

The diacritizer reads Arabic text with its marks removed and gives each letter one class: what
follows it (nothing, a short vowel, sukun, tanween, or shadda with one of those).
"""
import unicodedata

# Inputs: Arabic letters, a space and "other" (punctuation, digits, Latin). Index 0 pads.
LETTERS = [chr(c) for c in range(0x0621, 0x063B)] + [chr(c) for c in range(0x0641, 0x064B)] + ["\u0671"]
PAD, SPACE, OTHER = 0, 1, 2
CHAR_IDS = {ch: i + 3 for i, ch in enumerate(LETTERS)}
N_CHARS = len(LETTERS) + 3

FATHA, DAMMA, KASRA, SUKUN, SHADDA = "\u064E", "\u064F", "\u0650", "\u0652", "\u0651"
FATHATAN, DAMMATAN, KASRATAN = "\u064B", "\u064C", "\u064D"
# The class list, in the order the Rust side reads it (crates/chimera/src/phonetics/arabic.rs).
VOWELS = ["", FATHA, DAMMA, KASRA, SUKUN, FATHATAN, DAMMATAN, KASRATAN]
CLASSES = VOWELS + [SHADDA + v for v in VOWELS if v != SUKUN]
CLASS_IDS = {c: i for i, c in enumerate(CLASSES)}
MARKS = set(VOWELS[1:]) | {SHADDA}
TATWEEL = "\u0640"


def char_id(ch):
    if ch.isspace():
        return SPACE
    return CHAR_IDS.get(ch, OTHER)


def split_marks(text):
    """Diacritized text -> (bare characters, one class per character).

    Marks on a non-letter are dropped; a letter with marks the class list can't hold (two vowels)
    keeps the first vowel."""
    text = unicodedata.normalize("NFC", text).replace(TATWEEL, "")
    bare, classes = [], []
    for ch in text:
        if ch in MARKS:
            if not bare or bare[-1] not in CHAR_IDS:
                continue
            classes[-1] += ch
        elif unicodedata.category(ch) == "Mn":
            continue
        else:
            bare.append(ch)
            classes.append("")
    out = []
    for c in classes:
        shadda = SHADDA in c
        vowel = next((m for m in c if m in VOWELS[1:]), "")
        if shadda and vowel == SUKUN:
            vowel = ""
        out.append(CLASS_IDS[(SHADDA if shadda else "") + vowel])
    return "".join(bare), out
