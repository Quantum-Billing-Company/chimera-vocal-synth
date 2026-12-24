"""Vowel lines of Arabic text with CATT's encoder-only model (Apache 2.0), in our 15 classes: how
data/fleurs-catt.txt was made (RECIPE.md, "Modern text").

    python3 tools/arabic-diacritizer/label_catt.py catt_eo.int8.onnx fleurs_ar.txt fleurs_catt.txt
"""
import os, sys, unicodedata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from der import catt, CLASSES, CHAR_IDS
from common import TATWEEL
model, src, dst = sys.argv[1:4]
pred = catt(model)
out = []
for line in open(src, encoding="utf-8"):
    text = unicodedata.normalize("NFC", line.strip()).replace(TATWEEL, "")
    bare = "".join(c for c in text if unicodedata.category(c) != "Mn")
    if not bare:
        continue
    p = pred(bare)
    out.append("".join(c + (CLASSES[k] if c in CHAR_IDS else "") for c, k in zip(bare, p)))
open(dst, "w", encoding="utf-8").write("\n".join(out) + "\n")
print(len(out), "lines")
