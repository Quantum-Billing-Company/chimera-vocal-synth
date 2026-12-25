"""A seeded sample of CATT's training text (github.com/abjadai/catt, release v2, dataset.zip,
Apache 2.0), for training beside the Fadel split. The zip is 209 MB (1.74 million voweled lines,
mostly Tashkeela), so it isn't committed: this script rebuilds the exact sample.

    curl -LO https://github.com/abjadai/catt/releases/download/v2/dataset.zip
    python3 tools/arabic-diacritizer/catt_sample.py dataset.zip runs/catt-sample.txt --lines 200000

Lines that are also in the Fadel validation or test split are left out, so those stay held out.
"""
import argparse, hashlib, io, lzma, os, random, zipfile
from train import read_lines

SHA256 = "fa332ca9d3118ed8bc974debc681ba3f9d5ebca3cb824073b24bef0314e5fb00"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip")
    ap.add_argument("out")
    ap.add_argument("--lines", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--data", default=os.path.join(os.path.dirname(__file__), "data"))
    a = ap.parse_args()
    h = hashlib.sha256()
    with open(a.zip, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != SHA256:
        raise SystemExit(f"{a.zip}: sha256 {h.hexdigest()}, expected {SHA256}")
    held = {l.strip() for name in ("val.txt", "test.txt") for l in read_lines(a.data, name)}
    with zipfile.ZipFile(a.zip) as z, z.open("dataset/train/train.txt") as f:
        lines = [l.strip() for l in io.TextIOWrapper(f, encoding="utf-8")]
    lines = [l for l in lines if l and l not in held]
    random.Random(a.seed).shuffle(lines)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines[: a.lines]) + "\n")
    print(f"{a.out}: {min(a.lines, len(lines))} of {len(lines)} lines")


if __name__ == "__main__":
    main()
