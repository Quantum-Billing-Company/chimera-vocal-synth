"""Diacritic and word error rates of a diacritizer on voweled lines, with and without case endings
(a word's last letter). See RECIPE.md, "Modern text".

    python3 tools/arabic-diacritizer/der.py ours checkpoints/best.pt CATT_data_gt.txt
    python3 tools/arabic-diacritizer/der.py catt catt_eo.int8.onnx CATT_data_gt.txt

`ours` reads a checkpoint (float weights); `catt` an ONNX export of CATT's encoder-only model
(huggingface.co/TigreGotico/catt-diacritizer), run with onnxruntime. Every Arabic letter is scored,
one of the 15 classes in common.py, so a letter left bare counts as "nothing".
"""
import os, sys, lzma
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import split_marks, CHAR_IDS, CLASSES, CLASS_IDS, char_id, FATHA, DAMMA, KASRA, SUKUN, SHADDA, FATHATAN, DAMMATAN, KASRATAN
import numpy as np

def read(p):
    return (lzma.open(p, "rt", encoding="utf-8") if p.endswith(".xz") else open(p, encoding="utf-8")).read().splitlines()

def pieces(bare, n=200):
    s = 0
    while s < len(bare):
        e = min(len(bare), s + n)
        if e < len(bare):
            c = bare.rfind(" ", s, e)
            e = c + 1 if c > s else e
        yield s, e
        s = e

def ours(ck):
    import torch
    from train import Diacritizer
    d = torch.load(ck, map_location="cpu")
    sd = d["state"]
    hidden = sd["lstm.weight_hh_l0"].shape[1]
    m = Diacritizer(hidden=hidden); m.load_state_dict(sd); m.eval()
    def pred(bare):
        out = []
        with torch.no_grad():
            for s, e in pieces(bare):
                x = torch.tensor([[char_id(c) for c in bare[s:e]]])
                out += m(x).argmax(-1)[0].tolist()
        return out
    return pred

BW = dict(zip("ءآأؤإئابةتثجحخدذرزسشصضطظعغفقكلمنهوىيٱ", "'|>&<}AbptvjHxd*rzs$SDTZEgfqklmnhwYyA"))
CATT_LETTERS = ['<PAD>', '<BOS>', '<EOS>', ' ', '$', '&', "'", '*', '<', '>', 'A', 'D', 'E', 'H', 'S', 'T', 'Y', 'Z', 'b', 'd', 'f', 'g', 'h', 'j', 'k', 'l', 'm', 'n', 'p', 'q', 'r', 's', 't', 'v', 'w', 'x', 'y', 'z', '|', '}', '<MASK>']
CATT_TAGS = ['<PAD>', '<BOS>', '<EOS>', '<NT>', '<SD>', '<SDD>', '<SF>', '<SFF>', '<SK>', '<SKK>', 'F', 'K', 'N', 'a', 'i', 'o', 'u', '~']
TAG2CLS = {'<NT>': "", '<SD>': SHADDA + DAMMA, '<SDD>': SHADDA + DAMMATAN, '<SF>': SHADDA + FATHA, '<SFF>': SHADDA + FATHATAN, '<SK>': SHADDA + KASRA, '<SKK>': SHADDA + KASRATAN,
           'F': FATHATAN, 'K': KASRATAN, 'N': DAMMATAN, 'a': FATHA, 'i': KASRA, 'o': SUKUN, 'u': DAMMA, '~': SHADDA}

def catt(path):
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = 2
    sess = ort.InferenceSession(path, so)
    lid = {c: i for i, c in enumerate(CATT_LETTERS)}
    def pred(bare):
        out = []
        for s, e in pieces(bare):
            ids = np.array([[lid[BW[c]] if c in BW else lid[' '] for c in bare[s:e]]], dtype=np.int64)
            n = ids.shape[1]
            mask = np.ones((1, 1, n, n), dtype=bool)
            logits = sess.run(None, {"src": ids, "src_mask": mask})[0][0]
            logits[:, :3] = -1e9
            for k in logits.argmax(-1):
                out.append(CLASS_IDS[TAG2CLS[CATT_TAGS[k]]])
        return out
    return pred

def main():
    kind, path, data = sys.argv[1:4]
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
    pred = ours(path) if kind == "ours" else catt(path)
    L = dict(all=[0, 0], noce=[0, 0], ce=[0, 0]); W = dict(ce=[0, 0], noce=[0, 0])
    lines = read(data)[:limit]
    for line in lines:
        bare, gold = split_marks(line.strip())
        if not bare: continue
        p = pred(bare)
        i = 0
        while i < len(bare):
            if bare[i] not in CHAR_IDS: i += 1; continue
            j = i
            while j < len(bare) and bare[j] in CHAR_IDS: j += 1
            wrong_any = wrong_noce = False
            for k in range(i, j):
                bad = p[k] != gold[k]
                last = k == j - 1
                L["all"][0] += bad; L["all"][1] += 1
                L["ce" if last else "noce"][0] += bad; L["ce" if last else "noce"][1] += 1
                wrong_any |= bad
                if not last: wrong_noce |= bad
            W["ce"][0] += wrong_any; W["ce"][1] += 1
            W["noce"][0] += wrong_noce; W["noce"][1] += 1
            i = j
    f = lambda a: f"{100*a[0]/a[1]:.2f}%"
    print(f"{kind} {path.split('/')[-1]} on {data.split('/')[-1]} ({len(lines)} lines): DER {f(L['all'])}, DER without case endings {f(L['noce'])}, case-ending errors {f(L['ce'])}, WER {f(W['ce'])}, WER without case endings {f(W['noce'])}")

if __name__ == '__main__':
    main()
