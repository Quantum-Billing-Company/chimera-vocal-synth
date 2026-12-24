"""Write a trained checkpoint as crates/chimera/src/phonetics/arabic_diacritizer.bin, the int8 form
the engine reads (arabic_diacritizer.rs), and report the error the quantized weights give.

    python3 tools/arabic-diacritizer/export.py checkpoints/best.pt <out.bin> [--data <dir>]
"""
import argparse, os, struct
import torch
from common import N_CHARS, CLASSES
from train import Diacritizer, chunks, evaluate, read_lines


def quantize(w):
    """Per-row symmetric int8: (scales, int8 values)."""
    scale = w.abs().amax(dim=1).clamp(min=1e-8) / 127
    q = torch.round(w / scale[:, None]).clamp(-127, 127).to(torch.int8)
    return scale, q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("--data")
    a = ap.parse_args()
    ck = torch.load(a.checkpoint, map_location="cpu")
    model = Diacritizer(hidden=ck["hidden"])
    model.load_state_dict(ck["state"])
    sd = model.state_dict()
    H, layers = ck["hidden"], model.lstm.num_layers
    emb = sd["emb.weight"].shape[1]
    out = bytearray(b"ARDZ")
    out += struct.pack("<6I", 1, N_CHARS, emb, H, layers, len(CLASSES))

    def matrix(name):
        scale, q = quantize(sd[name].float())
        sd[name] = q.float() * scale[:, None]  # the weights as the engine sees them
        for s, row in zip(scale.tolist(), q):
            out.extend(struct.pack("<f", s))
            out.extend(row.numpy().tobytes())

    def vector(t):
        out.extend(struct.pack(f"<{t.numel()}f", *t.float().tolist()))

    matrix("emb.weight")
    for l in range(layers):
        for sfx in ["", "_reverse"]:
            matrix(f"lstm.weight_ih_l{l}{sfx}")
            matrix(f"lstm.weight_hh_l{l}{sfx}")
            vector(sd[f"lstm.bias_ih_l{l}{sfx}"] + sd[f"lstm.bias_hh_l{l}{sfx}"])
    matrix("out.weight")
    vector(sd["out.bias"])
    with open(a.out, "wb") as f:
        f.write(out)
    print(f"{a.out}: {len(out)} bytes")
    if a.data:
        model.load_state_dict(sd)
        lines = read_lines(a.data, "test.txt")
        print(f"int8 test DER {evaluate(model, list(chunks(lines, 200)))*100:.2f}% (float {ck['val_der']*100:.2f}% on val)")


if __name__ == "__main__":
    main()
