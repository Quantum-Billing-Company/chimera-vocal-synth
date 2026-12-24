"""Train the Arabic diacritizer: a two-layer character BiLSTM (see RECIPE.md).

    python3 tools/arabic-diacritizer/train.py --data <dir with train.txt val.txt> --out <dir>
"""
import argparse, lzma, math, os, random, time
import torch
import torch.nn as nn
from common import N_CHARS, CLASSES, CHAR_IDS, char_id, split_marks


class Diacritizer(nn.Module):
    def __init__(self, emb=32, hidden=96, layers=2):
        super().__init__()
        self.emb = nn.Embedding(N_CHARS, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hidden, num_layers=layers, bidirectional=True, batch_first=True)
        self.out = nn.Linear(2 * hidden, len(CLASSES))

    def forward(self, x):
        h, _ = self.lstm(self.emb(x))
        return self.out(h)


def chunks(lines, max_len):
    """Each line cut at spaces into pieces of at most max_len characters."""
    for line in lines:
        bare, cls = split_marks(line.strip())
        start = 0
        while start < len(bare):
            end = min(len(bare), start + max_len)
            if end < len(bare):
                cut = bare.rfind(" ", start, end)
                end = cut + 1 if cut > start else end
            ids = [char_id(c) for c in bare[start:end]]
            # only letters are scored: everything else gets -100 (ignored)
            tgt = [k if bare[start + i] in CHAR_IDS else -100 for i, k in enumerate(cls[start:end])]
            if any(t != -100 for t in tgt):
                yield ids, tgt
            start = end


def batches(items, size, shuffle):
    items = sorted(items, key=lambda it: len(it[0]))
    groups = [items[i:i + size] for i in range(0, len(items), size)]
    if shuffle:
        random.shuffle(groups)
    for g in groups:
        n = max(len(ids) for ids, _ in g)
        x = torch.zeros(len(g), n, dtype=torch.long)
        y = torch.full((len(g), n), -100, dtype=torch.long)
        for i, (ids, tgt) in enumerate(g):
            x[i, :len(ids)] = torch.tensor(ids)
            y[i, :len(tgt)] = torch.tensor(tgt)
        yield x, y


def read_lines(data, name):
    """A split's lines, from name.txt or name.txt.xz (as committed in data/)."""
    path = os.path.join(data, name)
    if not os.path.exists(path):
        return lzma.open(path + ".xz", "rt", encoding="utf-8").read().splitlines()
    return open(path, encoding="utf-8").read().splitlines()


def evaluate(model, items):
    model.eval()
    right = total = 0
    with torch.no_grad():
        for x, y in batches(items, 128, False):
            p = model(x).argmax(-1)
            m = y != -100
            right += (p[m] == y[m]).sum().item()
            total += m.sum().item()
    model.train()
    return 1 - right / total  # diacritic error rate over letters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(os.path.dirname(__file__), "data"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--hidden", type=int, default=96)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-minutes", type=float, default=240)
    ap.add_argument("--extra", help="more voweled lines to train on (data/fleurs-catt.txt.xz: modern text CATT voweled)")
    ap.add_argument("--extra-repeat", type=int, default=1, help="how many times each extra line is seen per epoch")
    ap.add_argument("--init", help="start from this checkpoint's weights (same hidden size)")
    ap.add_argument("--max-lr", type=float, default=3e-3)
    a = ap.parse_args()
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(os.cpu_count())
    read = lambda f: read_lines(a.data, f)
    train = list(chunks(read("train.txt"), 200))
    if a.extra:
        extra = list(chunks(read(a.extra), 200))
        train += extra * a.extra_repeat
        print(f"{len(extra)} extra chunks x {a.extra_repeat}", flush=True)
    val = list(chunks(read("val.txt"), 200))
    print(f"{len(train)} train chunks, {len(val)} val chunks", flush=True)
    model = Diacritizer(hidden=a.hidden)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location="cpu")["state"])
    print(sum(p.numel() for p in model.parameters()), "parameters", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    steps = a.epochs * math.ceil(len(train) / 64)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.max_lr, total_steps=steps, pct_start=0.1)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    os.makedirs(a.out, exist_ok=True)
    t0, best = time.time(), 1.0
    for epoch in range(a.epochs):
        for step, (x, y) in enumerate(batches(train, 64, True)):
            loss = loss_fn(model(x).reshape(-1, len(CLASSES)), y.reshape(-1))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 200 == 0:
                print(f"epoch {epoch} step {step} loss {loss.item():.4f} {(time.time()-t0)/60:.1f} min", flush=True)
            if (time.time() - t0) / 60 > a.max_minutes:
                break
        der = evaluate(model, val)
        print(f"epoch {epoch}: val DER {der*100:.2f}% ({(time.time()-t0)/60:.1f} min)", flush=True)
        torch.save({"state": model.state_dict(), "hidden": a.hidden, "epoch": epoch, "val_der": der}, os.path.join(a.out, f"epoch{epoch}.pt"))
        if der < best:
            best = der
            torch.save({"state": model.state_dict(), "hidden": a.hidden, "epoch": epoch, "val_der": der}, os.path.join(a.out, "best.pt"))
        if (time.time() - t0) / 60 > a.max_minutes:
            break
    print(f"best val DER {best*100:.2f}%")


if __name__ == "__main__":
    main()
