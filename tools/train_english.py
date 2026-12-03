"""Train Adam's English (run on the laptop, e.g. overnight). Resumable: run it again and
it carries on from where it stopped.

Run:  python tools/train_english.py --hours 8
      python tools/train_english.py --hours 0.2 --data data/english/TinyStoriesV2-GPT4-valid.txt  (a quick try)

It reads the stories in order, learning to guess each next word, saves his English next
to his world save (saves/world.english.npz) every few minutes, and prints how he's doing:
how surprised he still is by new text (lower is better) and his guesses for a few
sentence starts.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim import english  # noqa: E402

TRIES = ["once upon a time there was a little", "the girl went to the", "the fire was very",
         "he picked up a stone and", "the water was"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", default="saves/world.json.gz", help="his world save (English goes next to it)")
    ap.add_argument("--data", default="data/english/TinyStoriesV2-GPT4-train.txt")
    ap.add_argument("--valid", default="data/english/TinyStoriesV2-GPT4-valid.txt")
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--every", type=float, default=10.0, help="minutes between saves/reports")
    ap.add_argument("--expand", type=int, default=0, help="add up to N frequent new words from --data")
    ap.add_argument("--min-count", type=int, default=5, help="minimum count in sample to add via --expand")
    ap.add_argument("--vocab-sample-mb", type=int, default=60, help="MB of --data scanned for --expand")
    ap.add_argument("--reset-pos", action="store_true", help="start reading --data from byte 0")
    a = ap.parse_args()
    if not os.path.exists(a.data):
        print(f"No text at {a.data}. Run: python tools/get_english.py")
        return 1
    out = english.path_for(a.save)
    pos_file = out + ".pos.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    if os.path.exists(out):
        model = english.English.load(out)
        pos = 0 if a.reset_pos else _load_pos(pos_file, a.data)
        print(f"Carrying on: {model.tokens:,} words read so far (vocab {len(model.words):,}, byte {pos:,}).")
    else:
        with open(a.data, encoding="utf-8", errors="ignore") as f:
            sample = f.read(30_000_000)
        model = english.English.from_text(english.tokenize(sample.replace("<|endoftext|>", " . ")))
        pos = 0
        print(f"New English: {len(model.words)} words to learn.")
    if a.expand > 0:
        with open(a.data, encoding="utf-8", errors="ignore") as f:
            sample = f.read(max(1, a.vocab_sample_mb) * 1_000_000)
        added = model.expand_from_text(
            english.tokenize(sample.replace("<|endoftext|>", " . ")),
            add=a.expand,
            min_count=a.min_count,
        )
        print(f"Expanded vocabulary by {len(added):,} words -> {len(model.words):,} total.")
    valid = None
    if os.path.exists(a.valid):
        with open(a.valid, encoding="utf-8", errors="ignore") as f:
            valid = english.tokenize(f.read(200_000))
    size = os.path.getsize(a.data)
    if pos >= size:
        pos = 0
    end = time.time() + a.hours * 3600
    last = time.time()
    bos = model.index[english.BOS]
    rng = np.random.default_rng(int(time.time()))
    with open(a.data, "rb") as f:                         # bytes, so positions are exact
        while time.time() < end:
            f.seek(pos)
            raw = f.read(2_000_000)
            if not raw:
                pos = 0                                   # read everything: start over
                continue
            if len(raw) == 2_000_000:
                cut = raw.rfind(b"<|endoftext|>")
                if cut <= 0:
                    cut = raw.rfind(b"\n")
                if cut <= 0:
                    cut = raw.rfind(b" ")
                if cut > 0:
                    raw = raw[:cut]
            pos += len(raw)
            text = raw.decode("utf-8", errors="ignore")
            ctx, tgt = model.windows(model.ids(english.tokenize(text.replace("<|endoftext|>", " . "))), bos)
            order = rng.permutation(len(tgt))
            for s in range(0, len(order), a.batch):
                b = order[s:s + a.batch]
                model.train_batch(ctx[b], tgt[b], a.lr)
                if time.time() - last > a.every * 60 or time.time() >= end:
                    break
            if time.time() - last > a.every * 60 or time.time() >= end:
                model.save(out)
                _save_pos(pos_file, a.data, pos)
                last = time.time()
                report(model, valid, pos, size, a.data)
    model.save(out)
    _save_pos(pos_file, a.data, pos)
    print(f"Saved his English to {out}.")
    return 0


def _load_pos(pos_file, data_path):
    if not os.path.exists(pos_file):
        return 0
    with open(pos_file, encoding="utf-8") as f:
        meta = json.load(f)
    key = os.path.basename(data_path)
    positions = meta.get("positions")
    if isinstance(positions, dict):
        return int(positions.get(key, 0))
    if meta.get("data"):
        return int(meta.get("pos", 0)) if meta["data"] == key else 0
    return int(meta.get("pos", 0)) if key.startswith("TinyStories") else 0


def _save_pos(pos_file, data_path, pos):
    meta = {}
    if os.path.exists(pos_file):
        try:
            with open(pos_file, encoding="utf-8") as f:
                meta = json.load(f)
        except (OSError, ValueError):
            meta = {}
    positions = meta.get("positions")
    if not isinstance(positions, dict):
        positions = {}
        if meta.get("pos") is not None:
            positions[meta.get("data") or "TinyStoriesV2-GPT4-train.txt"] = int(meta["pos"])
    key = os.path.basename(data_path)
    positions[key] = int(pos)
    with open(pos_file, "w", encoding="utf-8") as f:
        json.dump({"pos": int(pos), "data": key, "positions": positions}, f)


def report(model, valid, pos, size, data_path=""):
    s = model.surprise(valid) if valid else None
    label = os.path.basename(data_path) or "the stories"
    print(f"\n{time.strftime('%H:%M')}  words read {model.tokens:,}  ({100 * pos / max(1, size):.1f}% of {label})"
          f"  surprise {model.loss:.2f}" + (f"  on new text {s:.2f}" if s else ""))
    for t in TRIES:
        print(f"   {t} ... {', '.join(w for w, _ in model.next_words(t, 4))}")
    sys.stdout.flush()


if __name__ == "__main__":
    sys.exit(main())
