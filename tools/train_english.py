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
    ap.add_argument("--vocab-sample-mb", type=int, default=60, help="MB of --data scanned across the file for --expand")
    ap.add_argument("--mix", default="", help="optional second corpus mixed 1:1 with --data (e.g. TinyStories)")
    ap.add_argument("--skip-unk", action="store_true", help="skip <unk> as a target while keeping it in context")
    ap.add_argument("--random-chunks", action="store_true", help="sample random offsets across --data (good for A-Z sorted corpora)")
    ap.add_argument("--reset-pos", action="store_true", help="start reading --data from byte 0")
    a = ap.parse_args()
    if not os.path.exists(a.data):
        print(f"No text at {a.data}. Run: python tools/get_english.py")
        return 1
    if a.mix and not os.path.exists(a.mix):
        print(f"No mix corpus at {a.mix}.")
        return 1
    out = english.path_for(a.save)
    pos_file = out + ".pos.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    if os.path.exists(out):
        model = english.English.load(out)
        pos = 0 if a.reset_pos else _load_pos(pos_file, a.data)
        print(f"Carrying on: {model.tokens:,} words read so far (vocab {len(model.words):,}, byte {pos:,}).", flush=True)
    else:
        with open(a.data, encoding="utf-8", errors="ignore") as f:
            sample = f.read(30_000_000)
        model = english.English.from_text(english.tokenize(sample.replace("<|endoftext|>", " . ")))
        pos = 0
        print(f"New English: {len(model.words)} words to learn.", flush=True)
    if a.expand > 0:
        sample = _sample_file_for_vocab(a.data, a.vocab_sample_mb)
        added = model.expand_from_text(
            english.tokenize(sample.replace("<|endoftext|>", " . ")),
            add=a.expand,
            min_count=a.min_count,
        )
        print(f"Expanded vocabulary by {len(added):,} words -> {len(model.words):,} total.", flush=True)
    valid = None
    if os.path.exists(a.valid):
        with open(a.valid, encoding="utf-8", errors="ignore") as f:
            valid = english.tokenize(f.read(200_000))
    size = os.path.getsize(a.data)
    if pos >= size:
        pos = 0
    mix_pos = _load_pos(pos_file, a.mix) if a.mix else 0
    mix_size = os.path.getsize(a.mix) if a.mix else 0
    if mix_pos >= mix_size:
        mix_pos = 0
    chunk_bytes = 1_000_000 if a.mix else 2_000_000
    end = time.time() + a.hours * 3600
    last = time.time()
    bos = model.index[english.BOS]
    unk = model.index[english.UNK]
    rng = np.random.default_rng(int(time.time()))
    mix_f = open(a.mix, "rb") if a.mix else None
    try:
        with open(a.data, "rb") as f:                     # bytes, so positions are exact
            while time.time() < end:
                if a.random_chunks and size > chunk_bytes:
                    pos = _aligned_random_pos(f, size, chunk_bytes, rng)
                pos, ctx, tgt = _read_chunk_windows(f, pos, chunk_bytes, model, bos, unk, a.skip_unk)
                if mix_f is not None:
                    mix_pos, m_ctx, m_tgt = _read_chunk_windows(mix_f, mix_pos, chunk_bytes, model, bos, unk, a.skip_unk)
                    if len(m_tgt):
                        ctx = np.concatenate([ctx, m_ctx]) if len(tgt) else m_ctx
                        tgt = np.concatenate([tgt, m_tgt]) if len(tgt) else m_tgt
                if not len(tgt):
                    continue
                order = rng.permutation(len(tgt))
                for s in range(0, len(order), a.batch):
                    b = order[s:s + a.batch]
                    model.train_batch(ctx[b], tgt[b], a.lr)
                    if time.time() - last > a.every * 60 or time.time() >= end:
                        break
                if time.time() - last > a.every * 60 or time.time() >= end:
                    model.save(out)
                    _save_pos(pos_file, a.data, pos)
                    if a.mix:
                        _save_pos(pos_file, a.mix, mix_pos)
                    last = time.time()
                    report(model, valid, pos, size, a.data)
    finally:
        if mix_f is not None:
            mix_f.close()
    model.save(out)
    _save_pos(pos_file, a.data, pos)
    if a.mix:
        _save_pos(pos_file, a.mix, mix_pos)
    print(f"Saved his English to {out}.")
    return 0


def _sample_file_for_vocab(path, sample_mb, slices=12):
    size = os.path.getsize(path)
    total_bytes = max(1, int(sample_mb)) * 1_000_000
    if size <= total_bytes:
        with open(path, encoding="utf-8", errors="ignore") as f:
            return f.read()
    per_slice = max(1, total_bytes // slices)
    parts = []
    with open(path, "rb") as f:
        for i in range(slices):
            f.seek(int(i * size / slices))
            parts.append(f.read(per_slice).decode("utf-8", errors="ignore"))
    return "\n".join(parts)


def _aligned_random_pos(f, size, chunk_bytes, rng):
    pos = int(rng.integers(0, max(1, size - chunk_bytes)))
    if pos > 0:
        f.seek(pos)
        line = f.readline()
        if pos + len(line) < size - 1024:
            pos += len(line)
    return pos


def _read_chunk_windows(f, pos, chunk_bytes, model, bos, unk, skip_unk):
    f.seek(pos)
    raw = f.read(chunk_bytes)
    if not raw:
        f.seek(0)
        pos = 0
        raw = f.read(chunk_bytes)
    if len(raw) == chunk_bytes:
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
    if skip_unk and len(tgt):
        keep = tgt != unk
        ctx, tgt = ctx[keep], tgt[keep]
    return pos, ctx, tgt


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
