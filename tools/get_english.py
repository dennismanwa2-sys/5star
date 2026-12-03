"""Download the English corpora Adam reads from (run on the laptop).

Supports:
  - TinyStories (curriculum step 1, default): children's stories (~2 GB train, ~20 MB valid)
  - Simple English Wikipedia (curriculum step 2, --simplewiki): encyclopedic plain text

Run:
  python tools/get_english.py                    (TinyStories train + valid)
  python tools/get_english.py --small            (TinyStories valid only)
  python tools/get_english.py --simplewiki       (Simple Wikipedia, 2 shards ~50 MB gz -> SimpleWikipedia.txt)
  python tools/get_english.py --simplewiki --shards 8   (all 8 shards -> full Simple Wikipedia)
  python tools/get_english.py --both             (TinyStories + Simple Wikipedia)
"""
import argparse
import gzip
import os
import shutil
import subprocess
import sys
import time
import urllib.request

BASE = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
FILES = ["TinyStoriesV2-GPT4-valid.txt", "TinyStoriesV2-GPT4-train.txt"]
SIMPLEWIKI_BASE = "https://huggingface.co/datasets/ffatty/plain-text-wikipedia-simpleenglish/resolve/main/data/"
SIMPLEWIKI_TOTAL = 8
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "english")


def _download_curl(url, part):
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if not curl:
        return False
    proc = subprocess.run([curl, "-fL", "--retry", "3", "-o", part, url])
    return proc.returncode == 0 and os.path.exists(part) and os.path.getsize(part) > 0


def _download_urllib(url, part):
    req = urllib.request.Request(url, headers={"User-Agent": "5star-english/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done >> 20} / {total >> 20} MB", end="", flush=True)
    return os.path.exists(part) and os.path.getsize(part) > 0


def fetch_url(url, dest, label=None, tries=3):
    """Download `url` atomically to `dest` via curl (preferred) or urllib with retries."""
    name = label or os.path.basename(dest)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest):
        print(f"already have {name}")
        return True
    part = dest + ".part"
    print(f"downloading {name} ...")
    for t in range(tries):
        try:
            if _download_curl(url, part) or _download_urllib(url, part):
                os.replace(part, dest)
                print(f"  saved to {dest}")
                return True
        except OSError as e:
            print(f"\n  failed ({e}); {'trying again' if t < tries - 1 else 'giving up'}")
        if os.path.exists(part):
            os.remove(part)
        if t < tries - 1:
            time.sleep(3 * (t + 1))
    print(f"\nCouldn't download {name}. Try:\n  mkdir data\\english -Force\n"
          f"  curl.exe -L -o data\\english\\{os.path.basename(dest)} {url}")
    return False


def fetch_simplewiki(shards=2, refresh=False):
    """Download `shards` (1..8) Simple Wikipedia .txt.gz shards and assemble SimpleWikipedia.txt."""
    shards = max(1, min(SIMPLEWIKI_TOTAL, int(shards)))
    dest = os.path.join(OUT, "SimpleWikipedia.txt")
    if os.path.exists(dest) and not refresh:
        print(f"already have SimpleWikipedia.txt at {dest} (use --refresh to rebuild)")
        return True
    os.makedirs(OUT, exist_ok=True)
    part_out = dest + ".part"
    shard_paths = []
    for idx in range(1, shards + 1):
        fname = f"simplewiki_{idx:02d}_of_{SIMPLEWIKI_TOTAL:02d}.txt.gz"
        spath = os.path.join(OUT, fname)
        if not fetch_url(SIMPLEWIKI_BASE + fname, spath, label=fname):
            return False
        shard_paths.append(spath)
    print(f"extracting {len(shard_paths)} Simple Wikipedia shard(s) -> {dest} ...")
    with open(part_out, "wb") as out_f:
        for i, spath in enumerate(shard_paths):
            with gzip.open(spath, "rb") as gz:
                shutil.copyfileobj(gz, out_f, length=1 << 20)
            if i < len(shard_paths) - 1:
                out_f.write(b"\n\n")
            os.remove(spath)
    os.replace(part_out, dest)
    print(f"  saved {os.path.getsize(dest) >> 20} MB plain text to {dest}")
    return True


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", action="store_true", help="Only fetch TinyStories validation split")
    ap.add_argument("--simplewiki", action="store_true", help="Fetch Simple English Wikipedia plain text")
    ap.add_argument("--both", action="store_true", help="Fetch both TinyStories and Simple Wikipedia")
    ap.add_argument("--shards", type=int, default=2, help="Number of Simple Wikipedia shards (1..8, default 2)")
    ap.add_argument("--refresh", action="store_true", help="Re-download/rebuild SimpleWikipedia.txt if present")
    args = ap.parse_args(argv)

    want_stories = args.both or not args.simplewiki
    want_wiki = args.both or args.simplewiki
    if want_stories:
        targets = FILES[:1] if args.small else FILES
        for name in targets:
            if not fetch_url(BASE + name, os.path.join(OUT, name), label=name):
                return 1
    if want_wiki:
        if not fetch_simplewiki(shards=args.shards, refresh=args.refresh):
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
