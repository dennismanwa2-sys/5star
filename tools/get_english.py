"""Download the stories Adam learns English from (run on the laptop).

TinyStories (Eldan & Li, 2023): very simple English stories for small children, on
Hugging Face. Saved to data/english/ (not in git). The training file is about 2 GB;
the small validation file (~20 MB) is enough to try things out.

Run:  python tools/get_english.py          (both files)
      python tools/get_english.py --small  (only the small file)
"""
import os
import sys
import urllib.request

BASE = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
FILES = ["TinyStoriesV2-GPT4-valid.txt", "TinyStoriesV2-GPT4-train.txt"]
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "english")


def fetch(name):
    os.makedirs(OUT, exist_ok=True)
    dest = os.path.join(OUT, name)
    if os.path.exists(dest):
        print(f"already have {name}")
        return
    print(f"downloading {name} ...")
    with urllib.request.urlopen(BASE + name, timeout=60) as r, open(dest + ".part", "wb") as f:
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
    os.replace(dest + ".part", dest)
    print(f"\n  saved to {dest}")


def fetch_with_retries(name, tries=4):
    import time
    for t in range(tries):
        try:
            fetch(name)
            return True
        except OSError as e:
            print(f"\n  failed ({e}); {'trying again' if t < tries - 1 else 'giving up'}")
            time.sleep(5 * (t + 1))
    print(f"\nCouldn't download {name} with Python. Try Windows' own downloader instead:\n"
          f"  mkdir data\\english -Force\n"
          f"  curl.exe -L -o data\\english\\{name} {BASE}{name}\n"
          f"or open {BASE}{name} in a browser and put the file in {OUT}")
    return False


if __name__ == "__main__":
    for name in FILES[:1] if "--small" in sys.argv else FILES:
        if not fetch_with_retries(name):
            sys.exit(1)
