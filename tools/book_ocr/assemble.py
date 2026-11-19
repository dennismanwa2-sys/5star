"""Assemble Faraday's 'Various Forces of Nature' from per-page Tesseract TSV output."""
import csv, glob, os, re, statistics, sys

D = sys.argv[1]
OUT = sys.argv[2]
csv.field_size_limit(10 ** 9)


def page_lines(path):
    rows = list(csv.reader(open(path, encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE))
    lines = {}
    for r in rows[1:]:
        if len(r) < 12 or r[0] != "5" or not r[11].strip():
            continue
        key = (int(r[2]), int(r[3]), int(r[4]))
        lines.setdefault(key, []).append((int(r[6]), int(r[7]), float(r[10]), r[11]))
    out = []
    for key in sorted(lines, key=lambda k: min(w[1] for w in lines[k])):
        ws = sorted(lines[key])
        text = " ".join(w[3] for w in ws)
        conf = sum(w[2] for w in ws) / len(ws)
        out.append({"left": ws[0][0], "top": min(w[1] for w in ws), "text": text, "conf": conf})
    return out


HEADER = re.compile(r"^(\d+\.?\s+)?(THE\s+)?[A-Z][A-Z .,'—-]{6,}[.,]?\s*\S{0,4}$")


def clean_page(lines):
    if not lines:
        return []
    # running header: first line, all caps (with a page number)
    if HEADER.match(lines[0]["text"]) and ("NATURE" in lines[0]["text"] or re.search(r"\d", lines[0]["text"])
                                           or lines[0]["text"].isupper()):
        if not re.match(r"^LECTURE", lines[0]["text"]):
            lines = lines[1:]
    # footer: printer's signature / lone number
    while lines and len(re.sub(r"[^A-Za-z]", "", lines[-1]["text"])) <= 2:
        lines = lines[:-1]
    # junk from pictures: low confidence and few letters
    return [l for l in lines if not (l["conf"] < 45 and len(re.findall(r"[a-z]{3,}", l["text"])) < 3)]


pages = sorted(glob.glob(os.path.join(D, "a-*.tsv")))
pages = [p for p in pages if int(re.search(r"a-(\d+)", p).group(1)) >= 17]
pages += sorted(glob.glob(os.path.join(D, "b-*.tsv")))
pages = [p for p in pages if not (os.path.basename(p).startswith("b-") and int(re.search(r"b-(\d+)", p).group(1)) > 78)]

paras, cur = [], []
for p in pages:
    lines = clean_page(page_lines(p))
    if not lines:
        continue
    lefts = [l["left"] for l in lines if len(l["text"]) > 25]
    base = statistics.median(lefts) if lefts else min(l["left"] for l in lines)
    for l in lines:
        t = l["text"].strip()
        if re.match(r"^LECTURE\s+[IVXL1]+\.?$", t) or (t.isupper() and len(t) > 5 and l["left"] > base + 60):
            if cur:
                paras.append(cur)
            paras.append(["## " + t])
            cur = []
            continue
        if l["left"] > base + 25 and cur:          # indented first line = new paragraph
            paras.append(cur)
            cur = []
        cur.append(t)
if cur:
    paras.append(cur)


def join(lines):
    s = ""
    for part in lines:
        if s.endswith("-") and part[:1].islower():
            s = s[:-1] + part
        else:
            s = (s + " " + part) if s else part
    s = re.sub(r"\(\s*[\d*IlS]{1,2}\s*\)", "", s)     # note markers like (1)
    s = re.sub(r"\s+([,.;:?!])", r"\1", s)
    return re.sub(r"\s+", " ", s).strip()


text = "\n\n".join(join(p) for p in paras)
open(OUT, "w", encoding="utf-8").write(text + "\n")
print(len(text), "chars,", len(paras), "paragraphs")
