"""Clean the OCR'd Faraday text: headings, page headers, figure junk, misread words."""
import re, sys

t = open(sys.argv[1], encoding="utf-8").read()

# Lecture openings (drop caps, titles glued to the first words)
OPEN = [
    (r"I\* grieves me much to think that I may '\s*have been", "@@1 It grieves me much to think that I may have been"),
    (r":\s*P° me the favour to pay me as much at-\s*tention", "@@2 Do me the favour to pay me as much attention"),
    (r"COHESION—-CHEMICAL AFZiNITY\.\s*W\* will first return for a few minutes to\s*one", "@@3 We will first return for a few minutes to one"),
    (r"W\* shall have to pay a little more at-\s*tention", "@@4 We shall have to pay a little more attention"),
    (r"I WONDER whether we shall be too deep\s*to-day", "@@5 I wonder whether we shall be too deep to-day"),
    (r"THE CORRELATION OF THE PHYSICAL FORCES, Ww have frequently seen, during the course\s*of", "@@6 We have frequently seen, during the course of"),
    (r"\[Delivered before the Royal Institution on Friday,\s*gtk March, 1860\.\] @ ni is no part", "@@7 There is no part"),
]
for pat, rep in OPEN:
    t, n = re.subn(pat, rep, t)
    assert n == 1, pat
# Everything before Lecture I (title page) goes
t = t[t.index("@@1"):]

# Drop all generated headings (page headers mistaken for headings); real ones come back below
t = re.sub(r"(?m)^## .*$", "", t)
# Italic letters Tesseract misreads
t = t.replace("¢", "t").replace("€", "e")

# Running page headers that ended up inside paragraphs
TITLES = (r"THE VARIOUS FORCES OF NATURE|THE FORCE OF GRAVITATION|GRAVITATION—COHESION|"
          r"COHESION—-?CHEMICAL AFFINITY|CHEMICAL AFFINITY—HEAT|MAGNETISM—ELECTRICITY|"
          r"(THE )?CORRELATION OF (THE )?PHYSICAL FORCES|THE ELECTRIC LIGHT")
t = re.sub(r"\b[\dIlt]{2,4}\.?\s+THE VARIOUS FORCES OF NATURE[.,]?\s*", "", t)
t = re.sub(r"[—\s]*\b(" + TITLES + r")[.,]?\s+(\d{1,3}|[IlTt]{1,2}\d{0,2}|nai|WT|3t)\b\s*", " ", t)


# Figure labels and picture junk
t = re.sub(r"\bFig\. ?\d+\.?(?= )", "", t)
paras = [p.strip() for p in re.split(r"\n\s*\n", t)]
keep = []
for p in paras:
    words = re.findall(r"[A-Za-z]{3,}", p)
    letters = sum(c.isalpha() for c in p)
    if len(words) < 4 or letters < 0.6 * len(p):
        continue                                   # picture junk, stray header pieces
    keep.append(p)

# Words broken across a page/figure: "per- ... fectly", "at- tention", "espe- _ cially"
t = "\n\n".join(keep)
t = re.sub(r"(\w)-\n\n(\w)", r"\1\2", t)
t = re.sub(r"(\w)- [_' ]*(?=[a-z])", r"\1", t)
t = re.sub(r"(\w)-\.\s+(?=[a-z])", r"\1", t)
t = re.sub(r"to-:\s*gether", "together", t)

FIX = {
    "7//ustrations": "illustrations", "znto": "into", "pozyer": "power", "zame": "name",
    "qater": "water", "asmounts": "amounts", "eatth": "earth", "farticular": "particular",
    "qwater": "water", "oppesite": "opposite", "herea": "here a", "alla": "all a",
    "eractly": "exactly", "waxderstood": "understood", "madadroit": "maladroit",
    "zzversely": "inversely", "zuverse": "inverse", "sguware": "square", "veund": "round",
    "dJetzeen": "between", "thert": "their", "Z4at": "That", "Zitd/e": "little",
    "calesced": "coalesced", "zot": "not", "arhomboid": "a rhomboid", "azalyser": "analyser",
    "cach": "each", "partictes": "particles", "shere": "there", "orygen": "oxygen",
    "Aydrogen": "hydrogen", "flydrogen": "Hydrogen", "cubicinches": "cubic inches",
    "fewseconds": "few seconds", "powerfuliy": "powerfully", "zavter": "water", "ogygen": "oxygen",
    "inthe": "in the", "a//": "all", "2inds": "kinds", "«ole": "whole", "wucoloured": "uncoloured",
    "&ceper": "keeper", "itis": "it is", "beautifu]": "beautiful", "toa": "to a",
    "contінwed": "continued", "continwed": "continued", "ata": "at a", "durning": "burning",
    "eé/ectro": "electro", "isa": "is a", "subjets": "subjects", "ducrease": "increase",
    "mmzddle": "middle", "goldleaf": "gold-leaf", "onefourth": "one-fourth",
    "halfpint": "half-pint", "twentyfive": "twenty-five", "finelydivided": "finely-divided",
    "redhot": "red-hot", "sce": "see", "Il0": "", "I50": "", "IIt4": "", "I9t": "",
    "voltait": "voltaic", "Z4att": "That", "cen": "then", "condutor": "conductor",
    "ferve": "here", "sve": "nine", "ove": "one", "fo": "two", "t4zs": "this", "zts": "its",
    "a tracted": "attracted", "a@//": "all", "@M": "", "doe,": "hudor,", "yswaw,": "gennao,",
}
for bad, good in FIX.items():
    t = re.sub(r"(?<![\w/])" + re.escape(bad) + r"(?![\w/])", good, t)
t = t.replace("ther#", "their").replace("cond tinwed", "continued").replace("condtinwed", "continued")
t = t.replace("look through", "look through").replace("thrrough", "through")
t = re.sub(r"\(\s*[‘'`°]\s*\)", "", t)
t = t.replace("won-, derful", "wonderful")
t = re.sub(r" [|_~](?= )", "", t)                # stray marks from the page edges
t = re.sub(r"(?<=[a-z,;]) ° (?=[a-z])", " ", t)            # note markers like (‘)
t = re.sub(r"\s+([,.;:?!])", r"\1", t)
t = re.sub(r"[ \t]+", " ", t)

# Drop caps at lecture starts
t = t.replace("I* grieves me much to think that I may ' have been", "It grieves me much to think that I may have been")
t = t.replace("W* will first return", "We will first return")
t = t.replace("W* shall have to pay", "We shall have to pay")

# Footnote that landed mid-sentence (Greek roots of "hydrogen"), and its marker
t = re.sub(r"in so far\s*\*\s*hudor, ‘‘ water,” and gennao, ‘I generate\.” as it", "in so far as it", t)
t = t.replace("water.)*", "water.)").replace("(1 called it", "(I called it")
t = re.sub(r"(?<![\w/])zt(?![\w/])", "it", t)
t = re.sub(r"(?<![\w/])zz(?![\w/])", "in", t)
# A sentence cut by a picture or page: paragraph without end punctuation + lowercase start
t = re.sub(r"([a-z,;])\n\n(?=[a-z])", r"\1 ", t)
HEADS = {
    "1": "LECTURE I. THE FORCE OF GRAVITATION.",
    "2": "LECTURE II. GRAVITATION—COHESION.",
    "3": "LECTURE III. COHESION—CHEMICAL AFFINITY.",
    "4": "LECTURE IV. CHEMICAL AFFINITY—HEAT.",
    "5": "LECTURE V. MAGNETISM—ELECTRICITY.",
    "6": "LECTURE VI. THE CORRELATION OF THE PHYSICAL FORCES.",
    "7": "LECTURE ON LIGHTHOUSE ILLUMINATION—THE ELECTRIC LIGHT.\n[Delivered before the Royal Institution on Friday, 9th March, 1860.]",
}
t = re.sub(r"\s*@@(\d) ", lambda m: "\n\n\n" + HEADS[m.group(1)] + "\n\n", t)
# Text ends where the lighthouse lecture ends (before the editor's NOTES)
end = t.find("NOTES.")
if end > 0:
    t = t[:end]
head = ("ON THE VARIOUS FORCES OF NATURE\nby Michael Faraday\n\n"
        "Six lectures delivered to a juvenile audience at the Royal Institution (Christmas 1859-60),\n"
        "and the lecture on lighthouse illumination (1860). Text from the 1894 Chatto & Windus\n"
        "edition (public domain), read from Dennis's page photos with Tesseract OCR and cleaned.\n"
        "Editor's preface, notes and the publisher's catalogue are left out.\n")
t = head + t.strip() + "\n"
open(sys.argv[2], "w", encoding="utf-8").write(t)
