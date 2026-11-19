# Turning page photos into book text (OCR)

How books/forces.txt was made from Dennis's scan (240 pages, 1894 edition):

1. Pages to images:   `pdftoppm -r 300 -gray -png forces-1.pdf pages/a`
2. Text recognition:  `tesseract pages/a-017.png tsv/a-017 -l eng --psm 6 tsv`
   (Tesseract 5: `apt-get install tesseract-ocr` on Linux; on Windows, the
   "UB Mannheim" installer. `pip install pytesseract` to use it from Python.)
3. Put pages together: `python assemble.py tsv draft.txt`
   (drops page headers and picture junk; an indented line starts a paragraph)
4. Clean up:          `python fix_forces.py draft.txt forces.txt`
   (lecture headings, misread italic words, footnotes; specific to this book)
