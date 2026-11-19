# Books

Text of the two books left in Adam's world (see sim/books.py). Adam only reads these at
reading level 4 (sounding out the real words).

- `candle.txt`: Faraday, "The Chemical History of a Candle". From Dennis's PDF (the
  Hammack & DeCoste 2016 edition, five lectures, lightly edited, free for non-commercial
  use). Only Faraday's lecture text is kept; the modern guides and teaching material
  (which include modern chemistry Adam's world shouldn't hand him) are left out.
- `forces.txt`: Faraday, "On the Various Forces of Nature" (1894 Chatto & Windus
  edition, public domain), read from Dennis's 240 page photos with Tesseract OCR and
  cleaned (tools/book_ocr). Six lectures plus the 1860 lecture on lighthouse lights;
  the editor's preface and notes and the publisher's catalogue are left out.

`python -m sim fetch-books` can also download Project Gutenberg versions.
