"""Step 1: extract per-page text from a PDF and flag Bangla-specific problems."""
import json
import re
import sys
import unicodedata
from dataclasses import dataclass, asdict
from pathlib import Path

import pymupdf

# Remove invisible marks that break matching. Keep ZWNJ/ZWJ (U+200C/U+200D):
# they change how Bangla conjuncts are shaped.
_STRIP = dict.fromkeys(map(ord, "\u200b\u200e\u200f\ufeff"))
_BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def normalize(text: str) -> str:
    """Clean text for storage and display."""
    text = unicodedata.normalize("NFC", text).translate(_STRIP)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def fold_digits(text: str) -> str:
    """Map Bangla digits to ASCII. Use this for search only, never for display."""
    return text.translate(_BN_DIGITS)


def bangla_ratio(text: str) -> float:
    """Share of letters that are in the Bengali Unicode block (U+0980-U+09FF)."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum("\u0980" <= c <= "\u09ff" for c in letters) / len(letters)


@dataclass
class Page:
    page: int          # 1-based, matches what a human sees in the PDF viewer
    text: str
    n_chars: int
    bn_ratio: float
    status: str        # ok | empty (needs OCR) | suspect (maybe legacy font)


def classify(text: str, bn_ratio: float) -> str:
    if len(text) < 30:
        return "empty"
    # Plenty of letters but almost none are Bengali. In a Bangla document
    # this is the signature of legacy-font garbage such as "Avwg evsjvq".
    if bn_ratio < 0.1:
        return "suspect"
    return "ok"


def extract_pages(pdf_path: str | Path) -> list[Page]:
    pages = []
    with pymupdf.open(pdf_path) as doc:
        for i, p in enumerate(doc, start=1):
            text = normalize(p.get_text("text"))
            r = bangla_ratio(text)
            pages.append(Page(i, text, len(text), round(r, 3), classify(text, r)))
    return pages


def main(pdf: str) -> None:
    pages = extract_pages(pdf)
    print(f"{'page':>4} {'chars':>6} {'bn%':>5}  status")
    for p in pages:
        print(f"{p.page:>4} {p.n_chars:>6} {p.bn_ratio*100:>4.0f}%  {p.status}")
    bad = [p.page for p in pages if p.status != "ok"]
    if bad:
        print(f"\nPages needing attention (OCR or font issue): {bad}")
    out = Path("data") / (Path(pdf).stem + ".pages.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps([asdict(p) for p in pages], ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main(sys.argv[1])
