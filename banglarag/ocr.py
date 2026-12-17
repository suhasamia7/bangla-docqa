"""Step 2a: OCR scanned pages with Tesseract (Bangla + English), cached per page."""
import argparse
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import pymupdf
import pytesseract
from PIL import Image

from banglarag.ingest import Page, bangla_ratio, classify, extract_pages, normalize

CACHE = Path("data/ocr")


def _cache_file(pdf: str, page: int) -> Path:
    return CACHE / Path(pdf).stem / f"{page:04d}.txt"


def ocr_page(pdf: str, page: int, dpi: int = 250, lang: str = "ben+eng") -> str:
    """OCR one page (1-based). The result is cached, so re-runs are free."""
    cf = _cache_file(pdf, page)
    if cf.exists():
        return cf.read_text(encoding="utf-8")
    with pymupdf.open(pdf) as doc:
        pix = doc[page - 1].get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    img = Image.frombytes("L", (pix.width, pix.height), pix.samples)
    text = normalize(pytesseract.image_to_string(img, lang=lang))
    cf.parent.mkdir(parents=True, exist_ok=True)
    cf.write_text(text, encoding="utf-8")
    return text


def _job(args: tuple[str, int]) -> tuple[int, str]:
    pdf, page = args
    return page, ocr_page(pdf, page)


def parse_pages(spec: str, n: int) -> list[int]:
    """'all', '30-35' or '1,5,30-35' -> list of 1-based page numbers."""
    if spec == "all":
        return list(range(1, n + 1))
    out: list[int] = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out


def build_pages(pdf: str) -> list[Page]:
    """Text-layer extraction; pages with no text layer take their cached OCR text."""
    pages = []
    for p in extract_pages(pdf):
        if p.status == "empty":
            cf = _cache_file(pdf, p.page)
            if cf.exists():
                text = cf.read_text(encoding="utf-8")
                r = bangla_ratio(text)
                p = Page(p.page, text, len(text), round(r, 3), classify(text, r))
        pages.append(p)
    return pages


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--pages", default="all", help="all | 30-35 | 1,5,30-35")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--show", action="store_true", help="print the OCR text")
    a = ap.parse_args()

    with pymupdf.open(a.pdf) as d:
        n = len(d)
    todo = parse_pages(a.pages, n)
    os.environ["OMP_THREAD_LIMIT"] = "1"  # one thread per tesseract process
    with ProcessPoolExecutor(a.workers) as ex:
        results = ex.map(_job, [(a.pdf, p) for p in todo])
        for i, (page, text) in enumerate(results, 1):
            print(f"[{i}/{len(todo)}] page {page}: {len(text)} chars", flush=True)
            if a.show:
                print(text, "\n" + "-" * 60)

    pages = build_pages(a.pdf)
    out = Path("data") / (Path(a.pdf).stem + ".pages.json")
    out.write_text(json.dumps([asdict(p) for p in pages], ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(dict(Counter(p.status for p in pages)))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
