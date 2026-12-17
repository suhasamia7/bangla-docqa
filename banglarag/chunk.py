"""Step 2b: drop running headers/footers, split pages into page-aware chunks."""
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path

from banglarag.ingest import Page, fold_digits

_SENT = re.compile(r"(?<=[।?!])\s+")
_NUMERIC = re.compile(r"^[#\-–—.\s|/]*$")  # page numbers like "#" or "#-#"


@dataclass
class Chunk:
    id: str
    page: int      # PDF page number: the unit we cite
    text: str


def _line_key(line: str) -> str:
    """Line with all digits (Bangla or ASCII) replaced by '#', for repeat detection."""
    return re.sub(r"\d+", "#", fold_digits(line.strip()))


def _edge_lines(text: str, k: int = 3) -> tuple[list[str], set[int]]:
    """All lines, plus the indices of the first/last k non-empty ones."""
    lines = text.splitlines()
    idx = [i for i, l in enumerate(lines) if l.strip()]
    return lines, set(idx[:k] + idx[-k:])


def _header_like(key: str) -> bool:
    """Bangla text or a bare page number. Never code such as '#include <stdio.h>'."""
    return bool(_NUMERIC.match(key)) or any("\u0980" <= c <= "\u09ff" for c in key)


def find_running_lines(pages: list[Page], min_share: float = 0.04,
                       min_count: int = 5, max_len: int = 60) -> set[str]:
    """Short header-like lines at page edges that repeat across many pages."""
    counts: Counter = Counter()
    for p in pages:
        lines, edge = _edge_lines(p.text)
        counts.update({_line_key(lines[i]) for i in edge
                       if 0 < len(lines[i].strip()) <= max_len})
    n = max(len(pages), 1)
    return {k for k, c in counts.items()
            if c >= min_count and c / n >= min_share and _header_like(k)}


def split_sentences(text: str) -> list[str]:
    out: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())  # OCR hard line breaks -> spaces
        if para:
            out.extend(s for s in _SENT.split(para) if s)
    return out


def _hard_split(s: str, limit: int) -> list[str]:
    """Split a very long 'sentence' (e.g. a table with no danda) at word boundaries."""
    parts, cur = [], ""
    for w in s.split():
        if cur and len(cur) + len(w) + 1 > limit:
            parts.append(cur)
            cur = ""
        cur = f"{cur} {w}".strip()
    if cur:
        parts.append(cur)
    return parts


def chunk_page(page: Page, running: set[str], max_chars: int = 700,
               min_chars: int = 30) -> list[Chunk]:
    lines, edge = _edge_lines(page.text)
    kept = [l for i, l in enumerate(lines)
            if not (i in edge and _line_key(l) in running)]
    sents: list[str] = []
    for s in split_sentences("\n".join(kept)):
        sents.extend(_hard_split(s, int(max_chars * 1.2)) if len(s) > max_chars * 1.5 else [s])

    texts: list[str] = []
    cur: list[str] = []
    size = 0
    for s in sents:
        if cur and size + len(s) > max_chars:
            texts.append(" ".join(cur))
            # keep the last sentence as overlap, so an answer cut at a boundary is still found
            cur = cur[-1:] if len(cur[-1]) < max_chars / 2 else []
            size = sum(len(x) + 1 for x in cur)
        cur.append(s)
        size += len(s) + 1
    if cur:
        texts.append(" ".join(cur))

    return [Chunk(f"p{page.page:04d}-{k}", page.page, t)
            for k, t in enumerate(texts) if len(t) >= min_chars]


def build_chunks(pages: list[Page], max_chars: int = 700) -> tuple[list[Chunk], set[str]]:
    usable = [p for p in pages if p.status == "ok"]
    running = find_running_lines(usable)
    chunks = [c for p in usable for c in chunk_page(p, running, max_chars)]
    return chunks, running


def main(stem: str) -> None:
    pages = [Page(**d) for d in json.loads(
        Path(f"data/{stem}.pages.json").read_text(encoding="utf-8"))]
    chunks, running = build_chunks(pages)
    out = Path(f"data/{stem}.chunks.jsonl")
    out.write_text("\n".join(json.dumps(asdict(c), ensure_ascii=False) for c in chunks),
                   encoding="utf-8")
    lens = sorted(len(c.text) for c in chunks)
    skipped = [p.page for p in pages if p.status != "ok"]
    print(f"{len(chunks)} chunks from {len(pages) - len(skipped)} pages "
          f"(skipped {len(skipped)} non-ok pages)")
    print(f"chunk length chars: min={lens[0]} median={lens[len(lens)//2]} max={lens[-1]}")
    print(f"removed {len(running)} running header/footer patterns:")
    for k in sorted(running):
        print("   ", k)
    print(f"Saved {out}")


if __name__ == "__main__":
    main(sys.argv[1])
