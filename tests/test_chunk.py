from banglarag.ingest import Page
from banglarag.chunk import split_sentences, chunk_page, find_running_lines


def mk(n, text):
    return Page(n, text, len(text), 1.0, "ok")


def test_split_sentences():
    assert split_sentences("আমি যাই। তুমি এসো? ঠিক আছে!") == [
        "আমি যাই।", "তুমি এসো?", "ঠিক আছে!"]


def test_running_header_removed():
    pages = [mk(i, f"২০২৫-২০২৬\n{'ক' * i}খ বিষয়ে একটি দীর্ঘ লেখা আছে এখানে। আরও একটি বাক্য।")
             for i in range(1, 11)]
    running = find_running_lines(pages)
    chunks = chunk_page(pages[0], running)
    assert chunks and chunks[0].page == 1
    assert all("২০২৫-২০২৬" not in c.text for c in chunks)


def test_chunks_respect_max_chars():
    sent = "এটি একটি পরীক্ষামূলক বাক্য যা বেশ দীর্ঘ। "
    chunks = chunk_page(mk(3, sent * 50), set(), max_chars=300)
    assert len(chunks) > 3
    assert all(len(c.text) <= 450 for c in chunks)
    assert {c.page for c in chunks} == {3}


def test_code_lines_survive():
    pages = [mk(i, f"#include <stdio.h>\n{'ক'*i}খ কোড লেখার একটি উদাহরণ এখানে দেখানো হলো।")
             for i in range(1, 11)]
    running = find_running_lines(pages)
    assert "#include <stdio.h>" not in running
    chunks = chunk_page(pages[0], running)
    assert "#include <stdio.h>" in chunks[0].text
