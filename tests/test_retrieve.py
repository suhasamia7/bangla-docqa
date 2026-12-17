from banglarag.chunk import Chunk
from banglarag.retrieve import BM25Retriever, tokenize


def test_tokenize_folds_bangla_digits():
    assert "5" in tokenize("ধারা ৫")


def test_search_handles_suffix_variants():
    chunks = [
        Chunk("a", 1, "ব্লুটুথ একটি স্বল্প দূরত্বের তারবিহীন প্রযুক্তি। এর ব্যাপ্তি ১০ মিটার পর্যন্ত।"),
        Chunk("b", 2, "ডেটাবেজ ম্যানেজমেন্ট সিস্টেমে টেবিল ও রেকর্ড নিয়ে কাজ করা হয়।"),
        Chunk("c", 3, "এইচটিএমএল হলো ওয়েব পেজ তৈরির মার্কআপ ভাষা।"),
        Chunk("d", 4, "সি প্রোগ্রামিং ভাষায় ভেরিয়েবল ঘোষণা করতে হয়।"),
    ]
    r = BM25Retriever(chunks)
    assert r.search("ব্লুটুথের ব্যাপ্তি কত?", k=1)[0].chunk.id == "a"
    assert r.search("ডেটাবেজের টেবিল কী?", k=1)[0].chunk.id == "b"
