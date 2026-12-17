from banglarag.ocr import parse_pages


def test_parse_pages():
    assert parse_pages("all", 3) == [1, 2, 3]
    assert parse_pages("30-32", 100) == [30, 31, 32]
    assert parse_pages("1,5,30-31", 100) == [1, 5, 30, 31]
