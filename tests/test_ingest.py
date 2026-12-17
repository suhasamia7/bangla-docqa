from banglarag.ingest import normalize, fold_digits, bangla_ratio, classify


def test_fold_digits():
    assert fold_digits("ধারা ৫ এবং ১২") == "ধারা 5 এবং 12"


def test_normalize_strips_zero_width_space_keeps_zwj():
    assert normalize("ক\u200bখ") == "কখ"
    assert "\u200d" in normalize("র\u200dযাব")  # ZWJ must survive


def test_bangla_ratio():
    assert bangla_ratio("আমি বাংলায় কথা বলি") > 0.9
    assert bangla_ratio("Avwg evsjvq") == 0.0


def test_classify_flags_legacy_garbage():
    assert classify("Avwg evsjvq K_v ewj " * 5, 0.0) == "suspect"
    assert classify("", 0.0) == "empty"
