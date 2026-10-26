from data.filters import clean_pairs, fix_turkish_mojibake, normalize, reject_reason

def test_normalize_unifies_quotes_and_spaces():
    assert normalize("Kosova’nın   süreci ") == "Kosova'nın süreci"
    assert normalize("“tamam”") == '"tamam"'

def test_normalize_keeps_turkish_case():
    assert normalize("İstanbul Iğdır") == "İstanbul Iğdır"

def test_fix_turkish_mojibake():
    assert fix_turkish_mojibake("Baþlangýç") == "Başlangıç"
    assert fix_turkish_mojibake("üyeliði") == "üyeliği"

def test_keeps_a_good_pair():
    assert reject_reason(
        "Kosova'nın özelleştirme süreci büyüteç altında",
        "Kosovo's privatisation process is under scrutiny",
    ) is None

def test_rejects_known_bad_pairs():
    assert reject_reason("", "Hello") == "empty"
    assert reject_reason("Kosova", "Kosova") == "identical"
    assert reject_reason("17.", "The 17th Balkan Athletic Games will take place in Plovdiv") == "length_ratio"
    assert reject_reason("21/03/12", "21/03/12 -") == "few_letters"

def test_clean_pairs_removes_duplicates_and_eval_leaks():
    good = ("Merhaba dünya, nasılsın bugün?", "Hello world, how are you today?")
    leak = ("Bu bir test cümlesidir ve eval içindedir.", "This is a test sentence in the eval set.")
    kept, stats = clean_pairs([good, good, leak], eval_sentences={leak[0]})
    assert kept == [good]
    assert stats["duplicate"] == 1
    assert stats["eval_leak"] == 1
    assert stats["total"] == 3