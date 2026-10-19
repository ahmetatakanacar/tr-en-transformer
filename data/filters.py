import re
import unicodedata
from collections import Counter

_SPACES = re.compile(r"\s+")
_QUOTE_MAP = str.maketrans({
    "\u2018": "'", "\u2019": "'",
    "\u201c": '"', "\u201d": '"',
})
_MOJIBAKE_TR = str.maketrans("þýðÞÝÐ", "şığŞİĞ")

def fix_turkish_mojibake(text: str) -> str:
    return text.translate(_MOJIBAKE_TR)

def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(_QUOTE_MAP)
    return _SPACES.sub(" ", text).strip()

def letter_ratio(text: str) -> float:
    chars = [c for c in text if not c.isspace()]
    return sum(c.isalpha() for c in chars) / len(chars) if chars else 0.0

def reject_reason(tr, en, *, max_words=100, max_len_ratio=2.5, min_letter_ratio=0.5):
    if not tr or not en:
        return "empty"
    if tr == en:
        return "identical"
    if len(tr.split()) > max_words or len(en.split()) > max_words:
        return "too_long"
    lo, hi = sorted((len(tr), len(en)))
    if hi / lo > max_len_ratio:
        return "length_ratio"
    if letter_ratio(tr) < min_letter_ratio or letter_ratio(en) < min_letter_ratio:
        return "few_letters"
    return None

def clean_pairs(pairs, eval_sentences=frozenset(), lang_check=None, **kwargs):
    stats = Counter()
    seen = set()
    kept = []
    for tr, en in pairs:
        stats["total"] += 1
        tr, en = normalize(tr), normalize(en)
        fixed = fix_turkish_mojibake(tr)
        if fixed != tr:
            stats["mojibake_fixed"] += 1
            tr = fixed
        reason = reject_reason(tr, en, **kwargs)
        if reason is None and (tr, en) in seen:
            reason = "duplicate"
        if reason is None and (tr in eval_sentences or en in eval_sentences):
            reason = "eval_leak"
        if reason is None and lang_check is not None and not lang_check(tr, en):
            reason = "wrong_language"
        if reason is None:
            seen.add((tr, en))
            kept.append((tr, en))
        else:
            stats[reason] += 1
    stats["kept"] = len(kept)
    return kept, stats