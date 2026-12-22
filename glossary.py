"""Read and save the user's offline vocabulary."""

import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from pypinyin import Style, lazy_pinyin


HAN_CHARACTER = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]")


def unique_terms(values):
    return list(dict.fromkeys(value.strip() for value in values if value.strip()))


def has_matching_pinyin(recognized, spelling):
    return (
        bool(HAN_CHARACTER.search(recognized) and HAN_CHARACTER.search(spelling))
        and lazy_pinyin(recognized, style=Style.NORMAL) == lazy_pinyin(spelling, style=Style.NORMAL)
    )


def can_save_correction(recognized, spelling):
    if not (HAN_CHARACTER.search(recognized) or HAN_CHARACTER.search(spelling)):
        return True
    return has_matching_pinyin(recognized, spelling)


def add_corrected_spellings(terms, new_pairs):
    """Add corrections whose full Mandarin pronunciation matches without tones."""
    new_spellings = [
        spelling
        for recognized, spelling in new_pairs
        if has_matching_pinyin(recognized, spelling)
    ]
    return unique_terms([*terms, *new_spellings])


def new_correction_pairs(corrections, previous):
    for recognized, spellings in corrections.items():
        for spelling in spellings:
            if spelling not in previous.get(recognized, ()):
                yield recognized, spelling


def validate_new_corrections(new_pairs):
    for recognized, spelling in new_pairs:
        if not can_save_correction(recognized, spelling):
            raise ValueError(f"Pinyin differs for {recognized} → {spelling}.")


def validate_term(value):
    if not isinstance(value, str) or not value.strip() or len(value.splitlines()) != 1 or "=>" in value:
        raise ValueError("Each spelling must be a nonempty single line without =>.")
    return value.strip()


def read_glossary(path, *, importing=False):
    if not importing and not path.exists():
        return [], {}
    document = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(document, dict) or not isinstance(document.get("terms"), list) or not isinstance(document.get("corrections"), dict):
        raise ValueError("Expected a terms list and a corrections object.")
    terms = unique_terms(validate_term(term) for term in document["terms"])
    pairs = {}
    legacy = False
    for key, values in document["corrections"].items():
        key = validate_term(key)
        if isinstance(values, str):
            legacy = True
            values = [values]
        if not isinstance(values, list) or not values:
            raise ValueError("Each correction needs a spelling or a list of spellings.")
        pairs[key] = unique_terms([*pairs.get(key, []), *map(validate_term, values)])
    if legacy and not importing:
        import shutil
        backup = path.with_suffix(".legacy.json")
        if not backup.exists():
            shutil.copyfile(path, backup)
        save_glossary(path, terms, pairs)
    return terms, pairs


def save_glossary(path, terms, corrections):
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
            temporary = Path(output.name)
            json.dump({"terms": unique_terms(terms), "corrections": corrections}, output, ensure_ascii=False, indent=2)
            output.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
