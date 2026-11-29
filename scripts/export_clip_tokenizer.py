"""One-time export of the data the Rust CLIP tokenizer needs, taken from the exact
Python packages Shap-E uses (openai `clip`, `ftfy`, `regex`, stdlib `html`).

Writes weights/clip_tokenizer.json with:
  merges              BPE merges, in rank order (the slice SimpleTokenizer uses)
  html5               stdlib html.entities.html5 (used by html.unescape)
  invalid_charrefs    html._invalid_charrefs        invalid_codepoints  html._invalid_codepoints
  ftfy_entities       ftfy.chardata.HTML_ENTITIES (ftfy's own semicolon-only unescape)
  ligatures, width_map, control_chars, c1_map       ftfy translate tables
  single_quotes, double_quotes                      ftfy quote char ranges
  badness_re          ftfy.badness.BADNESS_RE pattern (mojibake detector, verbose syntax)
  classes             codepoint ranges for Python's \\p{L}, \\p{N}, \\s (regex module),
                      str.isspace(), and the tokenizer pattern's classes under IGNORECASE
  literal_ci          case-insensitive equivalents of the pattern's literal characters
  unicode             Python's NFC tables (ccc, canonical decompositions, compositions),
                      str.lower() map + Final_Sigma predicates, and re's \\d class

Usage: benchmarks/python/.venv/bin/python scripts/export_clip_tokenizer.py --out weights
"""

import argparse
import gzip
import html
import html.entities
import json
import sys
from pathlib import Path

import clip.simple_tokenizer as st
import ftfy.bad_codecs  # noqa: F401  registers sloppy-windows-1252
import ftfy.badness
import ftfy.chardata as cd
import regex


def ranges(pred) -> list[list[int]]:
    out, start = [], None
    for cp in range(sys.maxunicode + 1):
        ok = pred(cp)
        if ok and start is None:
            start = cp
        elif not ok and start is not None:
            out.append([start, cp - 1])
            start = None
    if start is not None:
        out.append([start, sys.maxunicode])
    return out


def char_ok(cp: int) -> bool:
    return not (0xD800 <= cp <= 0xDFFF)


def unicode_tables() -> dict:
    """Python's Unicode data for NFC and str.lower(), so Rust does not depend on
    its own (newer) Unicode version."""
    import re
    import unicodedata as ud

    ccc, decomp, compose = {}, {}, []
    for cp in range(sys.maxunicode + 1):
        if not char_ok(cp):
            continue
        c = chr(cp)
        if ud.combining(c):
            ccc[str(cp)] = ud.combining(c)
        d = ud.decomposition(c)
        if d and not d.startswith("<"):
            parts = [int(x, 16) for x in d.split()]
            decomp[str(cp)] = parts
            # primary composites: two-char canonical decompositions that NFC recomposes
            if len(parts) == 2 and ud.normalize("NFC", c) == c:
                compose.append([parts[0], parts[1], cp])

    lower = {}
    sigma_ignorable, sigma_cased = [], []
    for cp in range(sys.maxunicode + 1):
        if not char_ok(cp):
            continue
        c = chr(cp)
        if c.lower() != c and cp != 0x3A3:
            lower[str(cp)] = c.lower()
        # Final_Sigma context as CPython evaluates it (handle_capital_sigma):
        # t1 <=> !ignorable(c) && cased(c);  t2 <=> ignorable(c) || cased(c)
        t1 = (c + "\u03a3").lower()[-1] == "\u03c2"
        t2 = ("A" + c + "\u03a3").lower()[-1] == "\u03c2"
        if t2 and not t1:
            sigma_ignorable.append(cp)
        if t1:
            sigma_cased.append(cp)

    def to_ranges(cps):
        s = set(cps)
        return ranges(lambda c: c in s)

    digit = re.compile(r"\d")  # stdlib re, as used by ftfy's ANSI_RE
    return {
        "ccc": ccc,
        "decomp": decomp,
        "compose": compose,
        "lower": lower,
        "sigma_ignorable": to_ranges(sigma_ignorable),
        "sigma_cased": to_ranges(sigma_cased),
        "re_digit": ranges(lambda c: char_ok(c) and bool(digit.match(chr(c)))),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("weights"))
    args = ap.parse_args()

    lines = gzip.open(st.default_bpe()).read().decode("utf-8").split("\n")
    merges = lines[1 : 49152 - 256 - 2 + 1]  # identical slice to SimpleTokenizer.__init__

    letter = regex.compile(r"[\p{L}]")
    number = regex.compile(r"[\p{N}]")
    space = regex.compile(r"\s")
    # SimpleTokenizer.pat is compiled with re.IGNORECASE, which changes class
    # membership in non-obvious ways (e.g. U+0345 matches neither [\p{L}] nor its
    # complement). Record what each class of the actual pattern matches.
    letter_ci = regex.compile(r"[\p{L}]", regex.IGNORECASE)
    number_ci = regex.compile(r"[\p{N}]", regex.IGNORECASE)
    other_ci = regex.compile(r"[^\s\p{L}\p{N}]", regex.IGNORECASE)
    literal_chars = sorted(set("<|startoftext|><|endoftext|>'s't're've'm'll'd"))

    def tr(table):
        return {str(k): (v if isinstance(v, str) else (chr(v) if v is not None else None)) for k, v in table.items()}

    data = {
        "merges": merges,
        "html5": html.entities.html5,
        "invalid_charrefs": {str(k): v for k, v in html._invalid_charrefs.items()},
        "invalid_codepoints": sorted(html._invalid_codepoints),
        "ftfy_entities": cd.HTML_ENTITIES,
        "ligatures": tr(cd.LIGATURES),
        "width_map": tr(cd.WIDTH_MAP),
        "control_chars": sorted(cd.CONTROL_CHARS),
        "c1_map": {str(b): bytes([b]).decode("sloppy-windows-1252") for b in range(0x80, 0xA0)},
        "single_quotes": cd.SINGLE_QUOTE_RE.pattern,
        "double_quotes": cd.DOUBLE_QUOTE_RE.pattern,
        "badness_re": ftfy.badness.BADNESS_RE.pattern,
        "classes": {
            "letter": ranges(lambda c: char_ok(c) and bool(letter.match(chr(c)))),
            "number": ranges(lambda c: char_ok(c) and bool(number.match(chr(c)))),
            "regex_space": ranges(lambda c: char_ok(c) and bool(space.match(chr(c)))),
            "isspace": ranges(lambda c: char_ok(c) and chr(c).isspace()),
            "letter_ci": ranges(lambda c: char_ok(c) and bool(letter_ci.match(chr(c)))),
            "number_ci": ranges(lambda c: char_ok(c) and bool(number_ci.match(chr(c)))),
            "other_ci": ranges(lambda c: char_ok(c) and bool(other_ci.match(chr(c)))),
        },
        # chars matching each literal pattern character under IGNORECASE
        "literal_ci": {ch: [chr(c) for c in range(sys.maxunicode + 1) if char_ok(c)
                            and regex.match(regex.escape(ch), chr(c), regex.IGNORECASE)] for ch in literal_chars},
        "unicode": unicode_tables(),
        "python_unicode_version": __import__("unicodedata").unidata_version,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "clip_tokenizer.json"
    path.write_text(json.dumps(data, ensure_ascii=False))
    print(f"wrote {path}: {len(merges)} merges, {len(data['html5'])} html5 entities, "
          f"{len(data['ftfy_entities'])} ftfy entities, Unicode {data['python_unicode_version']}")


if __name__ == "__main__":
    main()
