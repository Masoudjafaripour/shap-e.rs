//! Port of the text cleaning OpenAI's CLIP tokenizer applies before BPE:
//!
//! ```python
//! def basic_clean(text):
//!     text = ftfy.fix_text(text)
//!     text = html.unescape(html.unescape(text))
//!     return text.strip()
//! def whitespace_clean(text):
//!     return re.sub(r'\s+', ' ', text).strip()
//! text = whitespace_clean(basic_clean(text)).lower()
//! ```
//!
//! `ftfy.fix_text` is reproduced with its default config, step by step, except
//! mojibake repair (`fix_encoding`), which is a large heuristic. Its entry gate is
//! ported exactly: text that is ASCII, or that ftfy's `is_bad` detector does not
//! flag, is never touched by `fix_encoding`. When `is_bad` fires, cleaning returns
//! [`CleanError::NeedsMojibakeRepair`] instead of risking a silent mismatch.
//!
//! All lookup tables (HTML entities, ftfy tables, Python's Unicode 14 character
//! classes, NFC and lowercase data) are exported from the Python packages by `scripts/export_clip_tokenizer.py`.

use std::collections::{HashMap, HashSet};

use regex::{Captures, Regex};

use super::tokenizer::TokenizerData;
use super::unicode::{CharSet, PyUnicode};

/// ftfy's `TextFixerConfig.max_decode_length`.
const MAX_DECODE_LENGTH: usize = 1_000_000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CleanError {
    /// ftfy would attempt mojibake repair (`fix_encoding`) on this text, which is not ported.
    NeedsMojibakeRepair(String),
}

impl std::fmt::Display for CleanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CleanError::NeedsMojibakeRepair(s) => {
                write!(f, "text looks like mojibake to ftfy (fix_encoding is not ported): {s:?}")
            }
        }
    }
}

impl std::error::Error for CleanError {}

pub struct TextCleaner {
    html5: HashMap<String, String>,
    invalid_charrefs: HashMap<u32, String>,
    invalid_codepoints: HashSet<u32>,
    ftfy_entities: HashMap<String, String>,
    ligatures: HashMap<char, String>,
    width_map: HashMap<char, String>,
    control_chars: HashSet<char>,
    c1_map: HashMap<char, String>,
    html_charref_re: Regex,
    ftfy_entity_re: Regex,
    single_quote_re: Regex,
    double_quote_re: Regex,
    ansi_re: Regex,
    badness_re: Regex,
    regex_space_run: Regex,
    isspace: CharSet,
    uni: PyUnicode,
}

fn char_map(m: &HashMap<String, Option<String>>) -> HashMap<char, String> {
    m.iter()
        .filter_map(|(k, v)| Some((char::from_u32(k.parse().ok()?)?, v.clone()?)))
        .collect()
}

/// Rust-regex character class body (`\x{41}-\x{5A}...`) from codepoint ranges.
pub(crate) fn class_body(ranges: &[(u32, u32)]) -> String {
    ranges.iter().map(|(a, b)| format!("\\x{{{a:X}}}-\\x{{{b:X}}}")).collect()
}

/// Translate ftfy's BADNESS_RE (Python `re.VERBOSE` syntax) into Rust syntax:
/// verbose whitespace outside classes is dropped, class contents are escaped
/// literally (Rust treats `-`-runs, `&&`, `~~` and `[` specially in classes).
fn translate_verbose(py: &str) -> String {
    let mut out = String::new();
    let mut in_class = false;
    let mut chars = py.chars().peekable();
    while let Some(c) = chars.next() {
        if in_class {
            match c {
                ']' => {
                    in_class = false;
                    out.push(']');
                }
                '-' => out.push('-'),
                '\\' => {
                    out.push('\\');
                    if let Some(n) = chars.next() {
                        out.push(n);
                    }
                }
                c if c.is_ascii_punctuation() || c.is_whitespace() || (c as u32) < 0x20 => {
                    out.push_str(&format!("\\x{{{:X}}}", c as u32));
                }
                c => out.push(c),
            }
        } else {
            match c {
                '[' => {
                    in_class = true;
                    out.push('[');
                    if chars.peek() == Some(&'^') {
                        out.push(chars.next().unwrap());
                    }
                }
                c if c.is_whitespace() => {}
                '#' => {
                    // verbose-mode comment until end of line
                    for n in chars.by_ref() {
                        if n == '\n' {
                            break;
                        }
                    }
                }
                '\\' => {
                    out.push('\\');
                    if let Some(n) = chars.next() {
                        out.push(n);
                    }
                }
                c => out.push(c),
            }
        }
    }
    out
}

impl TextCleaner {
    pub fn new(d: &TokenizerData) -> anyhow::Result<Self> {
        let uni = PyUnicode::new(&d.unicode)?;
        let regex_space = CharSet::new(&d.classes.regex_space);
        let digit = class_body(uni.re_digit.ranges());
        Ok(Self {
            html5: d.html5.clone(),
            invalid_charrefs: d.invalid_charrefs.iter().map(|(k, v)| Ok((k.parse()?, v.clone()))).collect::<anyhow::Result<_>>()?,
            invalid_codepoints: d.invalid_codepoints.iter().copied().collect(),
            ftfy_entities: d.ftfy_entities.clone(),
            ligatures: char_map(&d.ligatures),
            width_map: char_map(&d.width_map),
            control_chars: d.control_chars.iter().filter_map(|&c| char::from_u32(c)).collect(),
            c1_map: d.c1_map.iter().filter_map(|(k, v)| Some((char::from_u32(k.parse().ok()?)?, v.clone()))).collect(),
            // html._charref
            html_charref_re: Regex::new(r"&(#[0-9]+;?|#[xX][0-9a-fA-F]+;?|[^\t\n\x0C <&#;]{1,32};?)")?,
            // ftfy.chardata.HTML_ENTITY_RE
            ftfy_entity_re: Regex::new(r"&#?[0-9A-Za-z]{1,24};")?,
            single_quote_re: Regex::new(&d.single_quotes)?,
            double_quote_re: Regex::new(&d.double_quotes)?,
            // ftfy.fixes.ANSI_RE, with Python's \d spelled out
            ansi_re: Regex::new(&format!(r"\x1b\[((?:[{digit}]|;)*)([a-zA-Z])"))?,
            badness_re: Regex::new(&translate_verbose(&d.badness_re))?,
            regex_space_run: Regex::new(&format!("[{}]+", class_body(regex_space.ranges())))?,
            isspace: CharSet::new(&d.classes.isspace),
            uni,
        })
    }

    /// `whitespace_clean(basic_clean(text)).lower()`
    pub fn clean(&self, text: &str) -> Result<String, CleanError> {
        let t = self.fix_text(text)?;
        let t = self.html_unescape(&self.html_unescape(&t));
        let t = self.py_strip(&t);
        let t = self.regex_space_run.replace_all(t, " ");
        Ok(self.uni.lower(self.py_strip(&t)))
    }

    /// Python `str.strip()` (strips characters with `str.isspace()`).
    fn py_strip<'a>(&self, s: &'a str) -> &'a str {
        s.trim_matches(|c| self.isspace.contains(c))
    }

    // ---------------------------------------------------------------- ftfy

    /// `ftfy.fix_text(text)` with the default config.
    pub fn fix_text(&self, text: &str) -> Result<String, CleanError> {
        let chars: Vec<char> = text.chars().collect();
        let mut unescape = true; // unescape_html="auto"
        let mut out = String::with_capacity(text.len());
        let mut pos = 0;
        while pos < chars.len() {
            let mut end = chars[pos..].iter().position(|&c| c == '\n').map_or(chars.len(), |i| pos + i + 1);
            if end - pos > MAX_DECODE_LENGTH {
                end = pos + MAX_DECODE_LENGTH;
            }
            let segment: String = chars[pos..end].iter().collect();
            // fix_text disables unescaping for this *and all later* segments once a '<' is seen.
            if unescape && segment.contains('<') {
                unescape = false;
            }
            out.push_str(&self.fix_segment(segment, unescape)?);
            pos = end;
        }
        Ok(out)
    }

    /// `ftfy.fix_and_explain(segment)`: apply the fixers until nothing changes.
    fn fix_segment(&self, mut text: String, unescape: bool) -> Result<String, CleanError> {
        loop {
            let orig = text.clone();
            if unescape {
                text = self.ftfy_unescape_html(&text);
            }
            // fix_encoding: a no-op unless the text is non-ASCII and looks like mojibake.
            if !text.is_empty() && !text.is_ascii() && self.badness_re.is_match(&text) {
                return Err(CleanError::NeedsMojibakeRepair(text));
            }
            text = self.translate(&text, |c| self.c1_map.get(&c).map(|s| Some(s.as_str())));
            text = self.translate(&text, |c| self.ligatures.get(&c).map(|s| Some(s.as_str())));
            text = self.translate(&text, |c| self.width_map.get(&c).map(|s| Some(s.as_str())));
            text = self.single_quote_re.replace_all(&self.double_quote_re.replace_all(&text, "\""), "'").into_owned();
            text = text.replace("\r\n", "\n").replace(['\r', '\u{2028}', '\u{2029}', '\u{85}'], "\n");
            // fix_surrogates: a Rust &str cannot contain surrogates; nothing to do.
            text = self.ansi_re.replace_all(&text, "").into_owned();
            text = self.translate(&text, |c| self.control_chars.contains(&c).then_some(None));
            text = self.uni.nfc(&text);
            if text == orig {
                return Ok(text);
            }
        }
    }

    /// Python `str.translate`: `f(c)` = None (keep), Some(None) (delete), Some(Some(s)) (replace).
    fn translate<'a>(&'a self, s: &str, f: impl Fn(char) -> Option<Option<&'a str>>) -> String {
        let mut out = String::with_capacity(s.len());
        for c in s.chars() {
            match f(c) {
                None => out.push(c),
                Some(None) => {}
                Some(Some(r)) => out.push_str(r),
            }
        }
        out
    }

    /// `ftfy.fixes.unescape_html`.
    fn ftfy_unescape_html(&self, text: &str) -> String {
        self.ftfy_entity_re
            .replace_all(text, |c: &Captures| {
                let m = &c[0];
                if let Some(v) = self.ftfy_entities.get(m) {
                    v.clone()
                } else if m.starts_with("&#") {
                    let u = self.html_unescape(m);
                    if u.contains(';') { m.to_string() } else { u }
                } else {
                    m.to_string()
                }
            })
            .into_owned()
    }

    // ---------------------------------------------------------------- html

    /// Python stdlib `html.unescape`.
    pub fn html_unescape(&self, s: &str) -> String {
        if !s.contains('&') {
            return s.to_string();
        }
        self.html_charref_re.replace_all(s, |c: &Captures| self.replace_charref(&c[1])).into_owned()
    }

    /// `html._replace_charref`.
    fn replace_charref(&self, s: &str) -> String {
        if let Some(num) = s.strip_prefix('#') {
            let (digits, radix) = match num.strip_prefix(['x', 'X']) {
                Some(h) => (h, 16),
                None => (num, 10),
            };
            let digits = digits.trim_end_matches(';');
            // Python ints are unbounded; anything that overflows u64 is > 0x10FFFF.
            let n = u64::from_str_radix(digits, radix).unwrap_or(u64::MAX);
            if let Some(r) = u32::try_from(n).ok().and_then(|n| self.invalid_charrefs.get(&n)) {
                return r.clone();
            }
            if (0xD800..=0xDFFF).contains(&n) || n > 0x10FFFF {
                return "\u{FFFD}".into();
            }
            if self.invalid_codepoints.contains(&(n as u32)) {
                return String::new();
            }
            return char::from_u32(n as u32).map(String::from).unwrap_or_default();
        }
        if let Some(v) = self.html5.get(s) {
            return v.clone();
        }
        // longest matching prefix name, len(s)-1 down to 2 characters
        let idx: Vec<usize> = s.char_indices().map(|(i, _)| i).chain([s.len()]).collect();
        let n = idx.len() - 1;
        for x in (2..n).rev() {
            if let Some(v) = self.html5.get(&s[..idx[x]]) {
                return format!("{v}{}", &s[idx[x]..]);
            }
        }
        format!("&{s}")
    }

    /// ftfy's `is_bad` (exposed for parity tests).
    pub fn is_bad(&self, text: &str) -> bool {
        self.badness_re.is_match(text)
    }
}
