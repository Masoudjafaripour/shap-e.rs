//! Unicode operations pinned to Python's Unicode data (14.0 for Python 3.11), so the
//! tokenizer does not drift with Rust's newer tables: NFC normalisation
//! (`unicodedata.normalize("NFC", s)`) and `str.lower()` including CPython's
//! Final_Sigma rule. Tables come from `scripts/export_clip_tokenizer.py`.

use std::collections::HashMap;

use serde::Deserialize;

#[derive(Deserialize)]
pub struct UnicodeData {
    pub ccc: HashMap<String, u8>,
    pub decomp: HashMap<String, Vec<u32>>,
    pub compose: Vec<[u32; 3]>,
    pub lower: HashMap<String, String>,
    pub sigma_ignorable: Vec<[u32; 2]>,
    pub sigma_cased: Vec<[u32; 2]>,
    pub re_digit: Vec<[u32; 2]>,
}

/// Sorted, non-overlapping inclusive codepoint ranges.
#[derive(Debug, Clone)]
pub struct CharSet(Vec<(u32, u32)>);

impl CharSet {
    pub fn new(ranges: &[[u32; 2]]) -> Self {
        let mut v: Vec<(u32, u32)> = ranges.iter().map(|r| (r[0], r[1])).collect();
        v.sort_unstable();
        Self(v)
    }

    pub fn contains(&self, c: char) -> bool {
        let c = c as u32;
        let i = self.0.partition_point(|&(_, hi)| hi < c);
        i < self.0.len() && self.0[i].0 <= c
    }

    pub fn ranges(&self) -> &[(u32, u32)] {
        &self.0
    }
}

const S_BASE: u32 = 0xAC00;
const L_BASE: u32 = 0x1100;
const V_BASE: u32 = 0x1161;
const T_BASE: u32 = 0x11A7;
const L_COUNT: u32 = 19;
const V_COUNT: u32 = 21;
const T_COUNT: u32 = 28;
const N_COUNT: u32 = V_COUNT * T_COUNT;
const S_COUNT: u32 = L_COUNT * N_COUNT;

pub struct PyUnicode {
    ccc: HashMap<u32, u8>,
    decomp: HashMap<u32, Vec<u32>>,
    compose: HashMap<(u32, u32), u32>,
    lower: HashMap<char, String>,
    sigma_ignorable: CharSet,
    sigma_cased: CharSet,
    pub re_digit: CharSet,
}

impl PyUnicode {
    pub fn new(d: &UnicodeData) -> anyhow::Result<Self> {
        let key = |k: &String| -> anyhow::Result<u32> { Ok(k.parse()?) };
        Ok(Self {
            ccc: d.ccc.iter().map(|(k, v)| Ok((key(k)?, *v))).collect::<anyhow::Result<_>>()?,
            decomp: d.decomp.iter().map(|(k, v)| Ok((key(k)?, v.clone()))).collect::<anyhow::Result<_>>()?,
            compose: d.compose.iter().map(|&[a, b, c]| ((a, b), c)).collect(),
            lower: d
                .lower
                .iter()
                .filter_map(|(k, v)| Some((char::from_u32(k.parse().ok()?)?, v.clone())))
                .collect(),
            sigma_ignorable: CharSet::new(&d.sigma_ignorable),
            sigma_cased: CharSet::new(&d.sigma_cased),
            re_digit: CharSet::new(&d.re_digit),
        })
    }

    fn ccc(&self, c: u32) -> u8 {
        self.ccc.get(&c).copied().unwrap_or(0)
    }

    fn decompose_into(&self, c: u32, out: &mut Vec<u32>) {
        if (S_BASE..S_BASE + S_COUNT).contains(&c) {
            let s = c - S_BASE;
            out.push(L_BASE + s / N_COUNT);
            out.push(V_BASE + (s % N_COUNT) / T_COUNT);
            if s % T_COUNT != 0 {
                out.push(T_BASE + s % T_COUNT);
            }
        } else if let Some(d) = self.decomp.get(&c) {
            for &x in d {
                self.decompose_into(x, out);
            }
        } else {
            out.push(c);
        }
    }

    fn compose_pair(&self, a: u32, b: u32) -> Option<u32> {
        if (L_BASE..L_BASE + L_COUNT).contains(&a) && (V_BASE..V_BASE + V_COUNT).contains(&b) {
            return Some(S_BASE + ((a - L_BASE) * V_COUNT + (b - V_BASE)) * T_COUNT);
        }
        if (S_BASE..S_BASE + S_COUNT).contains(&a) && (a - S_BASE) % T_COUNT == 0 && (T_BASE + 1..T_BASE + T_COUNT).contains(&b) {
            return Some(a + (b - T_BASE));
        }
        self.compose.get(&(a, b)).copied()
    }

    /// `unicodedata.normalize("NFC", s)`.
    pub fn nfc(&self, s: &str) -> String {
        // 1. canonical decomposition
        let mut d = Vec::with_capacity(s.len());
        for c in s.chars() {
            self.decompose_into(c as u32, &mut d);
        }
        // 2. canonical ordering: stable sort each run of non-starters by ccc
        let mut i = 0;
        while i < d.len() {
            if self.ccc(d[i]) == 0 {
                i += 1;
                continue;
            }
            let start = i;
            while i < d.len() && self.ccc(d[i]) != 0 {
                i += 1;
            }
            d[start..i].sort_by_key(|&c| self.ccc(c));
        }
        // 3. canonical composition
        let mut out: Vec<u32> = Vec::with_capacity(d.len());
        let mut starter: Option<usize> = None;
        let mut last_ccc: u8 = 0;
        for c in d {
            let cc = self.ccc(c);
            if let Some(si) = starter {
                let adjacent = out.len() - 1 == si;
                let blocked = !adjacent && (last_ccc == 0 || last_ccc >= cc);
                if !blocked {
                    if let Some(comp) = self.compose_pair(out[si], c) {
                        out[si] = comp;
                        continue;
                    }
                }
            }
            if cc == 0 {
                starter = Some(out.len());
            }
            last_ccc = cc;
            out.push(c);
        }
        out.into_iter().filter_map(char::from_u32).collect()
    }

    /// Python `str.lower()`.
    pub fn lower(&self, s: &str) -> String {
        let chars: Vec<char> = s.chars().collect();
        let mut out = String::with_capacity(s.len());
        for (i, &c) in chars.iter().enumerate() {
            if c == '\u{3A3}' {
                out.push(if self.final_sigma(&chars, i) { '\u{3C2}' } else { '\u{3C3}' });
            } else if let Some(l) = self.lower.get(&c) {
                out.push_str(l);
            } else {
                out.push(c);
            }
        }
        out
    }

    /// CPython `handle_capital_sigma`:
    /// `\p{cased} \p{case-ignorable}* U+03A3 !( \p{case-ignorable}* \p{cased} )`.
    fn final_sigma(&self, chars: &[char], i: usize) -> bool {
        let mut j = i;
        while j > 0 && self.sigma_ignorable.contains(chars[j - 1]) {
            j -= 1;
        }
        if j == 0 || !self.sigma_cased.contains(chars[j - 1]) {
            return false;
        }
        let mut k = i + 1;
        while k < chars.len() && self.sigma_ignorable.contains(chars[k]) {
            k += 1;
        }
        k == chars.len() || !self.sigma_cased.contains(chars[k])
    }
}
