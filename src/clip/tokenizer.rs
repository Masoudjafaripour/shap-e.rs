//! Port of OpenAI CLIP's `SimpleTokenizer` and `clip.tokenize` (byte-level BPE,
//! 49408-token vocabulary, 77-token context).

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use regex::Regex;
use serde::Deserialize;

use super::text_cleaner::{CleanError, TextCleaner, class_body};

pub const CONTEXT_LENGTH: usize = 77;
pub const SOT_TOKEN: &str = "<|startoftext|>";
pub const EOT_TOKEN: &str = "<|endoftext|>";

/// Contents of `weights/clip_tokenizer.json` (see `scripts/export_clip_tokenizer.py`).
#[derive(Deserialize)]
pub struct TokenizerData {
    pub merges: Vec<String>,
    pub html5: HashMap<String, String>,
    pub invalid_charrefs: HashMap<String, String>,
    pub invalid_codepoints: Vec<u32>,
    pub ftfy_entities: HashMap<String, String>,
    pub ligatures: HashMap<String, Option<String>>,
    pub width_map: HashMap<String, Option<String>>,
    pub control_chars: Vec<u32>,
    pub c1_map: HashMap<String, String>,
    pub single_quotes: String,
    pub double_quotes: String,
    pub badness_re: String,
    pub classes: Classes,
    /// Characters each literal pattern character matches under IGNORECASE ('s' -> S, s, ſ).
    pub literal_ci: HashMap<String, Vec<String>>,
    pub unicode: super::unicode::UnicodeData,
}

#[derive(Deserialize)]
pub struct Classes {
    pub letter: Vec<[u32; 2]>,
    pub number: Vec<[u32; 2]>,
    pub regex_space: Vec<[u32; 2]>,
    pub isspace: Vec<[u32; 2]>,
    /// The three classes of `SimpleTokenizer.pat` as Python matches them under
    /// IGNORECASE: `[\p{L}]`, `[\p{N}]`, `[^\s\p{L}\p{N}]`.
    pub letter_ci: Vec<[u32; 2]>,
    pub number_ci: Vec<[u32; 2]>,
    pub other_ci: Vec<[u32; 2]>,
}

pub struct ClipTokenizer {
    cleaner: TextCleaner,
    encoder: HashMap<String, u32>,
    decoder: Vec<String>,
    bpe_ranks: HashMap<(String, String), usize>,
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
    pat: Regex,
    pub sot: u32,
    pub eot: u32,
}

/// `bytes_to_unicode()`: printable bytes map to themselves, the rest to U+0100...
fn bytes_to_unicode() -> Vec<(u8, char)> {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    bs.into_iter().zip(cs).map(|(b, c)| (b as u8, char::from_u32(c).unwrap())).collect()
}

impl ClipTokenizer {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let data: TokenizerData = serde_json::from_str(
            &std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?,
        )?;
        Self::new(&data)
    }

    pub fn new(d: &TokenizerData) -> Result<Self> {
        let b2u = bytes_to_unicode();
        let mut byte_encoder = ['\0'; 256];
        for &(b, c) in &b2u {
            byte_encoder[b as usize] = c;
        }
        let merges: Vec<(String, String)> = d
            .merges
            .iter()
            .map(|m| {
                let mut it = m.split_whitespace();
                Ok((it.next().context("bad merge")?.to_string(), it.next().context("bad merge")?.to_string()))
            })
            .collect::<Result<_>>()?;
        // vocab = bytes, bytes + "</w>", merges, then the two special tokens
        let mut vocab: Vec<String> = b2u.iter().map(|&(_, c)| c.to_string()).collect();
        vocab.extend(b2u.iter().map(|&(_, c)| format!("{c}</w>")));
        vocab.extend(merges.iter().map(|(a, b)| format!("{a}{b}")));
        vocab.push(SOT_TOKEN.into());
        vocab.push(EOT_TOKEN.into());
        let encoder: HashMap<String, u32> = vocab.iter().enumerate().map(|(i, s)| (s.clone(), i as u32)).collect();

        let class = |v: &Vec<[u32; 2]>| class_body(&v.iter().map(|r| (r[0], r[1])).collect::<Vec<_>>());
        let (l, n, o) = (class(&d.classes.letter_ci), class(&d.classes.number_ci), class(&d.classes.other_ci));
        // A literal, with each character widened to what it matches under IGNORECASE.
        let lit = |s: &str| -> String {
            s.chars()
                .map(|c| {
                    let eq = d.literal_ci.get(&c.to_string()).cloned().unwrap_or_else(|| vec![c.to_string()]);
                    let body: String = eq.iter().flat_map(|e| e.chars()).map(|e| format!("\\x{{{:X}}}", e as u32)).collect();
                    format!("[{body}]")
                })
                .collect()
        };
        // SimpleTokenizer.pat (re.IGNORECASE), spelled out with Python's exact
        // per-character matching so no Rust case folding is involved:
        //   <|startoftext|>|<|endoftext|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+
        let alts: Vec<String> = [SOT_TOKEN, EOT_TOKEN, "'s", "'t", "'re", "'ve", "'m", "'ll", "'d"]
            .iter()
            .map(|s| lit(s))
            .chain([format!("[{l}]+"), format!("[{n}]"), format!("[{o}]+")])
            .collect();
        let pat = alts.join("|");
        Ok(Self {
            cleaner: TextCleaner::new(d)?,
            sot: encoder[SOT_TOKEN],
            eot: encoder[EOT_TOKEN],
            bpe_ranks: merges.into_iter().enumerate().map(|(i, m)| (m, i)).collect(),
            byte_decoder: b2u.iter().map(|&(b, c)| (c, b)).collect(),
            decoder: vocab,
            encoder,
            byte_encoder,
            pat: Regex::new(&pat)?,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.decoder.len()
    }

    pub fn clean(&self, text: &str) -> Result<String, CleanError> {
        self.cleaner.clean(text)
    }

    pub fn is_bad(&self, text: &str) -> bool {
        self.cleaner.is_bad(text)
    }

    /// `SimpleTokenizer.bpe`: merge the lowest-ranked adjacent pair until none applies.
    fn bpe(&self, token: &str) -> Vec<String> {
        if token == SOT_TOKEN || token == EOT_TOKEN {
            return vec![token.to_string()];
        }
        let mut word: Vec<String> = token.chars().map(String::from).collect();
        if let Some(last) = word.last_mut() {
            last.push_str("</w>");
        }
        while word.len() > 1 {
            let best = word
                .windows(2)
                .filter_map(|p| self.bpe_ranks.get(&(p[0].clone(), p[1].clone())).map(|&r| (r, p[0].clone(), p[1].clone())))
                .min_by_key(|(r, _, _)| *r);
            let Some((_, first, second)) = best else { break };
            let mut merged = Vec::with_capacity(word.len());
            let mut i = 0;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == first && word[i + 1] == second {
                    merged.push(format!("{first}{second}"));
                    i += 2;
                } else {
                    merged.push(std::mem::take(&mut word[i]));
                    i += 1;
                }
            }
            word = merged;
        }
        word
    }

    /// `SimpleTokenizer.encode`: BPE ids without SOT/EOT.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, CleanError> {
        let text = self.clean(text)?;
        let mut ids = vec![];
        for m in self.pat.find_iter(&text) {
            let token: String = m.as_str().bytes().map(|b| self.byte_encoder[b as usize]).collect();
            ids.extend(self.bpe(&token).iter().map(|piece| self.encoder[piece]));
        }
        Ok(ids)
    }

    /// `SimpleTokenizer.decode`.
    pub fn decode(&self, ids: &[u32]) -> String {
        let text: String = ids.iter().map(|&i| self.decoder[i as usize].as_str()).collect();
        let bytes: Vec<u8> = text.chars().filter_map(|c| self.byte_decoder.get(&c).copied()).collect();
        String::from_utf8_lossy(&bytes).replace("</w>", " ")
    }

    /// `clip.tokenize(texts, context_length=77, truncate=True)`: SOT + ids + EOT,
    /// truncated to 77 (last token forced to EOT) and zero-padded.
    pub fn tokenize(&self, texts: &[&str]) -> Result<Vec<[u32; CONTEXT_LENGTH]>, CleanError> {
        texts
            .iter()
            .map(|t| {
                let mut tokens = vec![self.sot];
                tokens.extend(self.encode(t)?);
                tokens.push(self.eot);
                if tokens.len() > CONTEXT_LENGTH {
                    tokens.truncate(CONTEXT_LENGTH);
                    tokens[CONTEXT_LENGTH - 1] = self.eot;
                }
                let mut row = [0u32; CONTEXT_LENGTH];
                row[..tokens.len()].copy_from_slice(&tokens);
                Ok(row)
            })
            .collect()
    }
}
