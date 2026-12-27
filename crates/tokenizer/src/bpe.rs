use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::sync::LazyLock;

use regex::Regex;

use crate::byte_encoding::{byte_hex_token, byte_to_gpt2_piece, escape_whitespace};
use crate::error::Result;
use crate::vocab::{BpeOptions, BpePretokenizer, TokenizerConfig, TokenizerKind};

struct Symbol {
    start: usize,
    len: usize,
    prev: isize,
    next: isize,
}

struct Bigram {
    left: usize,
    right: usize,
    rank: isize,
    size: usize,
}

impl Eq for Bigram {}

impl PartialEq for Bigram {
    fn eq(&self, other: &Self) -> bool {
        self.rank == other.rank && self.left == other.left
    }
}

impl Ord for Bigram {
    fn cmp(&self, other: &Self) -> Ordering {
        match other.rank.cmp(&self.rank) {
            Ordering::Equal => other.left.cmp(&self.left),
            ord => ord,
        }
    }
}

impl PartialOrd for Bigram {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

static GPT2_SPLIT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?:'s|'t|'re|'ve|'m|'ll|'d)|\S+|\s+").expect("gpt2 pretokenizer regex")
});

static NEWLINE_SPLIT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[^\n]+|[\n]+").expect("newline pretokenizer regex"));

/// BPE encoding for GPT-2 / Llama 3 / Gemma-style models.
pub fn encode_bpe(config: &TokenizerConfig, text: &str) -> Result<Vec<u32>> {
    let BpeOptions {
        merge_ranks,
        ignore_merges,
        byte_encode,
        escape_whitespaces,
        pretokenizer,
    } = match &config.kind {
        TokenizerKind::Bpe(b) => b.clone(),
        _ => unreachable!(),
    };

    let words = pretokenize_words(
        text,
        byte_encode,
        escape_whitespaces,
        pretokenizer,
        &config.byte_to_gpt2,
    );
    let mut out = Vec::new();

    for word in words {
        if let Some(id) = config.lookup(&word) {
            out.push(id);
            continue;
        }
        if ignore_merges {
            out.extend(bpe_merge_word(&word, config, &merge_ranks, byte_encode)?);
            continue;
        }
        out.extend(bpe_merge_word(&word, config, &merge_ranks, byte_encode)?);
    }
    Ok(out)
}

fn pretokenize_words(
    text: &str,
    byte_encode: bool,
    escape_whitespaces: bool,
    pretokenizer: BpePretokenizer,
    byte_to_char: &HashMap<u8, char>,
) -> Vec<String> {
    if escape_whitespaces {
        let mut normalized = text.to_string();
        escape_whitespace(&mut normalized);
        return NEWLINE_SPLIT
            .find_iter(&normalized)
            .map(|m| m.as_str().to_string())
            .collect();
    }
    if matches!(pretokenizer, BpePretokenizer::Qwen2) {
        return crate::qwen2_pretokenize::split_qwen2(text)
            .into_iter()
            .map(|piece| {
                if byte_encode {
                    piece
                        .bytes()
                        .filter_map(|b| byte_to_char.get(&b).copied())
                        .collect()
                } else {
                    piece
                }
            })
            .collect();
    }
    let regex = match pretokenizer {
        BpePretokenizer::Gpt2 | BpePretokenizer::NewlineEscaped => &*GPT2_SPLIT,
        BpePretokenizer::Qwen2 => unreachable!(),
    };
    regex
        .find_iter(text)
        .map(|m| {
            let piece = m.as_str();
            if byte_encode {
                piece
                    .bytes()
                    .filter_map(|b| byte_to_char.get(&b).copied())
                    .collect()
            } else {
                piece.to_string()
            }
        })
        .collect()
}

#[cfg(test)]
pub(crate) fn pretokenize_bpe_test(
    text: &str,
    pretokenizer: BpePretokenizer,
    byte_encode: bool,
) -> Vec<String> {
    let (byte_to_char, _) = crate::byte_encoding::gpt2_byte_maps();
    pretokenize_words(text, byte_encode, false, pretokenizer, &byte_to_char)
}

fn bpe_merge_word(
    word: &str,
    config: &TokenizerConfig,
    merge_ranks: &HashMap<(String, String), usize>,
    byte_encode: bool,
) -> Result<Vec<u32>> {
    if word.is_empty() {
        return Ok(Vec::new());
    }
    if let Some(id) = config.lookup(word) {
        return Ok(vec![id]);
    }

    let bytes = word.as_bytes();

    let mut symbols = Vec::new();
    let mut index = 0usize;
    let mut offset = 0usize;
    while offset < bytes.len() {
        let len = utf8_char_len(bytes[offset]);
        symbols.push(Symbol {
            start: offset,
            len,
            prev: index as isize - 1,
            next: if offset + len >= bytes.len() {
                -1
            } else {
                (index + 1) as isize
            },
        });
        offset += len;
        index += 1;
    }

    let mut heap = BinaryHeap::new();
    if symbols.len() > 1 {
        for i in 1..symbols.len() {
            add_bigram(i - 1, i, word, &symbols, merge_ranks, &mut heap);
        }
    }

    while let Some(bigram) = heap.pop() {
        let left = bigram.left;
        let right = bigram.right;
        let (l_len, r_len) = {
            let l = &symbols[left];
            let r = &symbols[right];
            if l.len == 0 || r.len == 0 || l.len + r.len != bigram.size {
                continue;
            }
            (l.len, r.len)
        };
        symbols[left].len = l_len + r_len;
        symbols[right].len = 0;
        let right_next = symbols[right].next;
        symbols[left].next = right_next;
        if right_next >= 0 {
            symbols[right_next as usize].prev = left as isize;
        }
        let lp = symbols[left].prev;
        if lp >= 0 {
            add_bigram(lp as usize, left, word, &symbols, merge_ranks, &mut heap);
        }
        if right_next >= 0 {
            add_bigram(
                left,
                right_next as usize,
                word,
                &symbols,
                merge_ranks,
                &mut heap,
            );
        }
    }

    let mut out = Vec::new();
    let mut i: isize = if symbols.is_empty() { -1 } else { 0 };
    while i >= 0 {
        let sym = &symbols[i as usize];
        if sym.len == 0 {
            i = sym.next;
            continue;
        }
        let piece = &word[sym.start..sym.start + sym.len];
        if let Some(id) = config.lookup(piece) {
            out.push(id);
        } else {
            push_byte_fallback(&mut out, config, piece.as_bytes(), byte_encode);
        }
        i = sym.next;
    }
    Ok(out)
}

fn push_byte_fallback(
    out: &mut Vec<u32>,
    config: &TokenizerConfig,
    bytes: &[u8],
    byte_encode: bool,
) {
    for &b in bytes {
        let id = if byte_encode {
            let piece = byte_to_gpt2_piece(b, &config.byte_to_gpt2);
            config.lookup(&piece)
        } else {
            config.lookup(&byte_hex_token(b))
        };
        if let Some(id) = id {
            out.push(id);
        }
    }
}

fn add_bigram(
    left: usize,
    right: usize,
    word: &str,
    symbols: &[Symbol],
    merge_ranks: &HashMap<(String, String), usize>,
    heap: &mut BinaryHeap<Bigram>,
) {
    let l = &symbols[left];
    let r = &symbols[right];
    if l.len == 0 || r.len == 0 {
        return;
    }
    let left_piece = &word[l.start..l.start + l.len];
    let right_piece = &word[r.start..r.start + r.len];
    let Some(&rank) = merge_ranks.get(&(left_piece.to_string(), right_piece.to_string())) else {
        return;
    };
    heap.push(Bigram {
        left,
        right,
        rank: rank as isize,
        size: l.len + r.len,
    });
}

fn utf8_char_len(b: u8) -> usize {
    if b < 0x80 {
        1
    } else if b < 0xE0 {
        2
    } else if b < 0xF0 {
        3
    } else {
        4
    }
}
