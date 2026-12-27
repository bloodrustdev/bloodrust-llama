use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use crate::byte_encoding::{escape_whitespace, ESCAPE_SPACE};
use crate::error::{Result, TokenizerError};
use crate::vocab::TokenizerConfig;

struct Symbol {
    start: usize,
    len: usize,
    prev: isize,
    next: isize,
}

struct Bigram {
    left: usize,
    right: usize,
    score: f32,
    size: usize,
}

impl Eq for Bigram {}

impl PartialEq for Bigram {
    fn eq(&self, other: &Self) -> bool {
        self.score == other.score && self.left == other.left
    }
}

impl Ord for Bigram {
    fn cmp(&self, other: &Self) -> Ordering {
        match other
            .score
            .partial_cmp(&self.score)
            .unwrap_or(Ordering::Equal)
        {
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

/// SentencePiece-style encoding (Llama 2 / `tokenizer.ggml.model = llama`).
pub fn encode_spm(
    config: &TokenizerConfig,
    text: &str,
    add_space_prefix: bool,
) -> Result<Vec<u32>> {
    use crate::vocab::MetaspacePrependScheme;

    if text.is_empty() {
        return Ok(Vec::new());
    }
    let mut buffer = text.to_string();
    escape_whitespace(&mut buffer);
    if add_space_prefix {
        let prepend = match config.metaspace_prepend {
            MetaspacePrependScheme::Never => true,
            MetaspacePrependScheme::First => !buffer.starts_with(ESCAPE_SPACE),
            MetaspacePrependScheme::Always => !buffer.starts_with(ESCAPE_SPACE),
        };
        if prepend {
            buffer.insert(0, ESCAPE_SPACE);
        }
    }
    let buffer = buffer;

    let mut symbols = Vec::new();
    for (index, (offset, ch)) in buffer.char_indices().enumerate() {
        let len = ch.len_utf8();
        let prev = index as isize - 1;
        let next = if offset + len >= buffer.len() {
            -1
        } else {
            (index + 1) as isize
        };
        symbols.push(Symbol {
            start: offset,
            len,
            prev,
            next,
        });
    }

    let mut rev_merge: HashMap<String, (usize, usize)> = HashMap::new();
    let mut heap = BinaryHeap::new();

    let try_add = |left: isize,
                   right: isize,
                   symbols: &[Symbol],
                   buffer: &str,
                   config: &TokenizerConfig,
                   heap: &mut BinaryHeap<Bigram>,
                   rev_merge: &mut HashMap<String, (usize, usize)>| {
        if left < 0 || right < 0 {
            return;
        }
        let left = left as usize;
        let right = right as usize;
        let l = &symbols[left];
        let r = &symbols[right];
        if l.len == 0 || r.len == 0 {
            return;
        }
        let piece = &buffer[l.start..l.start + l.len + r.len];
        let Some(id) = config.lookup(piece) else {
            return;
        };
        let score = config.tokens[id as usize].score;
        heap.push(Bigram {
            left,
            right,
            score,
            size: l.len + r.len,
        });
        rev_merge.insert(piece.to_string(), (left, right));
    };

    if symbols.len() > 1 {
        for i in 1..symbols.len() {
            try_add(
                (i - 1) as isize,
                i as isize,
                &symbols,
                &buffer,
                config,
                &mut heap,
                &mut rev_merge,
            );
        }
    }

    while let Some(bigram) = heap.pop() {
        let left = bigram.left;
        let right = bigram.right;
        let (l_start, l_len, r_len) = {
            let l = &symbols[left];
            let r = &symbols[right];
            if l.len == 0 || r.len == 0 || l.len + r.len != bigram.size {
                continue;
            }
            (l.start, l.len, r.len)
        };
        symbols[left].len = l_len + r_len;
        symbols[right].len = 0;
        let right_next = symbols[right].next;
        symbols[left].next = right_next;
        if right_next >= 0 {
            symbols[right_next as usize].prev = left as isize;
        }
        let left_prev = symbols[left].prev;
        try_add(
            left_prev,
            left as isize,
            &symbols,
            &buffer,
            config,
            &mut heap,
            &mut rev_merge,
        );
        try_add(
            left as isize,
            right_next,
            &symbols,
            &buffer,
            config,
            &mut heap,
            &mut rev_merge,
        );
        let _ = l_start;
    }

    let mut out = Vec::new();
    let mut i: isize = if symbols.is_empty() { -1 } else { 0 };
    while i >= 0 {
        let sym = &symbols[i as usize];
        resegment(
            config,
            &buffer[sym.start..sym.start + sym.len],
            &rev_merge,
            &symbols,
            &buffer,
            &mut out,
        )?;
        i = sym.next;
    }
    Ok(out)
}

fn resegment(
    config: &TokenizerConfig,
    text: &str,
    rev_merge: &HashMap<String, (usize, usize)>,
    symbols: &[Symbol],
    buffer: &str,
    out: &mut Vec<u32>,
) -> Result<()> {
    let mut stack = vec![text];
    while let Some(cur) = stack.pop() {
        if let Some(id) = config.lookup(cur) {
            out.push(id);
            continue;
        }
        if let Some(&(left_idx, right_idx)) = rev_merge.get(cur) {
            let l = &symbols[left_idx];
            let r = &symbols[right_idx];
            stack.push(&buffer[r.start..r.start + r.len]);
            stack.push(&buffer[l.start..l.start + l.len]);
            continue;
        }
        for &b in cur.as_bytes() {
            let id = config
                .byte_to_token(b)
                .ok_or(TokenizerError::Metadata("missing byte fallback token"))?;
            out.push(id);
        }
    }
    Ok(())
}
