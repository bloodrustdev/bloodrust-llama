//! Qwen2 pretokenizer matching llama.cpp `LLAMA_VOCAB_PRE_TYPE_QWEN2` (includes `\s+(?!\S)`).

use fancy_regex::Regex;
use std::sync::LazyLock;

static QWEN2_SPLIT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    )
    .expect("qwen2 pretokenizer regex")
});

/// Split `text` into pretoken strings (same rules as llama.cpp Qwen2).
pub fn split_qwen2(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for m in QWEN2_SPLIT.find_iter(text) {
        let Ok(m) = m else { continue };
        let piece = m.as_str();
        if !piece.is_empty() {
            out.push(piece.to_string());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen2_whitespace_splits() {
        assert_eq!(
            split_qwen2("  leading spaces"),
            vec![" ", " leading", " spaces"]
        );
        assert_eq!(
            split_qwen2("   leading spaces"),
            vec!["  ", " leading", " spaces"]
        );
        assert_eq!(split_qwen2("a  b"), vec!["a", " ", " b"]);
    }

    #[test]
    fn qwen2_capital_of_france() {
        assert_eq!(
            split_qwen2("The capital of France is"),
            vec![
                "The".to_string(),
                " capital".to_string(),
                " of".to_string(),
                " France".to_string(),
                " is".to_string(),
            ]
        );
    }
}
