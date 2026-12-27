//! GPT-2 byte-level BPE unicode mapping (bytes_to_unicode).

use std::collections::HashMap;

/// SentencePiece-style space marker used in GGUF vocab strings.
pub const ESCAPE_SPACE: char = '\u{2581}';

/// Build GPT-2 `bytes_to_unicode` maps used for byte-level BPE.
pub fn gpt2_byte_maps() -> (HashMap<u8, char>, HashMap<char, u8>) {
    let mut byte_values: Vec<u32> = (b'!'..=b'~').map(u32::from).collect();
    byte_values.extend(0xA1_u32..=0xAC);
    byte_values.extend(0xAE_u32..=0xFF);
    let mut codepoints = byte_values.clone();
    let mut next = 0_u32;
    for b in 0_u32..256 {
        if !byte_values.contains(&b) {
            byte_values.push(b);
            codepoints.push(256 + next);
            next += 1;
        }
    }
    let mut byte_to_char = HashMap::with_capacity(256);
    let mut char_to_byte = HashMap::with_capacity(256);
    for (&b, &cp) in byte_values.iter().zip(codepoints.iter()) {
        let ch = char::from_u32(cp).expect("valid unicode codepoint");
        byte_to_char.insert(b as u8, ch);
        char_to_byte.insert(ch, b as u8);
    }
    (byte_to_char, char_to_byte)
}

/// Map a raw byte to the single-character GPT-2 vocab piece used for byte tokens.
pub fn byte_to_gpt2_piece(byte: u8, byte_to_char: &HashMap<u8, char>) -> String {
    byte_to_char
        .get(&byte)
        .map(|c| c.to_string())
        .unwrap_or_else(|| format!("<0x{byte:02X}>"))
}

/// Decode a GPT-2 BPE piece back into raw bytes (inverse of byte encoding).
pub fn decode_gpt2_bytes(text: &str, char_to_byte: &HashMap<char, u8>) -> Vec<u8> {
    let mut out = Vec::new();
    for ch in text.chars() {
        if let Some(b) = char_to_byte.get(&ch) {
            out.push(*b);
        } else {
            let mut buf = [0_u8; 4];
            let encoded = ch.encode_utf8(&mut buf);
            out.extend_from_slice(encoded.as_bytes());
        }
    }
    out
}

/// Format `<0xXX>` for SentencePiece byte fallback lookup.
pub fn byte_hex_token(byte: u8) -> String {
    format!("<0x{byte:02X}>")
}

/// Parse `<0xXX>` token text; returns `None` when the format does not match.
pub fn parse_byte_hex_token(text: &str) -> Option<u8> {
    if text.len() != 6 || !text.starts_with("<0x") || !text.ends_with('>') {
        return None;
    }
    u8::from_str_radix(&text[3..5], 16).ok()
}

/// Replace ASCII spaces with the SentencePiece underline marker.
pub fn escape_whitespace(text: &mut String) {
    *text = text.replace(' ', &ESCAPE_SPACE.to_string());
}

/// Replace underline markers with ASCII spaces.
pub fn unescape_whitespace(text: &mut String) {
    *text = text.replace(ESCAPE_SPACE, " ");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpt2_roundtrip_all_bytes() {
        let (b2c, c2b) = gpt2_byte_maps();
        for b in 0_u8..=255 {
            let piece = byte_to_gpt2_piece(b, &b2c);
            let decoded = decode_gpt2_bytes(&piece, &c2b);
            assert_eq!(decoded, vec![b]);
        }
    }

    #[test]
    fn hex_byte_token_parse() {
        assert_eq!(parse_byte_hex_token("<0x0A>"), Some(10));
        assert_eq!(parse_byte_hex_token("nope"), None);
    }
}
