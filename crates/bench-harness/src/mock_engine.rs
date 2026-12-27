//! Deterministic greedy decoder used until the GGUF inference path lands.

/// One greedy decode step from `state`, prompt `prompt`, and `seed`.
pub fn greedy_step(state: u64, prompt: &str, seed: u64) -> (u32, u64, f32) {
    let mut h = hash_mix(seed, prompt.as_bytes());
    h = hash_mix(h, &state.to_le_bytes());
    let token = (h & 0xffff) as u32;
    let logit = ((h >> 16) & 0xffff) as f32 / 65_535.0;
    (token, h.wrapping_add(1), logit)
}

/// Greedy token sequence for `prompt` with fixed `seed`.
pub fn greedy_tokens(prompt: &str, seed: u64, count: usize) -> Vec<u32> {
    let mut state = seed;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let (tok, next, _) = greedy_step(state, prompt, seed);
        out.push(tok);
        state = next;
    }
    out
}

/// Simulate prefill and decode work for timing (same CPU cost as parity checks).
pub fn simulate_prefill_decode(
    prompt: &str,
    seed: u64,
    prefill_tokens: usize,
    decode_tokens: usize,
) -> (Vec<u32>, Vec<u32>) {
    let prefill = greedy_tokens(prompt, seed, prefill_tokens);
    let decode_prompt = format!(
        "{prompt}:{}",
        prefill.iter().map(|t| t.to_string()).collect::<String>()
    );
    let decode = greedy_tokens(&decode_prompt, seed.wrapping_add(1), decode_tokens);
    (prefill, decode)
}

fn hash_mix(mut acc: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        acc ^= b as u64;
        acc = acc.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_is_deterministic() {
        let a = greedy_tokens("hello", 42, 8);
        let b = greedy_tokens("hello", 42, 8);
        assert_eq!(a, b);
    }

    #[test]
    fn greedy_changes_with_seed() {
        let a = greedy_tokens("hello", 1, 4);
        let b = greedy_tokens("hello", 2, 4);
        assert_ne!(a, b);
    }
}
