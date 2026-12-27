use kernels::transform::softmax_inplace;

#[derive(Clone, Debug)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            seed: 0,
        }
    }
}

pub struct Sampler {
    cfg: SamplerConfig,
    rng: Pcg64,
    scratch: Vec<f32>,
}

impl Sampler {
    pub fn new(cfg: SamplerConfig, vocab_size: usize) -> Self {
        let rng = Pcg64::new(cfg.seed);
        Self {
            cfg,
            rng,
            scratch: vec![0.0; vocab_size],
        }
    }

    pub fn sample(&mut self, logits: &[f32], history: &[u32]) -> u32 {
        if logits.is_empty() {
            return 0;
        }
        if logits.len() > self.scratch.len() {
            self.scratch.resize(logits.len(), 0.0);
        }
        let probs = &mut self.scratch[..logits.len()];
        probs.copy_from_slice(logits);

        apply_repetition_penalty(probs, history, self.cfg.repeat_penalty);

        if self.cfg.temperature <= 0.0 {
            return argmax(probs);
        }

        let inv_t = 1.0 / self.cfg.temperature;
        for p in probs.iter_mut() {
            *p *= inv_t;
        }

        if self.cfg.top_k > 0 && self.cfg.top_k < probs.len() {
            top_k_filter(probs, self.cfg.top_k);
        }

        softmax_inplace(probs);

        if self.cfg.min_p > 0.0 {
            min_p_filter(probs, self.cfg.min_p);
            renorm(probs);
        }

        if self.cfg.top_p < 1.0 {
            let idx = nucleus_sample(probs, self.cfg.top_p, &mut self.rng);
            return idx as u32;
        }

        sample_multinomial(probs, &mut self.rng) as u32
    }
}

fn argmax(probs: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in probs.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best as u32
}

fn apply_repetition_penalty(logits: &mut [f32], history: &[u32], penalty: f32) {
    if penalty <= 1.0 || history.is_empty() {
        return;
    }
    for &tok in history {
        let i = tok as usize;
        if i < logits.len() {
            if logits[i] > 0.0 {
                logits[i] /= penalty;
            } else {
                logits[i] *= penalty;
            }
        }
    }
}

fn top_k_filter(probs: &mut [f32], k: usize) {
    let mut idxs: Vec<usize> = (0..probs.len()).collect();
    idxs.sort_by(|&a, &b| {
        probs[b]
            .partial_cmp(&probs[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let cutoff = probs[idxs[k.saturating_sub(1)]];
    for v in probs.iter_mut() {
        if *v < cutoff {
            *v = f32::NEG_INFINITY;
        }
    }
}

fn min_p_filter(probs: &mut [f32], min_p: f32) {
    let max_p = probs.iter().copied().fold(0.0_f32, f32::max);
    let thresh = min_p * max_p;
    for v in probs.iter_mut() {
        if *v < thresh {
            *v = 0.0;
        }
    }
}

fn renorm(probs: &mut [f32]) {
    let sum: f32 = probs.iter().sum();
    if sum > 0.0 {
        for v in probs.iter_mut() {
            *v /= sum;
        }
    }
}

fn nucleus_sample(probs: &[f32], top_p: f32, rng: &mut Pcg64) -> usize {
    let mut idxs: Vec<usize> = (0..probs.len()).collect();
    idxs.sort_by(|&a, &b| {
        probs[b]
            .partial_cmp(&probs[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut cum = 0.0_f32;
    let mut cut = idxs.len();
    for (i, &idx) in idxs.iter().enumerate() {
        cum += probs[idx];
        if cum >= top_p {
            cut = i + 1;
            break;
        }
    }
    let candidates = &idxs[..cut];
    let sub: Vec<f32> = candidates.iter().map(|&i| probs[i]).collect();
    let pick = sample_multinomial(&sub, rng);
    candidates[pick]
}

fn sample_multinomial(probs: &[f32], rng: &mut Pcg64) -> usize {
    let r: f32 = rng.next_f32();
    let mut cum = 0.0_f32;
    for (i, &p) in probs.iter().enumerate() {
        cum += p;
        if r <= cum {
            return i;
        }
    }
    probs.len().saturating_sub(1)
}

/// Deterministic PCG64 generator (seeded).
struct Pcg64 {
    state: u64,
    inc: u64,
}

impl Pcg64 {
    fn new(seed: u64) -> Self {
        let mut rng = Self {
            state: 0,
            inc: (seed << 1) | 1,
        };
        let _ = rng.next_u64();
        rng.state = rng.state.wrapping_add(seed);
        let _ = rng.next_u64();
        rng
    }

    fn next_u64(&mut self) -> u64 {
        let old = self.state;
        self.state = old.wrapping_mul(6364136223846793005).wrapping_add(self.inc);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        let rot = (old >> 59) as u32;
        let shift = rot >> 4;
        u64::from(xorshifted).rotate_right(shift)
    }

    fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32
    }
}
