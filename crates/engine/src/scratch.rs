use kernels::blocks::{BlockQ8_0, BlockQ8_K, QK8_0, QK_K};

use crate::config::ModelConfig;

/// Preallocated activations; decode must not allocate on the heap.
pub struct ScratchBuffers {
    pub x: Vec<f32>,
    pub xb: Vec<f32>,
    pub xb2: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub attn: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub logits: Vec<f32>,
    pub attn_scores: Vec<f32>,
    pub kv_k: Vec<f32>,
    pub kv_v: Vec<f32>,
    pub norm_weight: Vec<f32>,
    pub q_head: Vec<f32>,
    pub k_head: Vec<f32>,
    pub x_q8: Vec<BlockQ8_0>,
    pub x_q8_k: Vec<BlockQ8_K>,
}

impl ScratchBuffers {
    pub fn new(config: &ModelConfig) -> Self {
        let d = config.embedding_length;
        let hd = config.head_dim;
        let q_dim = config.head_count * hd;
        let kv_dim = config.head_count_kv * hd;
        let v_dim = config.head_count_kv * config.value_head_dim;
        let ffn = config.feed_forward_length;
        let max_seq = config.context_length;
        Self {
            x: vec![0.0; d],
            xb: vec![0.0; d],
            xb2: vec![0.0; d],
            q: vec![0.0; q_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; v_dim],
            attn: vec![0.0; q_dim],
            gate: vec![0.0; ffn],
            up: vec![0.0; ffn],
            logits: vec![0.0; config.vocab_size],
            attn_scores: vec![0.0; max_seq],
            kv_k: vec![0.0; max_seq * kv_dim],
            kv_v: vec![0.0; max_seq * v_dim],
            norm_weight: vec![0.0; d],
            q_head: vec![0.0; hd],
            k_head: vec![0.0; hd],
            x_q8: vec![
                BlockQ8_0 {
                    d: 0,
                    qs: [0; QK8_0]
                };
                (d.max(config.vocab_size).max(ffn) / QK8_0).max(1)
            ],
            x_q8_k: vec![
                BlockQ8_K {
                    d: 0.0,
                    qs: [0; QK_K],
                    bsums: [0; QK_K / 16],
                };
                (d.max(config.vocab_size).max(ffn) / QK_K).max(1)
            ],
        }
    }
}
