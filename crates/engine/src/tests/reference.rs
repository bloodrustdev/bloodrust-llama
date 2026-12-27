//! Naive f32 reference forward (oracle for unit tests).

use gguf::GgufFileView;
use kernels::transform::{grouped_query_attention_step, rmsnorm, rope_inplace, swiglu_inplace};

use kernels::blocks::{BlockQ8_0, BlockQ8_K, QK8_0, QK_K};

use crate::config::ModelConfig;
use crate::matvec::matvec_parallel;
use crate::thread_pool::MatvecThreadPool;
use crate::weights::ModelWeights;

pub fn forward_reference(
    view: &GgufFileView<'_>,
    config: &ModelConfig,
    token: u32,
    pos: usize,
) -> Vec<f32> {
    let weights = ModelWeights::load_view(view, config).unwrap();
    let mut x = vec![0.0_f32; config.embedding_length];
    weights.token_embd.row_to_f32(token as usize, &mut x);
    let mut xb = vec![0.0_f32; config.embedding_length];
    let mut xb2 = vec![0.0_f32; config.embedding_length];
    let mut q = vec![0.0_f32; config.head_count * config.head_dim];
    let mut k = vec![0.0_f32; config.head_count_kv * config.head_dim];
    let mut v = vec![0.0_f32; config.head_count_kv * config.head_dim];
    let mut attn = vec![0.0_f32; config.head_count * config.head_dim];
    let mut gate = vec![0.0_f32; config.feed_forward_length];
    let mut up = vec![0.0_f32; config.feed_forward_length];
    let mut norm_w = vec![0.0_f32; config.embedding_length];
    let mut kcache = vec![0.0_f32; (pos + 1) * config.head_count_kv * config.head_dim];
    let mut vcache = vec![0.0_f32; (pos + 1) * config.head_count_kv * config.head_dim];
    let mut scores = vec![0.0_f32; pos + 1];
    let pool = MatvecThreadPool::new(1);
    let mut x_q8 = vec![
        BlockQ8_0 {
            d: 0,
            qs: [0; QK8_0]
        };
        (config.embedding_length.max(config.vocab_size) / QK8_0).max(1)
    ];
    let mut x_q8_k = vec![
        BlockQ8_K {
            d: 0.0,
            qs: [0; QK_K],
            bsums: [0; QK_K / 16],
        };
        (config.embedding_length.max(config.vocab_size) / QK_K).max(1)
    ];

    for layer in &weights.layers {
        layer.attn_norm.copy_norm_weights(&mut norm_w);
        rmsnorm(&mut xb, &x, &norm_w, config.rms_norm_eps);
        matvec_parallel(&pool, &layer.attn_q, &xb, &mut x_q8, &mut x_q8_k, &mut q, 1).unwrap();
        matvec_parallel(&pool, &layer.attn_k, &xb, &mut x_q8, &mut x_q8_k, &mut k, 1).unwrap();
        matvec_parallel(&pool, &layer.attn_v, &xb, &mut x_q8, &mut x_q8_k, &mut v, 1).unwrap();
        if config.qk_norm {
            if let Some(ref wq) = layer.attn_q_norm {
                apply_qk_norm(
                    wq,
                    &mut q,
                    config.head_count,
                    config.head_dim,
                    config.rms_norm_eps,
                );
            }
            if let Some(ref wk) = layer.attn_k_norm {
                apply_qk_norm(
                    wk,
                    &mut k,
                    config.head_count_kv,
                    config.head_dim,
                    config.rms_norm_eps,
                );
            }
        }
        rope_inplace(
            &mut q,
            &mut k,
            pos,
            config.head_dim,
            config.head_count,
            config.head_count_kv,
            config.rope_freq_base,
            config.neox_rope,
        );
        let kv_dim = config.head_count_kv * config.head_dim;
        kcache[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&k);
        vcache[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&v);
        let scale = 1.0 / (config.head_dim as f32).sqrt();
        grouped_query_attention_step(
            &mut attn,
            &q,
            &kcache[..(pos + 1) * kv_dim],
            &vcache[..(pos + 1) * kv_dim],
            pos,
            config.head_count,
            config.head_count_kv,
            config.head_dim,
            scale,
            &mut scores,
        );
        matvec_parallel(
            &pool,
            &layer.attn_output,
            &attn,
            &mut x_q8,
            &mut x_q8_k,
            &mut xb2,
            1,
        )
        .unwrap();
        for i in 0..config.embedding_length {
            x[i] += xb2[i];
        }
        layer.ffn_norm.copy_norm_weights(&mut norm_w);
        rmsnorm(&mut xb, &x, &norm_w, config.rms_norm_eps);
        matvec_parallel(
            &pool,
            &layer.ffn_gate,
            &xb,
            &mut x_q8,
            &mut x_q8_k,
            &mut gate,
            1,
        )
        .unwrap();
        matvec_parallel(
            &pool,
            &layer.ffn_up,
            &xb,
            &mut x_q8,
            &mut x_q8_k,
            &mut up,
            1,
        )
        .unwrap();
        swiglu_inplace(&mut gate, &up);
        matvec_parallel(
            &pool,
            &layer.ffn_down,
            &gate,
            &mut x_q8,
            &mut x_q8_k,
            &mut xb2,
            1,
        )
        .unwrap();
        for i in 0..config.embedding_length {
            x[i] += xb2[i];
        }
    }

    weights.output_norm.copy_norm_weights(&mut norm_w);
    rmsnorm(&mut xb, &x, &norm_w, config.rms_norm_eps);
    let mut logits = vec![0.0_f32; config.vocab_size];
    matvec_parallel(
        &pool,
        &weights.output,
        &xb,
        &mut x_q8,
        &mut x_q8_k,
        &mut logits,
        1,
    )
    .unwrap();
    logits
}

fn apply_qk_norm(
    w: &crate::WeightMatrix<'_>,
    buf: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    eps: f32,
) {
    let mut norm_w = vec![0.0_f32; w.ncols];
    let mut tmp = vec![0.0_f32; head_dim];
    w.copy_norm_weights(&mut norm_w);
    for h in 0..n_heads {
        let head = &mut buf[h * head_dim..(h + 1) * head_dim];
        rmsnorm(&mut tmp, head, &norm_w, eps);
        head.copy_from_slice(&tmp);
    }
}
