use kernels::kv_cache::KvCache;
use kernels::transform::{grouped_query_attention_step, rmsnorm, rope_inplace, swiglu_inplace};

use crate::config::ModelConfig;
use crate::error::{EngineError, Result};
use crate::matvec::{embed_row, matvec_parallel};
use crate::scratch::ScratchBuffers;
use crate::thread_pool::MatvecThreadPool;
use crate::weights::ModelWeights;

pub struct EngineOptions {
    pub threads: usize,
    pub fp16_kv: bool,
}

impl Default for EngineOptions {
    fn default() -> Self {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        Self {
            threads,
            fp16_kv: false,
        }
    }
}

pub struct InferenceEngine<'a> {
    pub config: ModelConfig,
    pub weights: ModelWeights<'a>,
    kv: KvCache,
    scratch: ScratchBuffers,
    threads: usize,
    pool: MatvecThreadPool,
}

impl<'a> InferenceEngine<'a> {
    pub fn new(config: ModelConfig, weights: ModelWeights<'a>, opts: EngineOptions) -> Self {
        let kv = KvCache::new(
            config.block_count as usize,
            config.head_count_kv,
            config.head_dim,
            config.context_length,
            opts.fp16_kv,
        );
        let threads = opts.threads.max(1);
        let scratch = ScratchBuffers::new(&config);
        let pool = MatvecThreadPool::new(threads);
        Self {
            config,
            weights,
            kv,
            scratch,
            threads,
            pool,
        }
    }

    pub fn reset_kv(&mut self) {
        let fp16 = self.kv.is_f16();
        self.kv = KvCache::new(
            self.config.block_count as usize,
            self.config.head_count_kv,
            self.config.head_dim,
            self.config.context_length,
            fp16,
        );
    }

    pub fn kv_len(&self) -> usize {
        self.kv.len()
    }

    pub fn forward_token(&mut self, token_id: u32, pos: usize) -> Result<&[f32]> {
        if pos >= self.config.context_length {
            return Err(EngineError::ContextExceeded {
                need: pos + 1,
                max: self.config.context_length,
            });
        }
        if self.kv.len() != pos {
            return Err(EngineError::InvalidConfig("kv position mismatch"));
        }

        embed_row(&self.weights.token_embd, token_id, &mut self.scratch.x);

        let threads = self.threads;
        let eps = self.config.rms_norm_eps;

        for layer_i in 0..self.weights.layers.len() {
            self.forward_layer(layer_i, pos, threads)?;
        }

        self.weights
            .output_norm
            .copy_norm_weights(&mut self.scratch.norm_weight);
        rmsnorm(
            &mut self.scratch.xb,
            &self.scratch.x,
            &self.scratch.norm_weight,
            eps,
        );

        matvec_parallel(
            &self.pool,
            &self.weights.output,
            &self.scratch.xb,
            &mut self.scratch.x_q8,
            &mut self.scratch.x_q8_k,
            &mut self.scratch.logits,
            threads,
        )?;

        self.kv.advance_token();
        Ok(&self.scratch.logits)
    }

    fn forward_layer(&mut self, layer_i: usize, pos: usize, threads: usize) -> Result<()> {
        let cfg = &self.config;
        let layer = self.weights.layers[layer_i];
        layer
            .attn_norm
            .copy_norm_weights(&mut self.scratch.norm_weight);
        rmsnorm(
            &mut self.scratch.xb,
            &self.scratch.x,
            &self.scratch.norm_weight,
            cfg.rms_norm_eps,
        );

        matvec_parallel(
            &self.pool,
            &layer.attn_q,
            &self.scratch.xb,
            &mut self.scratch.x_q8,
            &mut self.scratch.x_q8_k,
            &mut self.scratch.q,
            threads,
        )?;
        matvec_parallel(
            &self.pool,
            &layer.attn_k,
            &self.scratch.xb,
            &mut self.scratch.x_q8,
            &mut self.scratch.x_q8_k,
            &mut self.scratch.k,
            threads,
        )?;
        matvec_parallel(
            &self.pool,
            &layer.attn_v,
            &self.scratch.xb,
            &mut self.scratch.x_q8,
            &mut self.scratch.x_q8_k,
            &mut self.scratch.v,
            threads,
        )?;

        if cfg.qk_norm {
            if let Some(wq) = layer.attn_q_norm {
                apply_per_head_norm(
                    wq,
                    &mut self.scratch.q,
                    &mut self.scratch.q_head,
                    &mut self.scratch.k_head,
                    cfg.head_count,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                );
            }
            if let Some(wk) = layer.attn_k_norm {
                apply_per_head_norm(
                    wk,
                    &mut self.scratch.k,
                    &mut self.scratch.q_head,
                    &mut self.scratch.k_head,
                    cfg.head_count_kv,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                );
            }
        }

        rope_inplace(
            &mut self.scratch.q,
            &mut self.scratch.k,
            pos,
            cfg.head_dim,
            cfg.head_count,
            cfg.head_count_kv,
            cfg.rope_freq_base,
            cfg.neox_rope,
        );

        self.kv
            .write_layer_kv_f32(layer_i, &self.scratch.k, &self.scratch.v);

        let scale = 1.0 / (cfg.head_dim as f32).sqrt();
        let cache_pos = self.kv.len();
        let seq_len = cache_pos + 1;
        let attn_scratch = &mut self.scratch.attn_scores[..seq_len];

        let kv_dim = cfg.head_count_kv * cfg.head_dim;
        let v_dim = cfg.head_count_kv * cfg.value_head_dim;
        let prefix = cache_pos * kv_dim;
        let v_prefix = cache_pos * v_dim;
        if cache_pos > 0 {
            self.kv
                .layer_k_f32_scratch(layer_i, &mut self.scratch.kv_k[..prefix]);
            self.kv
                .layer_v_f32_scratch(layer_i, &mut self.scratch.kv_v[..v_prefix]);
        }
        self.scratch.kv_k[prefix..prefix + kv_dim].copy_from_slice(&self.scratch.k);
        self.scratch.kv_v[v_prefix..v_prefix + v_dim].copy_from_slice(&self.scratch.v);
        debug_assert_eq!(cfg.value_head_dim, cfg.head_dim);
        grouped_query_attention_step(
            &mut self.scratch.attn,
            &self.scratch.q,
            &self.scratch.kv_k[..seq_len * kv_dim],
            &self.scratch.kv_v[..seq_len * v_dim],
            cache_pos,
            cfg.head_count,
            cfg.head_count_kv,
            cfg.head_dim,
            scale,
            attn_scratch,
        );

        matvec_parallel(
            &self.pool,
            &layer.attn_output,
            &self.scratch.attn,
            &mut self.scratch.x_q8,
            &mut self.scratch.x_q8_k,
            &mut self.scratch.xb2,
            threads,
        )?;
        for i in 0..cfg.embedding_length {
            self.scratch.x[i] += self.scratch.xb2[i];
        }

        layer
            .ffn_norm
            .copy_norm_weights(&mut self.scratch.norm_weight);
        rmsnorm(
            &mut self.scratch.xb,
            &self.scratch.x,
            &self.scratch.norm_weight,
            cfg.rms_norm_eps,
        );

        matvec_parallel(
            &self.pool,
            &layer.ffn_gate,
            &self.scratch.xb,
            &mut self.scratch.x_q8,
            &mut self.scratch.x_q8_k,
            &mut self.scratch.gate,
            threads,
        )?;
        matvec_parallel(
            &self.pool,
            &layer.ffn_up,
            &self.scratch.xb,
            &mut self.scratch.x_q8,
            &mut self.scratch.x_q8_k,
            &mut self.scratch.up,
            threads,
        )?;
        swiglu_inplace(&mut self.scratch.gate, &self.scratch.up);
        matvec_parallel(
            &self.pool,
            &layer.ffn_down,
            &self.scratch.gate,
            &mut self.scratch.x_q8,
            &mut self.scratch.x_q8_k,
            &mut self.scratch.xb2,
            threads,
        )?;
        for i in 0..cfg.embedding_length {
            self.scratch.x[i] += self.scratch.xb2[i];
        }
        Ok(())
    }
}

fn apply_per_head_norm(
    weight: crate::weights::WeightMatrix<'_>,
    buf: &mut [f32],
    norm_scratch: &mut [f32],
    out_scratch: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    eps: f32,
) {
    for h in 0..n_heads {
        let head = &mut buf[h * head_dim..(h + 1) * head_dim];
        weight.copy_norm_weights(norm_scratch);
        rmsnorm(out_scratch, head, norm_scratch, eps);
        head.copy_from_slice(out_scratch);
    }
}
