use kernels::kv_cache::KvCache;
use kernels::transform::{
    add_inplace, grouped_query_attention_step, grouped_query_attention_step_kv_f16, rmsnorm,
    rope_inplace, swiglu_inplace,
};

use crate::config::ModelConfig;
use crate::error::{EngineError, Result};
use crate::matvec::{embed_row, matvec_fused_parallel, matvec_parallel};
use crate::scratch::ScratchBuffers;
use crate::thread_pool::MatvecThreadPool;
use crate::weights::{ModelWeights, WeightMatrix};

pub struct EngineOptions {
    pub threads: usize,
    pub fp16_kv: bool,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            threads: crate::generate::default_engine_options(None, false).threads,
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
    #[cfg(target_os = "macos")]
    metal: Option<crate::metal::Metal>,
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
            #[cfg(target_os = "macos")]
            metal: None,
        }
    }

    pub fn enable_metal(&mut self) -> Result<()> {
        #[cfg(target_os = "macos")]
        {
            if self.kv.is_f16() {
                return Err(EngineError::InvalidConfig("Metal requires f32 KV"));
            }
            let mut metal = crate::metal::Metal::new()?;
            for layer in &self.weights.layers {
                for weight in [
                    &layer.attn_q,
                    &layer.attn_k,
                    &layer.attn_v,
                    &layer.attn_output,
                ] {
                    metal.prepare(weight)?;
                }
                if let Some(router) = layer.router {
                    metal.prepare(&router)?;
                    for i in 0..self.config.expert_count {
                        for weight in [&layer.ffn_gate, &layer.ffn_up, &layer.ffn_down] {
                            metal.prepare(&weight.expert(i, self.config.expert_count)?)?;
                        }
                    }
                } else {
                    for weight in [&layer.ffn_gate, &layer.ffn_up, &layer.ffn_down] {
                        metal.prepare(weight)?;
                    }
                }
            }
            metal.prepare(&self.weights.output)?;
            self.metal = Some(metal);
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(EngineError::InvalidConfig("Metal requires macOS"))
        }
    }

    pub fn metal_allocated_bytes(&self) -> Option<usize> {
        #[cfg(target_os = "macos")]
        {
            self.metal.as_ref().map(|metal| metal.allocated_bytes())
        }
        #[cfg(not(target_os = "macos"))]
        {
            None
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

        #[cfg(target_os = "macos")]
        if self.metal.is_some() {
            return self.forward_token_metal(token_id, pos);
        }

        if matches!(self.config.arch, crate::Architecture::Qwen3Moe) {
            return Err(EngineError::InvalidConfig("Qwen3 MoE requires Metal"));
        }
        embed_row(&self.weights.token_embd, token_id, &mut self.scratch.x);

        let threads = self.threads;
        let eps = self.config.rms_norm_eps;

        for layer_i in 0..self.weights.layers.len() {
            self.forward_layer(layer_i, pos, threads)?;
        }

        copy_or_borrow_norm(self.weights.output_norm, &mut self.scratch.norm_weight);
        rmsnorm(
            &mut self.scratch.xb,
            &self.scratch.x,
            norm_weights(self.weights.output_norm, &self.scratch.norm_weight),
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
        copy_or_borrow_norm(layer.attn_norm, &mut self.scratch.norm_weight);
        rmsnorm(
            &mut self.scratch.xb,
            &self.scratch.x,
            norm_weights(layer.attn_norm, &self.scratch.norm_weight),
            cfg.rms_norm_eps,
        );

        matvec_fused_parallel(
            &self.pool,
            &[&layer.attn_q, &layer.attn_k, &layer.attn_v],
            &self.scratch.xb,
            &mut self.scratch.x_q8,
            &mut self.scratch.x_q8_k,
            &mut [
                &mut self.scratch.q,
                &mut self.scratch.k,
                &mut self.scratch.v,
            ],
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

        debug_assert_eq!(cfg.value_head_dim, cfg.head_dim);
        if self.kv.is_f16() {
            grouped_query_attention_step_kv_f16(
                &mut self.scratch.attn,
                &self.scratch.q,
                self.kv.layer_k_f16_npos(layer_i, seq_len),
                self.kv.layer_v_f16_npos(layer_i, seq_len),
                cache_pos,
                cfg.head_count,
                cfg.head_count_kv,
                cfg.head_dim,
                scale,
                attn_scratch,
            );
        } else {
            grouped_query_attention_step(
                &mut self.scratch.attn,
                &self.scratch.q,
                self.kv.layer_k_f32_npos(layer_i, seq_len),
                self.kv.layer_v_f32_npos(layer_i, seq_len),
                cache_pos,
                cfg.head_count,
                cfg.head_count_kv,
                cfg.head_dim,
                scale,
                attn_scratch,
            );
        }

        matvec_parallel(
            &self.pool,
            &layer.attn_output,
            &self.scratch.attn,
            &mut self.scratch.x_q8,
            &mut self.scratch.x_q8_k,
            &mut self.scratch.xb2,
            threads,
        )?;
        add_inplace(&mut self.scratch.x, &self.scratch.xb2);

        copy_or_borrow_norm(layer.ffn_norm, &mut self.scratch.norm_weight);
        rmsnorm(
            &mut self.scratch.xb,
            &self.scratch.x,
            norm_weights(layer.ffn_norm, &self.scratch.norm_weight),
            cfg.rms_norm_eps,
        );

        matvec_fused_parallel(
            &self.pool,
            &[&layer.ffn_gate, &layer.ffn_up],
            &self.scratch.xb,
            &mut self.scratch.x_q8,
            &mut self.scratch.x_q8_k,
            &mut [&mut self.scratch.gate, &mut self.scratch.up],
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
        add_inplace(&mut self.scratch.x, &self.scratch.xb2);
        Ok(())
    }
    #[cfg(target_os = "macos")]
    fn forward_token_metal(&mut self, token_id: u32, pos: usize) -> Result<&[f32]> {
        let metal = self.metal.as_mut().expect("Metal enabled");
        let cfg = &self.config;
        let s = &mut self.scratch;
        embed_row(&self.weights.token_embd, token_id, &mut s.x);
        for (i, layer) in self.weights.layers.iter().enumerate() {
            copy_or_borrow_norm(layer.attn_norm, &mut s.norm_weight);
            metal.rmsnorm(
                &mut s.xb,
                &s.x,
                norm_weights(layer.attn_norm, &s.norm_weight),
                cfg.rms_norm_eps,
            )?;
            metal.matvec(&layer.attn_q, &s.xb, &mut s.q)?;
            metal.matvec(&layer.attn_k, &s.xb, &mut s.k)?;
            metal.matvec(&layer.attn_v, &s.xb, &mut s.v)?;
            if cfg.qk_norm {
                for (weight, buf) in [(layer.attn_q_norm, &mut s.q), (layer.attn_k_norm, &mut s.k)]
                {
                    if let Some(weight) = weight {
                        weight.copy_norm_weights(&mut s.q_head);
                        let input = buf.clone();
                        metal.rmsnorm_heads(
                            buf,
                            &input,
                            &s.q_head,
                            cfg.rms_norm_eps,
                            cfg.head_dim,
                        )?;
                    }
                }
            }
            metal.rope(
                &mut s.q,
                &mut s.k,
                pos,
                cfg.head_dim,
                cfg.head_count,
                cfg.head_count_kv,
                cfg.rope_freq_base,
                cfg.neox_rope,
            )?;
            self.kv.write_layer_kv_f32(i, &s.k, &s.v);
            metal.attention(
                &mut s.attn,
                &s.q,
                self.kv.layer_k_f32_npos(i, pos + 1),
                self.kv.layer_v_f32_npos(i, pos + 1),
                pos + 1,
                cfg.head_count,
                cfg.head_count_kv,
                cfg.head_dim,
                1.0 / (cfg.head_dim as f32).sqrt(),
            )?;
            metal.matvec(&layer.attn_output, &s.attn, &mut s.xb2)?;
            metal.add(&mut s.x, &s.xb2)?;
            copy_or_borrow_norm(layer.ffn_norm, &mut s.norm_weight);
            metal.rmsnorm(
                &mut s.xb,
                &s.x,
                norm_weights(layer.ffn_norm, &s.norm_weight),
                cfg.rms_norm_eps,
            )?;
            if let Some(router) = layer.router {
                let mut logits = vec![0.; cfg.expert_count];
                let mut weights = vec![0.; cfg.expert_count];
                metal.matvec(&router, &s.xb, &mut logits)?;
                metal.route(&logits, &mut weights, cfg.expert_used_count)?;
                let mut indices: Vec<usize> = (0..cfg.expert_count).collect();
                indices.sort_by(|&a, &b| {
                    weights[b]
                        .partial_cmp(&weights[a])
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(a.cmp(&b))
                });
                let mut sum = vec![0.; cfg.embedding_length];
                for &expert in &indices[..cfg.expert_used_count] {
                    metal.matvec(
                        &layer.ffn_gate.expert(expert, cfg.expert_count)?,
                        &s.xb,
                        &mut s.gate,
                    )?;
                    metal.matvec(
                        &layer.ffn_up.expert(expert, cfg.expert_count)?,
                        &s.xb,
                        &mut s.up,
                    )?;
                    metal.swiglu(&mut s.gate, &s.up)?;
                    metal.matvec(
                        &layer.ffn_down.expert(expert, cfg.expert_count)?,
                        &s.gate,
                        &mut s.xb2,
                    )?;
                    metal.weighted_add(&mut sum, &s.xb2, weights[expert])?;
                }
                metal.add(&mut s.x, &sum)?;
            } else {
                metal.matvec(&layer.ffn_gate, &s.xb, &mut s.gate)?;
                metal.matvec(&layer.ffn_up, &s.xb, &mut s.up)?;
                metal.swiglu(&mut s.gate, &s.up)?;
                metal.matvec(&layer.ffn_down, &s.gate, &mut s.xb2)?;
                metal.add(&mut s.x, &s.xb2)?;
            }
        }
        copy_or_borrow_norm(self.weights.output_norm, &mut s.norm_weight);
        metal.rmsnorm(
            &mut s.xb,
            &s.x,
            norm_weights(self.weights.output_norm, &s.norm_weight),
            cfg.rms_norm_eps,
        )?;
        metal.matvec(&self.weights.output, &s.xb, &mut s.logits)?;
        self.kv.advance_token();
        Ok(&s.logits)
    }
}

fn copy_or_borrow_norm(weight: WeightMatrix<'_>, scratch: &mut [f32]) {
    if weight.f32_weights().is_none() {
        weight.copy_norm_weights(scratch);
    }
}

fn norm_weights<'a>(weight: WeightMatrix<'a>, scratch: &'a [f32]) -> &'a [f32] {
    weight.f32_weights().unwrap_or(scratch)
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
