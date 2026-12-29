mod reference;

use gguf::GgufFileView;

use crate::fixtures::{llama_f32_fixture, llama_q4_fixture, qwen3_f32_fixture};
use crate::{
    default_engine_options, GenerateConfig, InferenceEngine, ModelConfig, ModelWeights, Result,
    SamplerConfig,
};

fn engine_from_bytes(data: Vec<u8>, threads: usize) -> Result<InferenceEngine<'static>> {
    let leaked: &'static [u8] = Box::leak(data.into_boxed_slice());
    let view = GgufFileView::parse(leaked)?;
    let config = ModelConfig::from_metadata(&view.metadata)?;
    let weights = ModelWeights::load_view(&view, &config)?;
    let opts = default_engine_options(Some(threads), false);
    Ok(InferenceEngine::new(config, weights, opts))
}

#[test]
fn greedy_stable_across_threads() {
    let bytes = llama_f32_fixture();
    let baseline = greedy_ids(bytes.clone(), 1, 12);
    for threads in [1_usize, 2, 4, 8, 16, 24, 32] {
        let got = greedy_ids(bytes.clone(), threads, 12);
        assert_eq!(baseline, got, "greedy tokens drifted at {threads} threads");
    }
}

#[test]
fn qwen3_greedy_stable() {
    let bytes = qwen3_f32_fixture();
    let a = greedy_ids(bytes.clone(), 1, 10);
    for threads in [1_usize, 2, 4, 8, 16, 24, 32] {
        let b = greedy_ids(bytes.clone(), threads, 10);
        assert_eq!(a, b, "qwen3 greedy tokens drifted at {threads} threads");
    }
}

#[test]
fn q4_fixture_runs() {
    let bytes = llama_q4_fixture();
    let ids = greedy_ids(bytes, 1, 6);
    assert!(!ids.is_empty());
}

#[test]
fn forward_matches_reference_f32() {
    let bytes = llama_f32_fixture();
    let view = GgufFileView::parse(&bytes).unwrap();
    let config = ModelConfig::from_metadata(&view.metadata).unwrap();
    let weights = ModelWeights::load_view(&view, &config).unwrap();
    let mut eng = InferenceEngine::new(
        config.clone(),
        weights,
        default_engine_options(Some(1), false),
    );
    let ref_logits = reference::forward_reference(&view, &config, 3, 0);
    let eng_logits = eng.forward_token(3, 0).unwrap();
    let max_err = ref_logits
        .iter()
        .zip(eng_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_err < 1e-3, "max_err={max_err}");
}

fn greedy_ids(bytes: Vec<u8>, threads: usize, max_tokens: usize) -> Vec<u32> {
    let mut eng = engine_from_bytes(bytes, threads).unwrap();
    let gen = GenerateConfig {
        max_tokens,
        add_bos: false,
        sampler: SamplerConfig {
            temperature: 0.0,
            seed: 123,
            ..SamplerConfig::default()
        },
    };
    let out = eng.generate(&[3], &gen, |_| {});
    out.tokens
}

#[test]
fn generation_does_not_evaluate_unused_final_token() {
    let mut eng = engine_from_bytes(llama_f32_fixture(), 1).unwrap();
    let gen = GenerateConfig {
        max_tokens: 1,
        add_bos: false,
        sampler: SamplerConfig::default(),
    };
    let out = eng.generate(&[3], &gen, |_| {});
    assert_eq!(out.stats.decode_tokens, 1);
    assert_eq!(eng.kv_len(), 1);
    assert_eq!(out.stats.decode_tok_s, 0.0);
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires a Metal device; run explicitly on macOS"]
fn metal_qwen3_forward_matches_cpu() {
    let bytes = crate::fixtures::qwen3_bounded_f32_fixture();
    let mut cpu = engine_from_bytes(bytes.clone(), 1).unwrap();
    let mut gpu = engine_from_bytes(bytes, 1).unwrap();
    gpu.enable_metal().unwrap();
    let mut token = 3;
    for pos in 0..12 {
        let expected = cpu.forward_token(token, pos).unwrap();
        let actual = gpu.forward_token(token, pos).unwrap();
        for (index, (&a, &b)) in actual.iter().zip(expected).enumerate() {
            let tolerance = 1e-4 * b.abs().max(1.0);
            assert!(
                a.is_finite() && b.is_finite() && (a - b).abs() <= tolerance,
                "position {pos}, logit {index}: GPU {a}, CPU {b}, tolerance {tolerance}"
            );
        }
        let greedy = |logits: &[f32]| {
            logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32
        };
        let expected_id = greedy(expected);
        assert_eq!(greedy(actual), expected_id, "position {pos}");
        token = if pos < 3 { [1, 3, 0][pos] } else { expected_id };
    }
    assert!(gpu.metal_allocated_bytes().unwrap() > 0);
}
