use gguf::{GgmlType, GgufBuilder, MetadataValue, TensorSpec, GGML_MAX_DIMS};

const D: usize = 32;
const HD: usize = 8;
const FFN: usize = 64;
const LAYERS: u32 = 2;

pub fn llama_f32_fixture() -> Vec<u8> {
    build_fixture(
        "llama",
        false,
        GgmlType::F32,
        GgmlType::F32,
        GgmlType::F32,
        false,
    )
}

pub fn llama_f32_cli_fixture() -> Vec<u8> {
    build_fixture(
        "llama",
        false,
        GgmlType::F32,
        GgmlType::F32,
        GgmlType::F32,
        true,
    )
}

pub fn llama_q4_fixture() -> Vec<u8> {
    build_fixture(
        "llama",
        false,
        GgmlType::Q4_0,
        GgmlType::F32,
        GgmlType::F32,
        false,
    )
}

pub fn qwen3_f32_fixture() -> Vec<u8> {
    build_fixture(
        "qwen3",
        true,
        GgmlType::F32,
        GgmlType::F32,
        GgmlType::F32,
        false,
    )
}

fn build_fixture(
    arch: &str,
    qwen3: bool,
    weight_ty: GgmlType,
    norm_ty: GgmlType,
    embed_ty: GgmlType,
    spm_bytes: bool,
) -> Vec<u8> {
    build_fixture_scaled(arch, qwen3, weight_ty, norm_ty, embed_ty, spm_bytes, 0.001)
}

pub fn qwen3_bounded_f32_fixture() -> Vec<u8> {
    build_fixture_scaled(
        "qwen3",
        true,
        GgmlType::F32,
        GgmlType::F32,
        GgmlType::F32,
        false,
        1e-10,
    )
}

fn build_fixture_scaled(
    arch: &str,
    qwen3: bool,
    weight_ty: GgmlType,
    norm_ty: GgmlType,
    embed_ty: GgmlType,
    spm_bytes: bool,
    scale: f32,
) -> Vec<u8> {
    let mut token_strings = vec![
        "<unk>".to_string(),
        "<s>".to_string(),
        "</s>".to_string(),
        "a".to_string(),
    ];
    let mut score_elems = vec![0.0_f32, 0.0, 0.0, -1.0];
    let mut type_elems = vec![2_i32, 3, 3, 1];
    if spm_bytes {
        for b in 0_u8..=255 {
            token_strings.push(format!("<0x{b:02X}>"));
            score_elems.push(-100.0);
            type_elems.push(6);
        }
    }
    let vocab = token_strings.len();
    let tokens = MetadataValue::Array {
        element_type: gguf::GgufValueType::String,
        elements: token_strings
            .into_iter()
            .map(MetadataValue::String)
            .collect(),
    };
    let scores = MetadataValue::Array {
        element_type: gguf::GgufValueType::F32,
        elements: score_elems.into_iter().map(MetadataValue::F32).collect(),
    };
    let token_types = MetadataValue::Array {
        element_type: gguf::GgufValueType::I32,
        elements: type_elems.into_iter().map(MetadataValue::I32).collect(),
    };

    let mut b = GgufBuilder::new()
        .meta(
            "general.architecture",
            MetadataValue::String(arch.to_string()),
        )
        .meta(&format!("{arch}.block_count"), MetadataValue::U32(LAYERS))
        .meta(
            &format!("{arch}.embedding_length"),
            MetadataValue::U32(D as u32),
        )
        .meta(
            &format!("{arch}.feed_forward_length"),
            MetadataValue::U32(FFN as u32),
        )
        .meta(
            &format!("{arch}.attention.head_count"),
            MetadataValue::U32(4),
        )
        .meta(
            &format!("{arch}.attention.head_count_kv"),
            MetadataValue::U32(4),
        )
        .meta(
            &format!("{arch}.attention.layer_norm_rms_epsilon"),
            MetadataValue::F32(1e-5),
        )
        .meta(
            &format!("{arch}.rope.freq_base"),
            MetadataValue::F32(10_000.0),
        )
        .meta(&format!("{arch}.context_length"), MetadataValue::U32(64))
        .meta(
            "tokenizer.ggml.model",
            MetadataValue::String("llama".into()),
        )
        .meta("tokenizer.ggml.bos_token_id", MetadataValue::U32(1))
        .meta("tokenizer.ggml.eos_token_id", MetadataValue::U32(2))
        .meta("tokenizer.ggml.tokens", tokens)
        .meta("tokenizer.ggml.scores", scores)
        .meta("tokenizer.ggml.token_type", token_types);

    let mut rng = 0xDEADBEEF_u64;
    let mut next_f32 = || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((rng >> 32) as i32 as f32) * scale
    };

    b = b.tensor(tensor_spec(
        "token_embd.weight",
        &[D as i64, vocab as i64],
        embed_ty,
        weight_tensor(vocab, D, &mut next_f32, embed_ty),
    ));

    for i in 0..LAYERS {
        let prefix = format!("blk.{i}");
        b = push_layer(b, &prefix, &mut next_f32, weight_ty, norm_ty, qwen3);
    }

    b = b
        .tensor(tensor_spec(
            "output_norm.weight",
            &[D as i64],
            norm_ty,
            norm_vector(D, &mut next_f32, norm_ty),
        ))
        .tensor(tensor_spec(
            "output.weight",
            &[D as i64, vocab as i64],
            embed_ty,
            weight_tensor(vocab, D, &mut next_f32, embed_ty),
        ));

    b.build()
}

fn push_layer(
    mut b: GgufBuilder,
    prefix: &str,
    rng: &mut dyn FnMut() -> f32,
    wty: GgmlType,
    nty: GgmlType,
    qwen3: bool,
) -> GgufBuilder {
    let specs: [(&str, &[i64], bool); 9] = [
        ("attn_norm.weight", &[D as i64], true),
        ("attn_q.weight", &[D as i64, D as i64], false),
        ("attn_k.weight", &[D as i64, D as i64], false),
        ("attn_v.weight", &[D as i64, D as i64], false),
        ("attn_output.weight", &[D as i64, D as i64], false),
        ("ffn_norm.weight", &[D as i64], true),
        ("ffn_gate.weight", &[D as i64, FFN as i64], false),
        ("ffn_up.weight", &[D as i64, FFN as i64], false),
        ("ffn_down.weight", &[FFN as i64, D as i64], false),
    ];
    for (name, shape, is_norm) in specs {
        let full = format!("{prefix}.{name}");
        let data = if is_norm {
            norm_vector(shape[0] as usize, rng, nty)
        } else {
            let nrows = shape[1] as usize;
            let ncols = shape[0] as usize;
            weight_tensor(nrows, ncols, rng, wty)
        };
        let ty = if is_norm { nty } else { wty };
        b = b.tensor(tensor_spec(&full, shape, ty, data));
    }
    if qwen3 {
        b = b
            .tensor(tensor_spec(
                &format!("{prefix}.attn_q_norm.weight"),
                &[HD as i64],
                nty,
                norm_vector(HD, rng, nty),
            ))
            .tensor(tensor_spec(
                &format!("{prefix}.attn_k_norm.weight"),
                &[HD as i64],
                nty,
                norm_vector(HD, rng, nty),
            ));
    }
    b
}

fn tensor_spec(name: &str, dims: &[i64], ty: GgmlType, payload: Vec<u8>) -> TensorSpec {
    let n_dims = dims.len() as u32;
    let mut d = [1_i64; GGML_MAX_DIMS];
    d[..dims.len()].copy_from_slice(dims);
    TensorSpec {
        name: name.to_string(),
        dims: d,
        n_dims,
        ty: ty as u32,
        payload,
        offset_override: None,
    }
}

fn norm_vector(n: usize, rng: &mut dyn FnMut() -> f32, ty: GgmlType) -> Vec<u8> {
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        v.push(1.0 + rng());
    }
    pack_weights(&v, ty)
}

fn weight_tensor(
    nrows: usize,
    ncols: usize,
    rng: &mut dyn FnMut() -> f32,
    ty: GgmlType,
) -> Vec<u8> {
    let mut v = Vec::with_capacity(nrows * ncols);
    for _ in 0..(nrows * ncols) {
        v.push(rng());
    }
    pack_weights(&v, ty)
}

fn pack_weights(values: &[f32], ty: GgmlType) -> Vec<u8> {
    match ty {
        GgmlType::F32 => values.iter().flat_map(|f| f.to_le_bytes()).collect(),
        GgmlType::Q4_0 => quantize_q4_0_matrix(values),
        _ => values.iter().flat_map(|f| f.to_le_bytes()).collect(),
    }
}

fn quantize_q4_0_matrix(values: &[f32]) -> Vec<u8> {
    use kernels::blocks::{BlockQ4_0, QK4_0};
    use kernels::fp16::f32_to_f16;
    let mut out = Vec::new();
    for chunk in values.chunks(QK4_0) {
        let mut block = [0.0_f32; QK4_0];
        for (i, &v) in chunk.iter().enumerate() {
            block[i] = v;
        }
        let mut max = 0.0_f32;
        for &w in &block {
            max = max.max(w.abs());
        }
        let d = if max > 0.0 { -max / 8.0 } else { 1.0 };
        let id = 1.0 / d;
        let mut qs = [0_u8; 16];
        for j in 0..16 {
            let q0 = (block[j] * id + 8.5).round().clamp(0.0, 15.0) as u8;
            let q1 = (block[j + 16] * id + 8.5).round().clamp(0.0, 15.0) as u8;
            qs[j] = q0 | (q1 << 4);
        }
        let b = BlockQ4_0 {
            d: f32_to_f16(d),
            qs,
        };
        out.extend_from_slice(unsafe {
            std::slice::from_raw_parts(
                &b as *const BlockQ4_0 as *const u8,
                std::mem::size_of::<BlockQ4_0>(),
            )
        });
    }
    out
}
