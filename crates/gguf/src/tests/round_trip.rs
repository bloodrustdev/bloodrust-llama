use crate::fixture::{GgufBuilder, TensorSpec};
use crate::{GgmlType, GgufFile, GgufFileView, MetadataValue};
use tempfile::NamedTempFile;

#[test]
fn gguf_v3_round_trip_in_memory() {
    let nested = MetadataValue::Array {
        element_type: crate::GgufValueType::U32,
        elements: vec![
            MetadataValue::U32(1),
            MetadataValue::U32(2),
            MetadataValue::U32(3),
        ],
    };
    let n_f32 = 64 * 32;
    let payload: Vec<u8> = (0..n_f32 * 4).map(|i| (i % 256) as u8).collect();
    let bytes = GgufBuilder::new()
        .version(3)
        .meta(
            "general.architecture",
            MetadataValue::String("llama".into()),
        )
        .meta("llama.context_length", MetadataValue::U32(4096))
        .meta("sample.nested", nested)
        .tensor(TensorSpec {
            name: "tok_embd.weight".into(),
            n_dims: 2,
            dims: [64, 32, 1, 1],
            ty: GgmlType::F32 as u32,
            payload: payload.clone(),
            offset_override: None,
        })
        .tensor(TensorSpec {
            name: "blk.0.ffn_up.weight".into(),
            n_dims: 2,
            dims: [32, 32, 1, 1],
            ty: GgmlType::Q4_0 as u32,
            payload: vec![0u8; 32 * 18],
            offset_override: None,
        })
        .build();

    let view = GgufFileView::parse(&bytes).expect("parse");
    assert_eq!(view.version, 3);
    assert_eq!(view.tensors.len(), 2);
    assert_eq!(view.metadata.architecture(), Some("llama"));
    assert_eq!(view.metadata.context_length(), Some(4096));

    let data = view.tensor_data(&view.tensors[0]).expect("tensor data");
    assert_eq!(data, payload.as_slice());

    let mut tmp = NamedTempFile::new().expect("tempfile");
    std::io::Write::write_all(&mut tmp, &bytes).expect("write");
    let model = GgufFile::open(tmp.path()).expect("mmap open");
    assert_eq!(model.tensors.len(), 2);
    assert_eq!(
        model.tensor_data("tok_embd.weight").expect("get").len(),
        payload.len()
    );
}

#[test]
fn gguf_v2_header_supported() {
    let bytes = GgufBuilder::new()
        .version(2)
        .meta("general.architecture", MetadataValue::String("gpt2".into()))
        .tensor(TensorSpec {
            name: "w".into(),
            n_dims: 1,
            dims: [16, 1, 1, 1],
            ty: GgmlType::F16 as u32,
            payload: vec![0u8; 16 * 2],
            offset_override: None,
        })
        .build();
    let view = GgufFileView::parse(&bytes).expect("v2 parse");
    assert_eq!(view.version, 2);
}
