use crate::error::GgufError;
use crate::fixture::{GgufBuilder, TensorSpec};
use crate::{GgmlType, GgufFileView};

#[test]
fn rejects_bad_magic() {
    let mut bytes = GgufBuilder::new().build();
    bytes[0] = b'X';
    let err = GgufFileView::parse(&bytes).unwrap_err();
    assert!(matches!(err, GgufError::BadMagic));
}

#[test]
fn rejects_truncated_header() {
    let bytes = vec![b'G', b'G', b'U', b'F'];
    let err = GgufFileView::parse(&bytes).unwrap_err();
    assert!(matches!(err, GgufError::Truncated { .. }));
}

#[test]
fn rejects_duplicate_metadata_key() {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&0i64.to_le_bytes());
    out.extend_from_slice(&2i64.to_le_bytes());
    for _ in 0..2 {
        let key = b"k";
        out.extend_from_slice(&(key.len() as u64).to_le_bytes());
        out.extend_from_slice(key);
        out.extend_from_slice(&(4i32).to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
    }
    let err = GgufFileView::parse(&out).unwrap_err();
    assert!(matches!(err, GgufError::DuplicateKey(_)));
}

#[test]
fn rejects_tensor_offset_mismatch() {
    let bytes = GgufBuilder::new()
        .tensor(
            TensorSpec {
                name: "a".into(),
                n_dims: 1,
                dims: [32, 1, 1, 1],
                ty: GgmlType::Q4_0 as u32,
                payload: vec![0u8; 18],
                offset_override: None,
            }
            .offset_override(64),
        )
        .build();
    let err = GgufFileView::parse(&bytes).unwrap_err();
    assert!(matches!(err, GgufError::TensorOffsetMismatch { .. }));
}

#[test]
fn rejects_file_shorter_than_data_section() {
    let bytes = GgufBuilder::new()
        .tensor(TensorSpec {
            name: "t".into(),
            n_dims: 1,
            dims: [32, 1, 1, 1],
            ty: GgmlType::Q4_0 as u32,
            payload: vec![0u8; 18],
            offset_override: None,
        })
        .build();
    let truncated = &bytes[..bytes.len() - 4];
    let err = GgufFileView::parse(truncated).unwrap_err();
    assert!(matches!(err, GgufError::FileTooSmall { .. }));
}

#[test]
fn rejects_unsupported_version() {
    let bytes = GgufBuilder::new().version(99).build();
    let err = GgufFileView::parse(&bytes).unwrap_err();
    assert!(matches!(err, GgufError::UnsupportedVersion { version: 99 }));
}

#[test]
fn rejects_row_not_block_aligned() {
    let bytes = GgufBuilder::new()
        .tensor(TensorSpec {
            name: "bad".into(),
            n_dims: 1,
            dims: [30, 1, 1, 1],
            ty: GgmlType::Q4_0 as u32,
            payload: vec![0u8; 18],
            offset_override: None,
        })
        .build();
    let err = GgufFileView::parse(&bytes).unwrap_err();
    assert!(matches!(err, GgufError::RowNotBlockAligned { .. }));
}

#[test]
fn rejects_removed_ggml_type() {
    let bytes = GgufBuilder::new()
        .tensor(TensorSpec {
            name: "x".into(),
            n_dims: 1,
            dims: [32, 1, 1, 1],
            ty: 4, // removed Q4_2
            payload: vec![0u8; 18],
            offset_override: None,
        })
        .build();
    let err = GgufFileView::parse(&bytes).unwrap_err();
    assert!(matches!(err, GgufError::UnsupportedGgmlType { raw: 4 }));
}
