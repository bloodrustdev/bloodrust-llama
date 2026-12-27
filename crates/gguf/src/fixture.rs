use std::collections::HashMap;

use crate::ggml_type::GGML_MAX_DIMS;
use crate::model::GGUF_MAGIC;
use crate::value::{GgufValueType, MetadataValue};

/// In-memory GGUF v3 builder for unit tests.
#[derive(Default)]
pub struct GgufBuilder {
    version: u32,
    alignment: u64,
    metadata: HashMap<String, MetadataValue>,
    tensors: Vec<TensorSpec>,
}

pub struct TensorSpec {
    pub name: String,
    pub dims: [i64; GGML_MAX_DIMS],
    pub n_dims: u32,
    pub ty: u32,
    pub payload: Vec<u8>,
    /// When set, writes this offset in the tensor header (for negative tests).
    #[allow(dead_code)]
    pub offset_override: Option<u64>,
}

impl TensorSpec {
    pub fn offset_override(mut self, offset: u64) -> Self {
        self.offset_override = Some(offset);
        self
    }
}

impl GgufBuilder {
    pub fn new() -> Self {
        Self {
            version: 3,
            alignment: 32,
            ..Default::default()
        }
    }

    pub fn version(mut self, v: u32) -> Self {
        self.version = v;
        self
    }

    #[allow(dead_code)]
    pub fn alignment(mut self, a: u64) -> Self {
        self.alignment = a;
        self
    }

    pub fn meta(mut self, key: &str, value: MetadataValue) -> Self {
        self.metadata.insert(key.to_string(), value);
        self
    }

    pub fn tensor(mut self, spec: TensorSpec) -> Self {
        self.tensors.push(spec);
        self
    }

    pub fn build(mut self) -> Vec<u8> {
        if !self.metadata.contains_key("general.alignment") {
            self.metadata.insert(
                "general.alignment".to_string(),
                MetadataValue::U32(self.alignment as u32),
            );
        }
        let mut out = Vec::new();
        out.extend_from_slice(GGUF_MAGIC);
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as i64).to_le_bytes());
        out.extend_from_slice(&(self.metadata.len() as i64).to_le_bytes());

        let mut keys: Vec<_> = self.metadata.keys().cloned().collect();
        keys.sort();
        for key in keys {
            let val = self.metadata.get(&key).unwrap();
            write_string(&mut out, &key);
            write_metadata_value(&mut out, val);
        }

        let mut offset = 0_u64;
        for t in &self.tensors {
            write_string(&mut out, &t.name);
            out.extend_from_slice(&t.n_dims.to_le_bytes());
            for d in t.dims.iter().take(t.n_dims as usize) {
                out.extend_from_slice(&d.to_le_bytes());
            }
            for _ in t.n_dims as usize..GGML_MAX_DIMS {
                // only write actual dims per GGUF spec
            }
            out.extend_from_slice(&t.ty.to_le_bytes());
            let written_offset = t.offset_override.unwrap_or(offset);
            out.extend_from_slice(&written_offset.to_le_bytes());
            offset += pad_len(t.payload.len() as u64, self.alignment);
        }

        pad_vec(&mut out, self.alignment);
        for t in &self.tensors {
            out.extend_from_slice(&t.payload);
            pad_vec(&mut out, self.alignment);
        }
        out
    }
}

fn pad_len(n: u64, alignment: u64) -> u64 {
    let mask = alignment - 1;
    (n + mask) & !mask
}

fn pad_vec(v: &mut Vec<u8>, alignment: u64) {
    let mis = v.len() as u64 & (alignment - 1);
    if mis != 0 {
        let pad = (alignment - mis) as usize;
        v.extend(std::iter::repeat(0u8).take(pad));
    }
}

fn write_string(out: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    out.extend_from_slice(&(b.len() as u64).to_le_bytes());
    out.extend_from_slice(b);
}

fn write_metadata_value(out: &mut Vec<u8>, val: &MetadataValue) {
    match val {
        MetadataValue::U8(v) => {
            write_type(out, GgufValueType::U8);
            out.push(*v);
        }
        MetadataValue::I8(v) => {
            write_type(out, GgufValueType::I8);
            out.push(*v as u8);
        }
        MetadataValue::U16(v) => {
            write_type(out, GgufValueType::U16);
            out.extend_from_slice(&v.to_le_bytes());
        }
        MetadataValue::I16(v) => {
            write_type(out, GgufValueType::I16);
            out.extend_from_slice(&v.to_le_bytes());
        }
        MetadataValue::U32(v) => {
            write_type(out, GgufValueType::U32);
            out.extend_from_slice(&v.to_le_bytes());
        }
        MetadataValue::I32(v) => {
            write_type(out, GgufValueType::I32);
            out.extend_from_slice(&v.to_le_bytes());
        }
        MetadataValue::F32(v) => {
            write_type(out, GgufValueType::F32);
            out.extend_from_slice(&v.to_le_bytes());
        }
        MetadataValue::Bool(v) => {
            write_type(out, GgufValueType::Bool);
            out.push(u8::from(*v));
        }
        MetadataValue::String(s) => {
            write_type(out, GgufValueType::String);
            write_string(out, s);
        }
        MetadataValue::U64(v) => {
            write_type(out, GgufValueType::U64);
            out.extend_from_slice(&v.to_le_bytes());
        }
        MetadataValue::I64(v) => {
            write_type(out, GgufValueType::I64);
            out.extend_from_slice(&v.to_le_bytes());
        }
        MetadataValue::F64(v) => {
            write_type(out, GgufValueType::F64);
            out.extend_from_slice(&v.to_le_bytes());
        }
        MetadataValue::Array {
            element_type,
            elements,
        } => {
            write_type(out, GgufValueType::Array);
            write_type(out, *element_type);
            out.extend_from_slice(&(elements.len() as u64).to_le_bytes());
            for el in elements {
                write_metadata_payload(out, *element_type, el);
            }
        }
    }
}

fn write_metadata_payload(out: &mut Vec<u8>, ty: GgufValueType, val: &MetadataValue) {
    match ty {
        GgufValueType::U8 => {
            if let MetadataValue::U8(v) = val {
                out.push(*v);
            }
        }
        GgufValueType::I8 => {
            if let MetadataValue::I8(v) = val {
                out.push(*v as u8);
            }
        }
        GgufValueType::U16 => {
            if let MetadataValue::U16(v) = val {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        GgufValueType::I16 => {
            if let MetadataValue::I16(v) = val {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        GgufValueType::U32 => {
            if let MetadataValue::U32(v) = val {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        GgufValueType::I32 => {
            if let MetadataValue::I32(v) = val {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        GgufValueType::F32 => {
            if let MetadataValue::F32(v) = val {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        GgufValueType::Bool => {
            if let MetadataValue::Bool(v) = val {
                out.push(u8::from(*v));
            }
        }
        GgufValueType::String => {
            if let MetadataValue::String(s) = val {
                write_string(out, s);
            }
        }
        GgufValueType::U64 => {
            if let MetadataValue::U64(v) = val {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        GgufValueType::I64 => {
            if let MetadataValue::I64(v) = val {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        GgufValueType::F64 => {
            if let MetadataValue::F64(v) = val {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        GgufValueType::Array => unreachable!("nested array payload"),
    }
}

fn write_type(out: &mut Vec<u8>, ty: GgufValueType) {
    out.extend_from_slice(&(ty as i32).to_le_bytes());
}
