use std::collections::HashMap;

use crate::error::{GgufError, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum GgufValueType {
    U8 = 0,
    I8 = 1,
    U16 = 2,
    I16 = 3,
    U32 = 4,
    I32 = 5,
    F32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    U64 = 10,
    I64 = 11,
    F64 = 12,
}

impl GgufValueType {
    pub fn try_from_raw(raw: i32) -> Result<Self> {
        match raw {
            0 => Ok(GgufValueType::U8),
            1 => Ok(GgufValueType::I8),
            2 => Ok(GgufValueType::U16),
            3 => Ok(GgufValueType::I16),
            4 => Ok(GgufValueType::U32),
            5 => Ok(GgufValueType::I32),
            6 => Ok(GgufValueType::F32),
            7 => Ok(GgufValueType::Bool),
            8 => Ok(GgufValueType::String),
            9 => Ok(GgufValueType::Array),
            10 => Ok(GgufValueType::U64),
            11 => Ok(GgufValueType::I64),
            12 => Ok(GgufValueType::F64),
            other => Err(GgufError::UnknownValueType(other as u32)),
        }
    }

    pub fn fixed_size(self) -> Option<usize> {
        match self {
            GgufValueType::U8 | GgufValueType::I8 | GgufValueType::Bool => Some(1),
            GgufValueType::U16 | GgufValueType::I16 => Some(2),
            GgufValueType::U32 | GgufValueType::I32 | GgufValueType::F32 => Some(4),
            GgufValueType::U64 | GgufValueType::I64 | GgufValueType::F64 => Some(8),
            GgufValueType::String | GgufValueType::Array => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum MetadataValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Array {
        element_type: GgufValueType,
        elements: Vec<MetadataValue>,
    },
}

impl MetadataValue {
    pub fn value_type(&self) -> GgufValueType {
        match self {
            MetadataValue::U8(_) => GgufValueType::U8,
            MetadataValue::I8(_) => GgufValueType::I8,
            MetadataValue::U16(_) => GgufValueType::U16,
            MetadataValue::I16(_) => GgufValueType::I16,
            MetadataValue::U32(_) => GgufValueType::U32,
            MetadataValue::I32(_) => GgufValueType::I32,
            MetadataValue::F32(_) => GgufValueType::F32,
            MetadataValue::Bool(_) => GgufValueType::Bool,
            MetadataValue::String(_) => GgufValueType::String,
            MetadataValue::U64(_) => GgufValueType::U64,
            MetadataValue::I64(_) => GgufValueType::I64,
            MetadataValue::F64(_) => GgufValueType::F64,
            MetadataValue::Array { .. } => GgufValueType::Array,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetadataValue::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_u32(&self) -> Option<u32> {
        match self {
            MetadataValue::U32(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            MetadataValue::U64(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_i32(&self) -> Option<i32> {
        match self {
            MetadataValue::I32(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<(&GgufValueType, &[MetadataValue])> {
        match self {
            MetadataValue::Array {
                element_type,
                elements,
            } => Some((element_type, elements.as_slice())),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct MetadataMap(HashMap<String, MetadataValue>);

impl MetadataMap {
    pub fn new() -> Self {
        Self(HashMap::new())
    }

    pub fn insert(&mut self, key: String, value: MetadataValue) {
        self.0.insert(key, value);
    }

    pub fn get(&self, key: &str) -> Option<&MetadataValue> {
        self.0.get(key)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&String, &MetadataValue)> {
        self.0.iter()
    }

    pub fn get_str(&self, key: &str) -> Result<&str> {
        self.0
            .get(key)
            .and_then(MetadataValue::as_str)
            .ok_or_else(|| GgufError::KeyNotFound(key.to_string()))
    }

    pub fn get_u32(&self, key: &str) -> Result<u32> {
        let v = self
            .0
            .get(key)
            .ok_or_else(|| GgufError::KeyNotFound(key.to_string()))?;
        v.as_u32().ok_or_else(|| GgufError::TypeMismatch {
            key: key.to_string(),
            expected: GgufValueType::U32,
            actual: v.value_type(),
        })
    }

    pub fn get_u64(&self, key: &str) -> Result<u64> {
        let v = self
            .0
            .get(key)
            .ok_or_else(|| GgufError::KeyNotFound(key.to_string()))?;
        v.as_u64().ok_or_else(|| GgufError::TypeMismatch {
            key: key.to_string(),
            expected: GgufValueType::U64,
            actual: v.value_type(),
        })
    }

    /// Architecture string from `general.architecture`.
    pub fn architecture(&self) -> Option<&str> {
        self.0
            .get("general.architecture")
            .and_then(MetadataValue::as_str)
    }

    /// Context length from `{arch}.context_length` when present.
    pub fn context_length(&self) -> Option<u32> {
        let arch = self.architecture()?;
        let key = format!("{arch}.context_length");
        self.get(&key)
            .and_then(|v| v.as_u32())
            .or_else(|| self.get("llama.context_length").and_then(|v| v.as_u32()))
    }

    /// Vocabulary size from tokenizer metadata when present.
    pub fn vocab_size(&self) -> Option<u32> {
        if let Some(v) = self
            .0
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .map(|(_, els)| els.len())
        {
            return u32::try_from(v).ok();
        }
        self.get("tokenizer.ggml.n_vocab").and_then(|v| v.as_u32())
    }
}

impl From<HashMap<String, MetadataValue>> for MetadataMap {
    fn from(map: HashMap<String, MetadataValue>) -> Self {
        Self(map)
    }
}
