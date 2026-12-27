use crate::error::{GgufError, Result};
use crate::value::{GgufValueType, MetadataValue};

/// Bounded little-endian reader over a byte slice (no heap growth beyond parsed strings/arrays).
pub struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn align_to(&mut self, alignment: u64) -> Result<()> {
        if alignment == 0 || alignment & (alignment - 1) != 0 {
            return Err(GgufError::BadAlignment(alignment as u32));
        }
        let mask = (alignment - 1) as usize;
        let mis = self.pos & mask;
        if mis != 0 {
            let next = self
                .pos
                .checked_add(mask + 1 - mis)
                .ok_or(GgufError::InvalidOffset {
                    context: "align_to",
                    offset: self.pos,
                })?;
            if next > self.data.len() {
                return Err(GgufError::Truncated {
                    context: "alignment padding",
                });
            }
            self.pos = next;
        }
        Ok(())
    }

    pub fn read_exact(&mut self, len: usize, context: &'static str) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(len).ok_or(GgufError::InvalidOffset {
            context,
            offset: self.pos,
        })?;
        if end > self.data.len() {
            return Err(GgufError::Truncated { context });
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    pub fn read_u8(&mut self, context: &'static str) -> Result<u8> {
        Ok(self.read_exact(1, context)?[0])
    }

    pub fn read_bool(&mut self, context: &'static str) -> Result<bool> {
        let b = self.read_u8(context)?;
        Ok(b != 0)
    }

    pub fn read_u16(&mut self, context: &'static str) -> Result<u16> {
        let b = self.read_exact(2, context)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    pub fn read_i16(&mut self, context: &'static str) -> Result<i16> {
        Ok(self.read_u16(context)? as i16)
    }

    pub fn read_u32(&mut self, context: &'static str) -> Result<u32> {
        let b = self.read_exact(4, context)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub fn read_i32(&mut self, context: &'static str) -> Result<i32> {
        Ok(self.read_u32(context)? as i32)
    }

    pub fn read_u64(&mut self, context: &'static str) -> Result<u64> {
        let b = self.read_exact(8, context)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    pub fn read_i64(&mut self, context: &'static str) -> Result<i64> {
        Ok(self.read_u64(context)? as i64)
    }

    pub fn read_f32(&mut self, context: &'static str) -> Result<f32> {
        Ok(f32::from_bits(self.read_u32(context)?))
    }

    pub fn read_f64(&mut self, context: &'static str) -> Result<f64> {
        Ok(f64::from_bits(self.read_u64(context)?))
    }

    pub fn read_string(&mut self, context: &'static str) -> Result<String> {
        let len = self.read_u64(context)?;
        if len > self.remaining() as u64 {
            return Err(GgufError::StringTooLong { length: len });
        }
        let bytes = self.read_exact(len as usize, context)?;
        let s = String::from_utf8(bytes.to_vec()).map_err(|_| GgufError::InvalidUtf8)?;
        Ok(s)
    }

    pub fn read_metadata_value(
        &mut self,
        ty: GgufValueType,
        context: &'static str,
    ) -> Result<MetadataValue> {
        match ty {
            GgufValueType::U8 => Ok(MetadataValue::U8(self.read_u8(context)?)),
            GgufValueType::I8 => Ok(MetadataValue::I8(self.read_u8(context)? as i8)),
            GgufValueType::U16 => Ok(MetadataValue::U16(self.read_u16(context)?)),
            GgufValueType::I16 => Ok(MetadataValue::I16(self.read_i16(context)?)),
            GgufValueType::U32 => Ok(MetadataValue::U32(self.read_u32(context)?)),
            GgufValueType::I32 => Ok(MetadataValue::I32(self.read_i32(context)?)),
            GgufValueType::F32 => Ok(MetadataValue::F32(self.read_f32(context)?)),
            GgufValueType::Bool => Ok(MetadataValue::Bool(self.read_bool(context)?)),
            GgufValueType::String => Ok(MetadataValue::String(self.read_string(context)?)),
            GgufValueType::U64 => Ok(MetadataValue::U64(self.read_u64(context)?)),
            GgufValueType::I64 => Ok(MetadataValue::I64(self.read_i64(context)?)),
            GgufValueType::F64 => Ok(MetadataValue::F64(self.read_f64(context)?)),
            GgufValueType::Array => Err(GgufError::UnknownValueType(GgufValueType::Array as u32)),
        }
    }

    pub fn read_metadata_field(&mut self, context: &'static str) -> Result<MetadataValue> {
        let raw = self.read_i32(context)?;
        let ty = GgufValueType::try_from_raw(raw)?;
        if ty == GgufValueType::Array {
            let elem_raw = self.read_i32(context)?;
            let elem_ty = GgufValueType::try_from_raw(elem_raw)?;
            if elem_ty == GgufValueType::Array {
                return Err(GgufError::UnknownValueType(elem_raw as u32));
            }
            let count = self.read_u64(context)?;
            if count > self.remaining() as u64 {
                return Err(GgufError::ArrayTooLarge { count });
            }
            let mut elements = Vec::with_capacity(count.min(4096) as usize);
            for _ in 0..count {
                elements.push(self.read_metadata_value(elem_ty, context)?);
            }
            Ok(MetadataValue::Array {
                element_type: elem_ty,
                elements,
            })
        } else {
            self.read_metadata_value(ty, context)
        }
    }
}
