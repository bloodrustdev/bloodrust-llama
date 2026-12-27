use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;

use crate::error::{GgufError, Result};
use crate::ggml_type::{pad, GgmlType, GGML_MAX_DIMS};
use crate::reader::Reader;
use crate::tensor::TensorInfo;
use crate::value::{GgufValueType, MetadataMap};

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
pub const GGUF_DEFAULT_ALIGNMENT: u32 = 32;

#[derive(Debug)]
pub struct GgufFile {
    path: PathBuf,
    _file: File,
    mmap: Mmap,
    pub version: u32,
    pub alignment: u64,
    pub metadata: MetadataMap,
    pub tensors: Vec<TensorInfo>,
    data_offset: u64,
    data_size: u64,
}

impl GgufFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)?;
        // SAFETY: mmap is read-only; the file is not mutated while mapped.
        let mmap = unsafe { Mmap::map(&file)? };
        let mut model = Self {
            path,
            _file: file,
            mmap,
            version: 0,
            alignment: GGUF_DEFAULT_ALIGNMENT as u64,
            metadata: MetadataMap::new(),
            tensors: Vec::new(),
            data_offset: 0,
            data_size: 0,
        };
        model.parse()?;
        Ok(model)
    }

    /// Load from an in-memory buffer (used in unit tests).
    pub fn from_bytes(data: &[u8]) -> Result<GgufFileView<'_>> {
        GgufFileView::parse(data)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn file_len(&self) -> u64 {
        self.mmap.len() as u64
    }

    pub fn mapped_len(&self) -> u64 {
        self.mmap.len() as u64
    }

    pub fn data_section_offset(&self) -> u64 {
        self.data_offset
    }

    pub fn data_section_size(&self) -> u64 {
        self.data_size
    }

    pub fn tensor_data(&self, name: &str) -> Result<&[u8]> {
        let info = self
            .tensors
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| GgufError::KeyNotFound(name.to_string()))?;
        self.tensor_data_info(info)
    }

    pub fn tensor_data_info(&self, info: &TensorInfo) -> Result<&[u8]> {
        let start =
            self.data_offset
                .checked_add(info.offset)
                .ok_or(GgufError::TensorOutOfBounds {
                    name: info.name.clone(),
                    offset: info.offset,
                    need: info.nbytes,
                })?;
        let start = start as usize;
        let end = start
            .checked_add(info.nbytes as usize)
            .ok_or(GgufError::TensorOutOfBounds {
                name: info.name.clone(),
                offset: info.offset,
                need: info.nbytes,
            })?;
        if end > self.mmap.len() {
            return Err(GgufError::TensorOutOfBounds {
                name: info.name.clone(),
                offset: info.offset,
                need: info.nbytes,
            });
        }
        Ok(&self.mmap[start..end])
    }

    fn parse(&mut self) -> Result<()> {
        let data = &self.mmap[..];
        let mut view = GgufFileView::parse(data)?;
        self.version = view.version;
        self.alignment = view.alignment;
        self.metadata = std::mem::take(&mut view.metadata);
        self.tensors = std::mem::take(&mut view.tensors);
        self.data_offset = view.data_offset;
        self.data_size = view.data_size;
        Ok(())
    }
}

/// Parsed GGUF contents backed by a borrowed byte slice.
#[derive(Debug)]
pub struct GgufFileView<'a> {
    pub version: u32,
    pub alignment: u64,
    pub metadata: MetadataMap,
    pub tensors: Vec<TensorInfo>,
    pub data_offset: u64,
    pub data_size: u64,
    data: &'a [u8],
}

impl<'a> GgufFileView<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        let mut reader = Reader::new(data);
        if data.len() < 4 {
            return Err(GgufError::Truncated { context: "magic" });
        }
        let magic = reader.read_exact(4, "magic")?;
        if magic != GGUF_MAGIC {
            return Err(GgufError::BadMagic);
        }

        let version = reader.read_u32("version")?;
        if version == 0 {
            return Err(GgufError::UnsupportedVersion { version });
        }
        if (version & 0x0000_FFFF) == 0 {
            return Err(GgufError::EndiannessMismatch);
        }
        if version != 2 && version != 3 {
            return Err(GgufError::UnsupportedVersion { version });
        }

        let n_tensors = reader.read_i64("tensor_count")?;
        let n_kv = reader.read_i64("kv_count")?;
        if n_tensors < 0 {
            return Err(GgufError::Truncated {
                context: "tensor_count",
            });
        }
        if n_kv < 0 {
            return Err(GgufError::Truncated {
                context: "kv_count",
            });
        }

        let mut metadata = MetadataMap::new();
        let mut seen_keys = HashSet::new();
        for _ in 0..n_kv {
            let key = reader.read_string("metadata key")?;
            if key.is_empty() {
                return Err(GgufError::EmptyKey);
            }
            if key.contains('\0') {
                return Err(GgufError::NulInName);
            }
            if !seen_keys.insert(key.clone()) {
                return Err(GgufError::DuplicateKey(key));
            }
            let value = reader.read_metadata_field("metadata value")?;
            metadata.insert(key, value);
        }

        let alignment = match metadata.get("general.alignment") {
            None => GGUF_DEFAULT_ALIGNMENT as u64,
            Some(v) => {
                if v.value_type() != GgufValueType::U32 {
                    return Err(GgufError::AlignmentWrongType);
                }
                v.as_u32().ok_or(GgufError::AlignmentWrongType)? as u64
            }
        };
        if alignment == 0 || alignment & (alignment - 1) != 0 {
            return Err(GgufError::BadAlignment(alignment as u32));
        }

        let mut tensors = Vec::new();
        let mut seen_names = HashSet::new();
        for _ in 0..n_tensors {
            let name = reader.read_string("tensor name")?;
            if name.contains('\0') {
                return Err(GgufError::NulInName);
            }
            if !seen_names.insert(name.clone()) {
                return Err(GgufError::DuplicateTensor(name));
            }
            let n_dims = reader.read_u32("tensor n_dims")?;
            if n_dims as usize > GGML_MAX_DIMS {
                return Err(GgufError::TooManyDims {
                    name,
                    n_dims,
                    max: GGML_MAX_DIMS as u32,
                });
            }
            let mut dims = [1_i64; GGML_MAX_DIMS];
            for d in dims.iter_mut().take(n_dims as usize) {
                *d = reader.read_i64("tensor dim")?;
            }
            let ty_raw = reader.read_i32("tensor type")?;
            let ty = GgmlType::try_from_raw(ty_raw)?;
            let offset = reader.read_u64("tensor offset")?;
            let info = TensorInfo::from_parts(name, n_dims, dims, ty, offset)?;
            tensors.push(info);
        }

        reader.align_to(alignment)?;
        let data_offset = reader.position() as u64;

        let mut data_size = 0_u64;
        for info in &tensors {
            if info.offset != data_size {
                return Err(GgufError::TensorOffsetMismatch {
                    name: info.name.clone(),
                    offset: info.offset,
                    expected: data_size,
                });
            }
            let padded = pad(info.nbytes, alignment)?;
            data_size = data_size
                .checked_add(padded)
                .ok_or(GgufError::DataSectionOverflow)?;
        }

        let file_need = data_offset
            .checked_add(data_size)
            .ok_or(GgufError::FileTooSmall {
                file_len: data.len() as u64,
                need: data_size,
            })?;
        if file_need > data.len() as u64 {
            return Err(GgufError::FileTooSmall {
                file_len: data.len() as u64,
                need: file_need,
            });
        }

        for info in &tensors {
            let abs = data_offset
                .checked_add(info.offset)
                .ok_or(GgufError::TensorOutOfBounds {
                    name: info.name.clone(),
                    offset: info.offset,
                    need: info.nbytes,
                })?;
            let end = abs
                .checked_add(info.nbytes)
                .ok_or(GgufError::TensorOutOfBounds {
                    name: info.name.clone(),
                    offset: info.offset,
                    need: info.nbytes,
                })?;
            if end > file_need {
                return Err(GgufError::TensorOutOfBounds {
                    name: info.name.clone(),
                    offset: info.offset,
                    need: info.nbytes,
                });
            }
        }

        Ok(Self {
            version,
            alignment,
            metadata,
            tensors,
            data_offset,
            data_size,
            data,
        })
    }

    pub fn tensor_data(&self, info: &TensorInfo) -> Result<&'a [u8]> {
        let start =
            self.data_offset
                .checked_add(info.offset)
                .ok_or(GgufError::TensorOutOfBounds {
                    name: info.name.clone(),
                    offset: info.offset,
                    need: info.nbytes,
                })? as usize;
        let end = start
            .checked_add(info.nbytes as usize)
            .ok_or(GgufError::TensorOutOfBounds {
                name: info.name.clone(),
                offset: info.offset,
                need: info.nbytes,
            })?;
        Ok(&self.data[start..end])
    }
}

/// Aggregate stats for `info` output.
#[derive(Debug, Default)]
pub struct ModelStats {
    pub tensor_count: usize,
    pub total_elements: i64,
    pub total_bytes: u64,
    pub by_type: HashMap<&'static str, TypeStats>,
}

#[derive(Debug, Default, Clone)]
pub struct TypeStats {
    pub tensors: u64,
    pub bytes: u64,
    pub elements: i64,
}

pub fn compute_stats(tensors: &[TensorInfo]) -> ModelStats {
    let mut stats = ModelStats {
        tensor_count: tensors.len(),
        ..Default::default()
    };
    for t in tensors {
        stats.total_elements = stats.total_elements.saturating_add(t.n_elements);
        stats.total_bytes = stats.total_bytes.saturating_add(t.nbytes);
        let e = stats.by_type.entry(t.ty.name()).or_default();
        e.tensors += 1;
        e.bytes = e.bytes.saturating_add(t.nbytes);
        e.elements = e.elements.saturating_add(t.n_elements);
    }
    stats
}
