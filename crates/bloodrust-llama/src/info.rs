use std::io::{self, Write};

use gguf::{compute_stats, GgufFile};

pub fn run(path: &std::path::Path) -> io::Result<()> {
    let model = GgufFile::open(path).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let stats = compute_stats(&model.tensors);
    let out = io::stdout();
    let mut w = out.lock();

    writeln!(w, "file: {}", path.display())?;
    writeln!(w, "gguf version: {}", model.version)?;
    if let Some(arch) = model.metadata.architecture() {
        writeln!(w, "architecture: {arch}")?;
    }
    writeln!(w, "file size: {} bytes", format_bytes(model.file_len()))?;
    writeln!(w, "mapped size: {} bytes", format_bytes(model.mapped_len()))?;
    writeln!(w, "alignment: {} bytes", model.alignment)?;
    if let Some(ctx) = model.metadata.context_length() {
        writeln!(w, "context length: {ctx}")?;
    }
    if let Some(vocab) = model.metadata.vocab_size() {
        writeln!(w, "vocab size: {vocab}")?;
    }
    writeln!(w, "tensors: {}", stats.tensor_count)?;
    writeln!(w, "total elements: {}", format_int(stats.total_elements))?;
    writeln!(
        w,
        "tensor data (unpadded): {} bytes",
        format_bytes(stats.total_bytes)
    )?;
    writeln!(
        w,
        "tensor blob (padded): {} bytes",
        format_bytes(model.data_section_size())
    )?;
    writeln!(w)?;
    writeln!(w, "quantization breakdown:")?;
    let mut types: Vec<_> = stats.by_type.into_iter().collect();
    types.sort_by_key(|a| std::cmp::Reverse(a.1.bytes));
    for (name, t) in types {
        writeln!(
            w,
            "  {:12}  {:>6} tensors  {:>12} bytes  {:>14} elements",
            name,
            t.tensors,
            format_bytes(t.bytes),
            format_int(t.elements)
        )?;
    }
    writeln!(
        w,
        "cpu kernels: q4_0 block {} B (crate kernels v{})",
        core::mem::size_of::<kernels::BlockQ4_0>(),
        env!("CARGO_PKG_VERSION")
    )?;
    Ok(())
}

fn format_bytes(n: u64) -> String {
    const KIB: u64 = 1024;
    const MIB: u64 = KIB * 1024;
    const GIB: u64 = MIB * 1024;
    if n >= GIB {
        format!("{:.2} GiB ({n} B)", n as f64 / GIB as f64)
    } else if n >= MIB {
        format!("{:.2} MiB ({n} B)", n as f64 / MIB as f64)
    } else if n >= KIB {
        format!("{:.2} KiB ({n} B)", n as f64 / KIB as f64)
    } else {
        format!("{n} B")
    }
}

fn format_int(n: i64) -> String {
    let s = n.abs().to_string();
    let mut rev = String::new();
    for (i, ch) in s.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            rev.push(',');
        }
        rev.push(ch);
    }
    let grouped: String = rev.chars().rev().collect();
    if n < 0 {
        format!("-{grouped}")
    } else {
        grouped
    }
}
