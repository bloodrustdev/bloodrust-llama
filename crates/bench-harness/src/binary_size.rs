use std::fs;
use std::path::Path;

/// Measured on-disk size of one binary artifact.
#[derive(Debug, Clone, PartialEq)]
pub struct BinarySizeRecord {
    pub path: String,
    pub stripped: bool,
    pub bytes: u64,
    pub mib: f64,
    pub label: &'static str,
}

fn bytes_to_mib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

/// Measure file size at `path`. Missing files return `None`.
pub fn measure_file(path: &Path, stripped: bool, label: &'static str) -> Option<BinarySizeRecord> {
    let meta = fs::metadata(path).ok()?;
    let bytes = meta.len();
    Some(BinarySizeRecord {
        path: path.display().to_string(),
        stripped,
        bytes,
        mib: bytes_to_mib(bytes),
        label,
    })
}

/// Measure the main executable and optional `*.so` neighbors in the same directory.
pub fn measure_disk_footprint(executable: &Path) -> Vec<BinarySizeRecord> {
    let mut out = Vec::new();
    let unstripped = measure_file(executable, false, "measured");
    if let Some(u) = unstripped {
        out.push(u);
    }

    if let Some(parent) = executable.parent() {
        if let Ok(entries) = fs::read_dir(parent) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path == executable {
                    continue;
                }
                let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if name.ends_with(".so") || name.contains(".so.") {
                    if let Some(rec) = measure_file(&path, false, "measured") {
                        out.push(rec);
                    }
                }
            }
        }
    }

    out.sort_by(|a, b| a.path.cmp(&b.path));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn measures_temp_file() {
        let dir = std::env::temp_dir();
        let path = dir.join("bloodrust_bench_size_test.bin");
        let mut f = fs::File::create(&path).unwrap();
        f.write_all(&[0u8; 1024]).unwrap();
        drop(f);
        let rec = measure_file(&path, false, "measured").unwrap();
        assert_eq!(rec.bytes, 1024);
        let _ = fs::remove_file(path);
    }
}
