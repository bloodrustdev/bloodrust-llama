use std::fs;
use std::path::Path;

const ET_DYN: u16 = 3;
const PT_GNU_EH_FRAME: u32 = 0x6474e550;
const MH_PIE: u32 = 0x200_000;
const MH_MAGIC_64: u32 = 0xfeed_facf;
const MH_CIGAM_64: u32 = 0xcffaedfe;

/// Result of `verify_binary_honesty`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinaryHonestyReport {
    pub path: String,
    pub format: &'static str,
    pub pie: bool,
    pub unwind_tables: bool,
    pub ok: bool,
    pub notes: Vec<String>,
}

/// Verify PIE and unwind tables are present (Linux ELF or macOS Mach-O).
pub fn verify_binary_honesty(path: &Path) -> BinaryHonestyReport {
    let path_str = path.display().to_string();
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            return BinaryHonestyReport {
                path: path_str,
                format: "unknown",
                pie: false,
                unwind_tables: false,
                ok: false,
                notes: vec![format!("read error: {e}")],
            };
        }
    };

    if bytes.len() >= 4 && bytes[0..4] == [0x7f, b'E', b'L', b'F'] {
        return verify_elf(&path_str, &bytes);
    }
    if bytes.len() >= 4 {
        let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        if magic == MH_MAGIC_64 || magic == MH_CIGAM_64 {
            let le = magic == MH_MAGIC_64;
            return verify_mach_o(&path_str, &bytes, le);
        }
    }

    BinaryHonestyReport {
        path: path_str,
        format: "unknown",
        pie: false,
        unwind_tables: false,
        ok: false,
        notes: vec!["unsupported object format (expected ELF or Mach-O)".into()],
    }
}

fn read_u16(data: &[u8], off: usize, le: bool) -> Option<u16> {
    let b = data.get(off..off + 2)?;
    Some(if le {
        u16::from_le_bytes([b[0], b[1]])
    } else {
        u16::from_be_bytes([b[0], b[1]])
    })
}

fn read_u32(data: &[u8], off: usize, le: bool) -> Option<u32> {
    let b = data.get(off..off + 4)?;
    Some(if le {
        u32::from_le_bytes([b[0], b[1], b[2], b[3]])
    } else {
        u32::from_be_bytes([b[0], b[1], b[2], b[3]])
    })
}

fn read_u64(data: &[u8], off: usize, le: bool) -> Option<u64> {
    let b = data.get(off..off + 8)?;
    Some(if le {
        u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
    } else {
        u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
    })
}

fn verify_elf(path: &str, data: &[u8]) -> BinaryHonestyReport {
    let mut notes = Vec::new();
    let class = data.get(4).copied().unwrap_or(0);
    let le = data.get(5).copied().unwrap_or(1) == 1;
    if class != 2 {
        return BinaryHonestyReport {
            path: path.into(),
            format: "elf",
            pie: false,
            unwind_tables: false,
            ok: false,
            notes: vec!["ELF32 not supported for honesty check".into()],
        };
    }

    let e_type = read_u16(data, 16, le).unwrap_or(0);
    let pie = e_type == ET_DYN;
    if !pie {
        notes.push(format!(
            "ELF e_type={e_type} (expected ET_DYN={ET_DYN} for PIE)"
        ));
    }

    let e_phoff = read_u64(data, 0x20, le).unwrap_or(0) as usize;
    let e_phentsize = read_u16(data, 0x36, le).unwrap_or(0) as usize;
    let e_phnum = read_u16(data, 0x38, le).unwrap_or(0) as usize;

    let mut unwind_ph = false;
    for i in 0..e_phnum {
        let off = e_phoff + i * e_phentsize;
        let p_type = read_u32(data, off, le).unwrap_or(0);
        if p_type == PT_GNU_EH_FRAME {
            unwind_ph = true;
            break;
        }
    }

    let e_shoff = read_u64(data, 0x28, le).unwrap_or(0) as usize;
    let e_shentsize = read_u16(data, 0x3a, le).unwrap_or(0) as usize;
    let e_shnum = read_u16(data, 0x3c, le).unwrap_or(0) as usize;
    let e_shstrndx = read_u16(data, 0x3e, le).unwrap_or(0) as usize;

    let mut unwind_sh = false;
    if e_shnum > 0 && e_shstrndx < e_shnum && e_shentsize >= 0x40 {
        let shstr_off = e_shoff + e_shstrndx * e_shentsize;
        let shstr_offset = read_u64(data, shstr_off + 0x18, le).unwrap_or(0) as usize;
        let shstr_size = read_u64(data, shstr_off + 0x20, le).unwrap_or(0) as usize;
        let unwind_names = [".eh_frame", ".eh_frame_hdr", ".gcc_except_table"];
        for i in 0..e_shnum {
            let sh_off = e_shoff + i * e_shentsize;
            let name_off = read_u32(data, sh_off, le).unwrap_or(0) as usize;
            if name_off < shstr_size {
                if let Some(name) = read_cstr(data, shstr_offset + name_off) {
                    if unwind_names.contains(&name) {
                        unwind_sh = true;
                        break;
                    }
                }
            }
        }
    }

    let unwind_tables = unwind_ph || unwind_sh;
    if !unwind_tables {
        notes.push(
            "no PT_GNU_EH_FRAME and no .eh_frame/.eh_frame_hdr/.gcc_except_table section".into(),
        );
    }

    let ok = pie && unwind_tables;
    BinaryHonestyReport {
        path: path.into(),
        format: "elf",
        pie,
        unwind_tables,
        ok,
        notes,
    }
}

fn read_cstr(data: &[u8], off: usize) -> Option<&str> {
    let tail = data.get(off..)?;
    let end = tail.iter().position(|&b| b == 0)?;
    std::str::from_utf8(&tail[..end]).ok()
}

fn verify_mach_o(path: &str, data: &[u8], le: bool) -> BinaryHonestyReport {
    let mut notes = Vec::new();
    let flags = read_u32(data, 0x18, le).unwrap_or(0);
    let pie = flags & MH_PIE != 0;
    if !pie {
        notes.push("Mach-O MH_PIE flag not set".into());
    }

    let _ncmds = read_u32(data, 0x10, le).unwrap_or(0) as usize;
    let sizeofcmds = read_u32(data, 0x14, le).unwrap_or(0) as usize;
    let mut off: usize = 0x20;
    let end = off.saturating_add(sizeofcmds).min(data.len());

    let mut unwind = false;
    while off + 8 <= end {
        let cmd = read_u32(data, off, le).unwrap_or(0);
        let cmdsize = read_u32(data, off + 4, le).unwrap_or(0) as usize;
        if cmdsize < 8 {
            break;
        }
        if cmd == 0x19 && scan_mach_o_segment_64(data, off, cmdsize, le) {
            unwind = true;
            break;
        }
        off = off.saturating_add(cmdsize);
    }

    if !unwind {
        notes.push("no __eh_frame / __unwind_info section in LC_SEGMENT_64".into());
    }

    let ok = pie && unwind;
    BinaryHonestyReport {
        path: path.into(),
        format: "mach-o",
        pie,
        unwind_tables: unwind,
        ok,
        notes,
    }
}

fn scan_mach_o_segment_64(data: &[u8], cmd_off: usize, cmdsize: usize, le: bool) -> bool {
    if cmdsize < 72 {
        return false;
    }
    let nsects = read_u32(data, cmd_off + 64, le).unwrap_or(0) as usize;
    let mut sect_off = cmd_off + 72;
    for _ in 0..nsects {
        if sect_off + 80 > data.len() || sect_off + 80 > cmd_off + cmdsize {
            break;
        }
        let sectname = read_fixed_str(data, sect_off, 16);
        let segname = read_fixed_str(data, sect_off + 16, 16);
        if (segname.starts_with("__TEXT") || segname.starts_with("__DATA") || segname == "__LD")
            && (sectname == "__eh_frame" || sectname == "__unwind_info")
        {
            return true;
        }
        sect_off += 80;
    }
    false
}

fn read_fixed_str(data: &[u8], off: usize, len: usize) -> &str {
    let slice = data.get(off..off + len).unwrap_or(&[]);
    let end = slice.iter().position(|&b| b == 0).unwrap_or(len);
    std::str::from_utf8(&slice[..end]).unwrap_or("")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::process::Command;

    #[test]
    fn honesty_on_current_test_binary() {
        let exe = std::env::current_exe().expect("exe");
        let report = verify_binary_honesty(&exe);
        assert_eq!(
            report.format,
            if cfg!(target_os = "macos") {
                "mach-o"
            } else {
                "elf"
            }
        );
        assert!(
            report.pie,
            "test binaries should be PIE: {:?}",
            report.notes
        );
        assert!(
            report.unwind_tables,
            "test binaries should retain unwind: {:?}",
            report.notes
        );
        assert!(report.ok);
    }

    #[test]
    fn mach_o_flags_use_header_flags_not_reserved_word() {
        for le in [true, false] {
            let mut data = vec![0_u8; 32 + 152];
            let put = |data: &mut [u8], off: usize, value: u32| {
                data[off..off + 4].copy_from_slice(&if le {
                    value.to_le_bytes()
                } else {
                    value.to_be_bytes()
                });
            };
            put(&mut data, 0, MH_MAGIC_64);
            put(&mut data, 0x18, MH_PIE);
            put(&mut data, 0x10, 1);
            put(&mut data, 0x14, 152);
            put(&mut data, 32, 0x19);
            put(&mut data, 36, 152);
            put(&mut data, 32 + 64, 1);
            data[104..114].copy_from_slice(b"__eh_frame");
            data[120..126].copy_from_slice(b"__TEXT");
            assert!(verify_mach_o("fixture", &data, le).ok);
            put(&mut data, 0x18, 0);
            put(&mut data, 0x1c, MH_PIE);
            assert!(!verify_mach_o("fixture", &data, le).pie);
            data[104..120].fill(0);
            assert!(!verify_mach_o("fixture", &data, le).unwind_tables);
        }
    }

    #[test]
    fn non_elf_fails() {
        let dir = std::env::temp_dir();
        let path = dir.join("bloodrust_honesty_not_elf.bin");
        fs::File::create(&path)
            .unwrap()
            .write_all(b"not an elf")
            .unwrap();
        let report = verify_binary_honesty(&path);
        assert!(!report.ok);
        let _ = fs::remove_file(path);
    }

    #[test]
    fn release_binary_honesty_when_built() {
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Cargo.toml");
        if !manifest.exists() {
            return;
        }
        let release =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/release/bloodrust-llama");
        if !release.exists() {
            return;
        }
        let report = verify_binary_honesty(&release);
        assert!(report.pie);
        assert!(report.unwind_tables);
        assert!(report.ok);
    }

    #[test]
    fn compare_readelf_pie_when_available() {
        let exe = std::env::current_exe().unwrap();
        let report = verify_binary_honesty(&exe);
        if Command::new("readelf")
            .arg("-h")
            .arg(&exe)
            .output()
            .is_err()
        {
            return;
        }
        let out = Command::new("readelf")
            .args(["-h", "-W"])
            .arg(&exe)
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout);
        if text.contains("DYN") {
            assert!(report.pie);
        }
    }
}
