use std::io::{self, Write};
use std::path::Path;

use gguf::GgufFile;
use tokenizer::Tokenizer;

pub struct Options {
    pub ids: bool,
    pub decode: bool,
}

pub fn run(path: &Path, text: &str, opts: &Options) -> io::Result<()> {
    let model = GgufFile::open(path).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let tok =
        Tokenizer::from_gguf(&model).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

    let mut out = io::stdout().lock();
    if opts.decode {
        let ids = parse_ids(text)?;
        let decoded = tok
            .decode(&ids)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        writeln!(out, "{decoded}")?;
        return Ok(());
    }

    let ids = tok
        .encode(text, false)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

    if opts.ids {
        let rendered: Vec<String> = ids.iter().map(|i| i.to_string()).collect();
        writeln!(out, "{}", rendered.join(" "))?;
    } else {
        writeln!(out, "tokens: {}", ids.len())?;
        for (i, id) in ids.iter().enumerate() {
            let piece = tok.config().id_to_text(*id).unwrap_or("<invalid>");
            writeln!(out, "  [{i}] {id} '{piece}'")?;
        }
    }
    Ok(())
}

fn parse_ids(text: &str) -> io::Result<Vec<u32>> {
    if text.trim().is_empty() {
        return Ok(Vec::new());
    }
    text.split_whitespace()
        .map(|s| {
            s.parse::<u32>()
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid token id"))
        })
        .collect()
}
