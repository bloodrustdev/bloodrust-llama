use std::io::Write;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        return Err("usage: metal_logits MODEL OUTPUT TOKEN_ID...".into());
    }
    let mut model = engine::Model::open(&args[1])?;
    model.config.context_length = 2048;
    let mut engine = model.engine(engine::default_engine_options(Some(1), false))?;
    engine.enable_metal()?;
    let mut logits = Vec::new();
    for (pos, token) in args[3..].iter().enumerate() {
        logits = engine.forward_token(token.parse()?, pos)?.to_vec();
    }
    let mut output = std::fs::File::create(&args[2])?;
    for logit in logits {
        output.write_all(&logit.to_le_bytes())?;
    }
    Ok(())
}
