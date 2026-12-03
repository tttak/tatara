use clap::{Parser, Subcommand};
use shogi_format::{Color, PackedSfenValue};
use std::{
    error::Error,
    fs::File,
    io::{BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
};
mod features;
mod model;
#[cfg(feature = "cuda")]
mod train;
use features::{MAX_TERMS, extract};
use model::{Model, evaluate};
type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}
#[derive(Subcommand)]
enum Command {
    /// Fit a native Gikou2 parameter file to STM cp labels in 40-byte PSV.
    #[cfg(feature = "cuda")]
    Train(train::Train),
    /// Write the standard 259336912-byte params.bin from an FP32 checkpoint or a template.
    Export {
        #[arg(long, required_unless_present = "resume", conflicts_with = "resume")]
        init: Option<PathBuf>,
        #[arg(long)]
        resume: Option<PathBuf>,
        #[arg(long, requires = "init")]
        zero_values: bool,
        #[arg(long)]
        output: PathBuf,
    },
    /// Print native side-to-move static evaluation in cp for each PSV record.
    Eval {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        positions: Option<u64>,
    },
}
fn source(path: &Path) -> Result<(BufReader<File>, u64)> {
    let f = File::open(path)?;
    let len = f.metadata()?.len();
    if len == 0 || len % 40 != 0 {
        return Err("expected nonempty 40-byte PSV records".into());
    }
    Ok((BufReader::new(f), len / 40))
}

fn main() -> Result<()> {
    match Cli::parse().command {
        #[cfg(feature = "cuda")]
        Command::Train(args) => train::train(args),
        Command::Export {
            resume,
            init,
            zero_values,
            output,
        } => Model::load(
            resume.as_ref().or(init.as_ref()).unwrap(),
            resume.is_some(),
            zero_values,
        )?
        .save(&output, false),
        Command::Eval {
            model,
            input,
            positions,
        } => {
            let model = Model::load(&model, false, false)?;
            let (mut reader, n) = source(&input)?;
            let limit = positions.unwrap_or(n);
            if limit > n {
                return Err("positions exceeds file".into());
            }
            let mut terms = Vec::with_capacity(MAX_TERMS);
            let mut rec = PackedSfenValue::default();
            let mut out = BufWriter::new(std::io::stdout().lock());
            for _ in 0..limit {
                reader.read_exact(rec.as_bytes_mut())?;
                let pos = rec.decode();
                extract(&pos, &mut terms)?;
                let side = if pos.side_to_move == Color::Black {
                    1
                } else {
                    -1
                };
                writeln!(out, "{}", evaluate(&model.base, &terms, side).0)?;
            }
            out.flush()?;
            Ok(())
        }
    }
}
