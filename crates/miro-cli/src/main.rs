use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};

#[derive(Debug, Parser)]
#[command(name = "miro-cli", version, about = "Headless CLI for Miro")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Run a batch render queue without opening the desktop UI.
    Render {
        /// Path to the batch queue JSON file.
        #[arg(long)]
        queue: PathBuf,
        /// Output directory for rendered images and sidecars.
        #[arg(long)]
        out: PathBuf,
        /// Concurrent GPU render jobs (default 1).
        #[arg(long, default_value_t = 1)]
        concurrency: usize,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Render {
            queue,
            out,
            concurrency,
        } => {
            println!(
                "Batch rendering not implemented yet (Phase 2). Requested queue={}, out={}, concurrency={concurrency}.",
                queue.display(),
                out.display()
            );
        }
    }
    Ok(())
}
