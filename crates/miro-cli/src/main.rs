use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use miro_batch::{BatchControl, BatchJob, estimate_batch, run_batch_pipeline};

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
        /// Estimate time and disk space without rendering.
        #[arg(long)]
        dry_run: bool,
        /// Re-render outputs even if matching sidecar hash exists.
        #[arg(long)]
        no_skip: bool,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Render {
            queue,
            out,
            concurrency,
            dry_run,
            no_skip,
        } => {
            let text = std::fs::read_to_string(&queue)
                .with_context(|| format!("read queue {}", queue.display()))?;
            let jobs: Vec<BatchJob> = serde_json::from_str(&text)
                .with_context(|| format!("parse queue JSON {}", queue.display()))?;
            let est = estimate_batch(&jobs);
            println!(
                "Queue: {} job(s), est. {:.1}s, est. {:.1} MiB (concurrency={})",
                est.job_count,
                est.estimated_seconds,
                est.estimated_bytes as f64 / (1024.0 * 1024.0),
                concurrency.max(1)
            );
            if dry_run {
                return Ok(());
            }
            let control = Arc::new(BatchControl::default());
            control
                .overnight_mode
                .store(true, std::sync::atomic::Ordering::Relaxed);
            let summary = run_batch_pipeline(jobs, out, !no_skip, control, |ev| {
                println!(
                    "[{}] {} ({} ms)",
                    ev.job_id,
                    ev.state.display_text(),
                    ev.render_ms
                );
            })?;
            println!(
                "Finished in {:.2}s: {} done, {} skipped, {} failed, {} cancelled.",
                summary.elapsed_ms as f64 / 1000.0,
                summary.completed,
                summary.skipped,
                summary.failed,
                summary.cancelled
            );
        }
    }
    Ok(())
}
