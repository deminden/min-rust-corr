//! Build the output sinks for a run and finalise them (including the
//! v0.2 `.tar.gz` layout under `--legacy-tar`).

use crate::args::{Cli, Format};
use crate::naming::pvalue_path;
use crate::output::{Cells, EdgeFilter, EdgesSink, MatrixPair, MatrixSink, NpyWriter, Out, Sink, TsvWriter};
use anyhow::{Context, Result, bail};
use same_file::Handle;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Labels and shape of the output matrix.
pub struct Shape {
    pub row_ids: Arc<Vec<String>>,
    pub col_ids: Arc<Vec<String>>,
    pub cells: Cells,
    pub with_p: bool,
}

/// Planned output files.
pub struct Plan {
    /// Correlation file (or the archive under `--legacy-tar`).
    pub corr: PathBuf,
    /// P-value file, when requested.
    pub pvalues: Option<PathBuf>,
    legacy: Option<Legacy>,
}

struct Legacy {
    archive: PathBuf,
    staging: tempfile::TempDir,
}

fn ext(f: Format) -> &'static str {
    match f {
        Format::Tsv => "tsv",
        Format::TsvGz => "tsv.gz",
        Format::Npy => "npy",
        Format::Edges => "edges.tsv.gz",
    }
}

/// Decide output paths. `legacy_base`/`base` are the name stems.
pub fn plan(cli: &Cli, base: &str, legacy_base: &str, method: &str, with_p: bool) -> Result<Plan> {
    let o = &cli.output;
    if o.legacy_tar {
        let tsv = format!("{legacy_base}_{method}_correlations.tsv");
        let ptsv = format!("{legacy_base}_{method}_pvalues.tsv");
        let tar = PathBuf::from(format!("{legacy_base}_{method}_correlations.tar.gz"));
        // Fixed .partial names can belong to someone else or another run.
        let staging = tempfile::Builder::new()
            .prefix(".mincorr-")
            .tempdir_in(".")
            .context("cannot create a staging directory for --legacy-tar")?;
        return Ok(Plan {
            corr: staging.path().join(tsv),
            pvalues: with_p.then(|| staging.path().join(ptsv)),
            legacy: Some(Legacy { archive: tar, staging }),
        });
    }
    let corr = match &o.output {
        Some(p) => p.clone(),
        None => PathBuf::from(format!("{base}_{method}_correlations.{}", ext(o.format))),
    };
    if corr.as_os_str() == "-" && (with_p || !matches!(o.format, Format::Tsv | Format::TsvGz | Format::Edges))
    {
        bail!("-o - (stdout) supports text formats without --with-pvalues only");
    }
    let pvalues = (with_p && o.format != Format::Edges).then(|| pvalue_path(&corr));
    Ok(Plan { corr, pvalues, legacy: None })
}

/// Fail early, before a possibly long computation, when an output cannot be
/// created. Existing files are neither truncated nor created here; special
/// files such as pipes are left alone.
pub fn check_writable(cli: &Cli, plan: &Plan) -> Result<()> {
    // A derived p-value name can alias an input or the other output, even
    // through a hard link. Compare open files before building either sink.
    let inputs = std::iter::once(&cli.input)
        .chain(&cli.covariates)
        .chain(&cli.subset_a.file)
        .chain(&cli.subset_b.file);
    let mut files = Vec::new();
    for path in inputs.filter(|p| p.is_file()) {
        let handle = Handle::from_path(path).with_context(|| format!("cannot check {}", path.display()))?;
        files.push((path, handle));
    }
    let outputs =
        std::iter::once(&plan.corr).chain(&plan.pvalues).chain(plan.legacy.iter().map(|l| &l.archive));
    for path in outputs.filter(|p| p.as_os_str() != "-") {
        let context = || format!("cannot create {}", path.display());
        match std::fs::metadata(path) {
            Ok(m) if m.is_dir() => bail!("{}: is a directory", context()),
            Ok(m) if m.is_file() => {
                let file = std::fs::OpenOptions::new().write(true).open(path).with_context(context)?;
                let handle = Handle::from_file(file).with_context(context)?;
                if let Some((other, _)) = files.iter().find(|(_, h)| *h == handle) {
                    bail!("{}: same file as {}", context(), other.display());
                }
                files.push((path, handle));
            }
            Ok(_) => {}
            Err(e) if e.kind() != std::io::ErrorKind::NotFound || path.is_symlink() => {
                return Err(e).with_context(context);
            }
            Err(_) => {
                let dir = path.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
                if !dir.is_dir() {
                    bail!("{}: no such directory", context());
                }
            }
        }
    }
    Ok(())
}

fn matrix_sink(cli: &Cli, path: &Path, s: &Shape) -> Result<Box<dyn MatrixSink>> {
    let fmt = if cli.output.legacy_tar { Format::Tsv } else { cli.output.format };
    let gz = fmt == Format::TsvGz && path.as_os_str() != "-";
    let out = Out::create(path, false)?;
    Ok(match fmt {
        Format::Npy => Box::new(NpyWriter::new(out, s.row_ids.len(), s.col_ids.len())?),
        _ => Box::new(TsvWriter::new(out, s.row_ids.clone(), &s.col_ids, cli.output.digits, gz)?),
    })
}

/// Create the sink for a plan.
pub fn build(cli: &Cli, plan: &Plan, s: &Shape) -> Result<Box<dyn Sink>> {
    let o = &cli.output;
    if o.format == Format::Edges && !o.legacy_tar {
        let filter = EdgeFilter { min_abs_r: o.min_abs_r, max_p: o.max_p, top_k: o.top_k };
        let out = Out::create(&plan.corr, plan.corr.as_os_str() != "-")?;
        let e =
            EdgesSink::new(out, s.row_ids.clone(), s.col_ids.clone(), s.cells, s.with_p, filter, o.digits)?;
        return Ok(Box::new(e));
    }
    let corr = matrix_sink(cli, &plan.corr, s)?;
    let pvalues = plan.pvalues.as_ref().map(|p| matrix_sink(cli, p, s)).transpose()?;
    Ok(Box::new(MatrixPair { corr, pvalues }))
}

/// Move finished files into place (legacy archive) and list the outputs.
pub fn finalize(plan: Plan) -> Result<Vec<PathBuf>> {
    let Some(legacy) = plan.legacy else {
        return Ok(std::iter::once(plan.corr).chain(plan.pvalues).collect());
    };
    let file = std::fs::File::create(&legacy.archive)?;
    let mut b = tar::Builder::new(flate2::write::GzEncoder::new(file, flate2::Compression::default()));
    for path in std::iter::once(&plan.corr).chain(&plan.pvalues) {
        b.append_path_with_name(path, path.strip_prefix(legacy.staging.path())?)?;
    }
    b.into_inner()?.finish()?;
    legacy.staging.close()?;
    Ok(vec![legacy.archive])
}
