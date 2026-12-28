#![allow(clippy::needless_range_loop)]

mod expression;
mod kernel;
mod math;
mod model;
mod random;
mod safetensors;
mod sample;

use expression::expression;

use eqfind_core::Mat;
use eqfind_npyrand::Generator;
use model::{COLUMNS, Cross, Network, POSITIONS};
use std::collections::HashSet;
use std::fmt;
use std::path::Path;

const REPO: &str = "psaegert/flash-ansr-v25.0-T8-120M";
const REVISION: &str = "4e181f36611dd58c484c13f13c0cd371e3c69c91";
const WEIGHTS: &str = "f30a3e0de593cf9d71caaee4912bc11a27df326fa464cf27099cbad067153da4";

#[derive(Debug)]
pub enum LoadError {
    Io(std::io::Error),
    Digest { found: String },
    Format(String),
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoadError::Io(e) => write!(f, "cannot read the checkpoint: {e}"),
            LoadError::Digest { .. } => write!(f, "expected {REPO} at {REVISION}"),
            LoadError::Format(what) => write!(f, "malformed checkpoint: {what}"),
        }
    }
}

impl std::error::Error for LoadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            LoadError::Io(e) => Some(e),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProposeError {
    Sampling,
    Table,
}

impl fmt::Display for ProposeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            ProposeError::Sampling => "invalid sampling configuration",
            ProposeError::Table => "expected a finite table with at most 17 inputs",
        })
    }
}

impl std::error::Error for ProposeError {}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    pub draws: usize,
    pub seed: u64,
    pub temperature: f64,
    pub length: usize,
    pub batch: usize,
    pub elementary: bool,
}

impl Default for Sampling {
    fn default() -> Self {
        Self { draws: 512, seed: 4771, temperature: 1., length: 96, batch: 512, elementary: false }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Batch {
    order: Vec<usize>,
    draws: usize,
    seed: u64,
}

impl Sampling {
    fn validate(&self) -> Result<(), ProposeError> {
        if self.draws < 1 || self.batch < 1 || !(5..=POSITIONS).contains(&self.length) || self.temperature <= 0. || self.temperature.is_nan() {
            return Err(ProposeError::Sampling);
        }
        Ok(())
    }

    fn batches(&self, inputs: usize) -> Result<Vec<Batch>, ProposeError> {
        self.validate()?;
        let mut rng = Generator::new(self.seed);
        let mut out = Vec::with_capacity(self.draws.div_ceil(self.batch));
        for start in (0..self.draws).step_by(self.batch) {
            let order = if start == 0 { (0..inputs).collect() } else { rng.permutation(inputs) };
            let seed = rng.integers(0, 1 << 32) as u64;
            out.push(Batch { order, draws: self.batch.min(self.draws - start), seed });
        }
        Ok(out)
    }
}

fn programs<'a>(passes: impl IntoIterator<Item = (&'a Batch, &'a [Vec<u16>])>) -> Vec<Vec<String>> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for (batch, rows) in passes {
        let labels: Vec<String> = batch.order.iter().map(|j| format!("x{}", j + 1)).collect();
        for row in rows {
            if let Some(program) = expression(row, &labels)
                && seen.insert(program.clone())
            {
                out.push(program);
            }
        }
    }
    out
}

pub struct Proposer {
    network: Network,
}

const _: fn() = || {
    fn shared<T: Send + Sync>() {}
    shared::<Proposer>();
};

impl Proposer {
    pub fn open(path: impl AsRef<Path>) -> Result<Proposer, LoadError> {
        let path = path.as_ref();
        let file = if path.is_dir() { path.join("model.safetensors") } else { path.to_path_buf() };
        let bytes = std::fs::read(file).map_err(LoadError::Io)?;
        let (found, network) = rayon::join(|| safetensors::sha256(&bytes), || safetensors::Tensors::parse(&bytes).and_then(|tensors| Network::load(&tensors)));
        if found != WEIGHTS {
            return Err(LoadError::Digest { found });
        }
        Ok(Proposer { network: network? })
    }

    fn memory(&self, x: &Mat, y: &[f64]) -> Result<Option<Cross>, ProposeError> {
        if x.cols() >= COLUMNS || y.len() != x.rows() || !x.is_finite() || !y.iter().all(|v| v.is_finite()) {
            return Err(ProposeError::Table);
        }
        Ok((x.rows() > 0).then(|| self.network.memory(x.rows(), |i| (x.row(i), y[i]))))
    }

    fn sample(&self, x: &Mat, y: &[f64], sampling: &Sampling) -> Result<Vec<Vec<u16>>, ProposeError> {
        sampling.validate()?;
        Ok(match self.memory(x, y)? {
            Some(cross) => sample::sample(&self.network, &cross, x.cols(), sampling),
            None => vec![Vec::new(); sampling.draws],
        })
    }

    pub fn propose(&self, x: &Mat, y: &[f64], sampling: &Sampling) -> Result<Vec<Vec<String>>, ProposeError> {
        let batches = sampling.batches(x.cols())?;
        let mut sequences = Vec::with_capacity(batches.len());
        for (index, batch) in batches.iter().enumerate() {
            let permuted;
            let table = if index == 0 {
                x
            } else {
                permuted = x.select_cols(&batch.order);
                &permuted
            };
            sequences.push(self.sample(table, y, &Sampling { draws: batch.draws, seed: batch.seed, ..*sampling })?);
        }
        Ok(programs(batches.iter().zip(&sequences).map(|(batch, rows)| (batch, rows.as_slice()))))
    }
}
