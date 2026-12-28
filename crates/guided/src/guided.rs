use std::fmt;

use eqfind_attention::{Proposal, RANKS, cut_tokens, cuts, structure};
use eqfind_core::Mat;
use eqfind_core::linalg::ptp;
use eqfind_passive::passive;
use eqfind_vector::{Diagnostics, VectorState, blocks};

use crate::support::descending;

#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    Tokens(eqfind_attention::Error),
    Decoder(eqfind_vector::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Tokens(e) => e.fmt(f),
            Error::Decoder(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<eqfind_attention::Error> for Error {
    fn from(e: eqfind_attention::Error) -> Self {
        Error::Tokens(e)
    }
}

impl From<eqfind_vector::Error> for Error {
    fn from(e: eqfind_vector::Error) -> Self {
        Error::Decoder(e)
    }
}

const SPECTRUM: usize = 33;

fn geometric(x: &Mat, y: &[f64]) -> Result<Vec<Proposal>, Error> {
    let tokens = cut_tokens(x, y)?;
    let gaps = |token: usize| -> [f32; 3] {
        let logs = &tokens.row(token)[SPECTRUM..SPECTRUM + 4];
        [0. - logs[1], logs[1] - logs[2], logs[2] - logs[3]]
    };
    let mut results = Vec::new();
    for (c, (a, b)) in cuts(x.cols()).into_iter().enumerate() {
        let (u, v) = (gaps(2 * c), gaps(2 * c + 1));
        for (r, s) in RANKS {
            if r < a.len() && s < b.len() {
                let score = u[r - 1] + v[s - 1] - 0.5 * (r + s - 2) as f32;
                results.push(Proposal { axes: (a.clone(), b.clone()), dimensions: (r, s), mass: score as f64 });
            }
        }
    }
    results.sort_by(|p, q| descending(p.mass, q.mass));
    Ok(results)
}

fn ranked(x: &Mat, y: &[f64], learned: bool) -> Result<Vec<Proposal>, Error> {
    if learned { Ok(structure(x, y)?) } else { geometric(x, y) }
}

pub fn state(x: &Mat, y: &[f64], learned: bool, width: usize) -> Result<Option<VectorState>, Error> {
    if !((4..=8).contains(&x.cols()) && x.rows() >= 112 && ptp(y) != 0.) {
        return Ok(None);
    }
    let mut partial = None;
    for p in ranked(x, y, learned)?.into_iter().take(width) {
        let candidate = if p.dimensions == (1, 1) {
            let Some(chart) = passive::learn(x, y, Some([&p.axes.0, &p.axes.1])).into_iter().next() else { continue };
            let [u, v] = chart.coordinates;
            Some(VectorState::new(chart.axes, [1, 1], [vec![u], vec![v]], chart.expression, Diagnostics::Chart { chart: chart.method }))
        } else {
            let proposal = blocks::Proposal { axes: [p.axes.0, p.axes.1], dimensions: [p.dimensions.0, p.dimensions.1] };
            blocks::learn(x, y, false, Some(&proposal))?
        };
        if let Some(candidate) = candidate {
            if candidate.expression.is_some() {
                return Ok(Some(candidate));
            }
            partial.get_or_insert(candidate);
        }
    }
    Ok(partial)
}
