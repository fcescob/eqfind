mod bank;
mod qr;
mod search;
mod support;
mod witness;

use eqfind_core::linalg::{LinAlgError, max_abs, ptp};
use eqfind_core::{Columns, Expr, Mat};
use eqfind_npyrand::Generator;

use crate::bank::Bank;
use crate::search::{Candidate, Search, Verdict, decode};
use crate::support::{quantile, unique_rows};

struct Sample {
    bank: Bank,
    t: Vec<f64>,
    scale: f64,
}

fn sample(x: &Mat, y: &[f64]) -> Option<Sample> {
    if y.len() < 24 || ptp(y) == 0. {
        return None;
    }
    let rows = unique_rows(x);
    if rows.len() < 24 {
        return None;
    }
    let keep = 384.min(rows.len() - 4.max(rows.len() / 8));
    let mut rows = Generator::new(815).permutation_of(&rows);
    rows.truncate(keep);
    let panel = x.select_rows(&rows);
    let columns = panel.columns();
    let axes: Vec<usize> = (0..x.cols()).filter(|&i| ptp(&columns[i]) != 0. && !columns[..i].contains(&columns[i])).collect();
    let magnitude: Vec<f64> = rows.iter().map(|&i| y[i].abs()).collect();
    let quartile = quantile(&magnitude, 0.75);
    let scale = if quartile != 0. { quartile } else { max_abs(&magnitude) };
    if axes.is_empty() || scale == 0. {
        return None;
    }
    let t: Vec<f64> = rows.iter().map(|&i| y[i] / scale).collect();
    if !t.iter().all(|v| v.powf(3.).is_finite()) || ptp(&t) == 0. {
        return None;
    }
    let bank = Bank::new(&panel.select_cols(&axes), axes.iter().map(|&i| Expr::sym(i)).collect());
    Some(Sample { bank, t, scale })
}

fn search(x: &Mat, y: &[f64]) -> Result<Option<Expr>, LinAlgError> {
    let Some(Sample { bank, t, scale }) = sample(x, y) else { return Ok(None) };
    let table = Columns::new(x);
    let judge = |candidate: Candidate| -> Verdict<Expr> {
        let decoded = match decode(&bank, candidate.carriers, &candidate.recovered.transmission) {
            Ok(decoded) => decoded,
            Err(error) => return Some(Err(error)),
        };
        decoded.as_ref().and_then(|decoded| witness::verify(&bank, &table, y, scale, &candidate, decoded)).map(Ok)
    };
    Search::new(&bank, &t).run(&judge).transpose()
}

pub fn propose(x: &Mat, y: &[f64]) -> Vec<Expr> {
    search(x, y).ok().flatten().into_iter().collect()
}
