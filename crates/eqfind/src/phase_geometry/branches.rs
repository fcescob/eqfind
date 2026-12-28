use super::{Atom, Expr, Mat, affine_cauchy, all_finite, max_abs, median, ptp};

mod domain;
mod section;
mod sheets;

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(1..=6).contains(&x.cols()) || y.len() < 96 || y.len() != x.rows() || !x.is_finite() {
        return None;
    }
    let mut budget = 7;
    descend(x, y, 0, &mut budget)
}

const ROOT: u8 = 1;
const EXP: u8 = 2;
const FACTOR: u8 = 4;

fn descend(x: &Mat, y: &[f64], path: u8, budget: &mut usize) -> Option<Expr> {
    if *budget == 0 || !all_finite(y) || ptp(y) == 0. {
        return None;
    }
    *budget -= 1;
    let size = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>());
    if !size.is_normal() {
        return None;
    }
    let sign = if y.iter().all(|&v| v >= 0.) {
        1
    } else if y.iter().all(|&v| v <= 0.) {
        -1
    } else {
        0
    };
    let peak = max_abs(y);
    if sign != 0
        && peak >= 6. * size
        && x.cols() <= 4
        && let Some(law) = affine_cauchy::one_sided(x, y)
    {
        return Some(law);
    }
    if path & EXP != 0
        && peak >= 8. * size
        && let Some(law) = super::angular_pencil::propose(x, y)
    {
        return Some(law);
    }
    if (path & ROOT != 0 || peak <= 1. + 1e-11)
        && let Some(law) = sheets::wave(x, y)
    {
        return Some(law);
    }
    if let Some(law) = section::propose(x, y, size) {
        return Some(law);
    }
    if path == 0
        && let Some(law) = domain::propose(x, y, size)
    {
        return Some(law);
    }
    if sign != 0 {
        if sign == 1
            && path == 0
            && y.iter().any(|&v| v < 0.05 * size)
            && let Some(law) = sheets::square(x, y, size)
        {
            return Some(law);
        }
        if path & ROOT == 0 && peak < f64::MAX.sqrt() {
            let z: Vec<_> = y.iter().map(|t| t * t).collect();
            if let Some(child) = descend(x, &z, path | ROOT, budget) {
                return Some(sign * &child.sqrt());
            }
        }
        if path & (EXP | ROOT) == 0 && !y.contains(&0.) {
            let z: Vec<_> = y.iter().map(|t| t.abs().ln()).collect();
            if let Some(child) = descend(x, &z, path | EXP, budget) {
                return Some(sign * &child.exp());
            }
        }
    } else if path & FACTOR == 0 {
        for j in 0..x.cols() {
            let mut orientation = 0.;
            if !y.iter().zip(x.col_iter(j)).all(|(&v, t)| {
                if t == 0. {
                    return false;
                }
                if v == 0. {
                    return true;
                }
                if orientation == 0. {
                    orientation = v.signum() * t.signum();
                }
                v.signum() == orientation * t.signum()
            }) {
                continue;
            }
            for factor in [Atom::Axis(j), Atom::Inverse(j)] {
                let z: Vec<_> = y.iter().zip(x.row_iter()).map(|(&v, row)| v / factor.value(row)).collect();
                if let Some(child) = descend(x, &z, path | FACTOR, budget) {
                    return Some(factor.expr() * child);
                }
            }
        }
        if peak > 12. * size && x.cols() <= 4 {
            for j in 0..x.cols() {
                if !x.col_iter(j).any(|v| v == 0.) {
                    for weight in [Atom::Axis(j), Atom::Inverse(j)] {
                        if let Some(law) = affine_cauchy::weighted(x, y, weight) {
                            return Some(law);
                        }
                    }
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests;
