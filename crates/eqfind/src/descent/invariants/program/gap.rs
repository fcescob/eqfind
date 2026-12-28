use super::super::super::rational;
use eqfind_core::linalg::{dot, lstsq_gelsy, norm, ptp, qr};
use eqfind_core::{Columns, Expr, Mat};

const K: usize = 7;
type Point = [f64; K];

struct Pole {
    term: Expr,
    point: Point,
    residual: Point,
    norm_sq: f64,
}

fn fit(cols: &Columns, z: &[f64], basis: &[Expr], pole: &Expr, wave: &Expr) -> Option<Expr> {
    let terms: Vec<_> = basis.iter().chain([pole, wave]).collect();
    let a = Mat::from_cols(&terms.iter().map(|t| cols.eval(t)).collect::<Vec<_>>());
    let fit = lstsq_gelsy(&a, z, Some(1e-12)).ok()?;
    if fit.rank < terms.len() {
        return None;
    }
    let cutoff = norm(z) * 1e-11;
    let law = Expr::sum(terms.into_iter().zip(fit.x).zip(a.col_norms()).filter(|&((_, c), size)| c.abs() * size > cutoff).map(|((t, c), _)| rational(c) * t));
    cols.eval(&law).iter().zip(z).all(|(p, y)| (p - y).abs() < 1e-10 * (1. + y.abs())).then_some(law)
}

fn mixture(x: &Mat, cols: &Columns, z: &[f64], gate: &Expr) -> Option<Expr> {
    let axes = Expr::inputs(x.cols());
    let mut basis = vec![Expr::one()];
    let mut products = Vec::new();
    for (i, u) in axes.iter().enumerate() {
        basis.extend([u.clone(), u.sin(), u.cos()]);
        products.extend(axes[..=i].iter().map(|v| v * u));
    }
    basis.extend_from_slice(&products);
    let n = K + basis.len();
    let terms: Vec<_> = basis.iter().map(|b| cols.eval(b)).collect();
    let a = Mat::from_fn(n, n, |i, j| if j < basis.len() { terms[j][i] } else { f64::from(i == j) });
    let q = qr(&a).0.t();
    let sketch = |v: &[f64]| -> Point { std::array::from_fn(|j| dot(q.row(basis.len() + j), &v[..n])) };
    let target = sketch(z);
    let mut poles = Vec::new();
    for p in &products {
        let den = gate + p;
        let values = cols.eval(&den);
        if values.contains(&0.) {
            continue;
        }
        for (i, u) in axes.iter().enumerate() {
            let v: Vec<_> = (0..n).map(|r| x[(r, i)] / values[r]).collect();
            let point = sketch(&v);
            let norm_sq = dot(&point, &point);
            if !(1e-20..1e30).contains(&norm_sq) {
                continue;
            }
            let gain = dot(&point, &target) / norm_sq;
            let residual = std::array::from_fn(|i| target[i] - gain * point[i]);
            poles.push(Pole { term: u / &den, point, residual, norm_sq });
        }
    }
    let mut values = vec![0.; n];
    for p in &products {
        let v = cols.eval(p);
        for (i, u) in axes.iter().enumerate() {
            for (j, w) in axes.iter().enumerate() {
                if cols.col(j).contains(&0.) {
                    continue;
                }
                for sign in [1i64, -1] {
                    for cosine in [false, true] {
                        for r in 0..n {
                            let angle = (v[r] + sign as f64 * x[(r, i)]) / x[(r, j)];
                            values[r] = if cosine { angle.cos() } else { angle.sin() };
                        }
                        let point = sketch(&values);
                        let energy = dot(&point, &point);
                        for pole in &poles {
                            let cross = dot(&point, &pole.point);
                            let projected = energy - cross * cross / pole.norm_sq;
                            if projected > 1e-18 && dot(&point, &pole.residual).powi(2) >= (1. - 1e-10) * projected * dot(&pole.residual, &pole.residual) {
                                let angle = (p + sign * u) / w;
                                let wave = if cosine { angle.cos() } else { angle.sin() };
                                if let Some(law) = fit(cols, z, &basis, &pole.term, &wave) {
                                    return Some(law);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

pub(super) fn propose(x: &Mat, cols: &Columns, y: &[f64]) -> Option<Expr> {
    for (j, u) in Expr::inputs(x.cols()).iter().enumerate() {
        if ptp(cols.col(j)) <= std::f64::consts::TAU {
            continue;
        }
        for wave in [u.cos(), u.sin()] {
            if !cols.eval(&wave).iter().all(|v| *v > 0.) {
                continue;
            }
            let gate = wave.log().powi(2);
            if cols.col(j).iter().all(|&v| v > 0. && v != 1.) {
                let z: Vec<_> = y.iter().zip(cols.col(j)).map(|(y, x)| y / x.ln()).collect();
                if let Some(inner) = mixture(x, cols, &z, &gate) {
                    return Some(u.log() * inner);
                }
            }
            if let Some(inner) = mixture(x, cols, y, &gate) {
                return Some(inner);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;
    #[test]
    fn shared_input_in_a_background_wave_and_pole() {
        let mut x = Mat::from_vec(128, 4, Generator::new(614).uniform_vec(-5., 5., 512));
        for i in 0..128 {
            x[(i, 2)] = x[(i, 2)] * 0.25 + std::f64::consts::TAU * (i % 2) as f64;
        }
        let law = parse("0.83*x3/(x0*x1+log(cos(x2))**2)-2.11*cos((x0*x3-x2)/x1)+x1*x2+0.38*sin(x0)").unwrap();
        let cols = Columns::new(&x);
        let mut y = cols.eval(&law);
        let found = propose(&x, &cols, &y).unwrap();
        assert!(eqfind_core::check::fvu(&cols.eval(&found), &y).unwrap() < 1e-22);
        y[127] += 0.01;
        assert!(propose(&x, &cols, &y).is_none());
    }
}
