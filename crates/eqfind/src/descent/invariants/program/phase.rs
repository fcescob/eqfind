use super::super::super::rational;
use eqfind_core::linalg::{dot, lstsq_gelsy, mean, norm};
use eqfind_core::{Columns, Expr, Mat};

const N: usize = 9;
type Probe = [f64; N];

fn contrast(mut v: Probe) -> Probe {
    let c = mean(&v);
    for t in &mut v {
        *t -= c;
    }
    v
}

struct Pair {
    common: [usize; 2],
    a: usize,
    b: usize,
    u: usize,
    v: usize,
    uu: f64,
    uv: f64,
    vv: f64,
    det: f64,
}

fn dictionary(axes: &[Probe]) -> (Vec<Probe>, Vec<Pair>) {
    let mut columns = Vec::new();
    let mut out = Vec::new();
    for i in 0..axes.len() {
        for j in 0..=i {
            let start = columns.len();
            columns.extend(axes.iter().skip(1).map(|w| contrast(std::array::from_fn(|r| w[r] * axes[i][r] * axes[j][r]))));
            let cols = &columns[start..];
            for (a, &u) in cols.iter().enumerate() {
                for (b, &v) in cols[..a].iter().enumerate() {
                    let uu = dot(&u, &u);
                    let uv = dot(&u, &v);
                    let vv = dot(&v, &v);
                    let det = uu * vv - uv * uv;
                    if det > 1e-10 * uu * vv {
                        out.push(Pair { common: [i, j], a: a + 1, b: b + 1, u: start + a, v: start + b, uu, uv, vv, det });
                    }
                }
            }
        }
    }
    (columns, out)
}

fn reconstruct(target: &Probe, atoms: &[Probe], pair: &Pair, mask: Expr, sine: bool, cols: &Columns, z: &[f64]) -> Option<Expr> {
    let [u, v] = pair.common;
    let mat = Mat::from_fn(N, 3, |r, j| if j == 0 { 1. } else { atoms[u][r] * atoms[v][r] * atoms[if j == 1 { pair.a } else { pair.b }][r] });
    let fit = lstsq_gelsy(&mat, target, Some(1e-12)).ok()?;
    let atom = |j| if j == 0 { Expr::one() } else { Expr::sym(j - 1) };
    let mut scale = 1.;
    for _ in 0..=8 {
        let value = |j: usize| rational((fit.x[j] * scale).round() / scale);
        let p = value(0) + atom(u) * atom(v) * (value(1) * atom(pair.a) + value(2) * atom(pair.b));
        let t = (&mask * p).sqrt();
        let wave = if sine { t.sin() } else { t.cos() };
        let pred = cols.eval(&wave);
        for sign in [1i64, -1] {
            if pred.iter().zip(z).all(|(a, b)| (sign as f64 * a - b).abs() < 2e-11) {
                return Some(sign * &wave);
            }
        }
        scale *= 10.;
    }
    None
}

pub(super) fn propose(x: &Mat, z: &[f64]) -> Option<Expr> {
    if z.iter().any(|a| a.abs() > 1. + 1e-9) {
        return None;
    }
    let cols = Columns::new(x);
    let mut domains = vec![Expr::one()];
    for i in 0..x.cols() {
        for j in 0..x.cols() {
            if i == j {
                continue;
            }
            for sign in [1i64, -1] {
                if sign == 1 && i < j {
                    continue;
                }
                if x.row_iter().all(|r| r[i] + sign as f64 * r[j] > 0.) {
                    domains.push((Expr::sym(i) + sign * &Expr::sym(j)).sqrt());
                }
            }
        }
    }
    for j in 0..x.cols() {
        for sign in [1i64, -1] {
            if !x.col_iter(j).any(|t| t * (sign as f64) < -2.) {
                continue;
            }
            let mut order: Vec<_> = (0..x.rows()).collect();
            order.select_nth_unstable_by(N, |&a, &b| (x[(a, j)] * sign as f64).total_cmp(&(x[(b, j)] * sign as f64)));
            let rows = &order[..N];
            let sine = rows.iter().filter(|&&r| z[r].abs() < 0.45).count() >= N - 1;
            let cos = rows.iter().filter(|&&r| z[r].abs() > 0.93).count() >= N - 1;
            if !sine && !cos {
                continue;
            }
            let lift: Probe = std::array::from_fn(|r| {
                let v = z[rows[r]].abs().min(1.);
                let angle = if sine { v.asin() } else { v.acos() };
                angle * angle * (-(sign as f64) * x[(rows[r], j)]).exp()
            });
            let mut axes = vec![[1.; N]];
            axes.extend((0..x.cols()).map(|i| std::array::from_fn(|r| x[(rows[r], i)])));
            let (columns, pairs) = dictionary(&axes);
            let mut correlations = vec![0.; columns.len()];
            for domain in &domains {
                let h = cols.eval(domain);
                for (k, axis) in axes.iter().enumerate() {
                    let target: Probe = std::array::from_fn(|r| lift[r] * h[rows[r]] / axis[r]);
                    let t = contrast(target);
                    let energy = dot(&t, &t);
                    if !(1e-18..1e40).contains(&energy) {
                        continue;
                    }
                    for (c, column) in correlations.iter_mut().zip(&columns) {
                        *c = dot(&t, column);
                    }
                    for p in &pairs {
                        let a = correlations[p.u];
                        let b = correlations[p.v];
                        let g = (p.vv * a - p.uv * b) / p.det;
                        let f = (p.uu * b - p.uv * a) / p.det;
                        if a * g + b * f < (1. - 1e-10) * energy {
                            continue;
                        }
                        let defect: Probe = std::array::from_fn(|r| t[r] - g * columns[p.u][r] - f * columns[p.v][r]);
                        if norm(&defect) > 1e-7 * energy.sqrt() {
                            continue;
                        }
                        let m = if k == 0 { Expr::one() } else { Expr::sym(k - 1) };
                        let mask = m * (sign * &Expr::sym(j)).exp() / domain;
                        if let Some(law) = reconstruct(&target, &axes, p, mask, sine, &cols, z) {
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
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    #[test]
    fn distant_turns_do_not_set_the_training_branches() {
        let draw = |seed| {
            let mut x = Mat::from_vec(128, 5, Generator::new(seed).uniform_vec(0.35, 3.8, 640));
            let mut rng = Generator::new(seed + 1);
            x.set_col(1, &rng.uniform_vec(-10., 10., 128));
            x
        };
        let law = parse("sin(sqrt(exp(x1)*x3*(2.18+x0*x2*(0.337*x0+1.293*x4))/sqrt(x2+x4)))").unwrap();
        let x = draw(102);
        let mut y = Columns::new(&x).eval(&law);
        let solution = propose(&x, &y).unwrap();
        let test = Columns::new(&draw(142));
        assert!(test.eval(&solution).iter().zip(test.eval(&law)).all(|(p, y)| (p - y).abs() < 1e-10));
        let far = x.col_iter(1).position(|v| v > 8.).unwrap();
        y[far] *= -1.;
        assert!(propose(&x, &y).is_none());
    }
}
