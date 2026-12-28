use super::super::super::rational;
use eqfind_core::linalg::{dot, lstsq_gelsy, norm, qr};
use eqfind_core::{Columns, Expr, Mat};

struct Monomial {
    a: usize,
    b: usize,
    p: i64,
    q: i64,
    values: Vec<f64>,
}
impl Monomial {
    fn expr(&self) -> Expr {
        Expr::sym(self.a).powi(self.p) * Expr::sym(self.b).powi(self.q)
    }
}

fn fit(x: &Mat, cols: &Columns, y: &[f64], m: Expr) -> Option<Expr> {
    let d = x.cols();
    let v = cols.eval(&m);
    let weight: Vec<_> = y.iter().map(|t| 1. / (1. + t.abs())).collect();
    let a = Mat::from_fn(x.rows(), d + 2, |i, j| {
        weight[i]
            * if j == d + 1 {
                v[i]
            } else if j == d {
                1.
            } else {
                x[(i, j)]
            }
    });
    if !a.is_finite() {
        return None;
    }
    let rhs: Vec<_> = y.iter().zip(weight).map(|(v, w)| v * w).collect();
    let fit = lstsq_gelsy(&a, &rhs, Some(1e-12)).ok()?;
    if fit.rank <= d + 1 || !a.row_iter().zip(&rhs).all(|(r, t)| (dot(r, &fit.x) - t).abs() < 1e-10) {
        return None;
    }
    let terms = Expr::inputs(d).into_iter().chain([Expr::one(), m]);
    let cutoff = norm(&rhs) * 1e-11;
    let law = Expr::sum(terms.zip(fit.x).zip(a.col_norms()).filter_map(|((t, c), s)| (c.abs() * s > cutoff).then(|| rational(c) * t)));
    cols.eval(&law).iter().zip(y).all(|(p, y)| (p - y).abs() < 1e-10 * (1. + y.abs())).then_some(law)
}

pub(super) fn propose(x: &Mat, cols: &Columns, y: &[f64]) -> Option<Expr> {
    let d = x.cols();
    let n = d + 3;
    let a = Mat::from_fn(n, n, |i, j| {
        if j < d {
            x[(i, j)]
        } else if j == d {
            1.
        } else {
            f64::from(i == j)
        }
    });
    let q = qr(&a).0.t();
    let a = q.row(n - 1);
    let b = q.row(n - 2);
    let square: Vec<_> = y.iter().map(|t| t * t).collect();
    let mut monomials = Vec::new();
    for i in 0..d {
        for j in 0..=i {
            for k in 1..=4 {
                let mut add = |p: i64, q: i64| {
                    let values = (0..n).map(|r| x[(r, i)].powi(p as i32) * x[(r, j)].powi(q as i32)).collect();
                    monomials.push(Monomial { a: i, b: j, p, q, values });
                };
                if i == j {
                    add(k, 0);
                } else {
                    add(k, k);
                    if k > 1 {
                        add(k, 1);
                        add(1, k);
                    }
                }
            }
        }
    }
    let mut contrast = vec![0.; n];
    for (root, target) in [(false, y), (true, square.as_slice())] {
        if root && y.iter().any(|v| *v < 0.) {
            continue;
        }
        let u = dot(a, &target[..n]);
        let v = dot(b, &target[..n]);
        if u.hypot(v) < 1e-12 * norm(&target[..n]) {
            continue;
        }
        for den in &monomials {
            if den.values.contains(&0.) {
                continue;
            }
            for k in 0..n {
                contrast[k] = (u * b[k] - v * a[k]) / den.values[k];
            }
            for num in &monomials {
                if num.a == den.a || num.b == den.b || num.b == den.a || num.a == den.b {
                    continue;
                }
                let mut defect = 0.;
                let mut size = 0.;
                for (p, q) in num.values.iter().zip(&contrast) {
                    let term = p * q;
                    defect += term;
                    size += term.abs();
                }
                if defect.abs() < 1e-10 * size
                    && let Some(law) = fit(x, cols, target, num.expr() / den.expr())
                {
                    return Some(if root { law.sqrt() } else { law });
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
    fn free_affine_trend_under_a_radical() {
        let x = Mat::from_vec(120, 5, Generator::new(192).uniform_vec(0.3, 4., 600));
        let cols = Columns::new(&x);
        let law = parse("sqrt(2.16+x0+0.38*x3+0.51*x2**3*x4**3/(x1**2*x0))").unwrap();
        let y = cols.eval(&law);
        let found = propose(&x, &cols, &y).unwrap();
        assert!(eqfind_core::check::fvu(&cols.eval(&found), &y).unwrap() < 1e-22);
    }
}
