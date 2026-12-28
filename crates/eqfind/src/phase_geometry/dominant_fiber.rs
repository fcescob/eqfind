use super::{Expr, Mat, dot, finish, max_abs, median, norm, solve};

mod envelope;
mod residue;

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(2..=10).contains(&x.cols()) || y.len() < 80 {
        return None;
    }
    residue::propose(x, y).or_else(|| {
        let model = envelope::fit(x, y)?;
        finish(x, y, max_abs(y), |number| model.emit(number))
    })
}

pub(super) fn predict(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(2..=10).contains(&x.cols()) || y.len() < 80 {
        return None;
    }
    Some(envelope::fit(x, y)?.emit(Expr::float))
}

struct Span {
    q: Vec<Vec<f64>>,
    r: Vec<f64>,
}

impl Span {
    fn new(y: &[f64]) -> Self {
        Self { q: Vec::new(), r: y.to_vec() }
    }

    fn include(&mut self, mut v: Vec<f64>) -> Option<()> {
        let size = norm(&v);
        for _ in 0..2 {
            for q in &self.q {
                let a = dot(q, &v);
                for (u, t) in v.iter_mut().zip(q) {
                    *u -= a * t;
                }
            }
        }
        let len = norm(&v);
        if !len.is_normal() || len <= 1e-11 * size {
            return None;
        }
        for u in &mut v {
            *u /= len;
        }
        let a = dot(&self.r, &v);
        for (u, t) in self.r.iter_mut().zip(&v) {
            *u -= a * t;
        }
        self.q.push(v);
        Some(())
    }

    fn pick<T: Copy>(&self, candidates: impl Iterator<Item = T>, threshold: f64, mut fill: impl FnMut(T, &mut [f64])) -> Option<T> {
        let mut v = vec![0.; self.r.len()];
        let mut best = threshold * threshold * dot(&self.r, &self.r);
        let mut pick = None;
        for id in candidates {
            fill(id, &mut v);
            let raw = dot(&v, &v);
            let len = raw - self.q.iter().map(|q| dot(q, &v).powi(2)).sum::<f64>();
            if len > 1e-12 * raw {
                let gain = dot(&self.r, &v).powi(2) / len;
                if gain > best {
                    pick = Some(id);
                    best = gain;
                }
            }
        }
        pick
    }
}

fn remove(a: &Mat, mut r: Vec<f64>) -> Option<Vec<f64>> {
    let mut work = a.clone();
    let mut rhs = r.clone();
    for step in 0..6 {
        let c = solve(&mut work, &rhs)?;
        for (u, row) in r.iter_mut().zip(a.row_iter()) {
            *u -= dot(row, &c);
        }
        if step == 5 {
            break;
        }
        for (u, t) in rhs.iter_mut().zip(&r) {
            *u = t.abs();
        }
        let scale = median(&rhs);
        if !scale.is_normal() {
            return None;
        }
        for (i, (&v, b)) in r.iter().zip(&mut rhs).enumerate() {
            let w = (0.1 + v.abs() / scale).powf(-0.75);
            *b = v * w;
            for (p, t) in work.row_mut(i).iter_mut().zip(a.row(i)) {
                *p = t * w;
            }
        }
    }
    Some(r)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::{Columns, check::fvu, expr::parse};
    use eqfind_npyrand::Generator;

    fn transfer(d: usize, law: &str) {
        let draw = |seed, width: f64| Mat::from_vec(384, d, Generator::new(seed).uniform_vec(-width, width, 384 * d));
        let truth = parse(law).unwrap();
        let train = draw(659, 1.8);
        let mut y = Columns::new(&train).eval(&truth);
        let formula = propose(&train, &y).unwrap_or_else(|| panic!("lost {law}"));
        let test = Columns::new(&draw(998, 3.2));
        let error = fvu(&test.eval(&formula), &test.eval(&truth)).unwrap();
        assert!(error < 1e-18, "{formula}, extrapolation error {error}");
        y[25] = -y[25];
        assert!(propose(&train, &y).is_none());
    }

    #[test]
    fn weak_oblique_pole_and_slow_wave() {
        transfer(8, "-3000000*x4**2+810*x3*x1-71*x0*x2+5.2*x1*x5*x0+51*x7+0.03*sin(0.25*x3+0.07)+0.004/(x6+0.07*x0-0.1)");
    }

    #[test]
    fn a_product_of_two_residues_is_not_an_additive_pole() {
        transfer(7, "98000*x1**2+27*x4*x3-10*x4+0.9*sin(0.31*x0+0.18)+(0.02+0.0007*x4)/(x5-0.12)*(1+0.002/(x2+0.04))");
    }

    #[test]
    fn translating_a_squared_zero_and_modulating_a_simple_one() {
        transfer(7, "(3.7-0.31*x4)*(x5+0.12)*((x2-0.18)**2+0.004*x6-0.002)");
        transfer(7, "(20+0.6*x6+0.0007/(x1+0.15))*(x2-0.18)*(x5+0.12)**2");
        transfer(6, "400*(x4+0.15)**2*(x1-0.03)*(1-0.05*x3)*(0.5+0.2*x0+0.11*x2+(1+0.3*x5)*Abs(x0+0.05))");
    }

    #[test]
    fn displaced_carrier_under_sign_reversals() {
        transfer(7, "-10000*(x5-0.12)*(x2-0.03)*(1+0.03*x3)*(sin(3.13*x1-0.41)+0.2)+0.4*x0*x4");
    }

    #[test]
    fn a_small_unresolved_gain_never_counts_as_an_identity() {
        let draw = |seed, width: f64| Mat::from_vec(360, 7, Generator::new(seed).uniform_vec(-width, width, 7 * 360));
        let truth = parse("(1.2+0.09*x1)*(x4-0.13)*((x3+0.2)**2-0.007*x5)+0.00004*sin(8.7*x2)").unwrap();
        let train = draw(1128, 1.9);
        let y = Columns::new(&train).eval(&truth);
        assert!(propose(&train, &y).is_none());
        let expr = predict(&train, &y).unwrap();
        let test = Columns::new(&draw(896, 2.7));
        assert!(fvu(&test.eval(&expr), &test.eval(&truth)).unwrap() < 1e-8);
    }
}
