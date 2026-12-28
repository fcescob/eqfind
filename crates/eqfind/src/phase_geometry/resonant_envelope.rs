use super::{Expr, Mat, dot, finish, max_abs, median, norm, qr, solve};

mod sections;

fn relation(r: &Mat, j: usize) -> Vec<f64> {
    let mut p = vec![0.; j + 1];
    p[j] = 1.;
    for i in (0..j).rev() {
        p[i] = -dot(&p[i + 1..], &r.row(i)[i + 1..=j]) / r[(i, i)];
    }
    p
}

#[derive(Clone, Copy)]
enum Term {
    One,
    Axis(usize),
    Product(usize, usize, i32),
    Triple(usize, usize, usize),
}

impl Term {
    fn value(self, r: &[f64]) -> f64 {
        match self {
            Self::One => 1.,
            Self::Axis(i) => r[i],
            Self::Product(i, j, k) => r[i] * r[j].powi(k),
            Self::Triple(i, j, k) => r[i] * r[j] * r[k],
        }
    }

    fn expr(self) -> Expr {
        let x = Expr::sym;
        match self {
            Self::One => Expr::one(),
            Self::Axis(i) => x(i),
            Self::Product(i, j, k) => x(i) * x(j).powi(k.into()),
            Self::Triple(i, j, k) => x(i) * x(j) * x(k),
        }
    }

    fn axes(self) -> usize {
        match self {
            Self::One => 0,
            Self::Axis(i) => 1 << i,
            Self::Product(i, j, _) => (1 << i) | (1 << j),
            Self::Triple(i, j, k) => (1 << i) | (1 << j) | (1 << k),
        }
    }
}

fn polynomial(terms: &[Term], beta: &[f64], scales: &[f64], number: fn(f64) -> Expr) -> Expr {
    let peak = beta.iter().zip(scales).map(|(a, s)| a.abs() * s).fold(0., f64::max);
    let mut sum = Expr::zero();
    for ((term, &b), s) in terms.iter().zip(beta).zip(scales) {
        if b.abs() * s > 1e-12 * peak {
            sum = sum + number(b) * term.expr();
        }
    }
    sum
}

struct Chart<'a> {
    x: &'a Mat,
    y: &'a [f64],
    scale: f64,
    terms: Vec<Term>,
}

impl Chart<'_> {
    fn joint(&self, inner: &[Term], mut p: Vec<f64>) -> Option<Expr> {
        let n = self.y.len();
        let used = inner.iter().fold(0, |mask, t| mask | t.axes());
        let outer: Vec<_> = self.terms.iter().copied().filter(|t| t.axes() & used == 0).collect();
        let a = Mat::from_fn(n, inner.len(), |i, j| inner[j].value(self.x.row(i)));
        let b = Mat::from_fn(n, outer.len(), |i, j| outer[j].value(self.x.row(i)));
        let mut u: Vec<_> = a.row_iter().map(|r| dot(r, &p)).collect();
        let factor = (n as f64 / 3.).sqrt() / norm(&u);
        for v in p.iter_mut().chain(&mut u) {
            *v *= factor;
        }
        if max_abs(&u) > 2. {
            return None;
        }
        let mut seed = Mat::from_fn(n, b.cols(), |i, j| b[(i, j)] * u[i]);
        let mut q = solve(&mut seed, self.y)?;
        let size = norm(self.y);
        let mut rhs: Vec<_> = b.row_iter().zip(&u).zip(self.y).map(|((r, t), v)| t * dot(r, &q) - v).collect();
        if norm(&rhs) > 0.32 * size {
            return None;
        }
        let mut jac = Mat::zeros(n, p.len() + q.len());
        let mut polishing = false;
        for step in 0..14 {
            for (i, err) in rhs.iter_mut().enumerate() {
                let (s, g) = (dot(a.row(i), &p), dot(b.row(i), &q));
                let z = if g == 0. { 0. } else { self.y[i] / g };
                let (sn, cs) = z.sin_cos();
                let w = 1. / z.abs().max(1.);
                *err = w * g * (sn - s);
                let (left, right) = jac.row_mut(i).split_at_mut(p.len());
                for (v, h) in left.iter_mut().zip(a.row(i)) {
                    *v = w * g * h;
                }
                for (v, h) in right.iter_mut().zip(b.row(i)) {
                    *v = w * (s - sn + z * cs) * h;
                }
            }
            let loss = norm(&rhs) / size;
            if loss < 5e-14 && (polishing || step == 13) {
                let (sa, sb) = (a.col_norms(), b.col_norms());
                return finish(self.x, self.y, self.scale, |number| polynomial(&outer, &q, &sb, number) * polynomial(inner, &p, &sa, number).asin());
            }
            polishing = loss < 5e-14;
            if step >= 5 && loss > 0.01 {
                break;
            }
            for (t, delta) in p.iter_mut().chain(&mut q).zip(solve(&mut jac, &rhs)?) {
                *t += delta;
            }
        }
        None
    }

    fn constrained(&self) -> Option<Expr> {
        let a = Mat::from_fn(self.y.len(), self.terms.len(), |i, j| self.terms[j].value(self.x.row(i)));
        let scales = a.col_norms();
        if scales.iter().any(|v| !v.is_normal()) {
            return None;
        }
        let r = qr(&a).1;
        for j in 1..self.terms.len() {
            if !(1e-10..0.2).contains(&(r[(j, j)].abs() / scales[j])) {
                continue;
            }
            let p = relation(&r, j);
            let (terms, coeffs): (Vec<_>, Vec<_>) =
                self.terms.iter().copied().zip(p).zip(&scales).filter_map(|((t, v), s)| (s * v.abs() > 0.4 * r[(j, j)].abs()).then_some((t, v))).unzip();
            if (2..=10).contains(&terms.len())
                && let Some(law) = self.joint(&terms, coeffs)
            {
                return Some(law);
            }
        }
        None
    }

    fn mixed(&self, axes: &Mat) -> Option<Expr> {
        let x = self.x;
        let scales = x.col_norms();
        let mut v = vec![0.; x.rows()];
        for i in 0..x.cols() {
            for j in 0..x.cols() {
                v.copy_from_slice(axes.row(i));
                for k in 1..=5 {
                    for (t, z) in v.iter_mut().zip(axes.row(j)) {
                        *t *= z;
                    }
                    if k == 1 {
                        continue;
                    }
                    let size = norm(&v);
                    for (h, s) in scales.iter().enumerate() {
                        if h == i || h == j {
                            continue;
                        }
                        let c = dot(axes.row(h), &v);
                        if c.abs() > 0.98 * size * s
                            && let Some(law) = self.joint(&[Term::Axis(h), Term::Product(i, j, k)], vec![-c / (s * s), 1.])
                        {
                            return Some(law);
                        }
                    }
                }
            }
        }
        None
    }

    fn exposed(&self) -> Option<Expr> {
        let (x, y) = (self.x, self.y);
        let d = x.cols();
        let mut bounded = (0..d).filter(|&k| x.col_iter(k).all(|v| v.abs() <= 1.)).peekable();
        bounded.peek()?;
        let mut background = self.terms.clone();
        for i in 0..d {
            for j in i + 1..d {
                background.extend((j + 1..d).map(|k| Term::Triple(i, j, k)));
            }
        }
        let m = background.len();
        let width = m + self.terms.len();
        if width * 3 > 2 * y.len() {
            return None;
        }
        for k in bounded {
            let arc: Vec<_> = x.col_iter(k).map(f64::asin).collect();
            let entry = |i: usize, j: usize| {
                if j < m { background[j].value(x.row(i)) } else { arc[i] * self.terms[j - m].value(x.row(i)) }
            };
            let mut a = Mat::from_fn(y.len(), width, entry);
            let scales = a.col_norms();
            let Some(beta) = solve(&mut a, y) else { continue };
            if y.iter().enumerate().any(|(i, t)| {
                let fit = beta.iter().enumerate().map(|(j, b)| b * entry(i, j)).sum::<f64>();
                (fit - t).abs() > 1e-9 * self.scale
            }) {
                continue;
            }
            if let Some(law) = finish(x, y, self.scale, |number| {
                polynomial(&background, &beta[..m], &scales, number) + polynomial(&self.terms, &beta[m..], &scales[m..], number) * Expr::sym(k).asin()
            }) {
                return Some(law);
            }
        }
        None
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let d = x.cols();
    if !(2..=10).contains(&d) || y.len() < 80.max((d + 1) * (d + 2)) {
        return None;
    }
    let scale = median(&y.iter().map(|v| v.abs()).collect::<Vec<_>>());
    if !scale.is_normal() {
        return None;
    }
    let mut terms = vec![Term::One];
    terms.extend((0..d).map(Term::Axis));
    for i in 0..d {
        terms.extend((i..d).map(|j| Term::Product(i, j, 1)));
    }
    let chart = Chart { x, y, scale, terms };
    chart.constrained().or_else(|| {
        let axes = x.t();
        chart.mixed(&axes).or_else(|| chart.exposed()).or_else(|| chart.sections(&axes))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::Columns;

    fn transfer(panel: impl Fn(&mut [f64]), law: impl Fn(&[f64]) -> f64) {
        let rows = |start, n| {
            let mut x = Mat::from_fn(n, 7, |i, j| {
                let stride: f64 = [2., 3., 5., 7., 11., 13., 17.][j];
                14. * (((start + i + 1) as f64 * stride.sqrt()).fract() - 0.5)
            });
            for i in 0..n {
                panel(x.row_mut(i));
            }
            x
        };
        let x = rows(0, 383);
        let mut y: Vec<_> = x.row_iter().map(&law).collect();
        let expr = propose(&x, &y).expect("missed signed section");
        let fresh = rows(517, 71);
        for data in [&x, &fresh] {
            for (p, r) in Columns::new(data).eval(&expr).iter().zip(data.row_iter()) {
                let t = law(r);
                assert!((*p - t).abs() <= 1e-10 * t.abs() + 1e-12, "{expr}: {p} != {t}");
            }
        }
        y[117] += 0.1 * max_abs(&y);
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn cancellation_with_independent_multiplier() {
        transfer(
            |r| r[1] = (r[1] / 7.3 - r[5] * r[2] + 0.6 * r[3] * r[4]) / 1.7,
            |r| (r[6] * r[0] - 0.75 * r[6] + 1.3) * (r[5] * r[2] - 0.6 * r[3] * r[4] + 1.7 * r[1]).asin(),
        );
    }

    #[test]
    fn mixed_power_and_odd_section() {
        transfer(
            |r| {
                r[2] /= 5.;
                r[6] = r[6] / 7.1 + 1.4 * r[0] * r[2].powi(3);
            },
            |r| (r[3] + 3.8) * (r[6] - 1.4 * r[0] * r[2].powi(3)).asin(),
        );
    }

    #[test]
    fn shared_axis_inside_and_outside_the_arc() {
        transfer(|r| r[5] /= 7.1, |r| r[0] * (1.2 - r[1] * r[3]) + (r[5] * r[6] + 0.61 * r[2]) * r[5].asin());
    }

    #[test]
    fn rational_phase_after_trend_removal() {
        transfer(|r| r[3] = (r[3] / 3.).exp(), |r| -1.6 * r[2] + 1.25 * (r[3].ln() * (3.4 * r[6] + 2.1 * r[4]) / (r[0] - 5.2)).cos());
    }

    #[test]
    fn moving_cone_with_singular_sideband() {
        transfer(|_| {}, |r| r[6] * (1.42 * r[2] + 3.1) * (1.5 * r[1] - 0.73 * r[4] / r[0]).sin());
    }

    #[test]
    fn unrelated_harmonic_envelopes() {
        transfer(|_| {}, |r| r[4] * (r[0] * r[5].sin() + 0.44 * r[1] * r[5].cos()) / (r[3] * r[6].cos() + 0.7 * r[6].sin()));
    }
}
