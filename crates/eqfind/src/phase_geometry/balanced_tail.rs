use super::{Expr, Mat, all_finite, axpy, dot, finish, max_abs, median, solve};

mod pair;

#[derive(Clone, Copy, PartialEq)]
enum Leaf {
    One,
    X(usize),
    Log(usize),
    Root(usize),
    InvRoot(usize),
    Sin(usize),
    Cos(usize),
}
use Leaf::*;

impl Leaf {
    fn value(self, r: &[f64]) -> f64 {
        match self {
            One => 1.,
            X(j) => r[j],
            Log(j) => r[j].abs().ln(),
            Root(j) => r[j].abs().sqrt(),
            InvRoot(j) => 1. / r[j].abs().sqrt(),
            Sin(j) => r[j].sin(),
            Cos(j) => r[j].cos(),
        }
    }

    fn expr(self) -> Expr {
        match self {
            One => Expr::one(),
            X(j) => Expr::sym(j),
            Log(j) => Expr::sym(j).abs().log(),
            Root(j) => Expr::sym(j).abs().sqrt(),
            InvRoot(j) => Expr::sym(j).abs().sqrt().powi(-1),
            Sin(j) => Expr::sym(j).sin(),
            Cos(j) => Expr::sym(j).cos(),
        }
    }
}

type Word = (Leaf, Leaf);

fn affine(d: usize) -> Vec<Word> {
    (0..d).map(|j| (X(j), One)).chain([(One, One)]).collect()
}

fn quadratic(v: &[Leaf]) -> Vec<Word> {
    v.iter().enumerate().flat_map(|(i, &a)| v[..=i].iter().map(move |&b| (a, b))).collect()
}

fn basis(x: &Mat, terms: &[Word]) -> Mat {
    Mat::from_fn(x.rows(), terms.len(), |i, j| {
        let (a, b) = terms[j];
        a.value(x.row(i)) * b.value(x.row(i))
    })
}

fn sum(terms: &[Word], c: &[f64], num: fn(f64) -> Expr) -> Expr {
    Expr::sum(terms.iter().zip(c).filter(|(_, t)| **t != 0.).map(|(&(a, b), &t)| num(t) * a.expr() * b.expr()))
}

fn error(a: &Mat, c: &[f64], y: &[f64]) -> f64 {
    a.row_iter().zip(y).map(|(r, t)| (t - dot(r, c)).abs()).fold(0., f64::max)
}

fn sparse(a: &Mat, y: &[f64], split: usize, tol: f64) -> Option<Vec<f64>> {
    let c = solve(&mut a.clone(), y)?;
    let limit = max_abs(y) * tol;
    if error(a, &c, y) > 16. * limit {
        return None;
    }
    let mut sizes = a.col_norms();
    for (s, v) in sizes.iter_mut().zip(&c) {
        *s *= v.abs();
    }
    let (left, right) = sizes.split_at_mut(split);
    for block in [left, right] {
        let peak = max_abs(block);
        if peak > 0. {
            for t in block {
                *t /= peak;
            }
        }
    }
    let mut last = 0;
    for threshold in [0.01, 1e-4, 1e-7, 1e-10, 1e-13] {
        let ids: Vec<_> = (0..a.cols()).filter(|&j| sizes[j] >= threshold).collect();
        if ids.len() == last {
            continue;
        }
        if ids.len() > 20 {
            break;
        }
        last = ids.len();
        let b = a.select_cols(&ids);
        let mut fit = solve(&mut b.clone(), y)?;
        let residual: Vec<_> = b.row_iter().zip(y).map(|(r, t)| t - dot(r, &fit)).collect();
        if max_abs(&residual) > 16. * limit {
            continue;
        }
        axpy(1., &solve(&mut b.clone(), &residual)?, &mut fit);
        let rounded: Vec<_> = fit.iter().map(|t| if (t - t.round()).abs() < 1e-6 * t.abs() { t.round() } else { *t }).collect();
        let best = if error(&b, &rounded, y) <= limit {
            rounded
        } else if error(&b, &fit, y) <= limit {
            fit
        } else {
            continue;
        };
        let mut out = vec![0.; a.cols()];
        for (j, t) in ids.into_iter().zip(best) {
            out[j] = t;
        }
        return Some(out);
    }
    None
}

struct Tilt {
    terms: Vec<Word>,
    rates: Vec<f64>,
    scatter: f64,
}

impl Tilt {
    fn estimate(x: &Mat, log: &[f64], rows: &[usize], gate: Leaf) -> Option<Self> {
        let mut terms = affine(x.cols());
        if gate != One {
            terms.insert(0, (gate, One));
        }
        let z: Vec<_> = rows.iter().map(|&i| log[i] + gate.value(x.row(i)).abs().ln()).collect();
        let mean = z.iter().sum::<f64>() / z.len() as f64;
        let spread = z.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / z.len() as f64;
        if spread < 1. || !spread.is_finite() {
            return None;
        }
        let a = Mat::from_fn(rows.len(), terms.len(), |i, j| terms[j].0.value(x.row(rows[i])));
        let c = solve(&mut a.clone(), &z)?;
        let scatter = a.row_iter().zip(z).map(|(r, t)| (t - dot(r, &c)).powi(2)).sum::<f64>() / rows.len() as f64;
        if scatter > (0.25 * spread).min(3.) {
            return None;
        }
        if 2 * rows.len() < log.len()
            && x.row_iter().zip(log).filter(|(_, l)| l.is_finite()).map(|(r, l)| l - dot(r, &c[..x.cols()]) - c[x.cols()]).sum::<f64>() >= 0.
        {
            return None;
        }
        let mut active = Vec::new();
        for j in 0..terms.len() - 1 {
            let mid = a.col_iter(j).sum::<f64>() / rows.len() as f64;
            let strength = a.col_iter(j).map(|v| ((v - mid) * c[j]).powi(2)).sum::<f64>() / rows.len() as f64;
            if strength > 0.3 * scatter + 1e-5 * spread {
                active.push((terms[j], c[j], strength));
            }
        }
        active.sort_unstable_by(|a, b| b.2.total_cmp(&a.2));
        if active.is_empty() || active.len() > 4 {
            return None;
        }
        let (terms, rates) = active.into_iter().map(|(t, v, _)| (t, v)).unzip();
        Some(Self { terms, rates, scatter })
    }

    fn discrete(&self) -> Option<Vec<f64>> {
        let rates: Vec<_> = self.rates.iter().map(|t| t.round()).collect();
        (rates[0] != 0. && self.rates.iter().zip(&rates).all(|(v, t)| (v - t).abs() < 0.2)).then_some(rates)
    }
}

struct Panel<'a> {
    x: &'a Mat,
    y: &'a [f64],
    unit: f64,
}

fn scaled(y: f64, exponent: f64) -> f64 {
    if exponent.abs() < 700. { y * exponent.exp() } else { (y.abs().ln() + exponent).exp().copysign(y) }
}

impl Panel<'_> {
    fn pull(&self, tilt: &Tilt, h: Leaf, q: &[Word], r: &[Word]) -> Option<Expr> {
        let mut a = basis(self.x, &[q, r].concat());
        let u = basis(self.x, &tilt.terms);
        let mut z = vec![0.; self.y.len()];
        for (i, &t) in self.y.iter().enumerate() {
            for v in &mut a.row_mut(i)[q.len()..] {
                *v *= t;
            }
        }
        let mut rates = tilt.rates.clone();
        let mut discrete = tilt.discrete();
        let mut last = f64::INFINITY;
        let mut workspace = None;
        for _ in 0..12 {
            let g = discrete.as_ref().unwrap_or(&rates);
            for (i, value) in z.iter_mut().enumerate() {
                let f = -dot(u.row(i), g);
                *value = h.value(self.x.row(i)) * scaled(self.y[i], f);
            }
            if (last == f64::INFINITY || last < 1e-5)
                && all_finite(&z)
                && max_abs(&z).is_normal()
                && let Some(c) = sparse(&a, &z, q.len(), 3e-13)
            {
                return finish(self.x, self.y, self.unit, |num| {
                    let phase = sum(&tilt.terms, g, num);
                    let top = sum(q, &c, num);
                    if r.is_empty() { top * phase.exp() / h.expr() } else { top / (h.expr() * (-phase).exp() - sum(r, &c[q.len()..], num)) }
                });
            }
            if discrete.take().is_some() {
                continue;
            }
            let jac = workspace.get_or_insert_with(|| Mat::zeros(a.rows(), a.cols() + u.cols()));
            for (i, &v) in z.iter().enumerate() {
                let (base, tangent) = jac.row_mut(i).split_at_mut(a.cols());
                base.copy_from_slice(a.row(i));
                for (t, g) in tangent.iter_mut().zip(u.row(i)) {
                    *t = v * g;
                }
            }
            let step = solve(jac, &z)?;
            let delta = &step[a.cols()..];
            let change = u.row_iter().map(|v| dot(v, delta).abs()).fold(0., f64::max);
            if change >= 1.2 * last || (change < 1e-14 && last < 1e-5) {
                break;
            }
            last = change;
            axpy(1., delta, &mut rates);
        }
        None
    }

    fn flanks(&self, tilt: &Tilt, axis: usize) -> Option<Expr> {
        let rates = tilt.discrete()?;
        let u = basis(self.x, &tilt.terms);
        let phase: Vec<_> = u.row_iter().map(|v| dot(v, &rates)).collect();
        if phase.iter().all(|v| *v <= 0.) {
            return None;
        }
        let mut floor = affine(self.x.cols());
        floor.extend([(X(axis), X(axis)), (Root(axis), One)]);
        let mut q = affine(self.x.cols());
        let k = q.len();
        let mut z = vec![0.; phase.len()];
        let mut best = None;
        let mut size = usize::MAX;
        for parity in [0., -1., 1.] {
            let mut a = Mat::zeros(phase.len(), k + 1 + floor.len());
            for (i, &g) in phase.iter().enumerate() {
                let shift = if parity == 0. { g.max(0.) } else { g.abs() };
                let s = (g - shift).exp() + if parity == 0. { 0. } else { parity * (-g - shift).exp() };
                let w = (-shift).exp();
                z[i] = self.y[i] * w;
                let r = self.x.row(i);
                for (j, &(v, _)) in q.iter().enumerate() {
                    a[(i, j)] = s * v.value(r);
                }
                for (j, &(v, b)) in floor.iter().enumerate() {
                    a[(i, k + 1 + j)] = w * v.value(r) * b.value(r);
                }
            }
            for extra in [Log(axis), Root(axis), InvRoot(axis), Sin(axis), Cos(axis)] {
                for (i, r) in self.x.row_iter().enumerate() {
                    a[(i, k)] = a[(i, k - 1)] * extra.value(r);
                }
                let Some(c) = sparse(&a, &z, k + 1, 2e-15) else { continue };
                let count = c.iter().filter(|v| **v != 0.).count();
                if count < size {
                    size = count;
                    best = Some((parity, extra, c));
                }
            }
        }
        let (parity, extra, c) = best?;
        q.push((extra, One));
        finish(self.x, self.y, self.unit, |num| {
            let g = sum(&tilt.terms, &rates, num);
            let wave = if parity == 0. { g.exp() } else { g.exp() + num(parity) * (-g).exp() };
            sum(&q, &c, num) * wave + sum(&floor, &c[k + 1..], num)
        })
    }

    fn direct(&self, tilt: &Tilt, log: &[f64], rows: &[usize]) -> Option<Expr> {
        let X(axis) = tilt.terms[0].0 else { return None };
        let d = self.x.cols();
        let mut q = affine(d);
        let logs = (0..d).filter(|&j| self.x.col_iter(j).all(|t| t != 0.)).map(Log);
        q.extend(logs.clone().map(|v| (v, One)));
        for wave in [Sin(axis), Cos(axis)] {
            let neg = rows.iter().filter(|&&i| self.y[i] * wave.value(self.x.row(i)) < 0.).count();
            if neg.min(rows.len() - neg) < rows.len() / 10
                && let Some(t) = Tilt::estimate(self.x, log, rows, wave)
                && t.scatter < 0.25 * tilt.scatter
            {
                let v: Vec<_> = (0..d).map(X).chain(logs.clone()).chain([wave, One]).collect();
                if v.len() * (v.len() + 1) <= self.y.len()
                    && let Some(law) = self.pull(&t, wave, &quadratic(&v), &[])
                {
                    return Some(law);
                }
            }
            q.extend((0..d).map(|j| (X(j), wave)).chain([(wave, One)]));
        }
        if tilt.scatter < 0.01
            && let Some(law) = self.flanks(tilt, axis)
        {
            return Some(law);
        }
        self.pull(tilt, One, &q, &[])
    }

    fn quotient(&self, tilt: &Tilt) -> Option<Expr> {
        let d = self.x.cols();
        let q = affine(d);
        for h in std::iter::once(One).chain((0..d).map(X)) {
            let mut r = affine(d);
            r.extend((0..d).map(|j| (h, Root(j))));
            if let Some(law) = self.pull(tilt, h, &q, &r) {
                return Some(law);
            }
        }
        None
    }

    fn power(&self, axis: usize, m: i32) -> Option<Expr> {
        let d = self.x.cols();
        let leaves: Vec<_> = (0..d).map(X).chain([One]).collect();
        let terms = quadratic(&leaves);
        let p = basis(self.x, &terms);
        let mut rhs: Vec<_> = self.y.iter().zip(self.x.col_iter(axis)).map(|(t, h)| h * t.abs().powf(1. / m as f64).copysign(*t)).collect();
        let mut c = solve(&mut p.clone(), &rhs)?;
        let loss = p.row_iter().zip(&rhs).map(|(r, t)| (t - dot(r, &c)).powi(2)).sum::<f64>();
        if loss > 0.01 * dot(&rhs, &rhs) {
            return None;
        }
        let trend = affine(d);
        let mut b = vec![0.; d + 1];
        let mut jac = Mat::zeros(self.y.len(), c.len() + b.len());
        for _ in 0..14 {
            for (i, r) in self.x.row_iter().enumerate() {
                let h = r[axis];
                let u = dot(p.row(i), &c) / h;
                let v = u.powi(m);
                let w = self.y[i].abs().max(v.abs()).max(self.unit * 1e-14);
                let grad = m as f64 * u.powi(m - 1) / h / w;
                let (q, f) = jac.row_mut(i).split_at_mut(c.len());
                for (t, a) in q.iter_mut().zip(p.row(i)) {
                    *t = grad * a;
                }
                for (t, a) in f.iter_mut().zip(r) {
                    *t = a / w;
                }
                f[d] = 1. / w;
                rhs[i] = (self.y[i] - v) / w - dot(f, &b);
            }
            if max_abs(&rhs) < 1e-12 {
                for v in [&mut b, &mut c] {
                    let tol = max_abs(v) * 1e-12;
                    for t in v {
                        if t.abs() < tol {
                            *t = 0.;
                        }
                    }
                }
                return finish(self.x, self.y, self.unit, |num| (sum(&terms, &c, num) / Expr::sym(axis)).powi(m.into()) + sum(&trend, &b, num));
            }
            let step = solve(&mut jac, &rhs)?;
            axpy(1., &step[..terms.len()], &mut c);
            axpy(1., &step[terms.len()..], &mut b);
        }
        None
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if x.cols() == 0 || y.len() < 96.max((x.cols() + 2) * (x.cols() + 2)) || !all_finite(y) {
        return None;
    }
    let peak = max_abs(y);
    if y.iter().filter(|t| t.abs() < peak / 16.).count() < y.len() / 5 {
        return None;
    }
    let log: Vec<_> = y.iter().map(|t| t.abs().ln()).collect();
    let mut rows: Vec<_> = (0..y.len()).filter(|&i| log[i].is_finite()).collect();
    if rows.len() < y.len() / 2 {
        return None;
    }
    let panel = Panel { x, y, unit: median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>()) };
    if let Some(t) = Tilt::estimate(x, &log, &rows, One) {
        if let Some(law) = panel.direct(&t, &log, &rows) {
            return Some(law);
        }
    } else {
        let n = rows.len() / 4;
        rows.select_nth_unstable_by(n, |&i, &j| log[i].total_cmp(&log[j]));
        if let Some(t) = Tilt::estimate(x, &log, &rows[..n], One)
            && let Some(law) = panel.quotient(&t)
        {
            return Some(law);
        }
    }
    let l = rows.iter().map(|&i| log[i]).sum::<f64>() / rows.len() as f64;
    let spread = rows.iter().map(|&i| (log[i] - l).powi(2)).sum::<f64>();
    if spread < 6. * rows.len() as f64 {
        return None;
    }
    for j in 0..x.cols() {
        let u: Vec<_> = rows.iter().map(|&i| x[(i, j)].abs().ln()).collect();
        let mid = u.iter().sum::<f64>() / u.len() as f64;
        let mut var = 0.;
        let mut cov = 0.;
        for (&i, v) in rows.iter().zip(u) {
            var += (v - mid).powi(2);
            cov += (v - mid) * (log[i] - l);
        }
        let m = (-(cov / var) / 2.).floor() as i32;
        if (1..=5).contains(&m)
            && cov * cov > 0.4 * var * spread
            && let Some(law) = panel.power(j, 2 * m + 1)
        {
            return Some(law);
        }
    }
    panel.pair(&log, &rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::{Columns, expr::parse};
    use eqfind_npyrand::Generator;

    fn transfer(source: &str, domain: &[(f64, f64)], outside: &[(f64, f64)]) {
        let draw = |seed, axes: &[(f64, f64)]| {
            let mut rng = Generator::new(seed);
            let mut x = Mat::from_vec(380, axes.len(), rng.uniform_vec(0., 1., 380 * axes.len()));
            for i in 0..x.rows() {
                for (j, &(a, b)) in axes.iter().enumerate() {
                    x[(i, j)] = a + (b - a) * x[(i, j)];
                }
            }
            x
        };
        let x = draw(257, domain);
        let truth = parse(source).unwrap();
        let mut y = Columns::new(&x).eval(&truth);
        let law = propose(&x, &y).unwrap_or_else(|| panic!("missed {source}"));
        let test = Columns::new(&draw(723, outside));
        for (p, t) in test.eval(&law).iter().zip(test.eval(&truth)) {
            assert!((p - t).abs() <= 2e-10 * t.abs(), "{law}: {p} != {t}");
        }
        let i = (0..y.len()).min_by(|&i, &j| y[i].abs().total_cmp(&y[j].abs())).unwrap();
        y[i] = -y[i];
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn signed_oblique_tilt_and_quiet_floor() {
        transfer("(1.3*x0-0.42*x2+0.74)*exp(0.73*x3-0.36*x1)", &[(-65., 65.); 4], &[(-110., 110.); 4]);
        transfer("(x0-0.27*x1)/(x2*exp(x1-x0)+1.5*x2*sqrt(x0))", &[(2., 180.), (3., 200.), (1., 9.)], &[(0.5, 12.), (1., 16.), (8., 18.)]);
    }

    #[test]
    fn reflected_amplitude_and_pole() {
        transfer("(2*x0+sqrt(x2)-1)*(exp(x2)+exp(-x2))+x1-x2", &[(1., 8.), (-7., 9.), (9., 15.)], &[(1., 9.), (-9., 9.), (0.2, 4.)]);
        transfer("(x1+cos(x1)+x0)*(x1-log(x2))*exp(-x1-cos(x1))/cos(x1)", &[(10., 80.), (180., 390.), (0.2, 42.)], &[(1., 13.), (5., 40.), (2., 33.)]);
    }

    #[test]
    fn signed_logarithmic_slope() {
        transfer("((0.6*x1*x2-x0*x0+2*x3)/x1)**3 + 0.4*x3 - 0.6", &[(-9., 9.); 4], &[(-14., 14.); 4]);
    }

    #[test]
    fn two_unknown_oblique_directions() {
        transfer("(1.7*x2-x0)*exp(0.73*x3-0.42*x1)+(x4+1.6)*exp(0.38*x2-0.57*x0)", &[(-40., 40.); 5], &[(-63., 63.); 5]);
        transfer("1.52*exp(0.49*x1)-0.25*exp(-0.67*x0)", &[(-38., 38.); 3], &[(-77., 77.); 3]);
    }
}
