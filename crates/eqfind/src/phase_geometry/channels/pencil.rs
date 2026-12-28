use super::super::spectrum::{Rotor, accumulate, groups};
use super::super::trial::{Normal, Null, Stop, above};
use super::{Atom, Data, Expr, Mat, PI, all_finite, axpy, dot, max_abs, solve};
use eqfind_core::linalg::svd;

mod contrasts;

#[derive(Clone, Copy)]
struct Line {
    atom: Atom,
    rate: f64,
    score: f64,
    radius: f64,
}

const BINS: usize = 144;

fn lines(data: &Data<'_>, signal: &[f64], atom: Atom, t: &mut [f64], out: &mut Vec<Line>) {
    for (p, r) in t.iter_mut().zip(data.x.row_iter()) {
        *p = atom.value(r);
    }
    if !all_finite(t) {
        return;
    }
    let ratio = matches!(atom, Atom::Ratio(..));
    let radius = if ratio {
        let mut a: Vec<_> = t.iter().map(|t| t.abs()).collect();
        *a.select_nth_unstable_by(97 * t.len() / 100, f64::total_cmp).1
    } else {
        max_abs(t)
    };
    if !radius.is_normal() {
        return;
    }
    let step = PI / (4. * radius);
    let mut bins = [[[0.; 2]; 7]; BINS];
    let mut sum = [0.; 2];
    let mut energy = [0.; 2];
    let mut n = 0.;
    let rows = t.iter().zip(signal).filter(|(v, _)| v.abs() <= radius).map(|(&v, &z)| {
        let w = z * z;
        n += 1.;
        sum[0] += z;
        sum[1] += w;
        energy[0] += w;
        energy[1] += w * w;
        [v * step, z, w, 1.]
    });
    groups(rows, |[angle, z, w, one]| {
        let mut turn = Rotor::new(angle);
        for p in &mut bins {
            turn.turn();
            let (a, b) = (&turn.sin, &turn.cos);
            for (p, (u, v)) in p.iter_mut().zip([(a, one), (b, one), (a, a), (a, z), (b, z), (a, w), (b, w)]) {
                *p = accumulate(p, u, v);
            }
        }
    });
    let bins = bins.map(|p| p.map(|s| s[0] + s[1]));
    for h in 0..2 {
        let scale = energy[h] - sum[h] * sum[h] / n;
        if scale < 1e-12 * n {
            continue;
        }
        let mut scores = [0.; BINS];
        for (i, p) in bins.iter().enumerate() {
            let a = p[2] - p[0] * p[0] / n;
            let b = n - p[2] - p[1] * p[1] / n;
            if a.min(b) < 1e-8 * n {
                continue;
            }
            let c = p[3 + 2 * h] - p[0] * sum[h] / n;
            let d = p[4 + 2 * h] - p[1] * sum[h] / n;
            scores[i] = (c * c / a + d * d / b) / scale;
        }
        for k in 1..BINS - 1 {
            let score = scores[k];
            if score > 0.065 && score * n > 15. && score > scores[k - 1] && score >= scores[k + 1] {
                let rate = (k + 1) as f64 * step;
                out.push(Line { atom, rate: rate / (h + 1) as f64, score, radius });
                if h == 1 {
                    out.push(Line { atom, rate, score: 0.9 * score, radius });
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Feature {
    a: usize,
    b: usize,
    weight: Option<usize>,
}

struct System<'a> {
    data: &'a Data<'a>,
    lines: &'a [Line],
    terms: Vec<Feature>,
    rows: Vec<usize>,
}

impl<'a> System<'a> {
    fn new(data: &'a Data<'a>, lines: &'a [Line]) -> Self {
        let terms = (0..1 + 2 * lines.len()).map(|a| Feature { a, b: 0, weight: None }).collect();
        let rows = data.x.row_iter().enumerate().filter(|(_, r)| lines.iter().all(|l| l.atom.value(r).abs() <= l.radius)).map(|(i, _)| i).take(112).collect();
        Self { data, lines, terms, rows }
    }

    fn weight(&mut self, start: usize, axis: usize) {
        for a in start..start + 2 {
            self.terms.push(Feature { a, b: 0, weight: Some(axis) });
        }
    }

    fn cross(&mut self) {
        for a in 1..=2 {
            for b in 3..=4 {
                self.terms.push(Feature { a, b, weight: None });
            }
        }
    }

    fn trace(&self, i: usize, rates: &[f64]) -> ([f64; 7], [f64; 7]) {
        let mut f = [0.; 7];
        let mut df = [0.; 7];
        f[0] = 1.;
        for (h, (line, &k)) in self.lines.iter().zip(rates).enumerate() {
            let t = line.atom.value(self.data.x.row(i));
            let (s, c) = (k * t).sin_cos();
            let j = 2 * h + 1;
            f[j] = s;
            f[j + 1] = c;
            df[j] = t * c;
            df[j + 1] = -t * s;
        }
        (f, df)
    }

    fn design(&self, rates: &[f64], a: &mut Mat, traces: &mut [([f64; 7], [f64; 7])]) {
        let m = self.terms.len();
        let scale = self.data.size;
        for (l, &i) in self.rows.iter().enumerate() {
            traces[l] = self.trace(i, rates);
            let f = &traces[l].0;
            let y = self.data.y[i];
            let w = 1. / y.hypot(scale);
            let row = a.row_mut(l);
            for (j, h) in self.terms.iter().enumerate() {
                let c = w * h.weight.map_or(1., |d| self.data.x[(i, d)]);
                let u = c * f[h.a] * f[h.b];
                row[j] = scale * u;
                row[j + m] = -y * u;
            }
        }
    }

    fn slopes(&self, traces: &[([f64; 7], [f64; 7])], q: &[f64], g: &mut Mat) {
        let m = self.terms.len();
        let scale = self.data.size;
        for (l, &i) in self.rows.iter().enumerate() {
            let (f, df) = &traces[l];
            let y = self.data.y[i];
            let w = 1. / y.hypot(scale);
            let r = g.row_mut(l);
            r.fill(0.);
            for (j, h) in self.terms.iter().enumerate() {
                let c = w * h.weight.map_or(1., |d| self.data.x[(i, d)]) * (scale * q[j] - y * q[j + m]);
                if h.a > 0 {
                    r[(h.a - 1) / 2] += c * df[h.a] * f[h.b];
                }
                if h.b > 0 {
                    r[(h.b - 1) / 2] += c * f[h.a] * df[h.b];
                }
            }
        }
    }

    fn rehearse(&self) -> Result<(), Stop> {
        let n = self.rows.len();
        let m = self.terms.len() * 2;
        let d = self.lines.len();
        let mut a = Mat::zeros(n, m);
        let mut jac = Mat::zeros(n, d);
        let mut traces = vec![([0.; 7], [0.; 7]); n];
        let mut rates: Vec<_> = self.lines.iter().map(|s| s.rate).collect();
        let mut previous = f64::INFINITY;
        for _ in 0..10 {
            self.design(&rates, &mut a, &mut traces);
            let scale: Vec<_> = a.col_norms().iter().map(|v| v.recip()).collect();
            if scale.iter().any(|v| !v.is_normal()) {
                return Err(Stop::Reject);
            }
            let z = Null::new(&a, &scale, 0.92, 1e-8)?;
            if z.value > previous * (1. + 1e-7) {
                return Err(Stop::Reject);
            }
            if z.value > previous * (1. - 1e-7) || z.value < 1e-7 * z.next {
                return Err(Stop::Unsure);
            }
            previous = z.value;
            let v: Vec<_> = z.vector.iter().zip(&scale).map(|(p, s)| p * s).collect();
            self.slopes(&traces, &v, &mut jac);
            let mut rows = jac.t();
            let last: Vec<_> = rows.as_mut_slice().chunks_exact_mut(n).map(|g| -z.value * z.release(&a, &scale, g)).collect();
            let square = Mat::from_fn(d, d, |i, j| dot(rows.row(i), rows.row(j)));
            let step = Normal::from_gram(square)?.solve(last);
            for ((p, s), line) in rates.iter_mut().zip(step).zip(self.lines) {
                if above(s.abs() * line.radius, 2.)? {
                    return Err(Stop::Reject);
                }
                *p += s;
            }
        }
        Err(Stop::Reject)
    }

    fn locate(&self) -> Option<Expr> {
        let n = self.rows.len();
        let m = self.terms.len() * 2;
        let d = self.lines.len();
        if n < 2 * m || self.rehearse() == Err(Stop::Reject) {
            return None;
        }
        let mut a = Mat::zeros(n, m);
        let mut jac = Mat::zeros(n, d);
        let mut traces = vec![([0.; 7], [0.; 7]); n];
        let mut rates: Vec<_> = self.lines.iter().map(|s| s.rate).collect();
        let mut previous = f64::INFINITY;
        for _ in 0..10 {
            self.design(&rates, &mut a, &mut traces);
            let scale = a.col_norms();
            if scale.iter().any(|v| !v.is_normal()) {
                return None;
            }
            for row in a.as_mut_slice().chunks_exact_mut(m) {
                for (c, h) in row.iter_mut().zip(&scale) {
                    *c /= h;
                }
            }
            let z = svd(&a).ok()?;
            let loss = z.s[m - 1];
            let gap = z.s[m - 2];
            if !(gap > 1e-8 && loss < 0.92 * gap && loss < previous) {
                return None;
            }
            let v: Vec<_> = z.vt.row(m - 1).iter().zip(&scale).map(|(p, s)| p / s).collect();
            if loss < gap * 1e-8 {
                return self.polish(rates, &v, z.vt.row(m - 1));
            }
            previous = loss;
            self.slopes(&traces, &v, &mut jac);
            for k in 0..m - 1 {
                let mut slope = [0.; 3];
                for (r, t) in jac.row_iter().zip(z.u.col_iter(k)) {
                    for (p, &x) in slope.iter_mut().zip(r) {
                        *p += t * x;
                    }
                }
                for (r, t) in jac.as_mut_slice().chunks_exact_mut(d).zip(z.u.col_iter(k)) {
                    axpy(-t, &slope[..d], r);
                }
            }
            let rhs: Vec<_> = z.u.col_iter(m - 1).map(|u| -loss * u).collect();
            let step = solve(&mut jac, &rhs)?;
            for ((p, s), line) in rates.iter_mut().zip(step).zip(self.lines) {
                if s.abs() * line.radius > 2. {
                    return None;
                }
                *p += s;
            }
        }
        None
    }

    fn polish(&self, mut rates: Vec<f64>, v: &[f64], direction: &[f64]) -> Option<Expr> {
        let m = self.terms.len();
        let d = rates.len();
        let n = self.data.y.len();
        let mut active: Vec<_> = (0..v.len()).filter(|&j| direction[j].abs() > 1e-6).collect();
        let p = active.len();
        if !(2..=18).contains(&p) || !active.iter().any(|&j| j < m) {
            return None;
        }
        let pivot = (0..p).filter(|&i| active[i] >= m).max_by(|&i, &j| direction[active[i]].abs().total_cmp(&direction[active[j]].abs()))?;
        active.swap(pivot, p - 1);
        let mut beta: Vec<_> = active.iter().map(|&j| v[j] / v[active[p - 1]]).collect();
        for local in [true, false] {
            let count = if local { self.rows.len() } else { n };
            let mut a = Mat::zeros(count, p - 1 + d);
            let mut rhs = vec![0.; count];
            for _ in 0..4 {
                for (l, e) in rhs.iter_mut().enumerate() {
                    let i = if local { self.rows[l] } else { l };
                    let (f, df) = self.trace(i, &rates);
                    let y = self.data.y[i];
                    let scale = self.data.size;
                    let row = a.row_mut(l);
                    let mut slope = [0.; 3];
                    let mut error = 0.;
                    for (j, (&k, &b)) in active.iter().zip(&beta).enumerate() {
                        let term = self.terms[k % m];
                        let mult = term.weight.map_or(1., |d| self.data.x[(i, d)]);
                        let c = mult * (if k < m { scale } else { -y }) / y.hypot(scale);
                        let z = c * f[term.a] * f[term.b];
                        error += z * b;
                        if j < p - 1 {
                            row[j] = z;
                        }
                        if term.a > 0 {
                            slope[(term.a - 1) / 2] += b * c * df[term.a] * f[term.b];
                        }
                        if term.b > 0 {
                            slope[(term.b - 1) / 2] += b * c * f[term.a] * df[term.b];
                        }
                    }
                    row[p - 1..].copy_from_slice(&slope[..d]);
                    *e = -error;
                }
                let step = solve(&mut a, &rhs)?;
                axpy(1., &step[..p - 1], &mut beta[..p - 1]);
                axpy(1., &step[p - 1..], &mut rates);
                if max_abs(&step) < 1e-15 {
                    break;
                }
            }
        }
        self.data.finish(|num| {
            let atom = |j: usize| {
                if j == 0 {
                    return Expr::one();
                }
                let k = (j - 1) / 2;
                let t = num(rates[k]) * self.lines[k].atom.expr();
                if j % 2 == 1 { t.sin() } else { t.cos() }
            };
            let mut sides = [Expr::zero(), Expr::zero()];
            for (&j, &b) in active.iter().zip(&beta) {
                let f = self.terms[j % m];
                let gain = if j < m { b * self.data.size } else { b };
                let term = num(gain) * atom(f.a) * atom(f.b) * f.weight.map_or_else(Expr::one, Expr::sym);
                sides[j / m] = &sides[j / m] + term;
            }
            &sides[0] / &sides[1]
        })
    }
}

fn attempt(data: &Data<'_>, lines: &[Line]) -> Option<Expr> {
    let mut model = System::new(data, lines);
    if let Some(law) = model.locate() {
        return Some(law);
    }
    if lines.len() == 2 {
        model.cross();
        if let Some(law) = model.locate() {
            return Some(law);
        }
        model.terms.truncate(5);
        for j in 0..data.x.cols() {
            if lines.iter().any(|l| l.atom == Atom::Axis(j)) {
                continue;
            }
            for a in 0..=4 {
                model.terms.push(Feature { a, b: 0, weight: Some(j) });
            }
        }
        if model.terms.len() > 5 && model.terms.len() <= 25 {
            return model.locate();
        }
    }
    None
}

pub(super) fn recover(data: &Data<'_>) -> Option<Expr> {
    let (n, d) = data.x.shape();
    if let Some(law) = contrasts::recover(data) {
        return Some(law);
    }
    let signal: Vec<_> = data.y.iter().map(|y| y / y.hypot(data.size)).collect();
    let mut t = vec![0.; n];
    let mut bank = Vec::new();
    for i in 0..d {
        lines(data, &signal, Atom::Axis(i), &mut t, &mut bank);
    }
    if !bank.iter().any(|l| l.score > 0.14 && l.rate * l.radius > PI) {
        return None;
    }
    if max_abs(data.y) > 4. * data.size {
        for i in 0..d {
            for j in 0..d {
                if i != j {
                    lines(data, &signal, Atom::Ratio(i, j), &mut t, &mut bank);
                }
            }
        }
    }
    bank.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
    let mut chosen: Vec<Line> = Vec::new();
    for l in bank {
        if l.rate * l.radius < 1.6 || chosen.iter().any(|c| c.atom == l.atom && (c.rate - l.rate).abs() * l.radius < PI) {
            continue;
        }
        chosen.push(l);
        if chosen.len() == 4 {
            break;
        }
    }
    for j in 1..chosen.len() {
        for i in 0..j {
            if let Some(law) = attempt(data, &[chosen[i], chosen[j]]) {
                return Some(law);
            }
        }
        if j == 2
            && let Some(law) = attempt(data, &chosen[..3])
        {
            return Some(law);
        }
    }
    None
}
