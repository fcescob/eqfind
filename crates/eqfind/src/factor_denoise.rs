use eqfind_core::{Expr, Mat};

const N: usize = 128;

#[derive(Clone, Copy, PartialEq)]
enum Op {
    One,
    X,
    Square,
    Cube,
    Root,
    Abs,
    Sin,
    Cos,
    Inv(f64),
    Inv2(f64),
    Inv4,
    Log(f64),
    Exp(f64),
    Decay(f64),
    Bowl(f64, f64),
}
use Op::*;

#[derive(Clone, Copy, PartialEq)]
struct Leaf(usize, Op);

impl Leaf {
    fn variable(self) -> bool {
        matches!(self.1, Exp(_)) || matches!(self.1,Decay(k) if k!=1.)
    }

    fn value(self, row: &[f64]) -> f64 {
        let t = row[self.0];
        match self.1 {
            One => 1.,
            X => t,
            Square => t * t,
            Cube => t * t * t,
            Abs => t.abs(),
            Root => t.abs().sqrt(),
            Sin => t.sin(),
            Cos => t.cos(),
            Inv(e) => t / (t * t + e),
            Inv2(e) => 1. / (t * t + e),
            Inv4 => 1. / (1. + t.powi(4)),
            Log(e) => 0.5 * (t * t + e).ln(),
            Exp(k) => (k * t).exp(),
            Decay(k) => 1. / (k + t.abs()),
            Bowl(c, w) => 1. / (w + row.iter().map(|x| (x - c).powi(2)).sum::<f64>()),
        }
    }

    fn expr(self, d: usize) -> Expr {
        let t = Expr::sym(self.0);
        match self.1 {
            One => Expr::one(),
            X => t,
            Square => t.powi(2),
            Cube => t.powi(3),
            Abs => t.abs(),
            Root => t.abs().pow(&Expr::half()),
            Sin => t.sin(),
            Cos => t.cos(),
            Inv(e) => t.clone() / (t.powi(2) + Expr::float(e)),
            Inv2(e) => (t.powi(2) + Expr::float(e)).powi(-1),
            Inv4 => (Expr::one() + t.powi(4)).recip(),
            Log(e) => Expr::half() * (t.powi(2) + Expr::float(e)).log(),
            Exp(k) => (Expr::float(k) * t).exp(),
            Decay(k) => (Expr::float(k) + t.abs()).powi(-1),
            Bowl(c, w) => (Expr::float(w) + Expr::sum((0..d).map(|j| (Expr::sym(j) - Expr::float(c)).powi(2)))).powi(-1),
        }
    }
}

const UNIT: Leaf = Leaf(0, One);
type Product = [Leaf; 3];

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn center(z: &mut [f64]) -> (f64, f64) {
    let bias = z.iter().sum::<f64>() / z.len() as f64;
    for r in &mut *z {
        *r -= bias;
    }
    let norm = dot(z, z).sqrt();
    (bias, norm)
}

struct Search<'a> {
    x: &'a Mat,
    y: &'a [f64],
    prior: f64,
    literal: f64,
}

#[derive(Clone, Copy)]
struct Trial {
    p: Product,
    penalty: f64,
    score: f64,
}

struct Column {
    p: Product,
    penalty: f64,
    z: [f64; N],
    gain: f64,
    bias: f64,
    norm: f64,
}

struct Atom {
    leaf: Leaf,
    raw: Vec<f64>,
    penalty: f64,
    simple: bool,
    extended: bool,
}

struct Model {
    score: f64,
    terms: [(Product, f64); 3],
    bias: f64,
}

impl Search<'_> {
    fn penalty(&self, nats: f64) -> f64 {
        (2. * nats / self.y.len() as f64).exp()
    }

    fn atoms(&self) -> Vec<Atom> {
        let mut atoms = Vec::new();
        for j in 0..self.x.cols() {
            let (lo, hi, near) =
                self.x.col_iter(j).fold((f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY), |(lo, hi, m), t| (lo.min(t), hi.max(t), m.min(t.abs())));
            let peak = lo.abs().max(hi.abs());
            let span = hi - lo;
            if !(span > 1e-10 * peak && (1e-30..1e30).contains(&peak)) {
                continue;
            }
            let e = (near.max(peak * 1e-6) / 32.).powi(2);
            let mut add = |op: Op, cost: f64, simple: bool, extended: bool| {
                let leaf = Leaf(j, op);
                let raw = self.x.row_iter().map(|r| leaf.value(r)).collect();
                let penalty = self.penalty((self.x.cols() as f64).ln() + cost);
                atoms.push(Atom { leaf, raw, penalty, simple, extended });
            };
            add(X, 0., true, false);
            add(Square, 1., true, false);
            if near > 0. {
                add(Inv(e), 1., true, false);
                add(Inv2(e), 2., false, false);
                add(Log(e), 1.5, false, false);
            }
            add(Inv2(1.), 2., false, true);
            add(Inv4, 2.5, false, true);
            if lo < 0. && hi > 0. {
                add(Decay(1.), 2., false, false);
                add(Abs, 1., false, false);
            }
            add(Root, 1.5, false, false);
            for f in [Cube, Sin, Cos] {
                add(f, 2., false, true);
            }
            for k in [span / 64., span / 8., span] {
                add(Decay(k), 5., false, true);
            }
            for sign in [-1., 1.] {
                if peak <= 100. {
                    add(Exp(sign), 2., false, true);
                }
                for width in [1., 2., 4., 8., 16., 32., 64.] {
                    let k = sign * width / span;
                    if (k * peak).abs() <= 100. {
                        add(Exp(k), 5., false, true);
                    }
                }
            }
        }
        atoms
    }

    fn key(&self, z: &[f64], penalty: f64) -> f64 {
        let mut s = 0.;
        let mut v = 0.;
        let mut c = 0.;
        for (&a, &b) in z.iter().zip(self.y) {
            s += a;
            v += a * a;
            c += a * b;
        }
        let ss = v - s * s / z.len() as f64;
        if ss <= 1e-10 * v {
            return f64::INFINITY;
        }
        (1. + self.prior - c * c / ss) * penalty
    }

    fn score(&self, p: Product, penalty: f64) -> Trial {
        let mut raw = [0.; N];
        for (z, r) in raw.iter_mut().zip(self.x.row_iter()) {
            *z = p[0].value(r) * p[1].value(r) * p[2].value(r);
        }
        Trial { p, penalty, score: self.key(&raw[..self.y.len()], penalty) }
    }

    fn tune<T>(&self, leaf: Leaf, mut penalty: f64, mut score: f64, mut eval: impl FnMut(Leaf, f64) -> (f64, T)) -> Option<T> {
        let (mut k, op): (f64, fn(f64) -> Op) = match leaf.1 {
            Exp(k) => (k, Exp),
            Decay(k) => (k, Decay),
            _ => return None,
        };
        let mut step = k * 0.4;
        let mut best = None;
        let mut limit = f64::INFINITY;
        if matches!(leaf.1, Exp(_)) {
            limit = 120. / self.x.col_iter(leaf.0).map(f64::abs).fold(0., f64::max);
            if k.abs() == 1. {
                penalty *= self.penalty(3.);
            }
        }
        for _ in 0..11 {
            for rate in [k - step, k + step] {
                if rate.abs() > limit {
                    continue;
                }
                let (s, m) = eval(Leaf(leaf.0, op(rate)), penalty);
                if s < score {
                    score = s;
                    best = Some(m);
                    k = rate;
                }
            }
            step *= 0.5;
        }
        best
    }

    fn radial(&self) -> Option<Trial> {
        let (lo, hi) = self.x.as_slice().iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &t| (a.min(t), b.max(t)));
        let span = hi - lo;
        if !(span > 0. && span < 1e30) {
            return None;
        }
        let scale = self.x.cols() as f64 * span * span;
        let probe = |c: f64, w: f64| self.score([Leaf(0, Bowl(c, w)), UNIT, UNIT], self.literal * self.penalty(8.));
        let mut best = probe((lo + hi) / 2., scale / 16.);
        let mut dc = span / 4.;
        let mut dw = 2.;
        for _ in 0..14 {
            let Bowl(c, w) = best.p[0].1 else { unreachable!() };
            for center in [c - dc, c, c + dc] {
                for width in [w / dw, w, w * dw] {
                    let t = probe(center, width);
                    if t.score < best.score {
                        best = t;
                    }
                }
            }
            dc *= 0.5;
            dw = dw.sqrt();
        }
        Some(best)
    }

    fn column(&self, p: Product, penalty: f64, raw: impl Iterator<Item = f64>) -> Option<Column> {
        let mut z = [0.; N];
        for (t, r) in z.iter_mut().zip(raw) {
            *t = r;
        }
        let data = &mut z[..self.y.len()];
        let (bias, norm) = center(data);
        if !(norm > bias.abs() * 1e-8 && norm.is_finite()) {
            return None;
        }
        for r in &mut *data {
            *r /= norm;
        }
        let gain = dot(data, self.y);
        Some(Column { p, penalty, z, gain, bias, norm })
    }

    fn columns(&self, atoms: &[Atom]) -> Vec<Column> {
        let mut shortlist = Vec::new();
        let empty = Trial { p: [UNIT; 3], penalty: 1., score: f64::INFINITY };
        let mut top = vec![[empty; 4]; 1 << self.x.cols()];
        let mut offer = |t: Trial, mask: usize, simple: bool| {
            if simple && t.score.is_finite() {
                shortlist.push(t);
                return;
            }
            let pool = &mut top[mask];
            if t.score < pool[pool.len() - 1].score {
                let pos = pool.partition_point(|u| u.score <= t.score);
                pool[pos..].rotate_right(1);
                pool[pos] = t;
            }
        };
        let n = self.y.len();
        let mut pair = [0.; N];
        let mut triple = [0.; N];
        for (i, a) in atoms.iter().enumerate() {
            let mask = 1 << a.leaf.0;
            let pa = self.literal * a.penalty;
            offer(Trial { p: [a.leaf, UNIT, UNIT], penalty: pa, score: self.key(&a.raw, pa) }, mask, !a.leaf.variable());
            for (j, b) in atoms[..i].iter().enumerate() {
                if a.leaf.0 == b.leaf.0 || a.leaf.variable() && b.leaf.variable() {
                    continue;
                }
                let mask = mask | 1 << b.leaf.0;
                let pb = pa * b.penalty;
                for ((z, x), y) in pair.iter_mut().zip(&a.raw).zip(&b.raw) {
                    *z = x * y;
                }
                offer(Trial { p: [a.leaf, b.leaf, UNIT], penalty: pb, score: self.key(&pair[..n], pb) }, mask, a.simple && b.simple);
                if a.extended && b.extended {
                    continue;
                }
                for c in &atoms[..j] {
                    if c.leaf.0 == b.leaf.0 || c.extended && (a.extended || b.extended) {
                        continue;
                    }
                    let pc = pb * c.penalty;
                    for ((z, x), y) in triple.iter_mut().zip(&pair).zip(&c.raw) {
                        *z = x * y;
                    }
                    offer(Trial { p: [a.leaf, b.leaf, c.leaf], penalty: pc, score: self.key(&triple[..n], pc) }, mask | 1 << c.leaf.0, false);
                }
            }
        }
        for t in top.into_iter().flatten().filter(|t| t.score.is_finite()) {
            let refined = t.p.iter().position(|a| a.variable()).and_then(|j| {
                self.tune(t.p[j], t.penalty, t.score, |leaf, penalty| {
                    let mut p = t.p;
                    p[j] = leaf;
                    let next = self.score(p, penalty);
                    (next.score, next)
                })
            });
            shortlist.push(refined.unwrap_or(t));
        }
        shortlist.extend(self.radial());
        shortlist
            .into_iter()
            .filter_map(|t| {
                let p = t.p;
                self.column(p, t.penalty, self.x.row_iter().map(|r| p[0].value(r) * p[1].value(r) * p[2].value(r)))
            })
            .collect()
    }

    fn risk(&self, predict: impl Fn(usize) -> (f64, f64)) -> f64 {
        let n = self.y.len() as f64;
        let mut loss = self.prior;
        let mut uncertainty = 0.;
        for (i, y) in self.y.iter().enumerate() {
            let (f, h) = predict(i);
            let d = 1. - 1. / n - h;
            if d < 1e-10 {
                return f64::INFINITY;
            }
            loss += (y - f).powi(2) / d;
            uncertainty -= d.ln();
        }
        loss * (uncertainty / n).exp()
    }

    fn select(&self, cols: &[Column], shared: Option<f64>) -> Model {
        let corr = |a: &Column, b: &Column| dot(&a.z[..self.y.len()], &b.z);
        let mut best = 0.55;
        let mut chosen = [(0, 0.); 3];
        for (i, a) in cols.iter().enumerate() {
            let loss = 1. + self.prior - a.gain * a.gain;
            let pa = shared.unwrap_or(1.) * a.penalty;
            let score = loss * pa;
            if score < best {
                let risk = pa * self.risk(|m| (a.gain * a.z[m], a.z[m].powi(2)));
                if risk < best {
                    best = risk;
                    chosen = [(i, a.gain), (0, 0.), (0, 0.)];
                }
            }
            for (j, b) in cols[..i].iter().enumerate() {
                let r = corr(a, b);
                let den = 1. - r * r;
                if den < 1e-5 {
                    continue;
                }
                let g = b.gain - r * a.gain;
                let v = g / den;
                let u = a.gain - r * v;
                let penalty = pa * b.penalty;
                let score = (loss - g * v) * penalty;
                let hat = |m: usize| a.z[m].powi(2) + (b.z[m] - r * a.z[m]).powi(2) / den;
                if score < best {
                    let risk = penalty * self.risk(|m| (u * a.z[m] + v * b.z[m], hat(m)));
                    if risk < best {
                        best = risk;
                        chosen = [(i, u), (j, v), (0, 0.)];
                    }
                }
                if shared.is_none() {
                    continue;
                }
                for (k, c) in cols[..j].iter().enumerate() {
                    let s = corr(a, c);
                    let t = corr(b, c);
                    let h = (t - r * s) / den;
                    let f = s - r * h;
                    let norm = 1. - f * s - h * t;
                    if norm < 1e-5 {
                        continue;
                    }
                    let gain = c.gain - u * s - v * t;
                    let w = gain / norm;
                    let score = (score - penalty * gain * w) * c.penalty;
                    if score < best {
                        let risk = penalty
                            * c.penalty
                            * self.risk(|m| {
                                let q = c.z[m] - f * a.z[m] - h * b.z[m];
                                (u * a.z[m] + v * b.z[m] + w * q, hat(m) + q * q / norm)
                            });
                        if risk < best {
                            best = risk;
                            chosen = [(i, u - f * w), (j, v - h * w), (k, w)];
                        }
                    }
                }
            }
        }
        let mut bias = 0.;
        let terms = chosen.map(|(i, w)| {
            if w == 0. {
                return ([UNIT; 3], 0.);
            }
            let c = &cols[i];
            let scale = w / c.norm;
            bias -= scale * c.bias;
            (c.p, scale)
        });
        Model { score: best, terms, bias }
    }

    fn shared(&self, atoms: &[Atom], mut best: Model) -> Model {
        let mut columns = Vec::with_capacity(4 * self.x.cols() + 1);
        let mut profile = |leaf: Leaf, penalty: f64, raw: &[f64]| {
            columns.clear();
            if leaf != UNIT {
                columns.extend(self.column([leaf, UNIT, UNIT], self.literal, raw.iter().copied()));
            }
            for a in atoms.iter().filter(|a| a.simple && (leaf == UNIT || a.leaf.0 != leaf.0)) {
                columns.extend(self.column([leaf, a.leaf, UNIT], self.literal * a.penalty, raw.iter().zip(&a.raw).map(|(x, y)| x * y)));
                if matches!(leaf.1, Inv(_)) && a.leaf.1 == X {
                    columns.extend(self.column(
                        [leaf, leaf, a.leaf],
                        self.literal * a.penalty * self.penalty(1.),
                        raw.iter().zip(&a.raw).map(|(x, y)| x * x * y),
                    ));
                }
            }
            self.select(&columns, Some(penalty))
        };
        let mut raw = [1.; N];
        let plain = profile(UNIT, 1., &raw[..self.y.len()]);
        if plain.score < best.score {
            best = plain;
        }
        let mut seed = None;
        let mut lowest = 0.55;
        for a in atoms {
            let m = profile(a.leaf, a.penalty, &a.raw);
            if a.leaf.variable() && m.score < lowest {
                seed = Some((a.leaf, a.penalty));
                lowest = m.score;
            }
            if m.score < best.score {
                best = m;
            }
        }
        if let Some((leaf, penalty)) = seed
            && let Some(m) = self.tune(leaf, penalty, lowest, |a, p| {
                for (z, r) in raw.iter_mut().zip(self.x.row_iter()) {
                    *z = a.value(r);
                }
                let m = profile(a, p, &raw[..self.y.len()]);
                (m.score, m)
            })
            && m.score < best.score
        {
            return m;
        }
        best
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(24..=N).contains(&y.len()) || !(1..=6).contains(&x.cols()) || x.rows() != y.len() || !x.is_finite() {
        return None;
    }
    let mut z = y.to_vec();
    let (bias, norm) = center(&mut z);
    if !(norm > bias.abs() * 1e-12 && norm.is_finite()) {
        return None;
    }
    for v in &mut z {
        *v /= norm;
    }
    let n = y.len() as f64;
    let search = Search { x, y: &z, prior: 2. * 0.05_f64.powi(2) / n, literal: (7. / n).exp() };
    let atoms = search.atoms();
    let model = search.shared(&atoms, search.select(&search.columns(&atoms), None));
    let rest = 1. - z.iter().map(|t| t * t).fold(0., f64::max) * n / (n - 1.);
    if model.score >= rest + search.prior || model.terms.iter().all(|&(_, w)| w == 0.) {
        return None;
    }
    let offset = bias + norm * model.bias;
    if !offset.is_finite() || model.terms.iter().any(|(_, w)| !(w * norm).is_finite()) {
        return None;
    }
    let terms = Expr::sum(
        model
            .terms
            .into_iter()
            .filter(|&(_, w)| w != 0.)
            .map(|(p, w)| p.into_iter().filter(|a| *a != UNIT).fold(Expr::float(w * norm), |e, a| e * a.expr(x.cols()))),
    );
    Some(Expr::float(offset) + terms)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::{check::fvu, values};

    fn panel(f: impl Fn(&[f64]) -> f64) {
        let mut state = 31_u64;
        let mut draw = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        };
        let x = Mat::from_fn(160, 5, |_, _| 40. * draw());
        let mut y = x.row_iter().map(f).collect::<Vec<_>>();
        let sd = eqfind_core::linalg::std(&y[..48]);
        for t in &mut y[..48] {
            *t += 0.04 * sd * (0..12).map(|_| draw()).sum::<f64>();
        }
        let e = propose(&x.slice_rows(0, 48), &y[..48]).unwrap();
        let pred = values(&e, &x.slice_rows(48, 160));
        assert!(fvu(&pred, &y[48..]).unwrap() < 0.025, "{e}");
    }

    #[test]
    fn signed_exponential_amplitude() {
        panel(|r| 23. + (r[2] - 0.73 * r[0]) * (0.27 * r[4]).exp());
    }

    #[test]
    fn shifted_denominator_with_nuisance_axes() {
        panel(|r| -9. + (3.5 * r[4] - r[1]) / (r[0].abs() + 1.8));
    }

    #[test]
    fn multiple_inverse_powers() {
        panel(|r| 27. - 91. * r[3].powi(2) / (r[2] * r[0]));
    }

    #[test]
    fn impulse_alone_is_not_evidence_for_a_pole() {
        let x = Mat::from_fn(36, 2, |i, j| ((i * (1 + 4 * j)) % 37) as f64 + 0.001);
        let mut y = [0.; 36];
        y[0] = 100.;
        assert!(propose(&x, &y).is_none());
    }
}
