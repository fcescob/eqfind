use super::{Columns, Expr, Mat, constant, fvu, max_abs, median, predict};

mod powers;

const N: usize = 12;
type Jet = [f64; N];

struct Arc<'a> {
    x: &'a Mat,
    y: &'a [f64],
    t: Jet,
    z: Jet,
    peak: f64,
    floor: f64,
}

impl<'a> Arc<'a> {
    fn new(x: &'a Mat, y: &'a [f64]) -> Option<Self> {
        if x.cols() != 1 || y.len() < 3 * N {
            return None;
        }
        let t = x.as_slice();
        let lo = t.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = t.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let peak = max_abs(y);
        if lo * hi <= 0. || hi - lo > 8. * lo.abs().min(hi.abs()) || !(1e-50..1e50).contains(&peak) {
            return None;
        }
        let mut order: Vec<_> = (0..y.len()).collect();
        order.sort_unstable_by(|&i, &j| t[i].total_cmp(&t[j]));
        let mut direction = 0.;
        let mut turns = 0;
        for p in order.windows(2) {
            let d = y[p[1]] - y[p[0]];
            if d.abs() > 1e-13 * peak {
                if d * direction < 0. {
                    turns += 1;
                    if turns > 6 {
                        return None;
                    }
                }
                direction = d;
            }
        }
        let rows: [usize; N] = std::array::from_fn(|j| order[j * (order.len() - 1) / (N - 1)]);
        let t = rows.map(|i| t[i]);
        if direction == 0. || t.windows(2).any(|p| p[0] == p[1]) {
            return None;
        }
        let floor = median(&y.iter().map(|u| u.abs()).collect::<Vec<_>>()).min(1.);
        Some(Self { x, y, t, z: rows.map(|i| y[i]), peak, floor })
    }

    fn replay(&self, law: Expr) -> Option<Expr> {
        let p = predict(&law, &Columns::new(self.x))?;
        let mut energy = 0.;
        for (u, t) in p.iter().zip(self.y) {
            let e = (u - t).abs();
            if e > (1e-10 * t.abs() + 1e-12 * self.floor).min(2e-14 * self.peak) {
                return None;
            }
            energy += e * e;
        }
        (energy <= (4. * f64::EPSILON * self.peak).powi(2) * p.len() as f64 && fvu(&p, self.y)? <= 1e-22).then_some(law)
    }

    fn reconstruct(&self, law: impl Fn(fn(f64) -> Expr) -> Expr) -> Option<Expr> {
        self.replay(law(constant)).or_else(|| self.replay(law(Expr::float)))
    }
}

#[derive(Clone, Copy)]
enum Op {
    Recip,
    Root,
    Fourth,
    Log,
    Sin,
    Cos,
    Exp,
}

const OPS: [Op; 7] = [Op::Recip, Op::Root, Op::Fourth, Op::Log, Op::Sin, Op::Cos, Op::Exp];

impl Op {
    fn value(self, x: f64) -> f64 {
        match self {
            Self::Recip => x.recip(),
            Self::Root => x.sqrt(),
            Self::Fourth => x.sqrt().sqrt(),
            Self::Log => x.abs().ln(),
            Self::Sin => x.sin(),
            Self::Cos => x.cos(),
            Self::Exp => x.exp(),
        }
    }

    fn apply(self, x: Expr) -> Expr {
        match self {
            Self::Recip => x.powi(-1),
            Self::Root => x.sqrt(),
            Self::Fourth => x.sqrt().sqrt(),
            Self::Log => x.abs().log(),
            Self::Sin => x.sin(),
            Self::Cos => x.cos(),
            Self::Exp => x.exp(),
        }
    }
}

#[derive(Clone, Copy)]
enum Recipe {
    Axis,
    One,
    Unary(Op, usize),
    Sum(usize, usize, bool),
    Product(usize, usize, bool),
}

struct Bank {
    jets: Vec<Jet>,
    recipes: Vec<Recipe>,
}

impl Bank {
    fn new(t: Jet) -> Self {
        Self { jets: vec![t, [1.; N]], recipes: vec![Recipe::Axis, Recipe::One] }
    }

    fn expr(&self, i: usize) -> Expr {
        match self.recipes[i] {
            Recipe::Axis => Expr::sym(0),
            Recipe::One => Expr::one(),
            Recipe::Unary(op, a) => op.apply(self.expr(a)),
            Recipe::Sum(a, b, false) => self.expr(a) + self.expr(b),
            Recipe::Sum(a, b, true) => self.expr(a) - self.expr(b),
            Recipe::Product(a, b, false) => self.expr(a) * self.expr(b),
            Recipe::Product(a, b, true) => self.expr(a) / self.expr(b),
        }
    }

    fn push(&mut self, v: Jet, r: Recipe) -> Option<usize> {
        if !v.iter().all(|u| u.abs() < 1e50) || v.iter().all(|u| *u == v[0]) {
            return None;
        }
        let i = self.jets.len();
        self.jets.push(v);
        self.recipes.push(r);
        Some(i)
    }

    fn chart(&mut self, i: usize) -> Vec<usize> {
        let mut ids = vec![i];
        for op in OPS {
            let v = self.jets[i].map(|u| op.value(u));
            ids.extend(self.push(v, Recipe::Unary(op, i)));
        }
        ids
    }

    fn product(&mut self, i: usize, j: usize, div: bool) -> Option<usize> {
        let v = std::array::from_fn(|k| if div { self.jets[i][k] / self.jets[j][k] } else { self.jets[i][k] * self.jets[j][k] });
        self.push(v, Recipe::Product(i, j, div))
    }

    fn sum(&mut self, i: usize, j: usize, sub: bool) -> Option<usize> {
        let sign = if sub { -1. } else { 1. };
        let v = std::array::from_fn(|k| self.jets[i][k] + sign * self.jets[j][k]);
        self.push(v, Recipe::Sum(i, j, sub))
    }
}

fn pivot(x: &Jet) -> usize {
    (1..N).fold(0, |i, j| if x[j].abs() > x[i].abs() { j } else { i })
}

struct Quotient<'a> {
    a: &'a Jet,
    i: usize,
    j: usize,
    gain: f64,
    r: Jet,
    tol: f64,
}

impl<'a> Quotient<'a> {
    fn new(y: &Jet, a: &'a Jet) -> Option<Self> {
        let i = pivot(a);
        let gain = y[i] / a[i];
        let r = std::array::from_fn(|k| y[k] - gain * a[k]);
        let j = pivot(&r);
        let tol = max_abs(y) * 2e-12;
        (r[j].abs() > tol).then_some(Self { a, i, j, gain, r, tol })
    }

    fn reduce(&self, b: &Jet) -> Jet {
        let c = b[self.i] / self.a[self.i];
        std::array::from_fn(|k| b[k] - c * self.a[k])
    }

    fn pair(&self, b: &Jet) -> Option<[f64; 2]> {
        let s = b[self.i] / self.a[self.i];
        let d = b[self.j] - s * self.a[self.j];
        if d.abs() <= 1e-9 * b[self.i].abs() {
            return None;
        }
        let v = self.r[self.j] / d;
        let u = self.gain - v * s;
        (0..N).all(|k| (v * (b[k] - s * self.a[k]) - self.r[k]).abs() <= self.tol).then_some([u, v])
    }
}

fn snap(v: f64) -> f64 {
    let q = (2. * v).round() / 2.;
    if (v - q).abs() <= 1e-6 * v.abs() { q } else { v }
}

impl Arc<'_> {
    fn linear<const K: usize>(&self, bank: &Bank, ids: [usize; K], beta: [f64; K]) -> Option<Expr> {
        let sparse = std::array::from_fn(|i| if beta[i].abs() * max_abs(&bank.jets[ids[i]]) <= 2e-14 * self.peak { 0. } else { snap(beta[i]) });
        for (b, number) in [(sparse, constant as fn(f64) -> Expr), (beta, Expr::float)] {
            if (0..N).all(|k| {
                let pred = (0..K).map(|i| b[i] * bank.jets[ids[i]][k]).sum::<f64>();
                (pred - self.z[k]).abs() <= 2e-14 * self.peak
            }) {
                let law = (0..K).map(|i| number(b[i]) * bank.expr(ids[i])).reduce(|a, b| a + b)?;
                if let Some(law) = self.replay(law) {
                    return Some(law);
                }
            }
        }
        None
    }

    fn pairs(&self, bank: &Bank, ids: &[usize]) -> Option<Expr> {
        for (i, &a) in ids.iter().enumerate() {
            let Some(q) = Quotient::new(&self.z, &bank.jets[a]) else { continue };
            for &b in &ids[..i] {
                if let Some(beta) = q.pair(&bank.jets[b])
                    && let Some(law) = self.linear(bank, [a, b], beta)
                {
                    return Some(law);
                }
            }
        }
        None
    }

    fn triples(&self, bank: &Bank, seeds: &[usize], carriers: &[usize]) -> Option<Expr> {
        for (i, &a) in seeds.iter().enumerate() {
            let Some(p) = Quotient::new(&self.z, &bank.jets[a]) else { continue };
            for &b in &seeds[..i] {
                let v = p.reduce(&bank.jets[b]);
                let Some(q) = Quotient::new(&p.r, &v) else { continue };
                if q.r[q.j].abs() < 1e-6 * self.peak {
                    continue;
                }
                for &c in carriers {
                    if let Some([h, k]) = q.pair(&p.reduce(&bank.jets[c])) {
                        let g = (self.z[p.i] - h * bank.jets[b][p.i] - k * bank.jets[c][p.i]) / p.a[p.i];
                        if let Some(law) = self.linear(bank, [a, b, c], [g, h, k]) {
                            return Some(law);
                        }
                    }
                }
            }
        }
        None
    }

    fn transport(&self, bank: &Bank, offset: (usize, f64), pair: [usize; 2], beta: [f64; 3]) -> Option<Expr> {
        let [c, g, h] = beta;
        let [a, b] = pair;
        let short = |t: f64| {
            for unit in [1., c] {
                for d in 1..=4 {
                    let k = (t / unit * d as f64).round();
                    let v = k / d as f64 * unit;
                    if k.abs() <= 8. && (v - t).abs() <= 1e-6 * t.abs().max(1.) {
                        return Some(v);
                    }
                }
            }
            None
        };
        if short(g).is_some() && short(h).is_some() {
            return None;
        }
        for i in -3..=3 {
            let Some(p) = short(g - i as f64 / c) else { continue };
            for j in -3..=3 {
                let Some(q) = short(h - j as f64 / c) else { continue };
                let r = (0..N).map(|k| (i as f64 * bank.jets[a][k] + j as f64 * bank.jets[b][k]).abs()).fold(0., f64::max) / c;
                if !(0. ..=1e-5).contains(&r) {
                    continue;
                }
                let clock = constant(p) * bank.expr(a) + constant(q) * bank.expr(b);
                let amplitude = constant(c) + i * bank.expr(a) + j * bank.expr(b);
                if let Some(law) = self.replay((constant(offset.1) * bank.expr(offset.0) + amplitude * clock.exp()).log()) {
                    return Some(law);
                }
            }
        }
        None
    }

    fn products(&self, bank: &Bank, chart: &[usize], exterior: &[usize]) -> Option<Expr> {
        let i = pivot(&self.z);
        for (j, &a) in chart.iter().enumerate() {
            for &b in &chart[..=j] {
                let ab: Jet = std::array::from_fn(|k| bank.jets[a][k] * bank.jets[b][k]);
                for &c in exterior {
                    let g = self.z[i] / (ab[i] * bank.jets[c][i]);
                    if (0..N).all(|k| (self.z[k] - g * ab[k] * bank.jets[c][k]).abs() <= 2e-14 * self.peak)
                        && let Some(law) = self.replay(constant(g) * bank.expr(a) * bank.expr(b) * bank.expr(c))
                    {
                        return Some(law);
                    }
                }
            }
        }
        None
    }

    fn exponential(&self, bank: &Bank, seeds: &[usize], charts: &[Vec<usize>]) -> Option<Expr> {
        let y = self.z.map(f64::exp);
        if !y.iter().all(|v| v.is_normal()) {
            return None;
        }
        for &a in seeds {
            for sign in [1., -1.] {
                let z: Jet = std::array::from_fn(|i| (y[i] - sign * bank.jets[a][i]).ln());
                if !z.iter().all(|u| u.is_finite()) {
                    continue;
                }
                let target = z.map(|u| u - z[0]);
                let tol = 2e-14 * max_abs(&z);
                for &b in seeds {
                    let v = &bank.jets[b];
                    let base = v.map(|t| t - v[0]);
                    let j = pivot(&base);
                    if base[j] == 0. {
                        continue;
                    }
                    let g = target[j] / base[j];
                    if (0..N).all(|k| (target[k] - g * base[k]).abs() <= tol) {
                        let amplitude = (z[0] - g * v[0]).exp();
                        if amplitude.is_normal()
                            && let Some(law) = self.reconstruct(|num| (constant(sign) * bank.expr(a) + num(amplitude) * (num(g) * bank.expr(b)).exp()).log())
                        {
                            return Some(law);
                        }
                    }
                }
                for chart in charts {
                    let u = &bank.jets[chart[0]];
                    let base = u.map(|v| v - u[0]);
                    let Some(q) = Quotient::new(&target, &base) else { continue };
                    for &b in &chart[1..] {
                        let v = &bank.jets[b];
                        if let Some([g, h]) = q.pair(&v.map(|t| t - v[0])) {
                            let amplitude = (z[0] - g * u[0] - h * v[0]).exp();
                            if !amplitude.is_normal() {
                                continue;
                            }
                            if let Some(law) = self.transport(bank, (a, sign), [chart[0], b], [amplitude, g, h]) {
                                return Some(law);
                            }
                            if let Some(law) = self.reconstruct(|num| {
                                let exponent = num(g) * bank.expr(chart[0]) + num(h) * bank.expr(b);
                                (constant(sign) * bank.expr(a) + num(amplitude) * exponent.exp()).log()
                            }) {
                                return Some(law);
                            }
                        }
                    }
                }
            }
        }
        None
    }

    fn words(&self) -> Option<Expr> {
        let mut bank = Bank::new(self.t);
        let mut seeds = bank.chart(0);
        let charts: Vec<_> = seeds[1..].iter().map(|&j| bank.chart(j)).collect();
        seeds.push(1);
        let mut pairs = seeds.clone();
        for (i, &a) in seeds.iter().enumerate() {
            for &b in &seeds[..=i] {
                if a != 1 && b != 1 {
                    pairs.extend(bank.product(a, b, false));
                    if a != b {
                        pairs.extend(bank.product(a, b, true));
                        pairs.extend(bank.product(b, a, true));
                    }
                }
            }
        }
        if let Some(law) = self.pairs(&bank, &pairs).or_else(|| self.exponential(&bank, &seeds, &charts)) {
            return Some(law);
        }
        let mut exterior = pairs.clone();
        for chart in &charts {
            for &b in &chart[1..] {
                exterior.push(b);
                for &a in &seeds {
                    if a != 1 {
                        exterior.extend(bank.product(a, b, false));
                        exterior.extend(bank.product(a, b, true));
                    }
                }
            }
        }
        if let Some(law) = self.triples(&bank, &seeds, &exterior) {
            return Some(law);
        }
        for chart in &charts {
            for &b in &chart[1..] {
                let clear: Jet = std::array::from_fn(|k| self.z[k] * bank.jets[b][k]);
                for &a in &seeds {
                    let v: Jet = std::array::from_fn(|k| bank.jets[a][k] * bank.jets[b][k]);
                    let Some(q) = Quotient::new(&clear, &v) else { continue };
                    for &c in &pairs {
                        if let Some([g, h]) = q.pair(&bank.jets[c])
                            && let Some(law) = self.reconstruct(|num| num(g) * bank.expr(a) + num(h) * bank.expr(c) / bank.expr(b))
                        {
                            return Some(law);
                        }
                    }
                }
            }
        }
        for &b in &seeds[1..] {
            for sub in [false, true] {
                let Some(u) = bank.sum(b, 0, sub) else { continue };
                let weighted = bank.product(b, u, false);
                for w in [Some(u), weighted].into_iter().flatten() {
                    let chart = bank.chart(w);
                    if let Some(law) = self.pairs(&bank, &chart).or_else(|| self.products(&bank, &chart, &exterior)) {
                        return Some(law);
                    }
                }
            }
        }
        None
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let arc = Arc::new(x, y)?;
    arc.words().or_else(|| powers::recover(&arc))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn panel(a: f64, b: f64) -> Mat {
        Mat::from_fn(137, 1, |i, _| a + (b - a) * ((i * 31) % 137) as f64 / 136.)
    }

    fn transfer(train: (f64, f64), beyond: (f64, f64), f: fn(f64) -> f64) {
        let x = panel(train.0, train.1);
        let y: Vec<_> = x.as_slice().iter().copied().map(f).collect();
        let law = propose(&x, &y).expect("no recovered germ");
        let x = panel(beyond.0, beyond.1);
        let z = predict(&law, &Columns::new(&x)).expect("lost real domain");
        for (&t, value) in x.as_slice().iter().zip(z) {
            assert!((value - f(t)).abs() <= 1e-10 * (1. + f(t).abs()), "{law} at {t}");
        }
    }

    #[test]
    fn shared_arguments_continue_beyond_the_short_arc() {
        transfer((1.7, 2.1), (2.5, 4.), |t| {
            let u = t + t.cos();
            2.75 * u.sin() * u.ln() * t.sqrt() * t.cos().cos()
        });
        transfer((-2.87, -2.61), (-2.4, -1.7), |t| {
            let u = t.sin() * (t.sin() + t);
            1.49 * u.sqrt() - 0.67 * u.cos()
        });
    }

    #[test]
    fn independent_gains_and_reciprocal_clock() {
        transfer((80., 101.), (11., 52.), |t| 2.4 * t.ln() - 3.7 * t.sqrt() + 0.43 * t * t.sqrt().sin());
        transfer((51., 89.), (6., 10.), |t| (t.sqrt() + 7.14 * (4.5 / t - 1.773 * t.recip().sin()).exp()).ln());
        transfer((0.35, 0.65), (0.8, 0.9), |t| 0.472 * t.sqrt() * t.sin() - 2.673 * t.exp() / t.ln());
    }

    #[test]
    fn a_nearly_silent_amplitude_is_not_a_free_exponent() {
        transfer((430., 960.), (1.2, 4.7), |t| {
            let u = t.recip();
            let v = u.sin();
            let gain = 13.785;
            (t.ln() + (gain + 2. * (u - v)) * (gain * u / 3. - 1.5 * v).exp()).ln()
        });
    }

    #[test]
    fn sparse_relations_keep_the_divisor() {
        transfer((132., 289.), (2., 21.), |t| {
            let p = t.sqrt().sqrt();
            (3. * t * t.sqrt() + 2. * t - 4. * p + p.recip()) / (1. + 3. * p)
        });
        transfer((42., 105.), (2., 21.), |t| {
            let l = t.ln();
            (2. * t * t.sqrt() - 3. * t.sqrt() * l.sqrt() + 2. * l - t.recip()) / (1. + l / t)
        });
    }

    #[test]
    fn rejects_an_unresolved_alias_and_corruption_between_probes() {
        let x = panel(320., 321.6);
        let y: Vec<_> = x.as_slice().iter().map(|&t| (t - 0.8).atan() + t.sqrt()).collect();
        assert!(propose(&x, &y).is_none());
        let x = panel(0.35, 0.65);
        let mut y: Vec<_> = x.as_slice().iter().map(|&t| t.sqrt() * t.sin() - 2. * t.exp() / t.ln()).collect();
        y[1] += 1e-7;
        assert!(propose(&x, &y).is_none());
    }
}
