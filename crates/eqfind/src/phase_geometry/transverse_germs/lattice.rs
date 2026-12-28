use super::{Expr, K, Letters, PI, Section, Trace, fit, plus, predict, times};

// Work in half turns. Both preimages of a periodic observation form one
// alternating lattice. A horizontal translation gives the cosine chart.
struct Lattice {
    phi: Trace,
    width: Trace,
}

impl Lattice {
    fn new(y: Trace, err: Trace) -> Self {
        let angle = |x: f64| x.clamp(-1., 1.).asin() / PI;
        let phi = y.map(angle);
        let width = std::array::from_fn(|i| 2e-8 + (angle(y[i] + err[i]) - phi[i]).max(phi[i] - angle(y[i] - err[i])));
        Self { phi, width }
    }

    fn lift(&self, i: usize, n: i32, shift: f64) -> f64 {
        f64::from(n) - shift + if n % 2 == 0 { self.phi[i] } else { -self.phi[i] }
    }

    fn agrees(&self, i: usize, t: f64, shift: f64, uncertainty: f64) -> bool {
        let n = (t + shift).round();
        let phi = if n as i64 % 2 == 0 { self.phi[i] } else { -self.phi[i] };
        (t + shift - n - phi).abs() <= self.width[i] + uncertainty
    }

    // Two well-separated rows fix two continuous gains for each choice
    // of winding numbers. All other rows are independent witnesses.
    fn plane(&self, panel: &Section, u: Trace, v: Trace, pivots: [usize; 2], bounds: [i32; 2], shift: f64, expr: impl Fn() -> (Expr, Expr)) -> Option<Expr> {
        let [i, j] = pivots;
        let det = u[i] * v[j] - v[i] * u[j];
        if !det.is_normal() {
            return None;
        }
        let w = (0..K).find(|&k| k != i && k != j)?;
        let p = (v[j] * u[w] - u[j] * v[w]) / det;
        let q = (u[i] * v[w] - v[i] * u[w]) / det;
        let tol = (p.abs() + q.abs()) * 1e-8;
        if tol > 1e-3 {
            return None;
        }
        let [m, n] = bounds;
        for k in -m..=m {
            let x = self.lift(i, k, shift);
            for l in -n..=n {
                let y = self.lift(j, l, shift);
                if !self.agrees(w, p * x + q * y, shift, tol) {
                    continue;
                }
                let a = (x * v[j] - y * v[i]) / det;
                let b = (y * u[i] - x * u[j]) / det;
                if !(0..K).all(|s| self.agrees(s, a * u[s] + b * v[s], shift, tol)) {
                    continue;
                }
                let Some([a, b]) = fit(K, 4, [a * PI, b * PI], |s, [a, b]| {
                    let (p, d) = (a * u[s] + b * v[s] + PI * shift).sin_cos();
                    (panel.t[s] - p, [u[s] * d, v[s] * d])
                }) else {
                    continue;
                };
                if !(0..K).all(|s| ((a * u[s] + b * v[s] + PI * shift).sin() - panel.t[s]).abs() < 1e-11) {
                    continue;
                }
                let (u, v) = expr();
                let t = Expr::float(a) * u + Expr::float(b) * v;
                if let Some(e) = panel.replay(if shift == 0. { t.sin() } else { t.cos() }) {
                    return Some(e);
                }
            }
        }
        None
    }
}

fn extreme(v: Trace) -> usize {
    (1..K).fold(0, |i, j| if v[j].abs() > v[i].abs() { j } else { i })
}

fn spans_wave(y: Trace) -> bool {
    let min = y.iter().copied().fold(f64::INFINITY, f64::min);
    let max = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    min < -0.5 && max > 0.5 && y.iter().filter(|v| v.abs() < 0.96).count() >= K / 2
}

pub(super) fn bounded(panel: &Section, bank: &Letters, atoms: &[usize], quadratics: &[usize]) -> Option<Expr> {
    let lattice = Lattice::new(panel.t, [0.; K]);
    let winding = spans_wave(panel.t);
    let radius = if winding { 7 } else { 1 };
    if panel.t.iter().all(|v| (v - panel.t[0]).abs() < 1e-7) {
        return None;
    }
    let basis: Vec<_> = atoms.iter().chain(quadratics).copied().collect();
    for (s, &a) in basis.iter().enumerate() {
        let u = bank.v[a];
        let i = extreme(u);
        for &b in &basis[..s] {
            let v = bank.v[b];
            let j = extreme(plus(v, u, -v[i] / u[i]));
            for shift in [0., 0.5] {
                if let Some(e) = lattice.plane(panel, u, v, [i, j], [radius, radius], shift, || (bank.expr(a), bank.expr(b))) {
                    return Some(e);
                }
            }
        }
    }
    if !winding {
        return None;
    }
    // Build new coordinate charts from the same basis. Near a zero of a
    // chart the admissible winding range contracts. Pick those rows first
    // and reject charts that require unbounded local gain before fitting.
    for (i, &a) in basis.iter().enumerate().skip(1) {
        for &b in &basis[..i] {
            for op in [Op::Sum, Op::Difference, Op::Product, Op::Ratio, Op::InverseRatio] {
                let t: Trace = std::array::from_fn(|k| op.apply(bank.v[a][k], bank.v[b][k]));
                let pair = t.map(f64::sin_cos);
                // A chart can be an arithmetic coordinate itself, not just
                // a periodic embedding. Normalize only the branch bounds;
                // the continuous regression stays in original units.
                enum Embedding {
                    Linear,
                    Sine,
                    Cosine,
                }
                use Embedding::*;
                for (u, embedding) in [(t, Linear), (pair.map(|p| p.0), Sine), (pair.map(|p| p.1), Cosine)] {
                    let radius = if matches!(embedding, Linear) { 7. / u[extreme(u)].abs() } else { 7. };
                    if !radius.is_normal() {
                        continue;
                    }
                    let mut pivots = [0, 1];
                    if u[0].abs() > u[1].abs() {
                        pivots.swap(0, 1)
                    }
                    for k in 2..K {
                        if u[k].abs() < u[pivots[1]].abs() {
                            pivots[1] = k;
                            if u[k].abs() < u[pivots[0]].abs() {
                                pivots.swap(0, 1)
                            }
                        }
                    }
                    let bounds = pivots.map(|k| (radius * u[k].abs() + 1.) as i32);
                    for shift in [0., 0.5] {
                        if (0..K).any(|k| (lattice.phi[k] - shift).abs() > radius * u[k].abs() + 1e-8) {
                            continue;
                        }
                        for &j in &atoms[1..] {
                            if let Some(e) = lattice.plane(panel, u, times(u, bank.v[j]), pivots, bounds, shift, || {
                                let t = op.apply(bank.expr(a), bank.expr(b));
                                let u = match embedding {
                                    Sine => t.sin(),
                                    Cosine => t.cos(),
                                    Linear => t,
                                };
                                (u.clone(), u * bank.expr(j))
                            }) {
                                return Some(e);
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

#[derive(Clone, Copy)]
enum Op {
    Sum,
    Difference,
    Product,
    Ratio,
    InverseRatio,
}
impl Op {
    fn apply<T>(self, a: T, b: T) -> T
    where
        T: std::ops::Add<Output = T> + std::ops::Sub<Output = T> + std::ops::Mul<Output = T> + std::ops::Div<Output = T>,
    {
        match self {
            Self::Sum => a + b,
            Self::Difference => a - b,
            Self::Product => a * b,
            Self::Ratio => a / b,
            Self::InverseRatio => b / a,
        }
    }
}

#[derive(Clone, Copy)]
struct Word {
    a: usize,
    b: usize,
    c: usize,
    inner: Op,
    outer: Op,
}
impl Word {
    fn eval(&self, v: &[Vec<f64>], i: usize) -> f64 {
        self.outer.apply(self.inner.apply(v[self.a][i], v[self.b][i]), v[self.c][i])
    }
    fn expr(&self, bank: &Letters, atoms: &[usize]) -> Expr {
        let x = |k: usize| bank.expr(atoms[k]);
        self.outer.apply(self.inner.apply(x(self.a), x(self.b)), x(self.c))
    }
}

// The response and clock spaces are two independent copies of a shallow
// arithmetic dictionary. Generate leaves lazily and construct no expression
// trees until the numeric constraints have been satisfied.
fn search<T>(n: usize, mut visit: impl FnMut(Word) -> Option<T>) -> Option<T> {
    use Op::*;
    for a in 0..n {
        for b in 0..=a {
            for inner in [Product, Sum, Difference] {
                if a == b && !matches!(inner, Product) {
                    continue;
                }
                for c in 0..n {
                    for outer in [Product, Ratio, InverseRatio] {
                        if matches!(outer, Ratio) && c == 0 || matches!((inner, outer), (Product, Product)) && c > b {
                            continue;
                        }
                        if let Some(value) = visit(Word { a, b, c, inner, outer }) {
                            return Some(value);
                        }
                    }
                }
            }
        }
    }
    None
}

struct Drift {
    word: Word,
    gain: f64,
    trend: Trace,
    lattice: Lattice,
}

pub(super) fn displaced(panel: &Section, bank: &Letters, atoms: &[usize], order: &[usize]) -> Option<Expr> {
    let y = panel.y;
    let hi = *order.last()?;
    let lo = if y[hi] > 0. { (0..y.len()).min_by(|&i, &j| y[i].total_cmp(&y[j]))? } else { (0..y.len()).max_by(|&i, &j| y[i].total_cmp(&y[j]))? };
    if (y[hi] - y[lo]).abs() < 1. {
        return None;
    }
    let anchors = [hi, lo];
    let (active, values): (Vec<_>, Vec<_>) = atoms.iter().filter_map(|&a| predict(&bank.expr(a), &panel.cols).map(|v| (a, v))).unzip();
    let atoms = active.as_slice();
    let mut trends = Vec::new();
    search::<()>(atoms.len(), |word| {
        let mut lo = f64::NEG_INFINITY;
        let mut hi = f64::INFINITY;
        for &i in anchors.iter().chain(&panel.rows).chain(order) {
            let t = word.eval(&values, i);
            if t == 0. {
                if y[i].abs() > 1. {
                    return None;
                }
                continue;
            }
            let l = (y[i] - 1.) / t;
            let r = (y[i] + 1.) / t;
            lo = lo.max(l.min(r));
            hi = hi.min(l.max(r));
            if lo > hi {
                return None;
            }
        }
        let gain = (lo + hi) * 0.5;
        let width = (hi - lo) * 0.5;
        if gain.is_finite() && width < 0.1 * gain.abs() {
            let t = panel.rows.map(|i| word.eval(&values, i));
            // A resolved winding visits both extrema repeatedly. Mere
            // clipping to [-1,1] also admits many non-periodic trends.
            if width * t[extreme(t)].abs() < PI / y.len() as f64 {
                let mut visits = [0; 2];
                for (i, &obs) in y.iter().enumerate() {
                    let r = obs - gain * word.eval(&values, i);
                    if r.abs() > 0.985 {
                        visits[usize::from(r.is_sign_positive())] += 1;
                    }
                }
                if visits.into_iter().min()? >= (y.len() / 100).max(2) {
                    let lattice = Lattice::new(plus(panel.t, t, -gain), t.map(|x| (width * x).abs()));
                    trends.push(Drift { word, gain, trend: t, lattice });
                }
            }
        }
        None
    });
    if trends.is_empty() {
        return None;
    }
    // Narrow gain intervals sometimes occur by accident. Search the hull
    // of all admissible phase lifts once, then intersect a surviving
    // clock with each individual lift.
    let mut lower = [f64::INFINITY; K];
    let mut upper = [f64::NEG_INFINITY; K];
    for drift in &trends {
        let l = &drift.lattice;
        for i in 0..K {
            lower[i] = lower[i].min(l.phi[i] - l.width[i]);
            upper[i] = upper[i].max(l.phi[i] + l.width[i]);
        }
    }
    let lattice = Lattice { phi: std::array::from_fn(|i| (lower[i] + upper[i]) * 0.5), width: std::array::from_fn(|i| (upper[i] - lower[i]) * 0.5) };
    search(atoms.len(), |clock| {
        let v = panel.rows.map(|i| clock.eval(&values, i));
        let max = v[extreme(v)].abs();
        let i = (0..K).filter(|&i| v[i].abs() > max * (12. * lattice.width[i]).max(0.001)).min_by(|&i, &j| v[i].abs().total_cmp(&v[j].abs()))?;
        for shift in [0., 0.5] {
            for n in -16..=16 {
                let f = lattice.lift(i, n, shift) / v[i];
                if !(0..K).all(|k| lattice.agrees(k, f * v[k], shift, lattice.width[i] * (v[k] / v[i]).abs())) {
                    continue;
                }
                for &Drift { word, gain, ref trend, ref lattice } in &trends {
                    let f = lattice.lift(i, n, shift) / v[i];
                    if !(0..K).all(|k| lattice.agrees(k, f * v[k], shift, lattice.width[i] * (v[k] / v[i]).abs())) {
                        continue;
                    }
                    let Some([alpha, w]) = fit(K, 6, [gain, f * PI], |k, [g, w]| {
                        let (s, c) = (w * v[k] + shift * PI).sin_cos();
                        (panel.t[k] - g * trend[k] - s, [trend[k], c * v[k]])
                    }) else {
                        continue;
                    };
                    if !(0..K).all(|k| (panel.t[k] - alpha * trend[k] - (w * v[k] + shift * PI).sin()).abs() < 1e-11) {
                        continue;
                    }
                    let phase = Expr::float(w) * clock.expr(bank, atoms);
                    let law = Expr::float(alpha) * word.expr(bank, atoms) + if shift == 0. { phase.sin() } else { phase.cos() };
                    if let Some(e) = panel.replay(law) {
                        return Some(e);
                    }
                }
            }
        }
        None
    })
}
