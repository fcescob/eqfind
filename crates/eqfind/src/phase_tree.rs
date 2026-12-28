use std::f64::consts::{PI, TAU};

use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::linalg::lstsq;
use eqfind_core::{Columns, Expr, Mat};

#[derive(Clone, Copy)]
struct Word([i8; 4]);

const ONE: Word = Word([0; 4]);

impl Word {
    fn value(self, row: &[f64]) -> f64 {
        let (mut top, mut bottom) = (1., 1.);
        for k in self.0 {
            if k == 0 {
                break;
            } else if k > 0 {
                top *= row[k as usize - 1];
            } else {
                bottom *= row[(-k) as usize - 1];
            }
        }
        top / bottom
    }

    fn expr(self) -> Expr {
        self.0.into_iter().take_while(|&k| k != 0).fold(Expr::one(), |p, k| {
            let x = Expr::sym(k.unsigned_abs() as usize - 1);
            if k > 0 { p * x } else { p / x }
        })
    }
}

fn products(d: usize, depth: usize) -> Vec<Word> {
    fn extend(out: &mut Vec<Word>, d: i8, depth: usize, mut w: Word, i: usize, first: i8, divisors: usize) {
        for j in first..=d {
            for k in [j, -j] {
                let den = divisors + usize::from(k < 0);
                if (i > 0 && w.0[i - 1] == -k) || den > 2 {
                    continue;
                }
                w.0[i] = k;
                out.push(w);
                if i + 1 < depth {
                    extend(out, d, depth, w, i + 1, j, den);
                }
            }
        }
    }
    let mut out = Vec::new();
    extend(&mut out, d as i8, depth, ONE, 0, 1, 0);
    out
}

#[derive(Clone, Copy)]
enum Form {
    Zero,
    One,
    Axis(usize),
    Pair(usize, usize, i64),
}

impl Form {
    fn value(self, x: &[f64]) -> f64 {
        match self {
            Self::Zero => 0.,
            Self::One => 1.,
            Self::Axis(i) => x[i],
            Self::Pair(i, j, s) => x[i] + s as f64 * x[j],
        }
    }

    fn expr(self) -> Expr {
        match self {
            Self::Zero => Expr::zero(),
            Self::One => Expr::one(),
            Self::Axis(i) => Expr::sym(i),
            Self::Pair(i, j, s) => Expr::sym(i) + s * &Expr::sym(j),
        }
    }
}

const SLACK: f64 = 2e-8;

struct Index<const N: usize> {
    head: [u16; N],
    links: Vec<(f64, u16, u16)>,
}

impl<const N: usize> Index<N> {
    fn new() -> Self {
        Self { head: [u16::MAX; N], links: Vec::new() }
    }

    fn clear(&mut self) {
        self.head.fill(u16::MAX);
        self.links.clear();
    }

    fn bin(value: f64) -> usize {
        (value * (N * 4) as f64).round_ties_even() as i64 as usize & (N - 1)
    }

    fn insert(&mut self, value: f64, id: usize) {
        let lo = Self::bin(value - SLACK);
        let hi = Self::bin(value + SLACK);
        for bin in [lo, hi] {
            self.links.push((value, id as u16, self.head[bin]));
            self.head[bin] = (self.links.len() - 1) as u16;
            if lo == hi {
                break;
            }
        }
    }

    fn hits(&self, value: f64) -> impl Iterator<Item = usize> + '_ {
        let mut i = self.head[Self::bin(value)];
        let mut budget = 16;
        std::iter::from_fn(move || {
            while i != u16::MAX && budget != 0 {
                budget -= 1;
                let (t, id, next) = self.links[i as usize];
                i = next;
                if (t - value).abs() <= SLACK {
                    return Some(id as usize);
                }
            }
            None
        })
    }
}

#[derive(Clone, Copy)]
enum Phase {
    Power { scale: Word, p: i32, base: Form, ratio: Word, u: Form, v: Form },
    Exponential(Word, Word),
}

impl Phase {
    fn eval(self, row: &[f64], [a, b, c]: [f64; 3]) -> (f64, [f64; 3]) {
        match self {
            Self::Power { scale, p, base, ratio, u, v } => {
                let (r, s, t) = (ratio.value(row), u.value(row), v.value(row));
                let q = base.value(row) + r * (a * s + b * t + c);
                let h = scale.value(row) * q.powi(p - 1);
                let slope = f64::from(p) * h * r;
                (h * q, [slope * s, slope * t, slope])
            }
            Self::Exponential(u, v) => {
                let (s, t) = (u.value(row), v.value(row));
                let h = (a * s + b + c * t).exp();
                (h, [h * s, h, h * t])
            }
        }
    }

    fn expr(self, [a, b, c]: [Expr; 3]) -> Expr {
        match self {
            Self::Power { scale, p, base, ratio, u, v } => {
                let linear = a * u.expr() + b * v.expr() + c;
                if p == 1 {
                    return scale.expr() * base.expr() + (scale.expr() * ratio.expr()) * linear;
                }
                scale.expr() * (base.expr() + ratio.expr() * linear).powi(i64::from(p))
            }
            Self::Exponential(u, v) => {
                let direction = if c == a {
                    a * (u.expr() + v.expr())
                } else if c == -&a {
                    a * (u.expr() - v.expr())
                } else {
                    a * u.expr() + c * v.expr()
                };
                (direction + b).exp()
            }
        }
    }
}

struct Panel<'a> {
    x: &'a Mat,
    wave: &'a [f64],
}

fn short(x: f64) -> Expr {
    let mut factor = 1.;
    for _ in 0..=12 {
        let z = (x * factor).round() / factor;
        if (x - z).abs() <= 2e-9 * x.abs().max(1.) {
            return constant(z);
        }
        factor *= 10.;
    }
    constant(x)
}

impl Panel<'_> {
    fn finish(&self, phase: Phase, sine: bool, mut coeff: [f64; 3], free: usize) -> Option<Expr> {
        if !coeff.iter().all(|v| v.is_finite()) {
            return None;
        }
        let mut sign = 0i64;
        let mut checks = 0;
        for (i, &y) in self.wave.iter().enumerate() {
            let h = phase.eval(self.x.row(i), coeff).0;
            if h.abs() > 1e5 {
                continue;
            }
            let w = if sine { h.sin() } else { h.cos() };
            if sign == 0 && y.abs() > 1e-4 {
                sign = if w * y > 0. { 1 } else { -1 };
            }
            let error = if sign == 0 { y.abs() - w.abs() } else { y - sign as f64 * w };
            if !(error.abs() < 1e-4) {
                return None;
            }
            checks += 1;
            if checks >= 8 && sign != 0 {
                break;
            }
        }
        if sign == 0 || checks < 5 {
            return None;
        }
        let cols = Columns::new(self.x);
        let replay = |numbers| {
            let t = phase.expr(numbers);
            let law = sign * &if sine { t.sin() } else { t.cos() };
            let pred = predict(&law, &cols)?;
            (fvu(&pred, self.wave)? <= 1e-22 && pred.iter().zip(self.wave).all(|(p, t)| (p - t).abs() <= 1e-10)).then_some(law)
        };
        if let Some(law) = replay(coeff.map(short)) {
            return Some(law);
        }
        let mut jac = Mat::zeros(self.x.rows(), free);
        let mut residual = vec![0.; self.x.rows()];
        for _ in 0..3 {
            for (i, e) in residual.iter_mut().enumerate() {
                let (h, deriv) = phase.eval(self.x.row(i), coeff);
                let (s, c) = h.sin_cos();
                let (w, tangent) = if sine { (s, c) } else { (c, -s) };
                *e = sign as f64 * self.wave[i] - w;
                if !(e.abs() < 0.1) {
                    return None;
                }
                for (dest, d) in jac.row_mut(i).iter_mut().zip(deriv) {
                    *dest = tangent * d;
                }
            }
            let fit = lstsq(&jac, &residual, Some(1e-13)).ok()?;
            if fit.rank != free {
                return None;
            }
            for (a, delta) in coeff.iter_mut().zip(fit.x) {
                *a += delta;
            }
        }
        replay(coeff.map(constant)).or_else(|| replay(coeff.map(Expr::float)))
    }
}

fn anchors(wave: &[f64], sine: bool, orientation: i64) -> Option<[usize; 4]> {
    let mut order: Vec<_> = (0..wave.len())
        .filter(|&i| {
            let y = wave[i];
            (orientation == 0 || orientation as f64 * y > 0.) && y.abs() < 1. - 1e-10 && y.abs() > 1e-8
        })
        .collect();
    order.sort_unstable_by(|&i, &j| {
        let cmp = wave[i].abs().total_cmp(&wave[j].abs());
        if sine { cmp } else { cmp.reverse() }
    });
    distinct(wave, &order)
}

fn distinct(wave: &[f64], order: &[usize]) -> Option<[usize; 4]> {
    let mut rows = [0; 4];
    let mut n = 0;
    for &i in order {
        if rows[..n].iter().all(|&j| (wave[i].abs() - wave[j].abs()).abs() > 1e-10) {
            rows[n] = i;
            n += 1;
            if n == 4 {
                return Some(rows);
            }
        }
    }
    None
}

fn widest(v: [f64; 3]) -> usize {
    let k = if v[0].abs() > v[1].abs() { 0 } else { 1 };
    if v[k].abs() > v[2].abs() { k } else { 2 }
}

fn small_angle(y: f64, sine: bool) -> f64 {
    if sine { y.abs().asin() } else { y.abs().acos() }
}

struct Lift {
    scale: Word,
    power: i32,
    z: [f64; 4],
}

struct Chart<'a> {
    rows: [&'a [f64]; 4],
    sine: bool,
    forms: Vec<(Form, [f64; 4])>,
    principal: Vec<Lift>,
    wound: Vec<Lift>,
}

impl<'a> Chart<'a> {
    fn new(panel: &'a Panel<'_>, sine: bool) -> Option<Self> {
        let d = panel.x.cols();
        let net = panel.wave.iter().map(|t| t.signum()).sum::<f64>();
        let orientation = if net.abs() > 2. * (panel.wave.len() as f64).sqrt() { net.signum() as i64 } else { 0 };
        let ids = anchors(panel.wave, sine, orientation)?;
        let angles = ids.map(|i| small_angle(panel.wave[i], sine));
        let width = PI / panel.wave.len() as f64;
        if angles[1] > width && angles[3] > 2. * width {
            return None;
        }
        let rows = ids.map(|i| panel.x.row(i));
        let mut forms = Vec::new();
        let mut add = |f: Form| forms.push((f, rows.map(|r| f.value(r))));
        add(Form::Zero);
        add(Form::One);
        for i in 0..d {
            add(Form::Axis(i));
        }
        for i in 0..d {
            for j in 0..i {
                add(Form::Pair(i, j, -1));
                add(Form::Pair(i, j, 1));
            }
        }
        let mut principal = Vec::new();
        let mut wound = Vec::new();
        for scale in std::iter::once(ONE).chain(products(d, 1)) {
            let m = rows.map(|r| scale.value(r).abs().recip());
            if !m.iter().all(|v| v.is_finite() && *v > 0.) {
                continue;
            }
            for power in 1..=4 {
                let root = |v: f64| match power {
                    1 => v,
                    2 => v.sqrt(),
                    3 => v.cbrt(),
                    _ => v.sqrt().sqrt(),
                };
                if power > 1 && angles[3] <= 2. * width {
                    let [a, b, c, e] = std::array::from_fn(|r| root(angles[r] * m[r]));
                    for y in [b, -b] {
                        for z in [c, -c] {
                            for w in [e, -e] {
                                principal.push(Lift { scale, power, z: [a, y, z, w] });
                            }
                        }
                    }
                }
                if angles[1] > width {
                    continue;
                }
                let branches = |i: usize| [angles[i], PI - angles[i], PI + angles[i]].map(|t| root(t * m[i]));
                for u in branches(0) {
                    for v in branches(1) {
                        for y in [v, -v] {
                            wound.push(Lift { scale, power, z: [u, y, 0., 0.] });
                        }
                    }
                }
            }
        }
        Some(Self { rows, sine, forms, principal, wound })
    }

    fn plane(&self, panel: &Panel<'_>, ratios: &[Word]) -> Option<Expr> {
        if self.principal.is_empty() {
            return None;
        }
        let mut index = Index::<2048>::new();
        let axes = &self.forms[2..panel.x.cols() + 2];
        let diff = |[a, b, c, d]: [f64; 4]| [b - a, c - a, d - a];
        for (i, &(u, a)) in axes.iter().enumerate() {
            let x = diff(a);
            for &(v, b) in &axes[..i] {
                let y = diff(b);
                let n = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
                let k = widest(n);
                if !(n[k].abs() > 1e-14 && n[k].is_finite()) {
                    continue;
                }
                let (l, h) = ((k + 1) % 3, (k + 2) % 3);
                for &ratio in ratios {
                    let r = self.rows.map(|row| ratio.value(row).recip());
                    let weights = [-(n[0] + n[1] + n[2]) * r[0], n[0] * r[1], n[1] * r[2], n[2] * r[3]];
                    let norm = weights.iter().map(|t| t.abs()).sum::<f64>();
                    if !(norm > 0. && norm.is_finite()) {
                        continue;
                    }
                    let m = weights.map(|t| t / norm);
                    let project = |t: [f64; 4]| t[0] * m[0] + t[1] * m[1] + t[2] * m[2] + t[3] * m[3];
                    index.clear();
                    for (id, &(_, values)) in self.forms.iter().enumerate() {
                        index.insert(project(values).abs(), id);
                    }
                    for lift in &self.principal {
                        let z = project(lift.z);
                        for id in index.hits(z.abs()) {
                            let (base, offset) = self.forms[id];
                            let sign = if project(offset) * z < 0. { -1. } else { 1. };
                            let q: [f64; 4] = std::array::from_fn(|j| (sign * lift.z[j] - offset[j]) * r[j]);
                            let e = diff(q);
                            let s = (e[l] * y[h] - e[h] * y[l]) / n[k];
                            let t = (x[l] * e[h] - x[h] * e[l]) / n[k];
                            let phase = Phase::Power { scale: lift.scale, p: lift.power, base, ratio, u, v };
                            if let Some(law) = panel.finish(phase, self.sine, [s, t, q[0] - s * a[0] - t * b[0]], 3) {
                                return Some(law);
                            }
                        }
                    }
                }
            }
        }
        None
    }

    fn line(&self, panel: &Panel<'_>, ratios: &[Word]) -> Option<Expr> {
        if self.wound.is_empty() {
            return None;
        }
        let mut index = Index::<16384>::new();
        let simple = panel.x.cols() + 2;
        let mut offsets = vec![0.; self.forms.len()];
        for &ratio in ratios {
            let r = self.rows.map(|x| ratio.value(x));
            for &(u, a) in &self.forms[1..simple] {
                let q = [r[0] * a[0], r[1] * a[1]];
                let i = usize::from(q[1].abs() > q[0].abs());
                let j = 1 - i;
                if !(q[i].abs() > 1e-10 && q[i].is_finite()) {
                    continue;
                }
                let t = q[j] / q[i];
                let project = |x: [f64; 4]| x[j] - t * x[i];
                index.clear();
                for (id, lift) in self.wound.iter().enumerate() {
                    index.insert(project(lift.z).abs(), id);
                }
                for (out, &(_, x)) in offsets.iter_mut().zip(&self.forms) {
                    *out = project(x);
                }
                let count = if matches!(u, Form::One) { self.forms.len() } else { simple };
                for &(v, b) in &self.forms[..count] {
                    let bias = r[j] * b[j] - t * r[i] * b[i];
                    for sign in [1., -1.] {
                        if sign < 0. && matches!(v, Form::Zero) {
                            break;
                        }
                        for (id, &offset) in offsets.iter().enumerate() {
                            let z = offset + sign * bias;
                            for hit in index.hits(z.abs()) {
                                let (base, values) = self.forms[id];
                                let lift = &self.wound[hit];
                                let s = if project(lift.z) * z < 0. { -1. } else { 1. };
                                let c = (s * lift.z[i] - values[i] - sign * r[i] * b[i]) / q[i];
                                let phase = Phase::Power { scale: lift.scale, p: lift.power, base, ratio, u, v };
                                if let Some(law) = panel.finish(phase, self.sine, [c, sign, 0.], 1) {
                                    return Some(law);
                                }
                            }
                        }
                    }
                }
            }
        }
        None
    }
}

struct Feature {
    word: Word,
    origin: f64,
    delta: [f64; 3],
    scale: f64,
}

fn common_rate(panel: &Panel<'_>, sine: bool, lifts: [[f64; 4]; 4], features: &[Feature], index: &mut Index<16384>) -> Option<Expr> {
    let turns = if features.len() > 1200 { 3 } else { 4 };
    for &a in &lifts[0][..turns] {
        for &b in &lifts[1][..turns] {
            for &c in &lifts[2][..turns] {
                let z = [b - a, c - a];
                let k = usize::from(z[1].abs() > z[0].abs());
                let t = z[1 - k] / z[k];
                let project = |f: &Feature| f.delta[1 - k] - t * f.delta[k];
                index.clear();
                for (id, x) in features.iter().enumerate() {
                    let p = project(x);
                    if p.abs() < SLACK * x.delta[k].abs() {
                        let rate = z[k] / x.delta[k];
                        if let Some(law) = panel.finish(Phase::Exponential(x.word, ONE), sine, [rate, a - rate * x.origin, 0.], 2) {
                            return Some(law);
                        }
                    }
                    for other in index.hits(p.abs()) {
                        let y = &features[other];
                        let s = if project(y) * p < 0. { 1. } else { -1. };
                        let rate = z[k] / (x.delta[k] + s * y.delta[k]);
                        let offset = a - rate * (x.origin + s * y.origin);
                        if let Some(law) = panel.finish(Phase::Exponential(x.word, y.word), sine, [rate, offset, s * rate], 3) {
                            return Some(law);
                        }
                    }
                    index.insert(p.abs(), id);
                }
            }
        }
    }
    None
}

fn independent_rates(panel: &Panel<'_>, sine: bool, lifts: [[f64; 4]; 4], features: &[Feature], index: &mut Index<16384>) -> Option<Expr> {
    for &a in &lifts[0][..2] {
        for &b in &lifts[1][..2] {
            for &c in &lifts[2][..2] {
                for &d in &lifts[3][..2] {
                    let z = [b - a, c - a, d - a];
                    let k = widest(z);
                    let (l, h) = ((k + 1) % 3, (k + 2) % 3);
                    let (s, t) = (z[l] / z[k], z[h] / z[k]);
                    index.clear();
                    for (id, &Feature { word: u, origin: u0, delta: x, scale }) in features.iter().enumerate() {
                        let (p, q) = (x[l] - s * x[k], x[h] - t * x[k]);
                        let norm = p.abs() + q.abs();
                        if norm < 1e-8 * scale {
                            let rate = z[k] / x[k];
                            if let Some(law) = panel.finish(Phase::Exponential(u, ONE), sine, [rate, a - rate * u0, 0.], 2) {
                                return Some(law);
                            }
                            continue;
                        }
                        let key = p.abs() / norm;
                        for other in index.hits(key) {
                            let Feature { word: v, origin: v0, delta: y, .. } = features[other];
                            let j = if p.abs() > q.abs() { l } else { h };
                            let det = x[k] * y[j] - x[j] * y[k];
                            let r = (z[k] * y[j] - z[j] * y[k]) / det;
                            let w = (x[k] * z[j] - x[j] * z[k]) / det;
                            let offset = a - r * u0 - w * v0;
                            if let Some(law) = panel.finish(Phase::Exponential(u, v), sine, [r, offset, w], 3) {
                                return Some(law);
                            }
                        }
                        index.insert(key, id);
                    }
                }
            }
        }
    }
    None
}

fn exponential(panel: &Panel<'_>) -> Option<Expr> {
    let Panel { x, wave } = *panel;
    let words = products(x.cols(), 4);
    let mut features = Vec::with_capacity(words.len());
    let mut index = Index::<16384>::new();
    let mut chart = |rows: [usize; 4], modes: &[(bool, i64)], extra_turns: bool| {
        features.clear();
        for &word in &words {
            let [a, b, c, d] = rows.map(|i| word.value(x.row(i)));
            let delta = [b - a, c - a, d - a];
            let scale = delta[0].abs().max(delta[1].abs()).max(delta[2].abs());
            if scale > 1e-12 && scale.is_finite() {
                features.push(Feature { word, origin: a, delta, scale });
            }
        }
        for &(sine, sign) in modes {
            let lifts = rows.map(|i| {
                let y = sign as f64 * wave[i];
                let t = if sine { y.asin() } else { y.acos() };
                let (u, v) = if t < 0. { (PI - t, TAU + t) } else { (t, if sine { PI - t } else { TAU - t }) };
                [u, v, u + TAU, v + TAU].map(f64::ln)
            });
            if let Some(law) = independent_rates(panel, sine, lifts, &features, &mut index) {
                return Some(law);
            }
            if extra_turns && let Some(law) = common_rate(panel, sine, lifts, &features, &mut index) {
                return Some(law);
            }
        }
        None
    };
    let modes = [(true, 1), (true, -1), (false, 1), (false, -1)];
    for mode @ &(sine, sign) in &modes {
        if let Some(rows) = anchors(wave, sine, sign)
            && let Some(law) = chart(rows, std::slice::from_ref(mode), false)
        {
            return Some(law);
        }
    }
    let mut interior: Vec<_> = (0..wave.len()).filter(|&i| (1e-7..1. - 1e-9).contains(&wave[i].abs())).collect();
    interior.sort_by_cached_key(|&i| {
        let size = x.row(i).iter().map(|v| v.abs() + 0.25 / v.abs()).sum::<f64>();
        size.to_bits()
    });
    chart(distinct(wave, &interior)?, &modes, true)
}

pub(super) fn propose(x: &Mat, wave: &[f64]) -> Option<Expr> {
    if !(2..=8).contains(&x.cols()) || x.rows() < 8 || wave.len() != x.rows() || !wave.iter().all(|v| v.abs() <= 1. + 1e-8) {
        return None;
    }
    let panel = Panel { x, wave };
    if let Some(law) = exponential(&panel) {
        return Some(law);
    }
    let mut ratios = products(x.cols(), 2);
    ratios.retain(|w| w.0[1] == 0 || w.0[0].signum() != w.0[1].signum());
    ratios.push(ONE);
    for sine in [true, false] {
        if let Some(chart) = Chart::new(&panel, sine)
            && let Some(law) = chart.plane(&panel, &ratios).or_else(|| chart.line(&panel, &ratios))
        {
            return Some(law);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn draw(seed: u64) -> Mat {
        Mat::from_vec(120, 6, Generator::new(seed).uniform_vec(0.42, 2.4, 720))
    }

    #[test]
    fn composed_phases_extrapolate_with_shared_coordinates() {
        let train = draw(731);
        let fresh = Columns::new(&draw(933));
        for text in [
            "sin(x3*(x2-x5+x1*(x3-1.48715*x0)/x4)**2)",
            "cos((x1-x4+x0*(1.3127*x5-0.91236*x3)/x1)**3/x2)",
            "sin((x4-x3+x2*(0.814723074592*x5-1.278365131*x0+0.5246332153)/x1)**3/x4)",
            "-sin((x4-x0+x2*(x1-x5+0.7183)/x3)**4/x4)",
            "cos(exp(0.31817*(x3*x0*x5-x4*x1/x2)+0.42173))",
            "cos(exp(0.046823*(x5*x1*x3/x0-x2*x4/x5)+2.1917))",
            "-sin(exp(0.56812*x5*x1-0.38176*x4*x2/x1-0.21873))",
        ] {
            let truth = parse(text).unwrap();
            let wave = Columns::new(&train).eval(&truth);
            let found = propose(&train, &wave).unwrap_or_else(|| panic!("missed {text}"));
            assert!(fvu(&fresh.eval(&found), &fresh.eval(&truth)).unwrap() < 1e-22, "{text} -> {found}");
        }
    }

    #[test]
    fn every_signed_row_can_veto_the_lifts() {
        let x = draw(144);
        let law = parse("cos(exp(0.3381*x1*x4/x5-0.21793))").unwrap();
        let mut wave = Columns::new(&x).eval(&law);
        assert!(propose(&x, &wave).is_some());
        wave[117] = -wave[117];
        assert!(propose(&x, &wave).is_none());
    }
}
