use super::{Columns, Expr, Mat, PI, constant, fit, fvu, predict};

mod lattice;
mod quotient;

const K: usize = 16;
type Trace = [f64; K];

fn plus(a: Trace, b: Trace, c: f64) -> Trace {
    std::array::from_fn(|i| a[i] + c * b[i])
}
fn times(a: Trace, b: Trace) -> Trace {
    std::array::from_fn(|i| a[i] * b[i])
}
fn dot(a: Trace, b: Trace) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn size(a: Trace) -> f64 {
    dot(a, a).sqrt()
}
fn harmonics(x: Trace, e: &Expr) -> [(Trace, Expr); 2] {
    let pairs = x.map(f64::sin_cos);
    [(pairs.map(|p| p.0), e.sin()), (pairs.map(|p| p.1), e.cos())]
}
fn near(a: Trace, scale: f64) -> bool {
    a.iter().all(|v| v.abs() <= 2e-14 * scale)
}

struct Letters {
    v: Vec<Trace>,
    e: Vec<Expr>,
    pairs: Vec<(usize, usize)>,
}

impl Letters {
    fn new() -> Self {
        Self { v: vec![[1.; K]], e: vec![Expr::one()], pairs: Vec::new() }
    }
    fn add(&mut self, v: Trace, e: Expr) -> usize {
        let i = self.v.len();
        self.v.push(v);
        self.e.push(e);
        i
    }
    fn product(&mut self, i: usize, j: usize) -> usize {
        let k = self.v.len();
        self.v.push(times(self.v[i], self.v[j]));
        self.pairs.push((i, j));
        k
    }
    fn expr(&self, i: usize) -> Expr {
        if i < self.e.len() {
            return self.e[i].clone();
        }
        let (a, b) = self.pairs[i - self.e.len()];
        self.e[a].clone() * self.e[b].clone()
    }
    fn sum(&self, terms: &[(usize, f64)]) -> Expr {
        terms.iter().fold(Expr::zero(), |a, &(i, k)| a + constant(k) * self.expr(i))
    }
}

struct Section<'a> {
    x: &'a Mat,
    y: &'a [f64],
    t: Trace,
    rows: [usize; K],
    cols: Columns,
    floor: f64,
}
impl Section<'_> {
    fn axis(&self, j: usize) -> Trace {
        self.rows.map(|i| self.x[(i, j)])
    }
    fn replay(&self, e: Expr) -> Option<Expr> {
        let v = predict(&e, &self.cols)?;
        (fvu(&v, self.y)? <= 1e-22 && v.iter().zip(self.y).all(|(p, y)| (p - y).abs() <= 1e-10 * y.abs() + 1e-12 * self.floor)).then_some(e)
    }
}

#[derive(Clone, Copy)]
struct Pair {
    next: u32,
    a: u16,
    b: u16,
    sign: f64,
}
struct Secants<'a> {
    v: &'a [Trace],
    pairs: Vec<Pair>,
    heads: Vec<u32>,
}
impl<'a> Secants<'a> {
    fn bin(x: f64) -> u64 {
        (1. + x).to_bits() >> 38
    }
    fn bucket(bin: u64, n: usize) -> usize {
        (bin.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32) as usize & (n - 1)
    }
    fn new(v: &'a [Trace]) -> Self {
        let mut pairs = Vec::with_capacity(v.len() * v.len());
        let mut heads = vec![u32::MAX; (2 * v.len() * v.len()).next_power_of_two()];
        for (i, a) in v.iter().enumerate() {
            for (j, b) in v[..=i].iter().enumerate() {
                for sign in [1., -1.] {
                    if i == j && sign < 0. {
                        continue;
                    }
                    let key = (a[0] + sign * b[0]).abs();
                    let bucket = Self::bucket(Self::bin(key), heads.len());
                    let next = std::mem::replace(&mut heads[bucket], pairs.len() as u32);
                    pairs.push(Pair { next, a: i as u16, b: j as u16, sign });
                }
            }
        }
        Self { v, pairs, heads }
    }
    fn complete(&self, r: Trace, scale: f64) -> Option<[(usize, f64); 2]> {
        let tol = scale * 2e-14;
        let key = r[0].abs();
        let lo = Self::bin((key - tol).max(0.));
        let hi = Self::bin(key + tol);
        // A wide interval relative to the witness is too imprecise to
        // identify a pair. It corresponds to severe cancellation.
        if hi.saturating_sub(lo) > 4 {
            return None;
        }
        for bin in lo..=hi {
            let mut j = self.heads[Self::bucket(bin, self.heads.len())];
            while let Some(p) = self.pairs.get(j as usize) {
                let i = usize::from(p.a);
                let k = usize::from(p.b);
                let a = self.v[i];
                let b = self.v[k];
                let value = a[0] + p.sign * b[0];
                let sign = if value.is_sign_negative() == r[0].is_sign_negative() { 1. } else { -1. };
                if (0..K).all(|s| (r[s] - sign * (a[s] + p.sign * b[s])).abs() <= tol) {
                    return Some([(i, sign), (k, p.sign * sign)]);
                }
                j = p.next;
            }
        }
        None
    }
}

fn pencil(panel: &Section, bank: &Letters, z: Trace, angle: bool) -> Option<Expr> {
    let n = bank.v.len();
    let mut v = Vec::with_capacity(2 * n);
    v.extend_from_slice(&bank.v);
    v.extend(bank.v.iter().map(|&t| times(t, z)));
    let sizes: Vec<_> = v.iter().map(|&t| size(t)).collect();
    let mut seeds = Vec::new();
    for i in 0..n {
        let scale = sizes[i];
        for j in n..2 * n {
            if sizes[j] < 0.25 * scale || sizes[j] > 1.5 * scale {
                continue;
            }
            let sign = dot(v[i], v[j]).signum();
            for k in [sign, 2. * sign] {
                let r = plus(v[i], v[j], -k);
                let sr = size(r);
                if sr > 0.48 * scale || sr < 1e-12 * scale {
                    continue;
                }
                seeds.push((sr / scale, i, j, k));
            }
        }
    }
    if seeds.is_empty() {
        return None;
    }
    const BEAM: usize = 384;
    if seeds.len() > BEAM {
        seeds.select_nth_unstable_by(BEAM, |a, b| a.0.total_cmp(&b.0));
        seeds.truncate(BEAM);
    }
    let pairs = Secants::new(&v);
    for (err, i, j, k) in seeds {
        let r = plus(v[i], v[j], -k);
        let scale = sizes[i];
        let sr = err * scale;
        for h in 0..=v.len() {
            let (h, s, t) = if h == 0 {
                (0, 0., r)
            } else {
                let h = h - 1;
                if h == i || h == j || sizes[h] > 2. * sr || sizes[h] < 0.3 * sr {
                    continue;
                }
                // In a signed three-term decomposition at least one
                // summand contributes a third of the residual energy.
                let contribution = dot(v[h], r);
                if contribution.abs() < 0.3 * sr * sr {
                    continue;
                }
                let s = contribution.signum();
                (h, s, plus(r, v[h], -s))
            };
            let Some(rest) = pairs.complete(t, scale) else { continue };
            if rest.iter().any(|&(t, _)| t == i || t == j || (t == h && s != 0.)) {
                continue;
            }
            let mut num = bank.expr(i);
            let mut den = constant(k) * bank.expr(j - n);
            for (t, c) in [(h, s), rest[0], rest[1]] {
                if t < n { num = num - constant(c) * bank.expr(t) } else { den = den + constant(c) * bank.expr(t - n) }
            }
            let law = num / den;
            if let Some(e) = panel.replay(if angle { law.sin() } else { law }) {
                return Some(e);
            }
        }
    }
    None
}

// In the quotient by y, two supporting columns are collinear. Screen
// their 2x2 minors before doing a full orthogonal regression.
fn gain_pair(v: &[Trace], y: Trace, scale: f64, projected: &mut Vec<(f64, f64)>, accept: impl Fn([(usize, f64); 2]) -> Option<Expr>) -> Option<Expr> {
    let pivot = (0..K).max_by(|&i, &j| y[i].abs().total_cmp(&y[j].abs()))?;
    let mut other = (0..K).filter(|&k| k != pivot);
    let [p, q] = [other.next()?, other.next()?];
    let yp = y[p] / y[pivot];
    let yq = y[q] / y[pivot];
    projected.clear();
    for (i, &u) in v.iter().enumerate() {
        let a = u[p] - yp * u[pivot];
        let b = u[q] - yq * u[pivot];
        for (j, &(x, z)) in projected.iter().enumerate() {
            let l = a * z;
            let r = b * x;
            if (l - r).abs() > 1e-7 * (l.abs() + r.abs()) {
                continue;
            }
            let w = v[j];
            let uu = dot(u, u);
            if !uu.is_normal() {
                break;
            }
            let d = dot(w, u) / uu;
            let t = plus(w, u, -d);
            let tt = dot(t, t);
            if tt <= 1e-18 * dot(w, w) {
                continue;
            }
            let c = dot(t, y) / tt;
            let h = dot(u, y) / uu - c * d;
            if near(plus(plus(y, u, -h), w, -c), scale)
                && let Some(e) = accept([(i, h), (j, c)])
            {
                return Some(e);
            }
        }
        projected.push((a, b));
    }
    None
}

fn transverse(panel: &Section, bank: &Letters) -> Option<Expr> {
    let y = panel.t;
    let scale = size(y);
    let mean = y.iter().sum::<f64>() / K as f64;
    let centered = y.map(|v| v - mean);
    let variance = dot(centered, centered);
    let mut leaders = Vec::new();
    for (j, &u) in bank.v.iter().enumerate() {
        let uu = dot(u, u);
        if !uu.is_normal() {
            continue;
        }
        let a = dot(u, y) / uu;
        let r = plus(y, u, -a);
        if near(r, scale)
            && let Some(e) = panel.replay(Expr::float(a) * bank.expr(j))
        {
            return Some(e);
        }
        let err = size(r);
        // A nonzero mean may hide a strong direction. Also rank after
        // removing the constant column, without committing to an offset.
        let mean = u.iter().sum::<f64>() / K as f64;
        let q = u.map(|v| v - mean);
        let corr = dot(q, centered).abs() / (dot(q, q) * variance).sqrt();
        if err < 0.6 * scale || corr > 0.5 {
            let score = if corr > 0.5 { err.min((1. - corr * corr).max(0.).sqrt() * scale) } else { err };
            leaders.push((score, j))
        }
    }
    let sum = |terms: [(usize, f64); 2]| {
        let [(i, a), (j, b)] = terms;
        Expr::float(a) * bank.expr(i) + Expr::float(b) * bank.expr(j)
    };
    let mut projected = Vec::with_capacity(bank.v.len());
    if let Some(e) = gain_pair(&bank.v, y, scale, &mut projected, |terms| panel.replay(sum(terms))) {
        return Some(e);
    }
    leaders.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut v = Vec::with_capacity(bank.v.len());
    let beam = 2 * bank.v.len().isqrt();
    for &(_, j) in leaders.iter().take(beam) {
        let u = bank.v[j];
        let uu = dot(u, u);
        let project = |r| plus(r, u, -dot(u, r) / uu);
        let r = project(y);
        v.clear();
        v.extend(bank.v.iter().copied().map(project));
        if let Some(e) = gain_pair(&v, r, scale, &mut projected, |terms| {
            let rem = terms.iter().fold(y, |a, &(k, c)| plus(a, bank.v[k], -c));
            panel.replay(sum(terms) + Expr::float(dot(u, rem) / uu) * bank.expr(j))
        }) {
            return Some(e);
        }
        if size(r) >= 0.08 * scale {
            continue;
        }
        let pairs = Secants::new(&v);
        for (i, &w) in v.iter().enumerate() {
            if i == j {
                continue;
            }
            for s in [1., -1., 2., -2.] {
                let h = plus(r, w, -s);
                let rest = if near(h, scale) {
                    [(0, 0.); 2]
                } else {
                    let Some(rest) = pairs.complete(h, scale) else { continue };
                    rest
                };
                let terms = [(i, s), rest[0], rest[1]];
                let rem = terms.iter().fold(y, |a, &(k, c)| plus(a, bank.v[k], -c));
                let a = dot(u, rem) / uu;
                if let Some(e) = panel.replay(bank.sum(&terms) + Expr::float(a) * bank.expr(j)) {
                    return Some(e);
                }
            }
        }
    }
    None
}

fn amplitude(panel: &Section, bank: &Letters, axes: &[usize], cofactors: &[usize]) -> Option<Expr> {
    let sign = panel.t[0].signum();
    if panel.y.iter().any(|y| y * sign <= 0.) {
        return None;
    }
    // Multiplication becomes a sparse additive completion after dividing
    // by a candidate factor. Augment linear forms by the most aligned
    // nonlinear coordinates of the squared response.
    let power = times(panel.t, panel.t);
    let mut basis = axes.to_vec();
    let mut ranked = Vec::new();
    for &i in &cofactors[1..] {
        if !axes.contains(&i) {
            let v = bank.v[i];
            ranked.push((dot(v, power).abs() / size(v), i));
        }
    }
    ranked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    basis.extend(ranked.iter().take(2).map(|&(_, i)| i));
    let mut v: Vec<_> = cofactors.iter().map(|&i| bank.v[i]).collect();
    v.push([0.; K]);
    let pairs = Secants::new(&v);
    for (h, &i) in basis.iter().enumerate() {
        for &j in &basis[..=h] {
            for s in if i == j { &[0.][..] } else { &[1., -1.][..] } {
                for k in [0., 1., -1.] {
                    let factor = plus(plus(bank.v[i], bank.v[j], *s), bank.v[0], k);
                    let r = std::array::from_fn(|l| power[l] / factor[l]);
                    let scale = size(r);
                    if !scale.is_normal() {
                        continue;
                    }
                    for p in &pairs.pairs {
                        let head = plus(v[usize::from(p.a)], v[usize::from(p.b)], p.sign);
                        if head[0].abs() > scale * 3. {
                            continue;
                        }
                        for a in [1., -1.] {
                            let Some(rest) = pairs.complete(plus(r, head, -a), scale) else { continue };
                            let terms = [(usize::from(p.a), a), (usize::from(p.b), p.sign * a), rest[0], rest[1]];
                            let g = bank.sum(&terms.map(|(i, k)| cofactors.get(i).map_or((0, 0.), |&u| (u, k))));
                            let f = bank.sum(&[(i, 1.), (j, *s), (0, k)]);
                            if let Some(e) = panel.replay(constant(sign) * (f * g).sqrt()) {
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

fn polar(panel: &Section, bank: &Letters, head: &[(usize, f64)], r: Trace, den: &[usize]) -> Option<Expr> {
    let v = &bank.v;
    let pairs = Secants::new(&v[..bank.e.len()]);
    for shift in [0., 1., -1., 2., -2.] {
        let t = plus(r, v[0], -shift);
        for &i in den {
            for &j in den {
                if i == j {
                    continue;
                }
                for k in [1., -1., 2., -2.] {
                    let d = plus(v[i], v[j], k);
                    let u = times(t, d);
                    let Some(rest) = pairs.complete(u, size(d) * size(panel.t)) else { continue };
                    let e = bank.sum(head) + constant(shift) + bank.sum(&rest) / bank.sum(&[(i, 1.), (j, k)]);
                    if let Some(e) = panel.replay(e) {
                        return Some(e);
                    }
                }
            }
        }
    }
    None
}

fn shifted(panel: &Section, bank: &Letters, head: &[(usize, f64)], r: Trace) -> Option<Expr> {
    let v = &bank.v[..bank.e.len()];
    let rr = dot(r, r);
    let scale = size(panel.t);
    for (i, &a) in v.iter().enumerate() {
        // r b = alpha a - beta r. Project away r to solve the
        // numerator gain without dividing by small residuals.
        let p = plus(a, r, -dot(a, r) / rr);
        let pp = dot(p, p);
        if pp < 1e-18 * dot(a, a) {
            continue;
        }
        for (j, &b) in v.iter().enumerate().skip(1) {
            let rb = times(r, b);
            let gain = dot(p, rb) / pp;
            let shift = dot(r, plus(rb, a, -gain)) / rr;
            if (0..K).all(|k| (r[k] - gain * a[k] / (b[k] - shift)).abs() <= 2e-14 * scale) {
                let e = bank.sum(head) + Expr::float(gain) * bank.expr(i) / (bank.expr(j) - Expr::float(shift));
                if let Some(e) = panel.replay(e) {
                    return Some(e);
                }
            }
        }
    }
    None
}

fn peel(panel: &Section, bank: &Letters, den: &[usize]) -> Option<Expr> {
    let v = &bank.v;
    let mut best = size(panel.t);
    let scale = best;
    let mut choice = None;
    for (i, &a) in v.iter().enumerate() {
        for (j, &b) in v[..i].iter().enumerate() {
            for s in [1., -1.] {
                let p = plus(a, b, s);
                let t = dot(panel.t, p).signum();
                let r = plus(panel.t, p, -t);
                let err = size(r);
                if err < best {
                    best = err;
                    choice = Some((r, [(i, t), (j, t * s)]))
                }
            }
        }
    }
    if best > 0.15 * scale {
        return None;
    }
    let (mut r, head) = choice?;
    if near(r, scale) {
        return panel.replay(bank.sum(&head));
    }
    if !den.is_empty()
        && let Some(e) = polar(panel, bank, &head, r, den)
    {
        return Some(e);
    }
    let mut head = head.to_vec();
    let pairs = Secants::new(v);
    for (i, &a) in v.iter().enumerate() {
        for s in [1., -1.] {
            if let Some(rest) = pairs.complete(plus(r, a, -s), scale) {
                let terms = [(i, s), rest[0], rest[1]];
                if let Some(e) = panel.replay(bank.sum(&head) + bank.sum(&terms)) {
                    return Some(e);
                }
            }
        }
    }
    for _ in 0..4 {
        if near(r, scale) {
            return panel.replay(bank.sum(&head));
        }
        if let Some(e) = shifted(panel, bank, &head, r) {
            return Some(e);
        }
        let mut next = None;
        for (i, &a) in v.iter().enumerate() {
            let s = dot(r, a).signum();
            let t = plus(r, a, -s);
            let err = size(t);
            if err < best {
                best = err;
                next = Some((i, s, t))
            }
            if err < 0.25 * size(r) && i < bank.e.len() {
                head.push((i, s));
                if let Some(e) = shifted(panel, bank, &head, t) {
                    return Some(e);
                }
                head.pop();
            }
        }
        let (i, s, t) = next?;
        r = t;
        head.push((i, s));
    }
    None
}

fn scalar(panel: &Section, j: usize) -> Option<Expr> {
    let x = panel.axis(j);
    // With only two abscissae, any full-rank pair can interpolate the
    // sketch. There is no independent evidence for a nonlinear shift.
    let other = *x.iter().find(|&&v| v != x[0])?;
    if x.iter().all(|&v| v == x[0] || v == other) {
        return None;
    }
    let e = Expr::sym(j);
    let mut b = Letters::new();
    let log = x.iter().all(|&a| a > 0.).then(|| (x.map(f64::ln), e.log()));
    let seeds = std::iter::once((x, e.clone())).chain(harmonics(x, &e)).chain(log);
    for (w, f) in seeds {
        b.add(w, f.clone());
        if !w.contains(&0.) {
            b.add(w.map(f64::recip), f.powi(-1));
        }
        if w.iter().all(|&a| a > 0.) {
            for power in [1, 3] {
                b.add(w.map(|a| a.powi(power).sqrt()), f.powi(i64::from(power)).sqrt());
            }
        }
        if w.iter().all(|a| a.abs() < 50.) {
            b.add(w.map(f64::exp), f.exp());
            b.add(w.map(|a| (-a).exp()), (-f).exp());
        }
    }
    b.add(times(x, x), e.powi(2));
    for i in 1..b.e.len() {
        for j in 1..=i {
            b.product(i, j);
        }
    }
    peel(panel, &b, &[])
}

fn mixed(panel: &Section, order: &[usize]) -> Option<Expr> {
    let mut bank = Letters::new();
    let mut axes = Vec::new();
    let mut inv = Vec::new();
    let mut roots = Vec::new();
    let mut atoms = vec![0];
    let mut quadratics = Vec::new();
    for j in 0..panel.x.cols() {
        let x = panel.axis(j);
        let e = Expr::sym(j);
        let axis = bank.add(x, e.clone());
        axes.push(axis);
        atoms.push(axis);
        if !x.contains(&0.) {
            inv.push((j, bank.add(x.map(f64::recip), e.powi(-1))));
        }
        quadratics.push(bank.add(times(x, x), e.powi(2)));
        if x.iter().all(|&a| a > 0.) {
            let root = bank.add(x.map(f64::sqrt), e.sqrt());
            roots.push(root);
            atoms.push(root);
            bank.add(x.map(|a| 1. / a.sqrt()), e.sqrt().powi(-1));
            atoms.push(bank.add(x.map(f64::ln), e.log()));
        }
        if x.iter().all(|&a| a.abs() < 50.) {
            atoms.push(bank.add(x.map(f64::exp), e.exp()));
        }
        for (w, f) in harmonics(x, &e) {
            atoms.push(bank.add(w, f.clone()));
            bank.add(times(w, w), f.powi(2));
            if w.iter().all(|&a| a > 0.) {
                roots.push(bank.add(w.map(f64::sqrt), f.sqrt()));
                roots.push(bank.add(w.map(|a| 1. / a.sqrt()), f.sqrt().powi(-1)));
            }
            for (v, g) in harmonics(w, &f) {
                if v.iter().all(|&a| a > 0.) {
                    bank.add(v.map(f64::sqrt), g.sqrt());
                }
            }
        }
    }
    let mut cofactors = atoms.clone();
    for (j, &a) in axes.iter().enumerate() {
        for &(k, b) in &inv {
            if k != j {
                cofactors.push(bank.product(a, b));
            }
        }
    }
    for (j, &a) in axes.iter().enumerate() {
        for &b in &axes[..j] {
            quadratics.push(bank.product(a, b));
        }
        for &b in &roots {
            bank.product(a, b);
        }
    }
    let bounded = panel.y[order[order.len() - 1]].abs() <= 1.;
    if bounded && let Some(e) = pencil(panel, &bank, panel.t.map(f64::asin), true) {
        return Some(e);
    }
    let mut den = atoms.clone();
    den.extend(&quadratics);
    transverse(panel, &bank)
        .or_else(|| pencil(panel, &bank, panel.t, false))
        .or_else(|| peel(panel, &bank, &den))
        .or_else(|| amplitude(panel, &bank, &axes, &cofactors))
        .or_else(|| quotient::recover(panel, &bank, &atoms))
        .or_else(|| if bounded { lattice::bounded(panel, &bank, &atoms, &quadratics) } else { lattice::displaced(panel, &bank, &atoms, order) })
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(1..=4).contains(&x.cols()) || y.len() < 64 || y.len() != x.rows() {
        return None;
    }
    let max = x.as_slice().iter().map(|a| a.abs()).fold(0., f64::max);
    if max >= 1e12 {
        return None;
    }
    let mut order: Vec<_> = (0..y.len()).collect();
    order.sort_unstable_by(|&i, &j| y[i].abs().total_cmp(&y[j].abs()));
    let rows = std::array::from_fn(|k| order[y.len() * (K - 1 + 6 * k) / (8 * (K - 1))]);
    let t = rows.map(|i| y[i]);
    let energy = size(t);
    if !energy.is_normal() || energy > 1e50 {
        return None;
    }
    let floor = y[order[y.len() / 2]].abs().min(1.);
    let panel = Section { x, y, t, rows, cols: Columns::new(x), floor };
    if y.iter().all(|&v| v == y[0]) {
        return panel.replay(Expr::float(y[0]));
    }
    let mut sorted = order.clone();
    for j in 0..x.cols() {
        sorted.sort_unstable_by(|&a, &b| x[(a, j)].total_cmp(&x[(b, j)]));
        let inc = sorted.windows(2).filter(|w| y[w[0]] < y[w[1]]).count();
        if inc.min(y.len() - 1 - inc) < y.len() / 50
            && let Some(e) = scalar(&panel, j)
        {
            return Some(e);
        }
    }
    mixed(&panel, &order)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    fn transfer(f: impl Fn(&mut [f64; 3]) -> f64) {
        let mut rng = Generator::new(57284);
        let mut data = |n, r: f64| {
            let mut x = Mat::from_vec(n, 3, rng.uniform_vec(-r, r, 3 * n));
            let y = x.as_mut_slice().as_chunks_mut::<3>().0.iter_mut().map(&f).collect::<Vec<_>>();
            (x, y)
        };
        let (x, mut y) = data(269, 1.);
        let law = propose(&x, &y).expect("no section");
        let (fresh, truth) = data(111, 1.35);
        let test = Columns::new(&fresh).eval(&law);
        assert!(fvu(&test, &truth).unwrap() < 1e-22, "{law}");
        y[235] += 0.17;
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn transverse_phase_pencil() {
        transfer(|x| {
            x[2] = 63. + 10. * x[2];
            x[0] = 17. + 6. * x[0];
            ((x[2] - x[0]) / (x[2] + x[0] / x[2] + 1. / x[2].sqrt())).sin()
        });
    }

    #[test]
    fn amplitude_with_a_shared_axis() {
        transfer(|x| {
            x[0] = 10. + 2. * x[0];
            x[2] = 26. + 3. * x[2];
            ((x[0] + x[2] - 1.) * (x[1].sin() - x[0].cos() + x[2] / x[0] + 1.)).sqrt()
        });
    }

    #[test]
    fn free_gain_obscuring_small_terms() {
        transfer(|x| {
            x[2] = 50. + 0.3 * x[2];
            x[0] = 11. + 4. * x[0];
            (1.731 * x[2] - 2.) / x[2].cos().sqrt() + x[2].sin() - 1. / x[0]
        });
    }

    #[test]
    fn two_winding_numbers_fix_the_clock() {
        transfer(|x| ((6.37 - 2.14 * x[0]) * (x[2].cos() + x[0] * x[1]).sin()).sin());
    }

    #[test]
    fn small_quotient_correction_has_two_free_gains() {
        transfer(|x| {
            x[0] = 85. + 30. * x[0];
            x[1] = 115. + 50. * x[1];
            x[2] = 35. + 13. * x[2];
            let q = x[1].sin() / x[0];
            x[0] * x[1] * (1. + 0.73 * q / x[2]) / ((1. + 1.41 * q) * x[1].sin() * x[0].ln())
        });
    }

    #[test]
    fn tiny_oscillation_on_a_large_head() {
        transfer(|x| {
            x[1] = 428.5 + 0.25 * x[1];
            let t = x[1].ln();
            let s = x[1].cos();
            x[1].powi(2) * t - x[1] * t * t.sqrt() + t * t - s * t + 1. / s
        });
    }

    #[test]
    fn clock_shares_its_divisor_with_the_offset() {
        transfer(|x| {
            x[0] = 156. + 42. * x[0];
            x[1] = 85. + 38. * x[1];
            x[2] *= 30.;
            let d = x[1] + x[0].ln();
            0.73 * x[0].sqrt() / d + (-1.325 * d * x[2].cos()).sin()
        });
    }

    #[test]
    fn randomized_independent_gains_and_clocks() {
        let mut rng = Generator::new(827934);
        for i in 0..3 {
            let [a, b, c]: [f64; 3] = rng.uniform_vec(0.61, 1.58, 3).try_into().unwrap();
            let [j, k, l] = [i, (i + 1) % 3, (i + 2) % 3];
            transfer(|x| {
                x[j] = 71. + 24. * x[j];
                x[k] = 29. + 11. * x[k];
                x[l] = 100. + 38. * x[l];
                a * x[l].sqrt() * x[j] / x[k].ln() * (1. + b * x[j].cos() / x[l]) / (1. - c * x[k].sin() / (x[l].sqrt() * x[j].sqrt()))
            });
            transfer(|x| {
                x[k] = 28. + 10. * x[k];
                x[j] = 21. + 8. * x[j];
                x[l] *= 19.;
                b * x[k].ln() / (x[j] + x[l].cos()) + (c * (x[k] - x[j].sqrt()) * x[l].sin()).cos()
            });
            transfer(|x| ((a + 3. * b * x[k].exp()) * (x[j].sin() - x[l].cos()).cos()).cos());
            transfer(|x| ((5. * a + b * x[j]) * (x[l] * x[k].sin()).sin()).cos());
            transfer(|x| (5. * a * x[j] * x[l] - 4. * c * x[k].sin()).sin());
            transfer(|x| (4. * a + b * x[j]) * x[l].cos().sqrt() + c * x[k].sin());
        }
    }

    #[test]
    fn polar_remainder_after_a_separated_head() {
        transfer(|x| {
            x[1] = 7. + 1.2 * x[1];
            x[2] = 118. + 35. * x[2];
            x[2] * x[1].sqrt() - x[1] * x[1].sqrt() - 1. + (x[1].exp() - x[1]) / (x[2] * x[1] + x[2] * x[2])
        });
    }
}
