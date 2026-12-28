use super::*;
use crate::phase_geometry::fit;
use rustc_hash::FxHashMap;

#[derive(Clone, Copy)]
struct Link {
    f: Fun,
    sign: f64,
}

impl Link {
    fn angle(self, z: f64) -> f64 {
        let z = (self.sign * z).clamp(-1., 1.);
        if self.f == Fun::Cos { z.acos() } else { z.asin().abs() }
    }
}

struct Panel<'a> {
    x: &'a Mat,
    cols: &'a Columns,
    w: &'a Wave,
    link: Link,
    plateau: Vec<usize>,
    resolved: Vec<(usize, f64)>,
}

impl<'a> Panel<'a> {
    fn new(x: &'a Mat, cols: &'a Columns, w: &'a Wave, link: Link) -> Option<Self> {
        let mut plateau = Vec::new();
        let mut resolved = Vec::new();
        for (i, &z) in w.z.iter().enumerate() {
            let p = link.angle(z);
            if p < 2e-6 {
                if plateau.len() < 64 {
                    plateau.push(i);
                }
            } else if (1e-3..std::f64::consts::PI - 1e-4).contains(&p) {
                resolved.push((i, p.ln()));
            }
        }
        if plateau.len() < 12 || resolved.len() < 8 {
            return None;
        }
        resolved.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        Some(Self { x, cols, w, link, plateau, resolved })
    }

    fn mask(&self, mut f: impl FnMut(&[f64]) -> f64) -> u64 {
        self.plateau.iter().fold(0u64, |m, &k| (m << 1) | u64::from(f(self.x.row(k)) < 0.))
    }

    fn residual(&self, i: usize, t: f64) -> (f64, f64) {
        let (sin, cos) = t.sin_cos();
        let (v, d) = if self.link.f == Fun::Cos { (cos, -sin) } else { (sin, cos) };
        (self.link.sign * self.w.z[i] - v, t * d)
    }

    fn forward(&self, phase: Expr) -> Option<Expr> {
        let mut bad = 0;
        for ((t, &z), row) in self.cols.eval(&phase).into_iter().zip(&self.w.z).zip(self.x.row_iter()) {
            if !t.is_finite() {
                return None;
            }
            if (self.link.sign * self.link.f.apply(t) - z).abs() > 2e-11 {
                bad += 1;
                if bad * 100 > self.w.z.len() || !rounding_witness(&function(self.link.f, phase.clone()), row, self.link.sign * z, 2e-11) {
                    return None;
                }
            }
        }
        Some(self.w.render(phase, self.link.f, self.link.sign))
    }
}

#[derive(Clone, Copy)]
struct Sum {
    left: Atom,
    right: Option<usize>,
    sign: f64,
}

impl Sum {
    fn at(self, x: &[f64]) -> f64 {
        self.left.at(x) + self.right.map_or(0., |j| self.sign * x[j])
    }
    fn expr(self) -> Expr {
        match self.right {
            Some(i) => add(self.left.expr(), scale(self.sign, axis(i))),
            None => self.left.expr(),
        }
    }
    fn bank(cols: &Columns) -> Vec<Self> {
        let d = cols.dimension();
        let mut atoms = Atom::dictionary(d);
        atoms.extend(Atom::primitives(cols).into_iter().filter(|a| !matches!(a, Atom::Axis(_))));
        for i in 0..d {
            for j in 0..d {
                for p in [2, 3] {
                    atoms.push(Atom::Product(i, j, p));
                }
            }
        }
        let mut sums = Vec::new();
        for left in atoms {
            sums.push(Self { left, right: None, sign: 1. });
            for j in 0..d {
                if matches!(left,Atom::Axis(i) if i>=j) {
                    continue;
                }
                for sign in [1., -1.] {
                    sums.push(Self { left, right: Some(j), sign });
                }
            }
        }
        sums
    }
}

fn intercept(panel: &Panel<'_>, s: Atom, a: Sum, b: Sum, sign: f64) -> Option<Expr> {
    // log(principal arc) lies below the true log-phase. Its two smallest
    // abscissae are contacts whenever the principal sheet is populated.
    let value = |k| {
        let r = panel.x.row(k);
        sign * s.at(r) * a.at(r) * b.at(r)
    };
    // Test a small collinear subset first. Tiny arcs are much more
    // frequent at the onset of the exponential than after wrapping.
    let tail = &panel.resolved[panel.resolved.len() - 4..];
    let points: [_; 4] = std::array::from_fn(|i| (value(tail[i].0), tail[i].1));
    if ![(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)].into_iter().any(|(i, j, k)| {
        let [(a, p), (b, q), (c, r)] = [points[i], points[j], points[k]];
        let slope = (q - p) / (b - a);
        slope > 0. && ((r - p) - slope * (c - a)).abs() < 1e-6
    }) {
        return None;
    }
    let mut low = [(f64::INFINITY, 0.); 2];
    for &(k, t) in &panel.resolved {
        let v = value(k);
        if v < low[1].0 {
            low[1] = (v, t);
            if v < low[0].0 {
                low.swap(0, 1);
            }
        }
    }
    let [(p, u), (q, v)] = low;
    let slope = (v - u) / (q - p);
    let intercept = u - slope * p;
    let gain = intercept.exp();
    if !(slope > 0. && gain.is_normal()) {
        return None;
    }
    let mut rows = Vec::new();
    for &(k, t) in &panel.resolved {
        let h = value(k);
        let r = slope * h;
        if !(r + intercept >= t - 1e-5 && r < 710.) {
            return None;
        }
        if gain * r.exp() < 1e3 {
            rows.push((k, h));
        }
    }
    if rows.len() < 3 {
        return None;
    }
    let [rate, c] = fit(rows.len(), 6, [slope, gain], |i, [rate, c]| {
        let (k, h) = rows[i];
        let t = c * (rate * h).exp();
        let (e, d) = panel.residual(k, t);
        // Phase roundoff grows with the number of turns. Prevent a few
        // large angles from dominating the estimate of both parameters.
        let w = t.max(1.).recip();
        (w * e, [w * d * h, w * d / c])
    })?
    .map(coefficient);
    if !rows.iter().all(|&(i, h)| panel.residual(i, c * (rate * h).exp()).0.abs() < 2e-7) {
        return None;
    }
    let (a, b) = (a.expr(), b.expr());
    for rate in nearby(rate) {
        let s = scale(sign * rate, s.expr());
        for (u, v, w) in [(&s, &a, &b), (&s, &b, &a), (&a, &b, &s)] {
            let arg = if u.is_one() { mul(v.clone(), w.clone()) } else { mul(mul(u.clone(), v.clone()), w.clone()) };
            let e = function(Fun::Exp, arg);
            for gain in nearby(c) {
                if let Some(law) = panel.forward(scale(gain, e.clone())) {
                    return Some(law);
                }
            }
        }
    }
    None
}

fn separated(panel: &Panel<'_>) -> Option<Expr> {
    let d = panel.x.cols();
    let sums = Sum::bank(panel.cols);
    let mut by_sign = FxHashMap::<u64, Vec<usize>>::default();
    let mut masks = Vec::with_capacity(sums.len());
    for (j, h) in sums.iter().enumerate() {
        let mask = panel.mask(|r| h.at(r));
        masks.push(mask);
        by_sign.entry(mask).or_default().push(j);
    }
    let all = u64::MAX >> (64 - panel.plateau.len());
    let mut attempts = 0;
    for s in std::iter::once(Atom::Unit).chain((0..d).map(Atom::Axis)) {
        let smask = panel.mask(|r| s.at(r));
        for (i, &a) in sums.iter().enumerate() {
            for sign in [1., -1.] {
                let key = masks[i] ^ smask ^ (if sign > 0. { all } else { 0 });
                let Some(partners) = by_sign.get(&key) else { continue };
                for &j in partners.iter().take_while(|&&j| j <= i) {
                    attempts += 1;
                    if attempts > 250_000 {
                        return None;
                    }
                    if let Some(e) = intercept(panel, s, a, sums[j], sign) {
                        return Some(e);
                    }
                }
            }
        }
    }
    None
}

#[derive(Clone, Copy)]
struct Slope {
    s: Atom,
    a: Atom,
    m: Atom,
    b: Atom,
    c: [f64; 3],
}

impl Slope {
    fn row(self, r: &[f64]) -> [f64; 3] {
        let s = self.s.at(r);
        let m = s * self.m.at(r);
        [s * self.a.at(r), m * self.b.at(r), m]
    }
    fn test(self, panel: &Panel<'_>) -> Option<Expr> {
        let phase = |[u, v, w]: [f64; 3], [a, b, c]: [f64; 3]| u * a + v * b + w * c;
        let mut rows = Vec::new();
        for &(i, t) in &panel.resolved {
            let q = self.row(panel.x.row(i));
            let h = phase(q, self.c);
            if !(h >= t - 1e-5 && h < 710.) {
                return None;
            }
            if h < 7. {
                rows.push((i, q));
            }
        }
        if rows.len() < 4 {
            return None;
        }
        let params = fit(rows.len(), 6, self.c, |j, c| {
            let (i, q) = rows[j];
            let t = phase(q, c).exp();
            let (e, d) = panel.residual(i, t);
            let w = t.max(1.).recip();
            (w * e, q.map(|v| w * d * v))
        })?;
        if !rows.iter().all(|&(i, q)| panel.residual(i, phase(q, params).exp()).0.abs() < 1e-7) {
            return None;
        }
        let [a, b, c] = params.map(coefficient);
        if b == 0. {
            return None;
        }
        let shift = coefficient(c / b);
        for a in nearby(a) {
            for b in nearby(b) {
                for shift in nearby(shift) {
                    if let Some(law) = self.replay(panel, a, b, shift) {
                        return Some(law);
                    }
                }
            }
        }
        None
    }

    fn replay(self, panel: &Panel<'_>, a: f64, b: f64, shift: f64) -> Option<Expr> {
        let slope = match shift {
            0. => self.b.expr(),
            k => add(self.b.expr(), Expr::float(k)),
        };
        let finish = |arg| panel.forward(function(Fun::Exp, mul(self.s.expr(), add(scale(a, self.a.expr()), arg))));
        if let Some(law) = finish(mul(scale(b, self.m.expr()), slope.clone())) {
            return Some(law);
        }
        if let Atom::Ratio(i, j) = self.m {
            if let Some(law) = finish(weighted(b, self.m, slope)) {
                return Some(law);
            }
            // Equivalent homogeneous coordinates can have different
            // rounding at a pole. Replay each admissible gauge globally.
            for k in 0..panel.x.cols() {
                if panel.cols.col(k).contains(&0.) {
                    continue;
                }
                let mut top = mul(axis(k), self.b.expr());
                if shift != 0. {
                    top = add(top, scale(shift, axis(k)));
                }
                let term = div(mul(scale(b, axis(i)), top), mul(axis(k), axis(j)));
                if let Some(law) = finish(term) {
                    return Some(law);
                }
            }
        }
        None
    }
}

fn sloped(panel: &Panel<'_>) -> Option<Expr> {
    let d = panel.x.cols();
    let words = Atom::dictionary(d);
    let primitives = Atom::primitives(panel.cols);
    // At four principal contacts divide by two candidate common factors.
    // The remaining law is affine in a pair of interchangeable features.
    let mut columns = Vec::with_capacity(primitives.len());
    for block in panel.resolved.rchunks_exact(4).take(3) {
        let rows: [_; 4] = std::array::from_fn(|i| panel.x.row(block[i].0));
        let factors: Vec<_> = words.iter().map(|&m| (m, rows.map(|r| m.at(r)))).collect();
        let values: Vec<_> = primitives.iter().map(|&m| (m, rows.map(|r| m.at(r)))).collect();
        for &(m, v) in &factors {
            if v.contains(&0.) {
                continue;
            }
            columns.clear();
            for &(a, x) in &values {
                columns.push((a, std::array::from_fn::<_, 4, _>(|j| x[j] / v[j])));
            }
            for &(s, u) in &factors {
                if u.contains(&0.) {
                    continue;
                }
                let y = std::array::from_fn::<_, 4, _>(|j| block[j].1 / (u[j] * v[j]));
                let [r, t, h] = [1, 2, 3].map(|j| y[j] - y[0]);
                for &(a, x) in &columns {
                    let [p, q, k] = [1, 2, 3].map(|j| x[j] - x[0]);
                    let normal = [q * h - k * t, k * r - p * h, p * t - q * r];
                    let size = normal.iter().map(|t| t.abs()).sum::<f64>();
                    if size == 0. {
                        continue;
                    }
                    for &(b, z) in &values {
                        let [l, j, g] = [1, 2, 3].map(|i| z[i] - z[0]);
                        if (normal[0] * l + normal[1] * j + normal[2] * g).abs() > 1e-6 * size {
                            continue;
                        }
                        let det = p * j - q * l;
                        if det == 0. {
                            continue;
                        }
                        let alpha = (r * j - t * l) / det;
                        let beta = normal[2] / det;
                        let c = [alpha, beta, y[0] - alpha * x[0] - beta * z[0]];
                        if c.iter().all(|v| v.is_finite())
                            && let Some(law) = (Slope { s, a, m, b, c }).test(panel)
                        {
                            return Some(law);
                        }
                    }
                }
            }
        }
    }
    None
}

pub(super) fn propose(w: &Wave, x: &Mat, cols: &Columns) -> Option<Expr> {
    if w.squared {
        return None;
    }
    for f in [Fun::Cos, Fun::Sin] {
        for sign in [1., -1.] {
            if let Some(panel) = Panel::new(x, cols, w, Link { f, sign })
                && let Some(law) = sloped(&panel).or_else(|| separated(&panel))
            {
                return Some(law);
            }
        }
    }
    None
}
