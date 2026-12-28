//! Alternate local posterior moments and weighted field regression,
//! initially accounting for both signs of a reflected observation.
//! Decrease the width only after fitting the linear readout; use that
//! readout to identify a missing unary correction in the residual.
use super::*;
impl Cells {
    fn regress(&self, estimate: &Trace, sigma: f64, scales: &Trace, initial: bool) -> (Trace, Trace) {
        let mut y = [0.; ROWS];
        let mut w = [0.; ROWS];
        for i in 0..ROWS {
            let unit = sigma * scales[i];
            let center = estimate[i];
            let mut s = 0.;
            let mut m = 0.;
            let mut v = 0.;
            for &(t, scale) in self.row(i) {
                if t.abs() > center.abs() + 6. * unit {
                    break;
                }
                for z in [t, -t].into_iter().take(1 + usize::from(!initial && self.fun == Fun::Cos)) {
                    let e = z - center;
                    if e.abs() > 6. * unit {
                        continue;
                    }
                    let h = scale * (-0.5 * (e / unit).powi(2)).exp();
                    s += h;
                    m += h * e;
                    v += h * e * e;
                }
            }
            if s > 0. {
                y[i] = center + m / s;
                w[i] = ((m * m / (v * s)).clamp(0.2, 1.) * s / (s + 0.08 * unit)).sqrt() / scales[i]
            }
        }
        (y, w)
    }
    fn gap(&self, z: &Trace) -> f64 {
        let mut loss = [0.; ROWS];
        for (i, &v) in z.iter().enumerate() {
            let val = if self.fun == Fun::Cos { v.abs() } else { v };
            loss[i] = self.row(i).iter().map(|(a, _)| (a - val).abs()).fold(f64::INFINITY, f64::min)
        }
        median(&loss)
    }
}
pub(super) struct Field<'a> {
    x: &'a Mat,
    y: &'a [f64],
    p: &'a Exposure,
    cloud: Cells,
    b: Dictionary<ROWS>,
    axes: Vec<usize>,
    root: Vec<usize>,
    extra: Vec<usize>,
}
impl<'a> Field<'a> {
    pub(super) fn new(x: &'a Mat, y: &'a [f64], p: &'a Exposure, cloud: Cells) -> Self {
        let mut b = Dictionary::new(x);
        let d = x.cols();
        let axes = (0..=d).collect();
        let mut root = vec![];
        let mut extra = vec![];
        for i in 1..=d {
            for op in [Sin, Cos, Tan, Exp, Log, Root, Inv, Square, Cube] {
                if let Some(h) = b.unary(i, op) {
                    extra.push(h);
                    if matches!(op, Sin | Cos | Tan) {
                        extra.extend(b.unary(h, Inv));
                    }
                }
            }
            for j in 1..=d {
                for op in [Mul, Div, Sum, Diff] {
                    if i == j && op != Mul || i < j && op != Div {
                        continue;
                    }
                    let Some(a) = b.append(op, i, j) else { continue };
                    if op == Mul || op == Div {
                        root.push(a)
                    }
                    for g in [Sin, Cos] {
                        root.extend(b.unary(a, g));
                    }
                }
            }
        }
        Self { x, y, p, cloud, b, axes, root, extra }
    }
    fn design(&self, ids: &[usize], w: &Trace, y: &Trace) -> Option<Trace> {
        let a = Mat::from_fn(ROWS, ids.len(), |i, j| w[i] * self.b.v[ids[j]][i]);
        let t = from_fn::<_, ROWS, _>(|i| w[i] * y[i]);
        let c = lstsq_gelsy(&a, &t, Some(2e-12)).ok()?.x;
        let mut z = [0.; ROWS];
        for (&j, &v) in ids.iter().zip(&c) {
            axpy(v, &self.b.v[j], &mut z)
        }
        Some(z)
    }
    fn emit(&self, ids: &[usize], v: &Trace) -> Option<Expr> {
        let mut a = vec![];
        let mut y = vec![];
        for (i, &e) in v.iter().enumerate() {
            let mut limit = 0.02;
            let mut win = None;
            for &(z, _) in self.cloud.row(i) {
                let z = if self.cloud.fun == Fun::Cos { z.copysign(e) } else { z };
                if (e - z).abs() < limit {
                    limit = (e - z).abs();
                    win = Some(z)
                }
            }
            if let Some(w) = win {
                a.push(i);
                y.push(w)
            }
        }
        if a.len() < ROWS / 2 {
            return None;
        }
        let m = Mat::from_fn(a.len(), ids.len(), |i, j| self.b.v[ids[j]][a[i]]);
        let ans = sparse(&m, &y)?;
        let q = Expr::sum(ans.iter().map(|&(i, c)| coeff(c) * self.b.expr(ids[i])));
        self.p.check(self.x, self.y, if self.cloud.fun == Fun::Cos { q.cos() } else { q.sin() })
    }
    fn pursue(&self, ids: &[usize], est: &Trace, unit: f64, scales: &Trace) -> Option<(usize, Trace)> {
        let (t, w) = self.cloud.regress(est, unit, scales, false);
        let mut best = 0.25;
        let mut winner = None;
        for &j in &self.extra {
            let v = &self.b.v[j];
            let center = median(v);
            let mad = median(&v.map(|q| (q - center).abs()));
            if !mad.is_normal() {
                continue;
            }
            let weights: Trace = from_fn(|i| w[i] * (1.25 * mad / (v[i] - center).abs()).min(1.));
            let a = Mat::from_fn(ids.len(), ROWS, |k, i| self.b.v[ids[k]][i] * weights[i]);
            let qr = QrFactor::pivoted_rows(&a);
            let mut r: Trace = from_fn(|i| weights[i] * t[i]);
            let mut h: Trace = from_fn(|i| weights[i] * v[i]);
            qr.apply_qt(&mut r);
            qr.apply_qt(&mut h);
            let r = &r[ids.len()..];
            let h = &h[ids.len()..];
            let score = dot(r, h).abs() / (norm(r) * norm(h));
            if score > best {
                best = score;
                winner = Some((j, from_fn(|i| (1.25 * mad / (v[i] - center).abs()).min(1.))))
            }
        }

        winner
    }
    fn solve(&self, mut ids: Vec<usize>, initial: &Trace, weights: &Trace, scales: &Trace) -> Option<Expr> {
        let mut unit = self.cloud.unit;
        let mut est = self.design(&ids, weights, initial)?;
        let mut damping = [1.; ROWS];
        for k in 0..27 {
            if k == 6 && self.cloud.gap(&est) > 0.42 {
                if let Some((j, w)) = self.pursue(&ids, &est, unit * 0.4, scales) {
                    ids.push(j);
                    damping = w;
                }
            }
            let (a, mut w) = self.cloud.regress(&est, unit, scales, false);
            for (i, v) in w.iter_mut().enumerate() {
                *v *= damping[i]
            }
            est = self.design(&ids, &w, &a)?;
            if k % 4 == 2 {
                let e = self.cloud.gap(&est);

                if e < 0.003
                    && let Some(law) = self.emit(&ids, &est)
                {
                    return Some(law);
                }
                if k >= 10 && e > unit.max(1.5) {
                    break;
                }
            }
            unit *= if k < 2 { 0.9 } else { 0.73 };
        }
        self.emit(&ids, &est)
    }

    // A load also changes phase dispersion. Interpolate the marginal
    // likelihood at each row's transported scale before assigning signs.
    fn widths(&self, id: usize) -> Trace {
        let a = &self.b.v[id];
        let mag = median(&a.map(f64::abs)).max(1e-105);
        from_fn(|i| (0.2 + 0.8 * (a[i] / mag).powi(2)).sqrt().min(64.))
    }
    fn rank(&self) -> Vec<(f64, usize)> {
        let mut grid = vec![[0.; 16]; ROWS];
        for (i, row) in grid.iter_mut().enumerate() {
            for (k, val) in row.iter_mut().enumerate() {
                let s = self.cloud.unit * (2f64).powf(0.5 * k as f64 - 1.5);
                let mut p = 0.01;
                for &(h, w) in self.cloud.row(i) {
                    let z = h / s;
                    if z.abs() > 6. {
                        break;
                    }
                    p += w / s * (-0.5 * z * z).exp()
                }
                *val = p.ln()
            }
        }
        let mut out = vec![];
        for &j in &self.root {
            let scales = self.widths(j);
            let mut score = 0.;
            for (i, &s) in scales.iter().enumerate() {
                let z = (3. + 2. * s.log2()).clamp(0., 14.99);
                let h = z as usize;
                score += grid[i][h] + (z - h as f64) * (grid[i][h + 1] - grid[i][h]) - grid[i][3];
            }
            out.push((score / ROWS as f64, j));
        }
        out.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        out
    }
    fn trial(&mut self, root: usize, gate: usize) -> Option<Expr> {
        let d = self.x.cols();
        let mut ids = self.axes.clone();
        let idx = self.b.len();
        let scales = self.widths(root);
        let (mut y, w) = self.cloud.regress(&[0.; ROWS], self.cloud.unit, &scales, true);
        for j in 0..=d {
            if j == 0 { ids.push(root) } else { ids.extend(self.b.product(root, j)) }
        }
        if self.cloud.fun == Fun::Cos {
            for (i, t) in y.iter_mut().enumerate() {
                *t = t.copysign(self.b.v[root][i] * self.b.v[gate][i])
            }
        }
        let result = self.solve(ids, &y, &w, &scales);
        self.b.nodes.truncate(idx);
        self.b.v.truncate(idx);
        result
    }

    fn drift(&self) -> Option<(f64, usize)> {
        let (y, w) = self.cloud.regress(&[0.; ROWS], self.cloud.unit, &[1.; ROWS], true);
        let d = self.x.cols();
        let mat = Mat::from_fn(d + 1, ROWS, |j, i| w[i] * self.b.v[j][i]);
        let qr = QrFactor::pivoted_rows(&mat);
        let res = |v: &Trace| {
            let mut z = from_fn::<_, ROWS, _>(|i| w[i] * v[i]);
            qr.apply_qt(&mut z);
            z[..d + 1].fill(0.);
            z
        };
        let r = res(&y);
        let mass = norm(&r);
        let mut high = 0.28;
        let mut win = None;
        for &a in &self.root {
            let z = res(&self.b.v[a]);
            let s = dot(&z, &r).abs() / (mass * norm(&z));
            if s > high {
                high = s;
                win = Some((s, a))
            }
        }
        win
    }
    fn orientation(&self, id: usize) -> usize {
        let (y, w) = self.cloud.regress(&[0.; ROWS], self.cloud.unit, &self.widths(id), true);
        let mu = median(&y);
        let y = from_fn::<_, ROWS, _>(|i| (y[i] - mu) * w[i]);
        let mut score = 0.;
        let mut k = 0;
        for j in 1..=self.x.cols() {
            let t = &self.b.v[j];
            if !t.iter().any(|v| *v < 0.) || !t.iter().any(|v| *v > 0.) {
                continue;
            }
            let mut x = t.map(f64::abs);
            let m = mean(&x);
            for v in &mut x {
                *v -= m
            }
            let c = dot(&x, &y).abs() / norm(&x);
            if c > score {
                k = j;
                score = c
            }
        }
        k
    }
    pub(super) fn fit(&mut self) -> Option<Expr> {
        let ranked = self.rank();
        let drift = if self.cloud.fun == Fun::Sin { self.drift() } else { None };
        if let Some((_, j)) = drift
            && let Some(e) = self.trial(j, 0)
        {
            return Some(e);
        }
        for &(sc, j) in ranked.iter().take(3) {
            if sc < 0.008 {
                break;
            }
            if drift.is_some_and(|(_, i)| i == j) {
                continue;
            }
            if let Some(e) = self.trial(j, 0) {
                return Some(e);
            }
            if sc > 0.017 && self.cloud.fun == Fun::Cos {
                let k = self.orientation(j);
                if k > 0
                    && let Some(e) = self.trial(j, k)
                {
                    return Some(e);
                }
            }
        }
        None
    }
}
