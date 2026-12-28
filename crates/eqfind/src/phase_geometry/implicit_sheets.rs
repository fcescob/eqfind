use super::{Columns, Expr, Mat, axpy, dot, fvu, max_abs, median, norm, predict as evaluate, solve};

struct Data<'a> {
    x: &'a Mat,
    y: &'a [f64],
    z: Vec<f64>,
    scale: f64,
}

impl Data<'_> {
    fn replay(&self, law: Expr) -> Option<Expr> {
        let law = Expr::float(self.scale) * law;
        let z = evaluate(&law, &Columns::new(self.x))?;
        let floor = 1e-12 * self.scale.min(1.);
        (fvu(&z, self.y)? <= 1e-22 && z.iter().zip(self.y).all(|(p, y)| (p - y).abs() <= 1e-10 * y.abs() + floor)).then_some(law)
    }
}

fn num(c: f64) -> Expr {
    if c.abs() < 5e-15 { Expr::zero() } else { Expr::float(c) }
}

fn linear<const N: usize>(n: usize, row: impl Fn(usize) -> (f64, [f64; N])) -> Option<([f64; N], Vec<f64>)> {
    let mut m = Mat::zeros(n, N);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let (z, v) = row(i);
        m.row_mut(i).copy_from_slice(&v);
        y.push(z);
    }
    let c: [f64; N] = solve(&mut m, &y)?.try_into().ok()?;
    for (i, t) in y.iter_mut().enumerate() {
        *t -= dot(&c, &row(i).1);
    }
    Some((c, y))
}

struct Frame {
    jac: Mat,
    err: Vec<f64>,
    weights: Vec<f64>,
}

#[derive(Clone, Copy, PartialEq)]
enum Weight {
    Robust,
    Balanced,
    Root,
}

fn polish(data: &Data<'_>, p: &mut [f64], mode: Weight, mut eval: impl FnMut(&[f64], &[f64], &mut [f64]) -> f64) -> Option<Frame> {
    let robust = mode == Weight::Robust;
    let n = data.z.len();
    let mut jac = Mat::zeros(n, p.len());
    let mut err = vec![0.; n];
    let mut weights = vec![0.; n];
    let mut cutoff = f64::INFINITY;
    let steps = if robust { 12 } else { 8 };
    for iter in 0..=steps {
        for (i, row) in data.x.row_iter().enumerate() {
            let grad = jac.row_mut(i);
            let r = data.z[i] - eval(row, p, grad);
            let w = if mode == Weight::Root { 1. / (1e-11 + data.z[i].abs()).sqrt() } else { 1. / (1. + data.z[i].abs()) };
            let weight = if robust && r.abs() * w > cutoff { w * (cutoff / (r.abs() * w)).powf(0.8) } else { w };
            weights[i] = weight;
            err[i] = r * weight;
            for v in grad {
                *v *= weight;
            }
        }
        if iter == steps || (mode != Weight::Root && max_abs(&err) < 1e-13) {
            break;
        }
        let step = solve(&mut jac, &err)?;
        for (v, s) in p.iter_mut().zip(step) {
            *v += s;
        }
        if robust {
            cutoff = 2. * median(&err.iter().enumerate().map(|(i, r)| r.abs() / weights[i] / (1. + data.z[i].abs())).collect::<Vec<_>>());
        }
    }
    Some(Frame { jac, err, weights })
}

fn project(v: &mut [f64], basis: &[Vec<f64>]) {
    for q in basis {
        axpy(-dot(v, q), q, v);
    }
}

struct Pick {
    axis: usize,
    slot: usize,
    gain: f64,
    slope: f64,
    curve: f64,
}

impl Frame {
    fn pick(&self, data: &Data<'_>, used: u32, slots: impl Iterator<Item = usize> + Clone, quadratic: bool) -> Option<Pick> {
        let mut basis = Vec::with_capacity(self.jac.cols());
        for j in 0..self.jac.cols() {
            let mut v = self.jac.col(j);
            project(&mut v, &basis);
            let size = norm(&v);
            if !size.is_normal() {
                return None;
            }
            for t in &mut v {
                *t /= size;
            }
            basis.push(v);
        }
        let n = data.z.len();
        let mut u = vec![0.; n];
        let mut v = vec![0.; n];
        let mut best = None;
        let mut gain = 0.;
        let energy = dot(&self.err, &self.err);
        for axis in 0..data.x.cols() {
            if used & (1 << axis) != 0 {
                continue;
            }
            for slot in slots.clone() {
                for i in 0..n {
                    let t = data.x[(i, axis)];
                    let j = if slot == self.jac.cols() { self.weights[i] * data.z[i] - self.err[i] } else { self.jac[(i, slot)] };
                    u[i] = t * j;
                    v[i] = t * u[i];
                }
                project(&mut u, &basis);
                let size = dot(&u, &u);
                let corr = dot(&self.err, &u);
                let mut slope = corr / size;
                let mut value = slope * corr;
                let mut curve = 0.;
                if quadratic {
                    project(&mut v, &basis);
                    let mix = dot(&u, &v) / size;
                    axpy(-mix, &u, &mut v);
                    let cross = dot(&self.err, &v);
                    curve = cross / dot(&v, &v);
                    slope -= curve * mix;
                    value += curve * cross;
                }
                if value > gain {
                    gain = value;
                    best = Some(Pick { axis, slot, gain: value / energy, slope, curve });
                }
            }
        }
        best
    }
}

struct Divisor {
    pair: [usize; 2],
    fibre: usize,
    partner: Option<usize>,
    second: Option<[usize; 2]>,
}

impl Divisor {
    fn seed(data: &Data<'_>, fibre: usize) -> Option<(Self, Vec<f64>)> {
        let mut best = 0.18 * norm(&data.z.iter().map(|v| v / (1. + v.abs())).collect::<Vec<_>>());
        let mut seed = None;
        for i in 0..data.x.cols() {
            for j in 0..i {
                if i == fibre || j == fibre {
                    continue;
                }
                let Some((c, e)) = linear(data.z.len(), |k| {
                    let x = data.x.row(k);
                    let (a, b, t, y) = (x[i], x[j], x[fibre], data.z[k]);
                    let w = 1. / (1. + y.abs());
                    (w * y, [w, w * a, w * b, w * a * b, w * t, w * t * a, w * t * b, w * t * a * b, -w * y * a, -w * y * b, -w * y * a * b])
                }) else {
                    continue;
                };
                let err = norm(&e);
                if err >= best || c[7] == 0. || c[10] == 0. || (c[8] * c[9] / c[10] - 1.).abs() > 0.2 {
                    continue;
                }
                let s = -1. / c[8];
                let t = -1. / c[9];
                let u = c[6] / c[7] + s;
                let v = c[5] / c[7] + t;
                let p = vec![s, t, u, v, c[4] / c[7] - s * t + t * u + s * v, c[3] / c[10], c[7] / c[10]];
                seed = Some((Self { pair: [i, j], fibre, partner: None, second: None }, p));
                best = err;
            }
        }
        seed
    }

    fn eval(&self, x: &[f64], p: &[f64], g: &mut [f64]) -> f64 {
        let a = x[self.pair[0]] - p[0];
        let b = x[self.pair[1]] - p[1];
        let t = x[self.fibre];
        let carrier = 1. + p[2] / a + p[3] / b + p[4] / (a * b);
        let mut load = p[5] + p[6] * t;
        g[5] = carrier;
        g[6] = carrier * t;
        let mut pos = 7;
        if let Some(j) = self.partner {
            load += (p[pos] + t * p[pos + 1]) * x[j];
            g[pos] = carrier * x[j];
            g[pos + 1] = g[pos] * t;
            pos += 2;
        }
        if let Some([i, j]) = self.second {
            let u = x[i] - p[pos];
            let v = x[j] - p[pos + 1];
            let r = (p[pos + 2] + p[pos + 3] * t) / (u * v);
            load += r;
            g[pos] = r * carrier / u;
            g[pos + 1] = r * carrier / v;
            g[pos + 2] = carrier / (u * v);
            g[pos + 3] = g[pos + 2] * t;
        }
        g[0] = load * (p[2] + p[4] / b) / (a * a);
        g[1] = load * (p[3] + p[4] / a) / (b * b);
        g[2] = load / a;
        g[3] = load / b;
        g[4] = load / (a * b);
        load * carrier
    }

    fn secondary(&mut self, data: &Data<'_>, f: &Frame, p: &mut Vec<f64>) {
        let n = data.z.len();
        let r: Vec<_> = (0..n).map(|i| f.err[i] / f.weights[i]).collect();
        let g: Vec<_> = (0..n).map(|i| f.jac[(i, 5)] / f.weights[i]).collect();
        let key = |i: usize| r[i].abs() / (1. + g[i].abs());
        let count = (n / 10).max(20);
        let mut rows: Vec<_> = (0..n).collect();
        rows.select_nth_unstable_by(count, |&a, &b| key(b).total_cmp(&key(a)));
        let rows = &rows[..count];
        let med = median(&rows.iter().map(|&i| r[i].abs()).collect::<Vec<_>>());
        let base: Vec<_> = rows.iter().map(|&i| 1. / (r[i].abs() + med * g[i].abs())).collect();
        let mut weights = base.clone();
        let mut best = 0.06;
        let mut coeff = None;
        for i in 0..data.x.cols() {
            for j in 0..i {
                if i == self.fibre || j == self.fibre {
                    continue;
                }
                weights.copy_from_slice(&base);
                for step in 0..4 {
                    let Some((c, mut e)) = linear(count, |l| {
                        let k = rows[l];
                        let x = data.x.row(k);
                        let (u, v) = (x[i], x[j]);
                        let z = weights[l] * r[k];
                        let h = weights[l] * g[k];
                        (z * u * v, [z * u, z * v, z, h * x[self.fibre], h])
                    }) else {
                        break;
                    };
                    for l in 0..count {
                        e[l] = e[l].abs() * base[l] / weights[l];
                    }
                    let s = median(&e);
                    if step == 3 || s == 0. {
                        let size = median(&rows.iter().enumerate().map(|(l, &k)| (base[l] * r[k] * data.x[(k, i)] * data.x[(k, j)]).abs()).collect::<Vec<_>>());
                        if s < best * size {
                            best = s / size;
                            coeff = Some(([i, j], [c[1], c[0], c[4], c[3]]));
                        }
                        break;
                    }
                    for l in 0..count {
                        weights[l] = base[l] / e[l].max(1.5 * s);
                    }
                }
            }
        }
        if let Some((pair, c)) = coeff {
            self.second = Some(pair);
            p.extend(c);
        }
    }

    fn expr(&self, p: &[Expr]) -> Expr {
        let x = Expr::sym;
        let a = x(self.pair[0]) - p[0].clone();
        let b = x(self.pair[1]) - p[1].clone();
        let carrier = Expr::one() + p[2].clone() / a.clone() + p[3].clone() / b.clone() + p[4].clone() / (a * b);
        let affine = |i: usize| p[i].clone() + p[i + 1].clone() * x(self.fibre);
        let mut load = affine(5);
        let mut pos = 7;
        if let Some(j) = self.partner {
            load = load + affine(pos) * x(j);
            pos += 2;
        }
        if let Some([i, j]) = self.second {
            load = load + affine(pos + 2) / ((x(i) - p[pos].clone()) * (x(j) - p[pos + 1].clone()));
        }
        carrier * load
    }
}

struct Loading {
    axis: usize,
    slot: usize,
    rational: bool,
}

fn divisors(data: &Data<'_>, fibre: usize) -> Option<Expr> {
    let (mut model, mut p) = Divisor::seed(data, fibre)?;
    let mut used = (1 << fibre) | (1 << model.pair[0]) | (1 << model.pair[1]);
    let mut weights = vec![1.; data.z.len()];
    for _ in 0..5 {
        let (step, mut e) = linear(data.z.len(), |i| {
            let x = data.x.row(i);
            let (a, b, t) = (x[model.pair[0]] - p[0], x[model.pair[1]] - p[1], x[fibre]);
            let y = data.z[i];
            let g = a * b + p[2] * b + p[3] * a + p[4];
            let l = p[5] + p[6] * t;
            let w = weights[i] / (1. + y.abs());
            (w * (y * a * b - l * g), [w * (y * b - l * (b + p[3])), w * (y * a - l * (a + p[2])), w * l * b, w * l * a, w * l, w * g, w * g * t])
        })?;
        for (u, s) in p.iter_mut().zip(step) {
            *u += s;
        }
        for (r, w) in e.iter_mut().zip(&weights) {
            *r = r.abs() / w;
        }
        let cutoff = 2. * median(&e);
        if cutoff < 1e-14 {
            break;
        }
        for (w, r) in weights.iter_mut().zip(e) {
            *w = (cutoff / r.max(cutoff)).powf(0.8);
        }
    }
    let mut frame = polish(data, &mut p, Weight::Robust, |x, p, g| model.eval(x, p, g))?;
    if let Some(hit) = frame.pick(data, used, 5..7, false)
        && hit.gain > 0.3
    {
        model.partner = Some(hit.axis);
        used |= 1 << hit.axis;
        p.extend([0., 0.]);
        frame = polish(data, &mut p, Weight::Robust, |x, p, g| model.eval(x, p, g))?;
    }
    model.secondary(data, &frame, &mut p);
    let end = p.len();
    if let Some([i, j]) = model.second {
        used |= (1 << i) | (1 << j);
    }
    p.push(0.);
    let mut loads: Vec<Loading> = Vec::new();
    loop {
        let frame = polish(data, &mut p, Weight::Balanced, |x, p, g| {
            let mut fields = [0.; 15];
            fields[..=end].copy_from_slice(&p[..=end]);
            fields[end + 1] = 1.;
            for (load, c) in loads.iter().zip(p[end + 1..].as_chunks::<2>().0) {
                let t = x[load.axis];
                fields[load.slot] += if load.rational { c[0] * t / (1. + c[1] * t) } else { t * (c[0] + c[1] * t) };
            }
            let base = model.eval(x, &fields, g);
            for v in &mut g[..end] {
                *v *= fields[end + 1];
            }
            g[end] = 1.;
            for (j, load) in loads.iter().enumerate() {
                let i = end + 1 + 2 * j;
                let t = x[load.axis];
                let der = if load.slot == end + 1 { base } else { g[load.slot] };
                if load.rational {
                    let u = t / (1. + p[i + 1] * t);
                    g[i] = der * u;
                    g[i + 1] = -g[i] * p[i] * u;
                } else {
                    g[i] = der * t;
                    g[i + 1] = der * t * t;
                }
            }
            fields[end] + base * fields[end + 1]
        })?;
        if max_abs(&frame.err) < 1e-9 {
            let mut fields: Vec<_> = p[..=end].iter().copied().map(num).collect();
            fields.push(Expr::one());
            for (load, c) in loads.iter().zip(p[end + 1..].as_chunks::<2>().0) {
                let t = Expr::sym(load.axis);
                let h = if load.rational { num(c[0]) * t.clone() / (Expr::one() + num(c[1]) * t) } else { num(c[0]) * t.clone() + num(c[1]) * t.powi(2) };
                fields[load.slot] = fields[load.slot].clone() + h;
            }
            if let Some(law) = data.replay(fields[end].clone() + fields[end + 1].clone() * model.expr(&fields)) {
                return Some(law);
            }
        }
        let hit = frame.pick(data, used, (0..=end).chain([frame.jac.cols()]), true)?;
        if hit.gain < 0.24 {
            return None;
        }
        let slot = if hit.slot == frame.jac.cols() { end + 1 } else { hit.slot };
        let pole = slot < 2 || (model.second.is_some() && (end - 4..end - 2).contains(&slot));
        let rational = pole && hit.slope != 0.;
        used |= 1 << hit.axis;
        loads.push(Loading { axis: hit.axis, slot, rational });
        p.extend([hit.slope, if rational { -hit.curve / hit.slope } else { hit.curve }]);
    }
}

struct Crossing {
    axes: [usize; 2],
    tilt: Option<(usize, usize)>,
    child: Option<usize>,
    clock: Option<usize>,
    harmonic: bool,
    power: i32,
    sign: f64,
}

impl Crossing {
    fn planes(&self, x: &[f64], p: &[f64]) -> [f64; 2] {
        let mut h = [x[self.axes[0]] - p[0], x[self.axes[1]] - p[1]];
        if let Some((j, i)) = self.tilt {
            h[j] -= p[2] * x[i];
        }
        h
    }

    fn basis(&self, x: &[f64], freq: &[f64], out: &mut [f64]) {
        let v = x[self.axes[1]];
        out[..5].copy_from_slice(&[1., v, v * v, v * v * v, v * v * v * v]);
        let mut k = 5;
        if let Some(j) = self.child {
            let c = x[j];
            if self.harmonic {
                let (s, t) = (freq[0] * c).sin_cos();
                for i in 0..3 {
                    out[k] = s * out[i];
                    out[k + 1] = t * out[i];
                    k += 2;
                }
                out[k] = 2. * s * t;
                out[k + 1] = t * t - s * s;
                k += 2;
            } else {
                for i in 0..3 {
                    let mut r = out[i];
                    for _ in 0..4 {
                        r *= c;
                        out[k] = r;
                        k += 1;
                    }
                }
            }
        }
        if let Some(j) = self.clock {
            let (s, t) = (freq[usize::from(self.harmonic)] * x[j]).sin_cos();
            out[k] = s;
            out[k + 1] = t;
        }
    }

    fn fit(&self, data: &Data<'_>, initial: &[f64], freq: &[f64]) -> Option<(Vec<f64>, Frame)> {
        let k = initial.len();
        let width =
            5 + if self.child.is_none() {
                0
            } else if self.harmonic {
                8
            } else {
                12
            } + 2 * usize::from(self.clock.is_some());
        let mut design = Mat::zeros(data.z.len(), width);
        let mut target = Vec::with_capacity(data.z.len());
        for (i, x) in data.x.row_iter().enumerate() {
            let [u, v] = self.planes(x, initial);
            let t = (data.z[i] / (u * v)).abs().powf(1. / f64::from(self.power));
            let w = data.z[i].abs() / (1. + data.z[i].abs()) / t;
            target.push(t * w);
            let row = design.row_mut(i);
            self.basis(x, freq, row);
            for value in row {
                *value *= w;
            }
        }
        let mut p = initial.to_vec();
        p.extend(solve(&mut design, &target)?);
        p.extend_from_slice(freq);
        let frame = polish(data, &mut p, Weight::Balanced, |x, p, jac| {
            let [u, v] = self.planes(x, p);
            let c = &p[k..k + width];
            let (low, high) = jac.split_at_mut(k + width);
            let h = &mut low[k..];
            self.basis(x, &p[k + width..], h);
            let r = dot(c, h);
            let derivative = self.sign * r.powi(self.power - 1);
            let gain = f64::from(self.power) * u * v * derivative;
            let angle = |j| c[j] * h[j + 1] - c[j + 1] * h[j];
            if self.harmonic
                && let Some(j) = self.child
            {
                high[0] = gain * x[j] * (angle(5) + angle(7) + angle(9) + 2. * angle(11));
            }
            if let Some(j) = self.clock {
                high[usize::from(self.harmonic)] = gain * x[j] * angle(width - 2);
            }
            for t in h {
                *t *= gain;
            }
            low[0] = -v * derivative * r;
            low[1] = -u * derivative * r;
            if let Some((j, i)) = self.tilt {
                low[2] = low[j] * x[i];
            }
            u * v * derivative * r
        })?;
        Some((p, frame))
    }

    fn expr(&self, p: &[f64]) -> Expr {
        let x = Expr::sym;
        let b = x(self.axes[1]);
        let mut planes = [x(self.axes[0]) - num(p[0]), b.clone() - num(p[1])];
        let mut pos = 2;
        if let Some((j, i)) = self.tilt {
            planes[j] = planes[j].clone() - num(p[2]) * x(i);
            pos += 1;
        }
        let mut root = Expr::sum((0..5).map(|k| num(p[pos + k]) * b.powi(k as i64)));
        pos += 5;
        let wave = |i: usize, t: Expr| num(p[i]) * t.sin() + num(p[i + 1]) * t.cos();
        if let Some(j) = self.child {
            if self.harmonic {
                let t = num(p[p.len() - 1 - usize::from(self.clock.is_some())]) * x(j);
                for k in 0..3 {
                    root = root + wave(pos, t.clone()) * b.powi(k);
                    pos += 2;
                }
                root = root + wave(pos, Expr::int(2) * t);
                pos += 2;
            } else {
                for k in 0..3 {
                    for l in 1..=4 {
                        root = root + num(p[pos]) * b.powi(k) * x(j).powi(l);
                        pos += 1;
                    }
                }
            }
        }
        if let Some(j) = self.clock {
            root = root + wave(pos, num(p[p.len() - 1]) * x(j));
        }
        let [u, v] = planes;
        num(self.sign) * u * v * root.powi(i64::from(self.power))
    }
}

fn frequency(data: &Data<'_>, signal: &[f64], used: u32, mut best: f64) -> Option<(usize, f64)> {
    let mut pick = None;
    for j in 0..data.x.cols() {
        if used & (1 << j) != 0 {
            continue;
        }
        let t = data.x.col(j);
        let step = 0.25 * (t.len() as f64).sqrt() / norm(&t);
        let trace = super::spectrum::trace(128, t.iter().zip(signal).map(|(a, &z)| (a * step, z)));
        for k in 1..=128 {
            let (v, u) = trace.bin(k);
            let score = u.hypot(v);
            if score > best {
                best = score;
                pick = Some((j, step * k as f64));
            }
        }
    }
    pick
}

fn crossing(data: &Data<'_>, mut axes: [usize; 2], sign: f64) -> Option<Expr> {
    let mut cut = axes.map(|j| median(&data.x.col(j)));
    let mut order: Vec<_> = (0..data.z.len()).collect();
    for _ in 0..3 {
        for k in 0..2 {
            order.sort_unstable_by(|&a, &b| data.x[(a, axes[k])].total_cmp(&data.x[(b, axes[k])]));
            let mut prefix = 0.;
            let mut low = 0.;
            for w in order.windows(2) {
                let i = w[0];
                prefix += sign * data.z[i].signum() * (data.x[(i, axes[1 - k])] - cut[1 - k]).signum();
                if prefix < low {
                    low = prefix;
                    cut[k] = 0.5 * (data.x[(i, axes[k])] + data.x[(w[1], axes[k])]);
                }
            }
        }
    }
    let mut corr = [0., 0.];
    let mut wrong = 0;
    for (x, y) in data.x.row_iter().zip(&data.z) {
        let product = (x[axes[0]] - cut[0]) * (x[axes[1]] - cut[1]);
        wrong += usize::from(sign * product * y < 0.);
        let l = (y / product).abs().ln();
        for k in 0..2 {
            corr[k] += l * x[axes[k]];
        }
    }
    if wrong * 10 > data.z.len() {
        return None;
    }
    if corr[0].abs() > corr[1].abs() {
        axes.swap(0, 1);
        cut.swap(0, 1);
    }
    let mut model = Crossing { axes, sign, tilt: None, child: None, clock: None, harmonic: false, power: 2 };
    let mut used = (1 << axes[0]) | (1 << axes[1]);
    let (p, mut f) = model.fit(data, &cut, &[])?;
    let mut planes = p[..2].to_vec();
    if let Some(hit) = f.pick(data, used, 0..2, false)
        && hit.gain > 0.1
    {
        model.tilt = Some((hit.slot, hit.axis));
        planes.push(hit.slope);
        used |= 1 << hit.axis;
        let (p, frame) = model.fit(data, &planes, &[])?;
        planes.copy_from_slice(&p[..3]);
        f = frame;
    }
    let k = planes.len();
    if let Some(hit) = f.pick(data, used, k..k + 1, true)
        && hit.gain > 0.1
    {
        model.child = Some(hit.axis);
        used |= 1 << hit.axis;
        let (p, frame) = model.fit(data, &planes, &[])?;
        planes.copy_from_slice(&p[..k]);
        f = frame;
    }
    let mut freq = Vec::new();
    let gain = f.jac.col(k);
    let signal: Vec<_> = gain.iter().zip(&f.err).map(|(a, b)| a * b).collect();
    if let Some((j, w)) = frequency(data, &signal, used, 0.25 * norm(&gain) * norm(&f.err)) {
        model.clock = Some(j);
        freq.push(w);
    }
    for power in 1..=6 {
        model.power = power;
        model.harmonic = false;
        let Some((p, f)) = model.fit(data, &planes, &freq) else { continue };
        let error = norm(&f.err);
        if error < 1e-8
            && let Some(law) = data.replay(model.expr(&p))
        {
            return Some(law);
        }
        if error > 0.001 || model.child.is_none() {
            continue;
        }
        let (mut moment, mut mass) = (0., 0.);
        for c in p[k + 9..k + 17].as_chunks::<4>().0 {
            moment -= 6. * c[0] * c[2] + 12. * c[1] * c[3];
            mass += c[0] * c[0] + c[1] * c[1];
        }
        let w = (moment / mass).sqrt();
        if !w.is_normal() {
            continue;
        }
        model.harmonic = true;
        let mut both = vec![w];
        if model.clock.is_some() {
            both.push(*p.last()?);
        }
        if let Some((p, f)) = model.fit(data, &p[..k], &both)
            && norm(&f.err) < 1e-8
            && let Some(law) = data.replay(model.expr(&p))
        {
            return Some(law);
        }
    }
    None
}

struct Coincident {
    axis: usize,
    power: i32,
    clock: usize,
    shift: Vec<usize>,
    pole: Option<usize>,
    tilt: Option<usize>,
}

impl Coincident {
    fn eval(&self, x: &[f64], p: &[f64], g: &mut [f64]) -> f64 {
        let k = 5 + 2 * self.shift.len();
        let mut u = x[self.axis] - p[0];
        for (j, &i) in self.shift.iter().enumerate() {
            let t = x[i];
            u -= t * (p[5 + 2 * j] + p[6 + 2 * j] * t);
        }
        let (s, c) = (p[4] * x[self.clock]).sin_cos();
        let gain = p[1] + p[2] * s + p[3] * c;
        g[0] = -f64::from(self.power) * gain * u.powi(self.power - 1);
        for (j, &i) in self.shift.iter().enumerate() {
            g[5 + 2 * j] = g[0] * x[i];
            g[6 + 2 * j] = g[5 + 2 * j] * x[i];
        }
        let mut amplitude = u.powi(self.power);
        let mut offset = 0.;
        if p.len() > k {
            let m = k + x.len() + 1;
            let end = m + x.len() + 1;
            amplitude += p[k] + dot(&p[k + 1..m], x);
            offset = p[m] + dot(&p[m + 1..end], x);
            g[k] = gain;
            g[m] = 1.;
            for (j, &v) in x.iter().enumerate() {
                g[k + 1 + j] = gain * v;
                g[m + 1 + j] = v;
            }
            if let Some(j) = self.pole {
                let d = x[j] - p[end + 1] - self.tilt.map_or(0., |i| p[end + 2] * x[i]);
                amplitude += p[end] / d;
                g[end] = gain / d;
                g[end + 1] = g[end] * p[end] / d;
                if let Some(i) = self.tilt {
                    g[end + 2] = g[end + 1] * x[i];
                }
            }
        }
        g[1] = amplitude;
        g[2] = amplitude * s;
        g[3] = amplitude * c;
        g[4] = amplitude * x[self.clock] * (p[2] * c - p[3] * s);
        offset + gain * amplitude
    }

    fn law(&self, d: usize, p: &[f64]) -> Expr {
        let x = Expr::sym;
        let mut u = x(self.axis) - num(p[0]);
        for (j, &i) in self.shift.iter().enumerate() {
            u = u - num(p[5 + 2 * j]) * x(i) - num(p[6 + 2 * j]) * x(i).powi(2);
        }
        let k = 5 + 2 * self.shift.len();
        let mut amp = u.powi(i64::from(self.power));
        let mut offset = Expr::zero();
        if p.len() > k {
            let affine = |j| num(p[j]) + Expr::sum((0..d).map(|i| num(p[j + 1 + i]) * x(i)));
            amp = amp + affine(k);
            offset = affine(k + d + 1);
            if let Some(j) = self.pole {
                let end = k + 2 * (d + 1);
                let mut divisor = x(j) - num(p[end + 1]);
                if let Some(i) = self.tilt {
                    divisor = divisor - num(p[end + 2]) * x(i);
                }
                amp = amp + num(p[end]) / divisor;
            }
        }
        let angle = num(p[4]) * x(self.clock);
        offset + amp * (num(p[1]) + num(p[2]) * angle.sin() + num(p[3]) * angle.cos())
    }
}

fn residual_pole(data: &Data<'_>, f: &Frame, gain: usize) -> Option<(usize, f64, f64)> {
    let mut basis = Vec::new();
    for j in 0..f.jac.cols() {
        let mut t = f.jac.col(j);
        project(&mut t, &basis);
        let n = norm(&t);
        if !n.is_normal() {
            return None;
        }
        for v in &mut t {
            *v /= n;
        }
        basis.push(t);
    }
    let m = basis.len();
    let mut best = 0.02;
    let mut candidate = None;
    for axis in 0..data.x.cols() {
        let x = data.x.col(axis);
        for j in 0..m {
            let mut t: Vec<_> = x.iter().zip(&basis[j]).map(|(a, b)| a * b).collect();
            let size = norm(&t);
            project(&mut t, &basis);
            let n = norm(&t);
            if n > 1e-9 * size {
                for v in &mut t {
                    *v /= n;
                }
                basis.push(t);
            }
        }
        let mut u = f.err.clone();
        let mut v: Vec<_> = x.iter().zip(&u).map(|(a, b)| a * b).collect();
        project(&mut u, &basis);
        project(&mut v, &basis);
        let h = dot(&u, &v) / dot(&u, &u);
        let size = norm(&v);
        axpy(-h, &u, &mut v);
        let error = norm(&v) / size;
        basis.truncate(m);
        if error < best {
            for (i, t) in u.iter_mut().enumerate() {
                *t = f.jac[(i, gain)] / (x[i] - h);
            }
            project(&mut u, &basis);
            best = error;
            candidate = Some((axis, dot(&u, &f.err) / dot(&u, &u), h));
        }
    }
    candidate
}

fn coincident(data: &Data<'_>) -> Option<Expr> {
    let n = data.z.len();
    if data.z.contains(&0.) {
        return None;
    }
    let mut rows: Vec<_> = (0..n).collect();
    rows.select_nth_unstable_by(n / 20, |&a, &b| data.z[a].abs().total_cmp(&data.z[b].abs()));
    let mut logs: Vec<_> = data.z.iter().map(|z| z.abs().ln()).collect();
    let mean = logs.iter().sum::<f64>() / n as f64;
    for v in &mut logs {
        *v -= mean;
    }
    let mut best = 0.75 * norm(&logs);
    let mut lead = None;
    for i in 0..data.x.cols() {
        let cut = median(&rows[..n / 20].iter().map(|&j| data.x[(j, i)]).collect::<Vec<_>>());
        let mut t: Vec<_> = data.x.col_iter(i).map(|x| (x - cut).abs().ln()).collect();
        let center = t.iter().sum::<f64>() / n as f64;
        for v in &mut t {
            *v -= center;
        }
        let corr = dot(&t, &logs) / norm(&t);
        let m = (corr / norm(&t)).round() as i32;
        if corr > best && (3..=6).contains(&m) {
            best = corr;
            lead = Some((i, cut, m));
        }
    }
    let (axis, cut, power) = lead?;
    let t: Vec<_> = data.x.col_iter(axis).map(|x| x - cut).collect();
    let away = 0.5 * median(&t.iter().map(|t| t.abs()).collect::<Vec<_>>());
    let mut signal = vec![0.; n];
    let (mut sum, mut count) = (0., 0.);
    for (i, &v) in t.iter().enumerate() {
        if v.abs() > away {
            signal[i] = data.z[i] / v.powi(power);
            sum += signal[i];
            count += 1.;
        }
    }
    for (i, v) in signal.iter_mut().enumerate() {
        if t[i].abs() > away {
            *v -= sum / count;
        }
    }
    let (clock, omega) = frequency(data, &signal, 1 << axis, 0.45 * count.sqrt() * norm(&signal))?;
    let ([a, b, c], _) = linear(n, |i| {
        let (s, c) = (omega * data.x[(i, clock)]).sin_cos();
        let w = 1. / (1. + data.z[i].abs());
        let u = w * t[i].powi(power);
        (w * data.z[i], [u, s * u, c * u])
    })?;
    let mut model = Coincident { axis, power, clock, shift: Vec::new(), pole: None, tilt: None };
    let mut p = vec![cut, a, b, c, omega];
    let mut used = (1 << axis) | (1 << clock);
    loop {
        let frame = polish(data, &mut p, Weight::Balanced, |x, p, g| model.eval(x, p, g))?;
        let Some(hit) = frame.pick(data, used, 0..1, true) else { break };
        if hit.gain < 0.25 {
            break;
        }
        model.shift.push(hit.axis);
        used |= 1 << hit.axis;
        p.extend([hit.slope, hit.curve]);
    }
    let k = p.len();
    p.resize(k + 2 * (data.x.cols() + 1), 0.);
    let frame = polish(data, &mut p, Weight::Balanced, |x, p, g| model.eval(x, p, g))?;
    if norm(&frame.err) > 1e-6 {
        return None;
    }
    if let Some(law) = data.replay(model.law(data.x.cols(), &p)) {
        return Some(law);
    }
    let (axis, gain, center) = residual_pole(data, &frame, k)?;
    model.pole = Some(axis);
    let slot = p.len() + 1;
    p.extend([gain, center]);
    let f = polish(data, &mut p, Weight::Root, |x, p, g| model.eval(x, p, g))?;
    if let Some(hit) = f.pick(data, 1 << axis, slot..slot + 1, false)
        && hit.gain > 0.15
    {
        model.tilt = Some(hit.axis);
        p.push(hit.slope);
        polish(data, &mut p, Weight::Root, |x, p, g| model.eval(x, p, g))?;
    }
    let active: Vec<_> = p.iter().enumerate().filter_map(|(j, v)| (v.abs() >= 5e-15).then_some(j)).collect();
    if active.len() < p.len() {
        let mut compact: Vec<_> = active.iter().map(|&j| p[j]).collect();
        let mut fields = vec![0.; p.len()];
        let mut grad = vec![0.; p.len()];
        polish(data, &mut compact, Weight::Root, |x, values, g| {
            for (&j, &v) in active.iter().zip(values) {
                fields[j] = v;
            }
            let z = model.eval(x, &fields, &mut grad);
            for (v, &j) in g.iter_mut().zip(&active) {
                *v = grad[j];
            }
            z
        })?;
        p = fields;
    }
    data.replay(model.law(data.x.cols(), &p))
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(4..=10).contains(&x.cols()) || y.len() < 120 {
        return None;
    }
    let scale = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>());
    if !scale.is_normal() || max_abs(y) < 12. * scale {
        return None;
    }
    let data = Data { x, y, z: y.iter().map(|v| v / scale).collect(), scale };
    let mut strongest = 0.38;
    let mut pick = None;
    let n = y.len() as f64;
    let mut halves: Vec<Vec<f64>> = Vec::new();
    for i in 0..x.cols() {
        let mut t = x.col(i);
        let center = median(&t);
        for h in &mut t {
            *h = (*h - center).signum();
        }
        for (j, u) in halves.iter().enumerate() {
            let score = t.iter().zip(u).zip(y).map(|((v, w), r)| v * w * r.signum()).sum::<f64>() / n;
            if score.abs() > strongest {
                strongest = score.abs();
                pick = Some((i, Some((j, score.signum()))));
            }
        }
        let score = t.iter().zip(y).map(|(v, r)| v * r.signum()).sum::<f64>().abs() / n;
        if score > strongest {
            strongest = score;
            pick = Some((i, None));
        }
        halves.push(t);
    }
    match pick {
        Some((i, Some((j, sign)))) => crossing(&data, [i, j], sign),
        Some((i, None)) => divisors(&data, i),
        None => None,
    }
    .or_else(|| coincident(&data))
}

fn cauchy(x: &Mat, y: &[f64]) -> Option<(usize, usize, [f64; 5])> {
    let n = y.len();
    let mut best = 0.45 * n as f64;
    let mut lead = None;
    for i in 0..x.cols() {
        let t = x.col(i);
        let center = median(&t);
        let score = t.iter().zip(y).map(|(a, b)| (a - center).signum() * b.signum()).sum::<f64>();
        if score.abs() > best {
            best = score.abs();
            lead = Some((i, score.signum()));
        }
    }
    let (axis, orientation) = lead?;
    let mut order: Vec<_> = (0..n).collect();
    order.sort_unstable_by(|&i, &j| x[(i, axis)].total_cmp(&x[(j, axis)]));
    let (mut prefix, mut low, mut cut) = (0., 0., 0.);
    for w in order.windows(2) {
        prefix += orientation * y[w[0]].signum();
        if prefix < low {
            low = prefix;
            cut = 0.5 * (x[(w[0], axis)] + x[(w[1], axis)]);
        }
    }
    let ratio: Vec<_> = x.col_iter(axis).zip(y).map(|(a, b)| b / (a - cut)).collect();
    let center = median(&ratio);
    let width = median(&ratio.iter().map(|t| (t - center).abs()).collect::<Vec<_>>());
    if !width.is_normal() || width > center.abs() {
        return None;
    }
    let angular: Vec<_> = ratio.iter().map(|t| (2. * ((t - center) / width).atan()).sin_cos()).collect();
    let mut best = 0.7 * n as f64;
    let mut pick = None;
    for j in 0..x.cols() {
        let t = x.col(j);
        let scale = norm(&t) / (n as f64).sqrt();
        order.sort_unstable_by(|&k, &l| t[k].total_cmp(&t[l]));
        let (mut corr, mut count) = (0., 0);
        for w in order.windows(2) {
            if t[w[1]] - t[w[0]] > 0.002 * scale {
                continue;
            }
            let ((s, c), (u, v)) = (angular[w[0]], angular[w[1]]);
            corr += s * u + c * v;
            count += 1;
        }
        if count < 10 || corr < 0.45 * count as f64 {
            continue;
        }
        let step = 0.5 / scale;
        let mut bins = vec![[0.; 4]; 1024];
        for (&a, &(s, c)) in t.iter().zip(&angular) {
            let (f, g) = (a * step).sin_cos();
            let (mut u, mut v) = (0., 1.);
            for h in &mut bins {
                (u, v) = (u * g + v * f, v * g - u * f);
                h[0] += c * v;
                h[1] += s * u;
                h[2] += s * v;
                h[3] += c * u;
            }
        }
        for (k, [a, b, c, d]) in bins.into_iter().enumerate() {
            for sign in [1., -1.] {
                let (u, v) = (a + sign * b, c - sign * d);
                let value = u.hypot(v);
                if value > best {
                    best = value;
                    pick = Some((axis, j, [cut, width / center, 0.5 * sign * (k + 1) as f64 * step, 0.5 * v.atan2(u), center]));
                }
            }
        }
    }
    pick
}

pub(super) fn predict(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (d, n) = (x.cols(), y.len());
    if !(2..=6).contains(&d) || n < 140 {
        return None;
    }
    let scale = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>());
    if !scale.is_normal() || max_abs(y) < 8. * scale {
        return None;
    }
    let z: Vec<_> = y.iter().map(|v| v / scale).collect();
    let (axis, clock, [cut, ratio, w, phase, mean]) = cauchy(x, &z)?;
    let mut terms = vec![Vec::<usize>::new()];
    let mut start = 0;
    for _ in 0..3 {
        let end = terms.len();
        for i in start..end {
            for j in terms[i].last().copied().unwrap_or(0)..d {
                let mut t = terms[i].clone();
                t.push(j);
                terms.push(t);
            }
        }
        start = end;
    }
    let nq = start - 1;
    for i in start..terms.len() {
        let mut t = terms[i].clone();
        t.push(axis);
        terms.push(t);
    }
    let np = terms.len();
    let m = np + nq + 4;
    if 2 * m > n {
        return None;
    }
    let jet = Mat::from_fn(n, np, |i, j| terms[j].iter().map(|&k| x[(i, k)]).product());
    let mut jac = Mat::zeros(n, m);
    let mut err = vec![0.; n];
    let mut p = vec![0.; m];
    p[..5].copy_from_slice(&[cut, ratio, w, phase, mean]);
    for _ in 0..8 {
        for (i, &y) in z.iter().enumerate() {
            let v = jet.row(i);
            let a = x[(i, axis)] - p[0];
            let b = x[(i, clock)];
            let (s, c) = (p[2] * b + p[3]).sin_cos();
            let num = dot(&p[4..4 + np], v);
            let den = 1. + dot(&p[4 + np..], &v[1..=nq]);
            let h = c + p[1] * s;
            let t = (y * den - a * num) * s + p[1] * a * num * c;
            let weight = 1. / (1. + y.abs()).sqrt();
            err[i] = weight * (y * den * c - a * num * h);
            let row = jac.row_mut(i);
            row[..4].copy_from_slice(&[-num * h, a * num * s, t * b, t]);
            for (g, f) in row[4..4 + np].iter_mut().zip(v) {
                *g = a * h * f;
            }
            for (g, f) in row[4 + np..].iter_mut().zip(&v[1..]) {
                *g = -y * c * f;
            }
            for g in row {
                *g *= weight;
            }
        }
        for (v, s) in p.iter_mut().zip(solve(&mut jac, &err)?) {
            *v += s;
        }
    }
    if jet.row_iter().any(|r| 1. + dot(&p[4 + np..], &r[1..=nq]) < 0.25) {
        return None;
    }
    let poly = |c: &[f64], start| Expr::sum(c.iter().zip(&terms[start..]).map(|(&v, t)| num(v) * Expr::product(t.iter().copied().map(Expr::sym))));
    let angle = num(p[2]) * Expr::sym(clock) + num(p[3]);
    let gain = poly(&p[4..4 + np], 0) / (Expr::one() + poly(&p[4 + np..], 1));
    let law = num(scale) * (Expr::sym(axis) - num(p[0])) * gain * (Expr::one() + num(p[1]) * angle.tan());
    let pred = evaluate(&law, &Columns::new(x))?;
    (fvu(&pred, y)? < 1e-8).then_some(law)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(n: usize, d: usize, mut s: u64, width: f64, f: impl Fn(&[f64]) -> f64) -> (Mat, Vec<f64>) {
        let x = Mat::from_fn(n, d, |_, _| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            width * ((s >> 11) as f64 / (1_u64 << 52) as f64 - 1.)
        });
        let y = x.row_iter().map(&f).collect::<Vec<_>>();
        (x, y)
    }

    fn transfer(d: usize, f: impl Fn(&[f64]) -> f64) {
        let (x, mut y) = sample(401, d, 21, 2., &f);
        let law = propose(&x, &y).expect("no sheet found");
        let (fresh, z) = sample(101, d, 39, 2.4, &f);
        for (u, v) in Columns::new(&fresh).eval(&law).iter().zip(z) {
            assert!((u - v).abs() <= 1e-9 * (1. + v.abs()), "{law}");
        }
        y[12] += 0.01 * median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>());
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn weak_transverse_pole_motion() {
        transfer(6, |v| {
            let a = v[4] + 0.62 + 0.000024 * v[2] / (1. - 0.045 * v[2]);
            let b = v[0] - 1.56;
            let h = 1. + 0.19 / a - 0.09 / b + 0.13 / (a * b);
            (0.22 + 1.3 * v[1] + 0.015 * v[5]) * h + 0.0000014 * v[3]
        });
    }

    #[test]
    fn secondary_poles_on_disjoint_axes() {
        transfer(7, |v| {
            let (a, b) = (v[2] - 0.48, v[5] + 1.67);
            let (u, w) = (v[4] + 0.2, v[0] - 0.31);
            let h = 1. - 0.28 / a + 0.18 / (a * b);
            let t = 0.1 + v[3] + (0.018 - 0.024 * v[3]) * v[1] + (0.00018 - 0.00032 * v[3]) / (u * w);
            h * t * (1. + 0.000003 * v[6] * v[6])
        });
    }

    #[test]
    fn quartic_gain_with_independent_clock() {
        transfer(6, |x| {
            let (a, b, t) = (x[3], x[0], x[5]);
            let h = 1.1 + 0.29 * b + 0.053 * b * b + (0.005 - 0.001 * b) * t * t - 0.0013 * t + 0.0018 * (4.4 * x[2] - 0.7).cos();
            -(a + 0.15) * (b - 0.19 + 0.007 * x[1]) * h.powi(4)
        });
    }

    #[test]
    fn transverse_residue_below_the_folded_gain() {
        transfer(6, |x| {
            let u = x[0] + 0.18 - 0.0024 * x[5] * x[5];
            let gain = 0.15 + 1.24 * (10.3 * x[4] + 0.53).cos();
            let hidden = 4e-11 / (x[1] - 1.71 + 0.0007 * x[2]);
            1e8 * (gain * (u.powi(4) + hidden + 2e-8 * x[3]) - 6e-9 * x[2])
        });
    }

    #[test]
    fn independent_harmonics_in_a_mixed_jet() {
        transfer(6, |x| {
            let (a, b, t) = (x[1], x[3], 0.19 * x[0]);
            let h = 0.9 + 0.29 * b + 0.032 * b * b + (0.074 + 0.021 * b) * t.cos() + 0.008 * (2. * t - 0.1).cos() + 0.0012 * (5.2 * x[2]).sin();
            (a - 0.08) * (b + 0.17 + 0.008 * x[4]) * h.powi(4)
        });
    }

    #[test]
    fn projected_tangent_predicts_a_smooth_nonpolynomial_gain() {
        let f = |v: &[f64]| {
            let gain = (0.17 * v[0]).exp() / (1. + 0.04 * v[2] * v[3]);
            (v[2] + 0.16) * gain * (1. - 0.34 * (82.4 * v[1] + 0.7).tan())
        };
        let (x, y) = sample(337, 4, 91, 1.5, f);
        let law = predict(&x, &y).unwrap();
        let (fresh, z) = sample(146, 4, 61, 1.6, f);
        let actual = Columns::new(&fresh).eval(&law);
        assert!(fvu(&actual, &z).unwrap() < 5e-8);
    }
}
