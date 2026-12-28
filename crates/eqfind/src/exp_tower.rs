use eqfind_core::check::{fvu, predict};
use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::{axpy, dot, lstsq_gelsy, max_abs, norm};
use eqfind_core::{Columns, Expr, Mat, Num};

fn number(x: f64) -> Expr {
    if let Some(q) = limit_denominator(x, 10000)
        && !q.is_zero()
        && (q.to_f64() - x).abs() <= 2e-11 * x.abs()
    {
        return Expr::num(Num::Rat(q));
    }
    Expr::float(x)
}

struct Observations<'a> {
    cols: Columns,
    y: &'a [f64],
}

impl Observations<'_> {
    fn accepts(&self, law: &Expr) -> bool {
        let Some(p) = predict(law, &self.cols) else { return false };
        p.iter().zip(self.y).all(|(p, t)| (p - t).abs() <= 3e-11 * t.abs()) && fvu(&p, self.y).is_some_and(|e| e <= 1e-22)
    }
}

struct Letter {
    name: Expr,
    v: Vec<f64>,
}

impl Letter {
    fn product(&self, other: &Self) -> Self {
        Self { name: &self.name * &other.name, v: self.v.iter().zip(&other.v).map(|(a, b)| a * b).collect() }
    }
}

fn basic(x: &Mat) -> Vec<Letter> {
    let mut out = vec![Letter { name: Expr::one(), v: vec![1.; x.rows()] }];
    out.extend(x.columns().into_iter().enumerate().map(|(j, v)| Letter { name: Expr::sym(j), v }));
    out
}

fn roots(axes: &[Letter]) -> Vec<Letter> {
    axes.iter()
        .skip(1)
        .map(|a| {
            let x = if a.v.iter().any(|t| *t < 0.) { a.name.abs() } else { a.name.clone() };
            Letter { name: x.sqrt(), v: a.v.iter().map(|t| t.abs().sqrt()).collect() }
        })
        .collect()
}

fn waves(axes: &[Letter], squares: bool) -> Vec<Letter> {
    let mut out = Vec::new();
    for a in axes.iter().skip(1) {
        for k in 1..=if squares { 2 } else { 1 } {
            let (s, c) = a.v.iter().map(|t| t.powi(k).sin_cos()).unzip();
            let arg = a.name.powi(k.into());
            out.push(Letter { name: arg.sin(), v: s });
            out.push(Letter { name: arg.cos(), v: c });
        }
    }
    out
}

fn quadratics(axes: &[Letter]) -> Vec<Letter> {
    (1..axes.len()).flat_map(|i| (1..=i).map(move |j| axes[i].product(&axes[j]))).collect()
}

fn trend(axes: &[Letter], other: &[Letter], y: &[f64]) -> Option<Expr> {
    let mut rows: Vec<_> = (0..y.len()).filter(|&i| y[i] != 0.).collect();
    if rows.len() < 12 {
        return None;
    }
    rows.sort_unstable_by(|&i, &j| y[i].abs().total_cmp(&y[j].abs()));
    let mut best = 6;
    let mut found = None;
    for a in axes {
        for b in axes.iter().skip(1).chain(other) {
            if std::ptr::eq(a, b) {
                continue;
            }
            for &i in rows.iter().take(36).step_by(4) {
                let ai = a.v[i];
                let bi = b.v[i];
                if ai == 0. {
                    continue;
                }
                let mut bins = [0u64; 64];
                for &j in rows.iter().take(40) {
                    let ratio = a.v[j] / ai;
                    let v = (y[j] - y[i] * ratio) / (b.v[j] - bi * ratio);
                    if !v.is_finite() {
                        continue;
                    }
                    let key = (v.to_bits() >> 28) + 1;
                    let bucket = &mut bins[(key.wrapping_mul(0x9e3779b97f4a7c15) >> 58) as usize];
                    if *bucket != key {
                        *bucket = key;
                        continue;
                    }
                    let u = (y[i] - v * bi) / ai;
                    if !u.is_finite() {
                        continue;
                    }
                    let count = rows.iter().filter(|&&k| (u * a.v[k] + v * b.v[k] - y[k]).abs() <= 8e-13 * y[k].abs()).count();
                    if count > best {
                        best = count;
                        found = Some(number(u) * &a.name + number(v) * &b.name);
                    }
                    if count >= 6 {
                        break;
                    }
                }
            }
        }
    }
    found
}

fn solve(cols: &[&[f64]], y: &[f64]) -> Option<Vec<f64>> {
    let scales: Vec<_> = cols.iter().map(|v| max_abs(v)).collect();
    if scales.iter().any(|s| !s.is_finite() || *s == 0.) {
        return None;
    }
    let a = Mat::from_fn(y.len(), cols.len(), |i, j| cols[j][i] / scales[j]);
    if !a.is_finite() {
        return None;
    }
    let mut c = lstsq_gelsy(&a, y, Some(1e-12)).ok()?.x;
    for (v, s) in c.iter_mut().zip(scales) {
        *v /= s;
    }
    c.iter().all(|v| v.is_finite()).then_some(c)
}

fn sparse(cols: &[&[f64]], y: &[f64]) -> Option<Vec<(usize, f64)>> {
    let c = solve(cols, y)?;
    let size = max_abs(y);
    let ids: Vec<_> = c.iter().enumerate().filter(|&(j, a)| a.abs() * max_abs(cols[j]) > 1e-10 * size).map(|(j, _)| j).collect();
    if ids.is_empty() || ids.len() > 14 {
        return None;
    }
    let active: Vec<_> = ids.iter().map(|&j| cols[j]).collect();
    let mut coeff = solve(&active, y)?;
    let mut r = y.to_vec();
    for (&a, &v) in coeff.iter().zip(&active) {
        axpy(-a, v, &mut r);
    }
    if max_abs(&r) > 2e-10 * size {
        return None;
    }
    for (a, step) in coeff.iter_mut().zip(solve(&active, &r)?) {
        *a += step;
    }
    Some(ids.into_iter().zip(coeff).collect())
}

fn reject(v: &mut [f64], basis: &[Vec<f64>]) {
    for q in basis {
        axpy(-dot(v, q), q, v);
    }
}

fn orthogonal(mut v: Vec<f64>, basis: &[Vec<f64>]) -> Option<Vec<f64>> {
    let scale = max_abs(&v);
    if !(scale > 0. && scale.is_finite()) {
        return None;
    }
    for t in &mut v {
        *t /= scale;
    }
    reject(&mut v, basis);
    reject(&mut v, basis);
    let length = norm(&v);
    if !(length > 1e-11) {
        return None;
    }
    for t in &mut v {
        *t /= length;
    }
    Some(v)
}

fn contrasts(mut space: Vec<Vec<f64>>, n: usize, k: usize) -> Option<Vec<Vec<f64>>> {
    let p = space.len();
    if p + k > n {
        return None;
    }
    for j in 1..=n {
        let a = std::f64::consts::PI * j as f64 / n as f64;
        let v = (0..n).map(|i| (a * (i as f64 + 0.5)).cos()).collect();
        if let Some(q) = orthogonal(v, &space) {
            space.push(q);
        }
        if space.len() == p + k {
            return Some(space.split_off(p));
        }
    }
    None
}

struct Field {
    shift: f64,
    terms: Vec<(f64, Expr)>,
    carrier: Expr,
    reversed: bool,
}

impl Field {
    fn new(shift: f64, terms: Vec<(f64, Expr)>) -> Self {
        Self { shift, terms, carrier: Expr::one(), reversed: false }
    }

    fn argument(&self, scale: f64) -> Expr {
        Expr::sum(self.terms.iter().map(|(a, e)| number(a / scale) * e))
    }

    fn exponential(&self, sign: f64) -> Expr {
        let carrier = &self.carrier;
        let flip = (sign < 0.) ^ self.reversed;
        let arg = self.argument(1.);
        let term = if self.shift.abs() < 20. { number(self.shift.exp()) * carrier * arg.exp() } else { carrier * (number(self.shift) + arg).exp() };
        if flip { -term } else { term }
    }
}

fn decode(fixed: &[Letter], d: usize, extra: &[Letter], z: &[f64]) -> Option<Field> {
    let all: Vec<_> = fixed.iter().chain(extra).map(|a| a.v.as_slice()).collect();
    let mut field = Field::new(0., Vec::new());
    for (j, c) in sparse(&all, z)? {
        if j == 0 {
            field.shift = c;
        } else if (d + 1..fixed.len()).contains(&j) {
            if (c - c.round()).abs() > 1e-9 || c.abs() > 12. {
                return None;
            }
            let p = c.round() as i64;
            let axis = &fixed[j - d];
            field.carrier = field.carrier * axis.name.powi(p);
            field.reversed ^= p % 2 != 0 && axis.v[0] < 0.;
        } else {
            let a = if j < fixed.len() { &fixed[j] } else { &extra[j - fixed.len()] };
            field.terms.push((c, a.name.clone()));
        }
    }
    (!field.terms.is_empty()).then_some(field)
}

fn product(axes: &[Letter], roots: &[Letter], waves: &[Letter], fixed: &[Letter], z: &[f64]) -> Option<Field> {
    let n = z.len().min(24);
    if n < axes.len() + 4 || axes.iter().any(|a| a.v[..n].contains(&0.)) {
        return None;
    }
    let mut logs = vec![vec![1.; n]];
    logs.extend(axes[1..].iter().map(|a| a.v[..n].iter().map(|v| v.abs().ln()).collect()));
    let mut basis = Vec::new();
    for v in &logs {
        basis.push(orthogonal(v.clone(), &basis)?);
    }
    let mut signal = vec![0.; n];
    let mut slope = vec![0.; n];
    let mut error = vec![0.; n];
    for wave in waves {
        if wave.v[..n].contains(&0.) {
            continue;
        }
        let mut c = 0.;
        let mut bound = f64::INFINITY;
        for _ in 0..8 {
            if z[..n].contains(&c) {
                break;
            }
            for i in 0..n {
                let r = z[i] - c;
                signal[i] = r.abs().ln() - wave.v[i].abs().ln();
                slope[i] = r.recip();
            }
            error.copy_from_slice(&signal);
            reject(&mut error, &basis);
            let loss = norm(&error);
            if !(loss < bound) {
                break;
            }
            if loss < 1e-8 {
                let Some(coeff) = solve(&logs.iter().map(Vec::as_slice).collect::<Vec<_>>(), &signal) else { break };
                if coeff[1..].iter().any(|a| a.abs() > 12. || (2. * a - (2. * a).round()).abs() > 1e-6) {
                    break;
                }
                let mut h = Letter { name: wave.name.clone(), v: wave.v.clone() };
                for (j, a) in coeff.iter().enumerate().skip(1) {
                    let p = (2. * a).round() as i32;
                    for (t, k) in [(&axes[j], p / 2), (&roots[j - 1], p % 2)] {
                        if k == 0 {
                            continue;
                        }
                        h.name = h.name * t.name.powi(k.into());
                        for (v, x) in h.v.iter_mut().zip(&t.v) {
                            *v *= x.powi(k);
                        }
                    }
                }
                if let Some(f) = decode(fixed, axes.len() - 1, &[h], z) {
                    return Some(f);
                }
                break;
            }
            reject(&mut slope, &basis);
            c += dot(&error, &slope) / dot(&slope, &slope);
            bound = 0.6 * loss;
        }
    }
    None
}

struct Line {
    trace: [f64; 4],
    along: f64,
    gate: usize,
    power: usize,
    next: usize,
}

fn pairs(axes: &[Letter], roots: &[Letter], waves: &[Letter], fixed: &[Letter], z: &[f64]) -> Option<Field> {
    let d = axes.len() - 1;
    let n = z.len().min(36);
    let mut space = Vec::new();
    for a in fixed {
        if let Some(q) = orthogonal(a.v[..n].to_vec(), &space) {
            space.push(q);
        }
    }
    let reading = orthogonal(z[..n].to_vec(), &space)?;
    space.push(reading.clone());
    let tests = contrasts(space, n, 4)?;
    let mut poly = quadratics(axes);
    for (j, a) in axes.iter().enumerate().skip(1) {
        for b in &axes[1..=j] {
            for r in roots {
                poly.push(a.product(b).product(r));
            }
        }
        for k in 3..=7 {
            poly.push(Letter { name: a.name.powi(k), v: a.v.iter().map(|t| t.powi(k as i32)).collect() });
        }
    }
    for (j, a) in roots.iter().enumerate() {
        for b in axes.iter().skip(1).chain(&roots[..j]) {
            poly.push(a.product(b));
        }
    }
    let powers: Vec<_> = axes.iter().chain(roots).chain(&poly).collect();
    let mut heads = vec![usize::MAX; (waves.len() * powers.len()).next_power_of_two()];
    let mask = heads.len() - 1;
    let mut lines: Vec<Line> = Vec::with_capacity(waves.len() * powers.len());
    let mut values = vec![0.; n];
    let mut refinements = 0;
    for (g, gate) in waves.iter().enumerate() {
        for (h, power) in powers.iter().enumerate() {
            for ((v, a), b) in values.iter_mut().zip(&gate.v).zip(&power.v) {
                *v = a * b;
            }
            let mut trace: [f64; 4] = std::array::from_fn(|i| dot(&values, &tests[i]));
            let along = dot(&values, &reading);
            let peak = max_abs(&trace);
            if !peak.is_finite() || !along.is_finite() {
                continue;
            }
            if peak <= 1e-8 * along.abs() {
                if along.abs() > 1e-9 * max_abs(&values) {
                    if refinements >= 16 {
                        return None;
                    }
                    refinements += 1;
                    if let Some(f) = decode(fixed, d, &[gate.product(power)], z) {
                        return Some(f);
                    }
                }
                continue;
            }
            let Some(pivot) = trace.iter().position(|a| a.abs() == peak) else { continue };
            let unit = trace[pivot];
            for t in &mut trace {
                *t /= unit;
            }
            let along = along / unit;
            let key = (trace[(pivot + 1) % 4] * 1e6).round() as i64;
            let idx = |key: i64| ((key as usize).wrapping_mul(0x9e3779b97f4a7c15) >> mask.leading_zeros()) & mask;
            for k in key - 1..=key + 1 {
                let mut index = heads[idx(k)];
                for _ in 0..12 {
                    let Some(other) = lines.get(index) else { break };
                    if (other.along - along).abs() > 1e-9 && trace.iter().zip(other.trace).all(|(a, b)| (a - b).abs() < 1e-7) {
                        if refinements >= 16 {
                            return None;
                        }
                        refinements += 1;
                        if let Some(f) = decode(fixed, d, &[gate.product(power), waves[other.gate].product(powers[other.power])], z) {
                            return Some(f);
                        }
                    }
                    index = other.next;
                }
            }
            let head = &mut heads[idx(key)];
            lines.push(Line { trace, along, gate: g, power: h, next: *head });
            *head = lines.len() - 1;
        }
    }
    None
}

fn polynomial(axes: &[Letter], roots: &[Letter], waves: &[Letter], z: &[f64]) -> Option<Field> {
    const K: usize = 6;
    let n = z.len();
    let mut extra = Vec::new();
    for k in 2..=7 {
        for a in &axes[1..] {
            extra.push(Letter { name: a.name.powi(k), v: a.v.iter().map(|t| t.powi(k as i32)).collect() });
        }
        if k == 2 && n > 50 {
            for (j, a) in axes.iter().enumerate().skip(1) {
                for b in &axes[1..j] {
                    extra.push(a.product(b));
                }
            }
        }
    }
    let mut space = Vec::new();
    let mut inside = Vec::new();
    let mut outside = Vec::new();
    for h in axes.iter().chain(&extra) {
        if space.len() + K >= n {
            outside.push(h);
        } else if let Some(q) = orthogonal(h.v.clone(), &space) {
            space.push(q);
            inside.push(h);
        }
    }
    let tests = contrasts(space, n, K)?;
    let sketch = |v: &[f64]| -> [f64; K] { std::array::from_fn(|i| dot(&tests[i], v)) };
    let tails: Vec<_> = outside.iter().map(|a| sketch(&a.v)).collect();
    let mut inv = vec![0.; n];
    let mut ratio = vec![0.; n];
    for a in axes {
        for r in std::iter::once(&axes[0]).chain(roots) {
            let mut divisor = Vec::with_capacity(n);
            divisor.extend(a.v.iter().zip(&r.v).map(|(x, y)| (x * y).recip()));
            for w in waves {
                for i in 0..n {
                    inv[i] = divisor[i] / w.v[i];
                    ratio[i] = inv[i] * z[i];
                }
                let b = sketch(&inv);
                let mut t = sketch(&ratio);
                let bb = dot(&b, &b);
                let size = dot(&t, &t);
                if !size.is_finite() {
                    continue;
                }
                if bb > 0. {
                    axpy(-dot(&b, &t) / bb, &b, &mut t);
                }
                let loss = dot(&t, &t);
                let tail = if loss <= 1e-14 * size || loss <= 1e-19 * dot(&ratio, &ratio) {
                    None
                } else {
                    let Some(k) = tails.iter().position(|v| {
                        let len = dot(v, v) - if bb > 0. { dot(v, &b).powi(2) / bb } else { 0. };
                        len > 0. && dot(v, &t).powi(2) > (1. - 1e-12) * loss * len
                    }) else {
                        continue;
                    };
                    Some(outside[k])
                };
                let gate = a.product(r).product(w);
                let mut cols = vec![axes[0].v.as_slice()];
                let terms: Vec<_> = inside.iter().copied().chain(tail).map(|h| gate.product(h)).collect();
                cols.extend(terms.iter().map(|h| h.v.as_slice()));
                let Some(c) = sparse(&cols, z) else { continue };
                let mut parts = Vec::new();
                let mut shift = 0.;
                for (j, v) in c {
                    if j == 0 {
                        shift = v;
                    } else {
                        parts.push(number(v) * &inside.get(j - 1).copied().or(tail)?.name);
                    }
                }
                if !parts.is_empty() {
                    return Some(Field::new(shift, vec![(1., gate.name * Expr::sum(parts))]));
                }
            }
        }
    }
    None
}

struct Radical<'a> {
    axes: &'a [Letter],
    gate: &'a Letter,
    inner: &'a [Letter],
    tests: Vec<Vec<f64>>,
}

impl Radical<'_> {
    fn project(&self, v: &[f64]) -> Vec<f64> {
        self.tests.iter().map(|q| dot(q, v)).collect()
    }

    fn recover(&self, z: &[f64], w: usize, intercept: f64, rate: f64) -> Option<Field> {
        let axis = &self.axes[w];
        let mut sign = 0.;
        let mut h = Vec::with_capacity(z.len());
        for (i, &v) in z.iter().enumerate() {
            let t = v - intercept - rate * axis.v[i];
            if sign * t * self.gate.v[i] < 0. || !t.is_finite() {
                return None;
            }
            if t != 0. {
                sign = t.signum() * self.gate.v[i].signum();
            }
            h.push(t * t);
        }
        let block = self.block();
        let cols: Vec<_> = block.iter().map(Vec::as_slice).collect();
        let parts = sparse(&cols, &h)?;
        let inner = Expr::sum(parts.iter().map(|&(i, c)| number(c) * &self.inner[i].name));
        let mut terms = vec![(sign, &self.gate.name * inner.sqrt())];
        if rate.abs() * max_abs(&axis.v) > 1e-10 * max_abs(z) {
            terms.push((rate, axis.name.clone()));
        }
        Some(Field::new(intercept, terms))
    }

    fn block(&self) -> Vec<Vec<f64>> {
        self.inner.iter().map(|a| a.v.iter().zip(&self.gate.v).map(|(x, g)| x * g * g).collect()).collect()
    }

    fn release(&self, z: &[f64], trial: &Trial, span: &[Vec<f64>]) -> Option<Field> {
        let [a, b] = trial.ratio;
        let axis = &self.axes[trial.w].v;
        let n = z.len();
        let mut v = vec![0.; n];
        let mut d = vec![0.; n];
        let mut residual = vec![0.; n];
        let mut jac = vec![vec![0.; n]; 4];
        let mut add = [0; 2];
        let mut params = [trial.intercept, trial.rate, 0., 0.];
        let mut center = params;
        let mut bound = f64::INFINITY;
        for iter in 0..20 {
            for i in 0..n {
                let top = self.axes[a].v[i] + params[2] * self.axes[add[0]].v[i];
                let bottom = self.axes[b].v[i] + params[3] * self.axes[add[1]].v[i];
                if top == 0. || bottom == 0. {
                    return None;
                }
                v[i] = z[i] - top.abs().ln() + bottom.abs().ln();
                d[i] = v[i] - params[0] - params[1] * axis[i];
                residual[i] = d[i] * d[i];
            }
            let scale = norm(&residual);
            reject(&mut residual, span);
            let loss = norm(&residual);
            if !(loss < 0.2 * scale) {
                return None;
            }
            if loss <= 5e-14 * scale {
                let mut field = self.recover(&v, trial.w, params[0], params[1])?;
                for side in 0..2 {
                    let lead = &self.axes[trial.ratio[side]];
                    let tail = &self.axes[add[side]];
                    let t = params[side + 2];
                    let e = if t.abs() * max_abs(&tail.v) > 1e-10 * max_abs(&lead.v) { &lead.name + number(t) * &tail.name } else { lead.name.clone() };
                    field.reversed ^= lead.v[0] + t * tail.v[0] < 0.;
                    field.carrier = if side == 0 { field.carrier * e } else { field.carrier / e };
                }
                return Some(field);
            }
            if loss >= bound {
                for j in 0..4 {
                    params[j] = 0.5 * (center[j] + params[j]);
                }
                continue;
            }
            if loss > 0.99999 * bound {
                return None;
            }
            center = params;
            bound = loss;
            for (j, a) in [&self.axes[0].v, axis].iter().enumerate() {
                for i in 0..n {
                    jac[j][i] = 2. * d[i] * a[i];
                }
                reject(&mut jac[j], span);
            }
            if iter == 0 {
                let mut fixed = Vec::new();
                for column in &jac[..2] {
                    fixed.push(orthogonal(column.clone(), &fixed)?);
                }
                let mut r = residual.clone();
                reject(&mut r, &fixed);
                let mut column = vec![0.; n];
                for side in 0..2 {
                    let id = trial.ratio[side];
                    let mut best = 0.;
                    for (j, x) in self.axes.iter().enumerate() {
                        if id == j {
                            continue;
                        }
                        for i in 0..n {
                            column[i] = d[i] * x.v[i] / self.axes[id].v[i];
                        }
                        reject(&mut column, span);
                        reject(&mut column, &fixed);
                        let score = dot(&r, &column).powi(2) / dot(&column, &column);
                        if score > best {
                            best = score;
                            add[side] = j;
                        }
                    }
                }
            }
            for side in 0..2 {
                let lead = &self.axes[trial.ratio[side]].v;
                let extra = &self.axes[add[side]].v;
                let t = params[side + 2];
                for i in 0..n {
                    jac[side + 2][i] = if side == 0 { 2. } else { -2. } * d[i] * extra[i] / (lead[i] + t * extra[i]);
                }
                reject(&mut jac[side + 2], span);
            }
            let step = solve(&[&jac[0], &jac[1], &jac[2], &jac[3]], &residual)?;
            for (a, delta) in params.iter_mut().zip(step) {
                *a += delta;
            }
        }
        None
    }
}

struct Trial {
    ratio: [usize; 2],
    w: usize,
    intercept: f64,
    rate: f64,
    defect: f64,
}

fn radical(axes: &[Letter], z: &[f64]) -> Option<Field> {
    let d = axes.len() - 1;
    if z.len() < 5 * d + 10 {
        return None;
    }
    let mut inner: Vec<_> = axes.iter().map(|a| Letter { name: a.name.clone(), v: a.v.clone() }).collect();
    inner.extend(waves(axes, false));
    let logs: Vec<_> = axes.iter().map(|a| a.v.iter().map(|x| if *x == 0. { f64::NAN } else { x.abs().ln() }).collect::<Vec<_>>()).collect();
    let mut fixed = Vec::new();
    for a in axes {
        if let Some(q) = orthogonal(a.v.clone(), &fixed) {
            fixed.push(q);
        }
    }
    for a in &axes[1..] {
        if let Some(q) = orthogonal(a.v.iter().map(|x| x * x).collect(), &fixed) {
            fixed.push(q);
        }
    }
    let mut v = vec![0.; z.len()];
    let mut square = vec![0.; z.len()];
    let mut slope = vec![0.; z.len()];
    for gate in &axes[1..] {
        if gate.v.contains(&0.) {
            continue;
        }
        let mut basis = fixed.clone();
        for a in &inner[1..] {
            let t = gate.v.iter().zip(&a.v).map(|(x, y)| x * x * y).collect();
            if let Some(q) = orthogonal(t, &basis) {
                basis.push(q);
            }
        }
        let r = Radical { axes, gate, inner: &inner, tests: contrasts(basis, z.len(), 8)? };
        let mut near: Vec<Trial> = Vec::new();
        for a in 0..=d {
            for b in 0..=d {
                if a == b && a != 0 {
                    continue;
                }
                for i in 0..z.len() {
                    v[i] = z[i] - logs[a][i] + logs[b][i];
                    square[i] = v[i] * v[i];
                }
                let mut target = r.project(&square);
                let level = r.project(&v);
                let ll = dot(&level, &level);
                if !(ll > 0.) {
                    continue;
                }
                let c = dot(&level, &target) / ll;
                let size = norm(&target);
                axpy(-c, &level, &mut target);
                for j in 1..=d {
                    for i in 0..z.len() {
                        slope[i] = v[i] * axes[j].v[i];
                    }
                    let mut t = r.project(&slope);
                    let k = dot(&t, &level) / ll;
                    axpy(-k, &level, &mut t);
                    let rate = dot(&target, &t) / dot(&t, &t);
                    if !rate.is_finite() {
                        continue;
                    }
                    let defect = target.iter().zip(&t).map(|(x, y)| (x - rate * y).powi(2)).sum::<f64>() / (size * size);
                    let intercept = 0.5 * (c - rate * k);
                    if defect > 1e-15 {
                        if defect < 0.012 {
                            let k = near.partition_point(|u| u.defect < defect);
                            if k < 3 {
                                near.insert(k, Trial { ratio: [a, b], w: j, intercept, rate: 0.5 * rate, defect });
                                near.truncate(3);
                            }
                        }
                        continue;
                    }
                    if let Some(mut f) = r.recover(&v, j, intercept, 0.5 * rate) {
                        f.carrier = &axes[a].name / &axes[b].name;
                        f.reversed = (axes[a].v[0] < 0.) ^ (axes[b].v[0] < 0.);
                        return Some(f);
                    }
                }
            }
        }
        if !near.is_empty() {
            let mut span = Vec::new();
            for t in r.block() {
                if let Some(q) = orthogonal(t, &span) {
                    span.push(q);
                }
            }
            for trial in near {
                if let Some(f) = r.release(z, &trial, &span) {
                    return Some(f);
                }
            }
        }
    }
    None
}

fn infer(axes: &[Letter], z: &[f64], carrier: bool) -> Option<Field> {
    let d = axes.len() - 1;
    let mut fixed = Vec::new();
    let len = if z.len() >= d + 6 { axes.len() } else { 1 };
    fixed.extend(axes[..len].iter().map(|a| Letter { name: a.name.clone(), v: a.v.clone() }));
    if carrier && z.len() >= 2 * d + 9 && axes.iter().all(|a| !a.v.contains(&0.)) {
        for a in &axes[1..] {
            fixed.push(Letter { name: a.name.abs().log(), v: a.v.iter().map(|v| v.abs().ln()).collect() });
        }
    }
    if let Some(f) = decode(&fixed, d, &[], z) {
        return Some(f);
    }
    let roots = roots(axes);
    let mut waves = waves(axes, true);
    waves.insert(0, Letter { name: Expr::one(), v: vec![1.; z.len()] });
    if let Some(f) = product(axes, &roots, &waves, &fixed, z) {
        return Some(f);
    }
    if let Some(f) = pairs(axes, &roots, &waves, &fixed, z) {
        return Some(f);
    }
    if carrier {
        if let Some(f) = polynomial(axes, &roots, &waves, z) {
            return Some(f);
        }
        return radical(axes, z);
    }
    None
}

struct Difference {
    y: Vec<f64>,
    q: Vec<f64>,
    basis: Vec<Vec<f64>>,
}

impl Difference {
    fn evaluate(&self, b: f64, values: &mut [f64], slopes: &mut [f64]) -> (f64, f64) {
        let peak = self.y.iter().chain(&self.q).map(|x| x / b).fold(f64::NEG_INFINITY, f64::max);
        for i in 0..values.len() {
            let (y, q) = (self.y[i] / b - peak, self.q[i] / b - peak);
            let delta = (self.y[i] - self.q[i]) / b;
            values[i] = if delta > 0. { -y.exp() * (-delta).exp_m1() } else { q.exp() * delta.exp_m1() };
            slopes[i] = if delta > 0. { -y * values[i] - delta * q.exp() } else { -q * values[i] - delta * y.exp() };
        }
        let size = norm(values);
        reject(values, &self.basis);
        reject(slopes, &self.basis);
        (norm(values) / size, -dot(values, slopes) / dot(slopes, slopes))
    }

    fn temperature(&self) -> Option<f64> {
        let mut values = vec![0.; self.y.len()];
        let mut slopes = values.clone();
        let mut loss = 0.55;
        let mut best = 0.;
        for k in -10..=12 {
            let b = 2f64.powf(k as f64 * 0.5);
            let (err, _) = self.evaluate(b, &mut values, &mut slopes);
            if err < loss {
                best = b;
                loss = err;
            }
        }
        if best == 0. {
            return None;
        }
        for _ in 0..14 {
            let (err, step) = self.evaluate(best, &mut values, &mut slopes);
            if err < 2e-13 {
                break;
            }
            if !step.is_finite() || err > loss * 1.1 {
                return None;
            }
            best *= step.clamp(-0.4, 0.4).exp();
            loss = err;
        }
        (self.evaluate(best, &mut values, &mut slopes).0 < 1e-9).then_some(best)
    }
}

fn nested(x: &Mat, obs: &Observations<'_>, sign: f64) -> Option<Expr> {
    let mut order: Vec<_> = (0..x.rows()).collect();
    order.sort_unstable_by(|&a, &b| (sign * obs.y[b]).total_cmp(&(sign * obs.y[a])));
    let n = 12.max(x.cols() + 6);
    if sign * (obs.y[order[n]] - obs.y[order[x.rows() - 1]]) < 7. {
        return None;
    }
    let top = &order[..n];
    let y: Vec<_> = top.iter().map(|&i| sign * obs.y[i]).collect();
    let field = infer(&basic(&x.select_rows(top)), &y, false)?;
    let q = predict(&field.argument(1.), &obs.cols)?;
    let mut rows = Vec::new();
    let mut diff = Difference { y: Vec::new(), q: Vec::new(), basis: Vec::new() };
    for (i, &t) in q.iter().enumerate() {
        let y = sign * obs.y[i] - field.shift;
        if (y - t).abs() > 2e-4 * (1. + t.abs()) {
            rows.push(i);
            diff.y.push(y);
            diff.q.push(t);
        }
    }
    if rows.len() < x.cols() + 8 {
        return None;
    }
    let mut letters = basic(&x.select_rows(&rows));
    let mut extra = roots(&letters);
    extra.extend(quadratics(&letters));
    extra.extend(waves(&letters, false));
    letters.extend(extra);
    let mut active = Vec::new();
    for a in &letters {
        if diff.basis.len() + 9 > rows.len() {
            break;
        }
        if let Some(v) = orthogonal(a.v.clone(), &diff.basis) {
            active.push(a);
            diff.basis.push(v);
        }
    }
    let b = diff.temperature()?;
    let f: Vec<_> = diff
        .y
        .iter()
        .zip(&diff.q)
        .map(|(y, q)| if y >= q { -(y / b).exp() * ((q - y) / b).exp_m1() } else { (q / b).exp() * ((y - q) / b).exp_m1() })
        .collect();
    if !f.iter().all(|t| t.is_finite()) {
        return None;
    }
    let parts = sparse(&active.iter().map(|a| a.v.as_slice()).collect::<Vec<_>>(), &f)?;
    let inner = Expr::sum(parts.into_iter().map(|(j, c)| number(c) * &active[j].name)) + field.argument(b).exp();
    let law = number(sign * field.shift) + number(sign * b) * inner.log();
    obs.accepts(&law).then_some(law)
}

#[derive(Clone, Copy)]
enum Chart {
    Direct,
    Reciprocal,
    Square,
    Log,
    Exp,
}

impl Chart {
    fn read(self, y: &[f64]) -> Option<std::borrow::Cow<'_, [f64]>> {
        if matches!(self, Self::Direct) {
            return Some(y.into());
        }
        y.iter()
            .map(|&t| {
                let v = match self {
                    Self::Direct => t,
                    Self::Reciprocal if t != 0. => t.recip(),
                    Self::Square => t * t,
                    Self::Log if t > 0. => t.ln(),
                    Self::Exp => t.exp(),
                    _ => return None,
                };
                v.is_finite().then_some(v)
            })
            .collect::<Option<Vec<_>>>()
            .map(Into::into)
    }

    fn restore(self, e: Expr) -> Expr {
        match self {
            Self::Direct => e,
            Self::Reciprocal => e.powi(-1),
            Self::Square => e.sqrt(),
            Self::Log => e.exp(),
            Self::Exp => e.log(),
        }
    }
}

fn chart(x: &Mat, obs: &Observations<'_>, y: &[f64], base: Expr, chart: Chart) -> Option<Expr> {
    let offset = predict(&base, &obs.cols)?;
    let mut rows = Vec::with_capacity(y.len());
    let mut z = Vec::with_capacity(y.len());
    for (i, (&t, &a)) in y.iter().zip(&offset).enumerate() {
        let r = t - a;
        if r.is_normal() && r.abs() > 0.001 * a.abs() {
            rows.push(i);
            z.push(r.abs().ln());
        }
    }
    if rows.len() < x.cols() + 8 {
        for (i, (&t, &a)) in y.iter().zip(&offset).enumerate() {
            let r = t - a;
            if r.is_normal() && r.abs() <= 0.001 * a.abs() && r.abs() > 2e-6 * a.abs() {
                rows.push(i);
                z.push(r.abs().ln());
            }
        }
    }
    if rows.len() < 8 {
        return None;
    }
    let f = infer(&basic(&x.select_rows(&rows)), &z, true)?;
    let i = rows[0];
    let law = chart.restore(base + f.exponential(y[i] - offset[i]));
    obs.accepts(&law).then_some(law)
}

fn endpoint(x: &Mat, obs: &Observations<'_>) -> Option<Expr> {
    let y = obs.y;
    let sign = y.iter().max_by(|a, b| a.abs().total_cmp(&b.abs()))?.signum();
    let mut order: Vec<_> = (0..y.len()).collect();
    order.sort_unstable_by(|&a, &b| (sign * y[a]).total_cmp(&(sign * y[b])));
    let i = order[0];
    let gap = (y[order[3]] - y[i]).abs();
    if gap == 0. {
        return None;
    }
    let rows: Vec<_> = (0..y.len()).filter(|&j| (y[j] - y[i]).abs() > 1e10 * gap).collect();
    if rows.len() < x.cols() + 9 {
        return None;
    }
    let z: Vec<_> = rows.iter().map(|&j| (y[j] - y[i]).abs().ln()).collect();
    let field = infer(&basic(&x.select_rows(&rows)), &z, false)?;
    let pred = predict(&field.exponential(sign), &obs.cols)?;
    let base = number(y[i] - pred[i]);
    chart(x, obs, y, base, Chart::Direct)
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(2..=8).contains(&x.cols()) || y.len() != x.rows() || y.len() < 32 || !x.is_finite() || !y.iter().all(|v| v.is_finite()) {
        return None;
    }
    let mut mags: Vec<_> = y.iter().map(|v| v.abs()).collect();
    mags.sort_unstable_by(f64::total_cmp);
    let n = y.len();
    let (low, high) = (mags[3], mags[n - 4]);
    let extreme = high > 1e4 * low || mags[n - 1] > 1e8 * mags[n / 2];
    let plateau = mags.windows(5).any(|w| w[4] - w[0] <= 1e-13 * w[4]);
    let obs = Observations { cols: Columns::new(x), y };
    let axes = basic(x);
    let mut other = quadratics(&axes);
    other.extend(roots(&axes));
    if !extreme && !plateau && mags[n - 1] <= 1e3 {
        if let Some(base) = trend(&axes, &other, y)
            && let Some(law) = chart(x, &obs, y, base, Chart::Direct)
        {
            return Some(law);
        }
        if mags[n - 1] < 7. {
            return None;
        }
    } else {
        for c in [Chart::Direct, Chart::Reciprocal, Chart::Square, Chart::Log, Chart::Exp] {
            let Some(target) = c.read(y) else { continue };
            let level = trend(&axes, &other, &target);
            if let Some(base) = level {
                if let Some(law) = chart(x, &obs, &target, base, c) {
                    return Some(law);
                }
            } else if (matches!(c, Chart::Direct) && extreme) || matches!(c, Chart::Log) && mags[n - 1] > 1e8 {
                if let Some(law) = chart(x, &obs, &target, Expr::zero(), c) {
                    return Some(law);
                }
                if matches!(c, Chart::Direct)
                    && let Some(law) = endpoint(x, &obs)
                {
                    return Some(law);
                }
            }
        }
    }
    if mags[n - 1] < 1e6 {
        for s in [1., -1.] {
            if let Some(law) = nested(x, &obs, s) {
                return Some(law);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn panel(seed: u64) -> Mat {
        let mut x = Mat::from_vec(128, 6, Generator::new(seed).uniform_vec(-1., 1., 768));
        for i in 0..x.rows() {
            for j in 0..x.cols() {
                let t = x[(i, j)];
                x[(i, j)] = if j == 0 {
                    (5. * t).exp()
                } else if j == 1 || j == 3 {
                    t * 1.3 + 1.65
                } else {
                    t * 2.
                };
            }
        }
        x
    }

    #[test]
    fn sparse_gated_exponents_and_compositions_extrapolate() {
        let x = panel(971);
        let cols = Columns::new(&x);
        let fresh = Columns::new(&panel(422));
        for law in [
            "1.14*x1-1.23*x2*x4+0.93*x5/x1*exp(20*x4*sqrt(x3)*sin(x2)-22*x3*sqrt(x1)*cos(x5**2))",
            "-2.375-1.625*exp(12*x2*sqrt(x3)*(x1-1.27*x4)*cos(x5**2))",
            "1.875+exp(x4*sqrt(x1)*(3.51*x2**4-1.15*x5**5+18*x3)*sin(x4**2))",
            "sqrt(3.55+exp(21*x3*sqrt(x1)*(x5-0.77*x4)*cos(x2)))",
            "1/(2.43+exp(24*x2*sqrt(x1)*x3*sin(x5**2)))",
            "1.67-1.28*log(2.31+x1*x3+exp(24*x1*x5+13*x3))",
            "-1.53*x5/x3*exp(3.4*x2*sqrt(1.7+x3+0.84*x1-0.42*cos(x5)))*exp(-2.39*x4)",
            "0.71*x1*exp(-3.1*x1*sqrt(x3+2.17+0.54*cos(x4)))*exp(-2.39*x4)/(1+0.83*x3)",
            "1.21+1.93*exp(8*x3*x2-3.1*x1*sin(x5))",
            "exp(0.73*exp(x2*sqrt(x3)*cos(x5)))",
            "0.91*x1+0.74*x2*x5+exp(-12*x1*x3)",
            "1.49*log(1.71+sqrt(x3)+exp(x5*x2*x1*sqrt(x3)*sin(x2)*21))",
        ] {
            let e = parse(law).unwrap();
            let y = predict(&e, &cols).unwrap();
            let got = propose(&x, &y).unwrap_or_else(|| panic!("no solution for {law}"));
            let check = &fresh.eval(&e);
            let pred = fresh.eval(&got);
            assert!(pred.iter().zip(check).all(|(p, y)| (p - y).abs() <= 3e-11 * y.abs()), "{law} recovered as {got}");
        }
    }

    #[test]
    fn overflow_in_unused_powers_does_not_mask_a_finite_law() {
        let mut x = panel(971);
        for i in 0..x.rows() {
            x[(i, 0)] *= 1e190;
        }
        let truth = parse("1.46*x1+0.93*x2*x4+exp(226*x3*sin(x5**2))").unwrap();
        let y = predict(&truth, &Columns::new(&x)).unwrap();
        let law = propose(&x, &y).unwrap();
        let fresh = Columns::new(&panel(221));
        assert!(fresh.eval(&law).iter().zip(fresh.eval(&truth)).all(|(p, y)| (p - y).abs() <= 3e-11 * y.abs()));
    }

    #[test]
    fn corrupted_extinct_readings_are_not_hidden_by_a_large_peak() {
        let x = panel(819);
        let e = parse("x3+x1*x5+exp(23*x3*sqrt(x1)*sin(x4)*x5)").unwrap();
        let mut y = Columns::new(&x).eval(&e);
        let i = (0..y.len()).find(|&i| y[i] == x[(i, 3)] + x[(i, 1)] * x[(i, 5)]).unwrap();
        y[i] *= -1.;
        assert!(propose(&x, &y).is_none());
    }
}
