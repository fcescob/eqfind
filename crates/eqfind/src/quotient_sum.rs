use eqfind_core::check::agrees;
use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::{all_finite, axpy, dot, lstsq, max_abs, mean, median, norm, qr, qr_complete};
use eqfind_core::{Columns, Expr, Mat, Num};

const DIM: usize = 8;
const CHECKS: usize = 13;

#[derive(Clone, Copy, PartialEq)]
enum Shape {
    Plain,
    Log(usize, i32),
    Wave(usize, Option<usize>, bool),
    Chirp(usize),
    Exp(usize, f64),
}

#[derive(Clone, Copy, PartialEq)]
struct Term {
    power: [i8; DIM],
    shape: Shape,
}

const ONE: Term = Term { power: [0; DIM], shape: Shape::Plain };

impl Term {
    fn times(mut self, j: usize, p: i8) -> Self {
        self.power[j] += p;
        self
    }

    fn degree(&self) -> Option<i8> {
        (matches!(self.shape, Shape::Plain) && self.power.iter().all(|&p| p >= 0 && p % 4 == 0)).then(|| self.power.iter().map(|p| p / 4).sum())
    }

    fn fill_shape(shape: Shape, cols: &[Vec<f64>], v: &mut [f64]) {
        match shape {
            Shape::Plain => v.fill(1.),
            Shape::Log(j, p) => {
                for (a, x) in v.iter_mut().zip(&cols[j]) {
                    *a = x.abs().ln().powi(p);
                }
            }
            Shape::Wave(j, k, cosine) => {
                for (i, a) in v.iter_mut().enumerate() {
                    let t = cols[j][i] / k.map_or(1., |k| cols[k][i]);
                    *a = if cosine { t.cos() } else { t.sin() };
                }
            }
            Shape::Chirp(j) => {
                for (a, x) in v.iter_mut().zip(&cols[j]) {
                    *a = (x * x).sin() / x;
                }
            }
            Shape::Exp(j, rate) => {
                for (a, x) in v.iter_mut().zip(&cols[j]) {
                    *a = (rate * x).exp();
                }
            }
        }
    }

    fn multiply(self, cols: &[Vec<f64>], v: &mut [f64]) {
        for (&p, axis) in self.power.iter().zip(cols) {
            if p != 0 {
                for (a, &x) in v.iter_mut().zip(axis) {
                    *a *= match p {
                        -2 => x.sqrt().recip(),
                        1 => x.sqrt().sqrt(),
                        2 => x.sqrt(),
                        4 => x,
                        6 => x * x.sqrt(),
                        8 => x * x,
                        _ => x.powi(i32::from(p) / 4),
                    };
                }
            }
        }
    }

    fn expr(self) -> Expr {
        let x = Expr::sym;
        let shape = match self.shape {
            Shape::Plain => Expr::one(),
            Shape::Log(j, p) => x(j).abs().log().powi(p.into()),
            Shape::Wave(j, k, cosine) => {
                let a = k.map_or_else(|| x(j), |k| x(j) / x(k));
                if cosine { a.cos() } else { a.sin() }
            }
            Shape::Chirp(j) => x(j).powi(2).sin() / x(j),
            Shape::Exp(j, rate) => (number(rate) * x(j)).exp(),
        };
        self.power.iter().enumerate().filter(|&(_, &p)| p != 0).fold(shape, |a, (j, &p)| a * x(j).powr(p.into(), 4))
    }
}

fn leading_product(axes: &[Vec<f64>], y: &[f64]) -> Option<Term> {
    let z: Vec<_> = y.iter().map(|t| t.abs().ln()).collect();
    if !all_finite(&z) {
        return None;
    }
    let a = Mat::from_fn(y.len(), axes.len() + 1, |i, j| if j == 0 { 1. } else { axes[j - 1][i].abs().ln() });
    if !a.is_finite() {
        return None;
    }
    let mut fit = lstsq(&a, &z, None).ok()?.x;
    for _ in 0..2 {
        let w: Vec<_> = a.row_iter().zip(&z).map(|(row, t)| 1. / (t - dot(row, &fit)).abs().max(0.02)).collect();
        let weighted = Mat::from_fn(a.rows(), a.cols(), |i, j| w[i] * a[(i, j)]);
        let target: Vec<_> = w.iter().zip(&z).map(|(u, v)| u * v).collect();
        fit = lstsq(&weighted, &target, None).ok()?.x;
    }
    let mut term = ONE;
    for (power, &p) in term.power.iter_mut().zip(&fit[1..]) {
        if (p - p.round()).abs() > 0.14 || p.abs() > 6. {
            return None;
        }
        *power = 4 * p.round() as i8;
    }
    Some(term)
}

fn trends(d: usize) -> Vec<Term> {
    let mut out = vec![ONE];
    for i in 0..d {
        let a = ONE.times(i, 4);
        out.push(a);
        for j in i..d {
            let b = a.times(j, 4);
            out.push(b);
            for k in j..d {
                out.push(b.times(k, 4));
            }
        }
        for p in [-4, -2, 1, 2, 6] {
            out.push(ONE.times(i, p));
        }
        for shape in [
            Shape::Log(i, 1),
            Shape::Log(i, 2),
            Shape::Wave(i, None, false),
            Shape::Wave(i, None, true),
            Shape::Chirp(i),
            Shape::Exp(i, -1.),
            Shape::Exp(i, 1.),
        ] {
            out.push(Term { shape, ..ONE });
        }
        for j in 0..d {
            if j != i {
                out.push(a.times(j, 2));
                out.push(a.times(j, -2));
                out.push(Term { shape: Shape::Log(j, 1), ..a });
            }
        }
    }
    out
}

fn extensions(d: usize) -> Vec<Term> {
    let mut out = Vec::new();
    let mut modulate = |shape, bare| {
        let t = Term { shape, ..ONE };
        if bare {
            out.push(t);
        }
        out.extend((0..d).map(|i| t.times(i, 4)));
    };
    for i in 0..d {
        for rate in [-4., -3., -2., -1., -0.5, 0.5, 1., 2., 3., 4.] {
            modulate(Shape::Exp(i, rate), rate.abs() != 1.);
        }
        for j in 0..d {
            if i != j {
                for cosine in [false, true] {
                    modulate(Shape::Wave(i, Some(j), cosine), true);
                }
            }
        }
    }
    for i in 0..d {
        out.push(ONE.times(i, 16));
        for j in 0..d {
            if i == j {
                continue;
            }
            for (p, q) in [(4, 12), (4, 16), (8, 12), (8, 16), (6, 4)] {
                out.push(ONE.times(i, p).times(j, q));
            }
            for k in j + 1..d {
                if k != i {
                    for p in [6, 8] {
                        out.push(ONE.times(i, p).times(j, 4).times(k, 4));
                    }
                }
            }
        }
    }
    out
}

struct Bank {
    names: Vec<Term>,
    scales: Vec<f64>,
    v: Mat,
}

#[derive(Clone, Copy)]
struct Letter<'a> {
    name: Term,
    v: &'a [f64],
    scale: f64,
}

impl Bank {
    fn letter(&self, id: usize) -> Letter<'_> {
        Letter { name: self.names[id], v: self.v.row(id), scale: self.scales[id] }
    }

    fn extend(self, cols: &[Vec<f64>], terms: Vec<Term>) -> Self {
        let Self { mut names, mut scales, v } = self;
        let n = v.cols();
        let mut data = v.into_vec();
        data.reserve(terms.len() * n);
        let mut values = vec![0.; n];
        let mut shape = vec![1.; n];
        let mut previous = Shape::Plain;
        for term in terms {
            if term.shape != previous {
                Term::fill_shape(term.shape, cols, &mut shape);
                previous = term.shape;
            }
            values.copy_from_slice(&shape);
            term.multiply(cols, &mut values);
            let length = norm(&values);
            if (1e-70..1e70).contains(&length) {
                names.push(term);
                scales.push(length);
                data.extend(values.iter().map(|a| a / length));
            }
        }
        Self { v: Mat::from_vec(names.len(), n, data), names, scales }
    }
}

struct Pilot {
    trend: Vec<usize>,
    residual: Vec<f64>,
    loss: f64,
}

fn deviations(y: &[f64], center: f64) -> f64 {
    median(&y.iter().map(|t| (t - center).abs()).collect::<Vec<_>>())
}

fn project(v: &Mat, y: &[f64], ids: &[usize], w: &[f64]) -> (Vec<f64>, Mat) {
    let q = qr(&Mat::from_fn(y.len(), ids.len(), |i, j| w[i] * v[(ids[j], i)])).0;
    let mut r: Vec<_> = y.iter().zip(w).map(|(a, b)| a * b).collect();
    let c = q.tmatvec(&r);
    for (a, row) in r.iter_mut().zip(q.row_iter()) {
        *a -= dot(row, &c);
    }
    (r, q)
}

fn pilot(v: &Mat, y: &[f64]) -> Option<Pilot> {
    let center = median(y);
    let spread = deviations(y, center);
    if !(spread > 1e-14 * center.abs()) {
        return None;
    }
    let mut w: Vec<_> = y.iter().map(|a| (6. * spread / (a - center).abs()).min(1.)).collect();
    let mut trend = vec![0];
    for pass in 0..3 {
        let lengths: Vec<f64> = v.row_iter().map(|row| row.iter().zip(&w).map(|(a, b)| (a * b).powi(2)).sum()).collect();
        for j in 1..=4 {
            if j < trend.len() {
                trend.remove(j);
            }
            let (r, q) = project(v, y, &trend, &w);
            let moments = v.matmul(&Mat::from_fn(y.len(), trend.len() + 1, |i, k| w[i] * if k == 0 { r[i] } else { q[(i, k - 1)] }));
            let mut best = None;
            let mut gain = 0.;
            for (id, row) in moments.row_iter().enumerate() {
                let remaining = lengths[id] - dot(&row[1..], &row[1..]);
                if remaining > 1e-10 * lengths[id] && row[0].powi(2) > gain * remaining && !trend.contains(&id) {
                    best = Some(id);
                    gain = row[0].powi(2) / remaining;
                }
            }
            trend.insert(j, best?);
        }
        let (mut residual, _) = project(v, y, &trend, &w);
        for (r, a) in residual.iter_mut().zip(&w) {
            *r /= a;
        }
        let scale = deviations(&residual, 0.);
        let loss = scale / spread;
        if !(1e-13..0.48).contains(&loss) {
            return None;
        }
        if pass == 2 {
            let length = norm(&residual);
            if loss > 0.23 || !length.is_finite() {
                return None;
            }
            for r in &mut residual {
                *r /= length;
            }
            return Some(Pilot { trend, residual, loss });
        }
        for (a, r) in w.iter_mut().zip(&residual) {
            *a = (1.3 * scale / r.abs()).min(1.);
        }
    }
    None
}

fn rank(bank: &Bank, r: &[f64], numerators: &[usize]) -> Vec<usize> {
    let ids: Vec<_> =
        bank.names.iter().enumerate().filter_map(|(id, t)| (matches!(t.shape, Shape::Plain) && !matches!(t.degree(), Some(0 | 1))).then_some(id)).collect();
    let floor = 0.03 * deviations(r, 0.);
    let lr: Vec<_> = r.iter().map(|a| a.abs().max(floor).ln()).collect();
    let logs = |ids: &[usize], with_r: bool| {
        let mut a = Mat::from_fn(ids.len(), r.len(), |i, j| bank.v[(ids[i], j)].abs().max(1e-14).ln() + if with_r { lr[j] } else { 0. });
        for row in a.as_mut_slice().chunks_exact_mut(r.len()) {
            let m = mean(row);
            for x in row {
                *x -= m;
            }
        }
        a
    };
    let den = logs(&ids, true);
    let num = logs(numerators, false);
    let cross = den.matmul(&num.t());
    let sizes: Vec<_> = num.row_iter().map(|a| dot(a, a)).collect();
    let mut order: Vec<_> = ids
        .into_iter()
        .zip(den.row_iter())
        .zip(cross.row_iter())
        .map(|((id, a), row)| {
            let loss = dot(a, a) + row.iter().zip(&sizes).map(|(v, s)| s - 2. * v).fold(f64::INFINITY, f64::min);
            (loss, id)
        })
        .collect();
    order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    order.into_iter().map(|(_, id)| id).collect()
}

fn number(x: f64) -> Expr {
    if let Some(q) = limit_denominator(x, 1024)
        && (q.to_f64() - x).abs() <= 2e-8 * x.abs()
    {
        Expr::num(Num::Rat(q))
    } else {
        Expr::float(x)
    }
}

fn defect(signature: &mut [f64]) -> f64 {
    let end = signature.len() - CHECKS;
    let scale = dot(&signature[end..], &signature[end..]);
    for j in (0..end).step_by(CHECKS) {
        let (q, rest) = signature[j..].split_at_mut(CHECKS);
        let size = dot(q, q);
        if size > 1e-24 {
            for col in rest.as_chunks_mut::<CHECKS>().0 {
                axpy(-dot(col, q) / size, q, col);
            }
        }
    }
    (dot(&signature[end..], &signature[end..]) / scale.max(1e-14)).sqrt()
}

fn rate_fit(gate: Letter<'_>, axis: &[f64], tests: &Mat, values: &mut [f64]) -> Option<(Term, f64)> {
    let Shape::Exp(j, mut rate) = gate.name.shape else { return None };
    values.copy_from_slice(gate.v);
    let mut scale = gate.scale;
    let k = tests.cols() / CHECKS - 1;
    let mut last = 1.;
    let mut derivative = vec![0.; axis.len()];
    for _ in 0..8 {
        let mut s = tests.tmatvec(values);
        let mut design = Mat::from_fn(CHECKS, k + 1, |i, p| s[p * CHECKS + i]);
        let loss = defect(&mut s);
        if loss < 1e-11 {
            return Some((Term { shape: Shape::Exp(j, rate), ..gate.name }, scale));
        }
        if !(loss < last) {
            return None;
        }
        last = loss;
        let z = design.col(k);
        let a = Mat::from_fn(CHECKS, k, |i, p| design[(i, p)]);
        let fit = lstsq(&a, &z, Some(1e-10)).ok()?;
        for ((d, &v), &x) in derivative.iter_mut().zip(values.iter()).zip(axis) {
            *d = v * x;
        }
        let ds = tests.tmatvec(&derivative);
        for i in 0..CHECKS {
            design[(i, k)] = ds[k * CHECKS + i] - fit.x.iter().enumerate().map(|(p, c)| c * ds[p * CHECKS + i]).sum::<f64>();
        }
        let step = -lstsq(&design, &z, Some(1e-10)).ok()?.x[k];
        if !(step.abs() * max_abs(axis) < 4.) {
            return None;
        }
        rate += step;
        for (v, &x) in values.iter_mut().zip(axis) {
            *v *= (step * x).exp();
        }
        let size = norm(values);
        scale *= size;
        for v in values.iter_mut() {
            *v /= size;
        }
    }
    None
}

fn reduced_ratio(numerator: &[(Letter<'_>, f64)], denominator: &[(Letter<'_>, f64)], accepts: impl Fn(&Expr) -> bool) -> Option<Expr> {
    for (n, a) in numerator {
        for (d, b) in denominator {
            if n.name.shape != d.name.shape || *b == 0. {
                continue;
            }
            let power = std::array::from_fn(|i| n.name.power[i] - d.name.power[i]);
            let gain = a / b;
            if !gain.is_finite() {
                continue;
            }
            let ratio = number(gain) * Term { power, ..ONE }.expr();
            if accepts(&ratio) {
                return Some(ratio);
            }
        }
    }
    None
}

struct Problem<'a> {
    bank: &'a Bank,
    pilot: &'a Pilot,
    numerator: Vec<usize>,
    target: &'a [f64],
    cols: &'a Columns,
    signed: &'a [f64],
    envelope: Expr,
}

impl Problem<'_> {
    fn search(&self) -> Option<Expr> {
        let pilot = self.pilot;
        let n = self.target.len();
        let room = n.checked_sub(self.numerator.len() + CHECKS)? / (pilot.trend.len() + 1);
        if room < 2 {
            return None;
        }
        if pilot.loss < 0.01
            && let Some(law) = self.small_correction()
        {
            return Some(law);
        }
        let mut base: Vec<_> = self.numerator.iter().copied().filter(|&id| matches!(self.bank.names[id].degree(), Some(0 | 1))).collect();
        let ranked = rank(self.bank, &pilot.residual, &self.numerator);
        base.truncate(room / 2 + 1);
        base.extend(ranked.iter().take(room - base.len()));
        if let Some(law) = self.eliminate(&base) {
            return Some(law);
        }
        if pilot.loss < 0.1 {
            let mut missing: Vec<_> = self.numerator.iter().copied().filter(|id| self.bank.names[*id].degree().is_some()).collect();
            if missing.iter().all(|id| base.contains(id)) {
                return None;
            }
            if missing.len() > room {
                missing.retain(|id| !base.contains(id));
            } else {
                missing.retain(|&id| id != 0);
            }
            for chunk in missing.chunks(room - 1) {
                let mut fixed = vec![0];
                fixed.extend_from_slice(chunk);
                if let Some(law) = self.eliminate(&fixed) {
                    return Some(law);
                }
            }
        }
        None
    }

    fn small_correction(&self) -> Option<Expr> {
        let trend = &self.pilot.trend;
        let v = &self.bank.v;
        let n = v.cols();
        let design = Mat::from_fn(n, trend.len() + 1, |i, j| if j < trend.len() { v[(trend[j], i)] } else { self.pilot.residual[i] });
        let fit = lstsq(&design, self.target, Some(1e-12)).ok()?;
        let mut r = self.target.to_vec();
        let mut b = Vec::new();
        for (&id, c) in trend.iter().zip(fit.x) {
            let term = self.bank.letter(id);
            let gain = (c / term.scale).round();
            if gain == 0. {
                continue;
            }
            axpy(-gain * term.scale, term.v, &mut r);
            b.push(number(gain) * term.name.expr());
        }
        let scale = deviations(&r, 0.);
        if b.is_empty() || !(scale > 0. && scale < 0.01 * deviations(self.target, median(self.target))) {
            return None;
        }
        let trend = Expr::sum(b);
        let ranked = rank(self.bank, &r, &self.numerator);
        let mut ids: Vec<_> = self.numerator.iter().copied().filter(|&j| matches!(self.bank.names[j].degree(), Some(0 | 1))).collect();
        let weights: Vec<_> = r.iter().map(|t| (t.abs() / scale).min(1.).sqrt()).collect();
        let scaled = Mat::from_fn(v.rows(), n, |j, i| v[(j, i)] * r[i] * weights[i]);
        let sizes = scaled.row_iter().map(|row| dot(row, row)).collect::<Vec<_>>();
        let rhs = Mat::from_fn(n, self.numerator.len(), |i, j| weights[i] * v[(self.numerator[j], i)]);
        for &dominant in ranked.iter().take(3) {
            ids.push(dominant);
            let q = qr(&Mat::from_fn(n, ids.len(), |i, j| scaled[(ids[j], i)])).0;
            let moments = scaled.matmul(&q);
            let mut residual = rhs.clone();
            let removed = q.matmul(&q.t_matmul(&rhs));
            axpy(-1., removed.as_slice(), residual.as_mut_slice());
            let lengths = residual.col_norms();
            let cross = scaled.matmul(&residual);
            for (gate, row) in moments.row_iter().enumerate() {
                let remaining = sizes[gate] - dot(row, row);
                if remaining <= 1e-12 * sizes[gate] {
                    continue;
                }
                for (j, &num) in self.numerator.iter().enumerate() {
                    if lengths[j] < 1e-11 || cross[(gate, j)].powi(2) < 0.99999 * lengths[j].powi(2) * remaining {
                        continue;
                    }
                    let y = rhs.col(j);
                    let solve = |ids: &[usize]| {
                        let design = Mat::from_fn(n, ids.len(), |i, j| scaled[(ids[j], i)] / sizes[ids[j]].sqrt());
                        lstsq(&design, &y, Some(1e-11)).ok().filter(|f| f.rank == ids.len()).map(|f| f.x)
                    };
                    ids.push(gate);
                    let fit = solve(&ids);
                    ids.pop();
                    let Some(coeff) = fit else { continue };
                    let floor = 1e-7 * max_abs(&coeff);
                    let keep = ids.iter().copied().chain([gate]).zip(coeff).filter_map(|(id, c)| (c.abs() > floor).then_some(id)).collect::<Vec<_>>();
                    if keep.len() < 2 {
                        continue;
                    }
                    let Some(coeff) = solve(&keep) else { continue };
                    let d = Expr::sum(keep.into_iter().zip(coeff).map(|(id, c)| {
                        let gain = c * self.bank.scales[num] / (self.bank.scales[id] * sizes[id].sqrt());
                        number(gain) * self.bank.names[id].expr()
                    }));
                    let expr = &self.envelope * (&trend + self.bank.names[num].expr() / d);
                    if agrees(&expr, self.cols, self.signed, 2e-12, 1e-13) {
                        return Some(expr);
                    }
                }
            }
            ids.pop();
        }
        None
    }

    fn eliminate(&self, base: &[usize]) -> Option<Expr> {
        let v = &self.bank.v;
        let trend = &self.pilot.trend;
        let k = trend.len();
        let n = v.cols();
        let r = &self.pilot.residual;
        let b = |i, j| if j == k { r[i] } else { v[(trend[j], i)] };
        let offset = self.numerator.len() + k * base.len();
        let width = offset + base.len();
        let a = Mat::from_fn(n, width, |i, j| {
            if j < self.numerator.len() {
                v[(self.numerator[j], i)]
            } else {
                let h = j - self.numerator.len();
                v[(base[h % base.len()], i)] * b(i, h / base.len())
            }
        });
        let (q, upper) = qr_complete(&a);
        for j in offset..width {
            if upper[(j, j)].abs() < 1e-10 {
                let m = j - offset;
                if m == 0 {
                    return None;
                }
                let block = Mat::from_fn(m + 1, m, |i, h| upper[(offset + i, offset + h)]);
                let rhs: Vec<_> = (offset..=j).map(|i| -upper[(i, j)]).collect();
                let mut d = lstsq(&block, &rhs, Some(1e-10)).ok()?.x;
                d.push(1.);
                if let Some(expr) = self.recover(base[..=m].iter().map(|&id| self.bank.letter(id)).zip(d)) {
                    return Some(expr);
                }
            }
        }
        let tests = Mat::from_fn(n, (k + 1) * CHECKS, |i, j| q[(i, width + j % CHECKS)] * b(i, j / CHECKS));
        let attempt = |gate: Letter<'_>| {
            let m = base.len();
            let z = Mat::from_fn(n, k + 1, |i, j| gate.v[i] * b(i, j));
            let tail = Mat::from_fn(n, n - offset, |i, j| q[(i, offset + j)]).t_matmul(&z);
            let block = Mat::from_fn(n - offset, m + k, |i, j| if j < m { upper[(offset + i, offset + j)] } else { tail[(i, j - m)] });
            let rhs: Vec<_> = tail.col_iter(k).map(|a| -a).collect();
            let d = lstsq(&block, &rhs, Some(1e-10)).ok()?.x;
            self.recover(base.iter().map(|&id| self.bank.letter(id)).zip(d).chain([(gate, 1.)]))
        };
        let mut signatures = v.matmul(&tests);
        let mut seeds = Vec::<(f64, usize)>::new();
        for (id, s) in signatures.as_mut_slice().chunks_exact_mut(tests.cols()).enumerate() {
            if base.contains(&id) {
                continue;
            }
            let loss = defect(s);
            if loss < 1e-6 {
                if let Some(expr) = attempt(self.bank.letter(id)) {
                    return Some(expr);
                }
            } else if loss < 0.13 && matches!(self.bank.names[id].shape, Shape::Exp(_, _)) {
                let pos = seeds.partition_point(|&(score, _)| score < loss);
                if pos < 3 {
                    seeds.insert(pos, (loss, id));
                    seeds.truncate(3);
                }
            }
        }
        if !seeds.is_empty() {
            let mut values = vec![0.; n];
            for (_, id) in seeds {
                let g = self.bank.letter(id);
                if let Shape::Exp(j, _) = g.name.shape
                    && let Some((name, scale)) = rate_fit(g, self.cols.col(j), &tests, &mut values)
                    && let Some(expr) = attempt(Letter { name, scale, v: &values })
                {
                    return Some(expr);
                }
            }
        }
        None
    }

    fn recover<'a>(&'a self, denominator: impl Iterator<Item = (Letter<'a>, f64)>) -> Option<Expr> {
        let v = &self.bank.v;
        let n = self.target.len();
        let mut den: Vec<_> = denominator.collect();
        let floor = 1e-7 * den.iter().map(|(_, c)| c.abs()).fold(0., f64::max);
        den.retain(|(_, c)| c.abs() > floor);
        if !(2..=7).contains(&den.len()) {
            return None;
        }
        den.sort_unstable_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
        let mut values = vec![0.; n];
        for &(letter, c) in &den {
            axpy(c, letter.v, &mut values);
        }
        let trend = &self.pilot.trend;
        let design = Mat::from_fn(n, trend.len() + self.numerator.len(), |i, j| {
            if j < trend.len() { v[(trend[j], i)] * values[i] } else { v[(self.numerator[j - trend.len()], i)] }
        });
        let rhs: Vec<_> = self.target.iter().zip(&values).map(|(y, d)| y * d).collect();
        let beta = lstsq(&design, &rhs, Some(1e-10)).ok()?.x;
        let sparse = |ids: &[usize], c: &[f64]| {
            let floor = 1e-7 * max_abs(c);
            ids.iter().zip(c).filter(|&(_, a)| a.abs() > floor).map(|(&id, &a)| (self.bank.letter(id), a)).collect::<Vec<_>>()
        };
        let mut base = sparse(trend, &beta[..trend.len()]);
        let mut num = sparse(&self.numerator, &beta[trend.len()..]);
        if base.is_empty() || !(1..=9).contains(&num.len()) {
            return None;
        }
        let width = base.len() + num.len() + den.len() - 1;
        let mut jac = Mat::zeros(n, width);
        let mut error = vec![0.; n];
        for _ in 0..4 {
            for (i, row) in jac.as_mut_slice().chunks_exact_mut(width).enumerate() {
                let at = |terms: &[(Letter<'_>, f64)]| terms.iter().map(|&(letter, c)| c * letter.v[i]).sum::<f64>();
                let r = self.target[i] - at(&base);
                let d = at(&den);
                error[i] = r * d - at(&num);
                let (left, tail) = row.split_at_mut(base.len());
                let (mid, right) = tail.split_at_mut(num.len());
                for (a, &(letter, _)) in left.iter_mut().zip(&base) {
                    *a = d * letter.v[i];
                }
                for (a, &(letter, _)) in mid.iter_mut().zip(&num) {
                    *a = letter.v[i];
                }
                for (a, &(letter, _)) in right.iter_mut().zip(&den[1..]) {
                    *a = -r * letter.v[i];
                }
            }
            let scales = jac.col_norms();
            if scales.iter().any(|&v| !(v > 0.)) {
                return None;
            }
            for row in jac.as_mut_slice().chunks_exact_mut(width) {
                for (v, s) in row.iter_mut().zip(&scales) {
                    *v /= s;
                }
            }
            let solved = lstsq(&jac, &error, Some(1e-10)).ok()?;
            if solved.rank < width {
                return None;
            }
            let step = solved.x.into_iter().zip(scales).map(|(c, s)| c / s);
            for ((_, c), s) in base.iter_mut().chain(&mut num).chain(&mut den[1..]).zip(step) {
                *c += s;
            }
        }
        for terms in [&mut base, &mut num, &mut den] {
            for (letter, c) in terms {
                *c /= letter.scale;
                if !c.is_finite() {
                    return None;
                }
            }
        }
        for convert in [number as fn(f64) -> Expr, Expr::float] {
            let sum = |terms: &[(Letter<'_>, f64)], scale: f64| Expr::sum(terms.iter().map(|&(letter, c)| convert(c / scale) * letter.name.expr()));
            let b = sum(&base, 1.);
            let pivot = den[0].1;
            let apply = |ratio: &Expr| &self.envelope * (&b + ratio);
            let expr = apply(&(sum(&num, pivot) / sum(&den, pivot)));
            if agrees(&expr, self.cols, self.signed, 2e-12, 1e-13) {
                if let Some(ratio) = reduced_ratio(&num, &den, |r| agrees(&apply(r), self.cols, self.signed, 2e-12, 1e-13)) {
                    return Some(apply(&ratio));
                }
                return Some(expr);
            }
        }
        None
    }
}

fn envelope(cols: &[Vec<f64>], y: &[f64]) -> Option<(usize, f64)> {
    let mut z: Vec<_> = y.iter().map(|a| a.abs().ln()).collect();
    let center = mean(&z);
    for a in &mut z {
        *a -= center;
    }
    let mut best = 0.65 * dot(&z, &z);
    let mut found = None;
    for (j, axis) in cols.iter().enumerate() {
        let m = mean(axis);
        let spread: f64 = axis.iter().map(|v| (v - m).powi(2)).sum();
        let cross = dot(&z, axis);
        let rate = (cross / spread).round();
        let gain = cross * cross / spread;
        if gain > best && (1.0..=8.0).contains(&rate.abs()) && rate.abs() * max_abs(axis) < 100. {
            best = gain;
            found = Some((j, rate));
        }
    }
    found
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let d = x.cols();
    if !(2..=DIM).contains(&d) || x.rows() != y.len() || y.len() < 80 || !(1e-30..1e40).contains(&max_abs(y)) || !all_finite(y) || !x.is_finite() {
        return None;
    }
    let axes = x.columns();
    let mut terms = trends(d);
    let extra = leading_product(&axes, y).filter(|term| !terms.contains(term));
    if let Some(term) = extra {
        terms.push(term);
    }
    let bank = Bank { names: Vec::new(), scales: Vec::new(), v: Mat::zeros(0, y.len()) }.extend(&axes, terms);
    let direct = pilot(&bank.v, y);
    let alternate = envelope(&axes, y).and_then(|(j, rate)| {
        let z: Vec<_> = y.iter().zip(&axes[j]).map(|(a, b)| a * (-rate * b).exp()).collect();
        let fit = pilot(&bank.v, &z)?;
        Some((fit, z, (number(rate) * Expr::sym(j)).exp()))
    });
    if direct.is_none() && alternate.is_none() {
        return None;
    }
    let mut additional = extensions(d);
    if let Some(term) = extra {
        additional.retain(|&t| t != term);
    }
    let bank = bank.extend(&axes, additional);
    let cols = Columns::new(x);
    let search = |pilot: &Pilot, target: &[f64], envelope| {
        let numerator = bank
            .names
            .iter()
            .enumerate()
            .filter_map(|(id, t)| {
                let exponential = d <= 6 && t.power == ONE.power && matches!(t.shape, Shape::Exp(_, rate) if rate.abs() == 1.);
                let shared = t.degree() == Some(3)
                    && pilot.trend.iter().any(|&b| {
                        let term = &bank.names[b];
                        matches!(term.shape, Shape::Plain) && t.power.iter().zip(term.power).all(|(&m, p)| m <= p)
                    });
                (exponential || shared || t.degree().is_some_and(|p| p <= 2)).then_some(id)
            })
            .collect();
        Problem { bank: &bank, pilot, numerator, target, cols: &cols, signed: y, envelope }.search()
    };
    direct.and_then(|fit| search(&fit, y, Expr::one())).or_else(|| alternate.and_then(|(fit, z, factor)| search(&fit, &z, factor)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn draw(seed: u64) -> Mat {
        Mat::from_vec(128, 4, Generator::new(seed).uniform_vec(0.7, 4.5, 512))
    }

    #[test]
    fn shared_trend_denominator_and_numerator_are_fitted_together() {
        let x = draw(627);
        let training = Columns::new(&x);
        let test = Columns::new(&draw(513));
        for law in [
            "17*x0*x1/11-19*log(x2)/13+3*x3/(31*(4+x0*x2+2*x1*sin(x2/x3)))",
            "13*x0*x2/7+11*sqrt(x1)/9+(3*x2-2*x1)/(23*(1+x0*x3+5*x1*exp(-x2)/7))",
            "x1*x2*(23*x3/19+7/(17*(3+x1*x3+2*x0*cos(x1/x2)/5)))",
            "exp(-2*x3)*(7*x0*x1/5+2*x2*x2/3+5*x0/(31*(3+x1*x2+x3*sin(x0/x2))))",
            "x0*x2*(13*x0*x1*x3/19+5*x1/(17*(4+x1*x3+x0*exp(-x2))))",
        ] {
            let truth = parse(law).unwrap();
            let y = training.eval(&truth);
            let got = propose(&x, &y).unwrap_or_else(|| panic!("no law: {law}"));
            assert!(agrees(&got, &test, &test.eval(&truth), 1e-10, 1e-12), "{got}");
        }
    }

    #[test]
    fn cancellation_in_a_small_correction_preserves_the_denominator() {
        let sample = |seed| Mat::from_vec(128, 6, Generator::new(seed).uniform_vec(0.1, 7.8, 768));
        let law = parse("x3*x2-log(x0)**2+sqrt(x4)+x1/(x4+43*x0**4*x5**2+x0*cos(x1/x2))").unwrap();
        let x = sample(4076);
        let y = Columns::new(&x).eval(&law);
        let got = propose(&x, &y).unwrap();
        let test = Columns::new(&sample(471));
        assert!(agrees(&got, &test, &test.eval(&law), 1e-10, 1e-12), "{got}");
    }

    #[test]
    fn a_nearly_common_factor_does_not_create_a_pole() {
        let x = draw(120);
        let cols = Columns::new(&x);
        let expected = parse("x0/x1").unwrap();
        let y = cols.eval(&expected);
        let bank = Bank { names: vec![], scales: vec![], v: Mat::zeros(0, x.rows()) }
            .extend(&x.columns(), vec![ONE.times(0, 4).times(2, 4), ONE.times(0, 4), ONE.times(1, 4).times(2, 4), ONE.times(1, 4)]);
        let n = [(bank.letter(0), 1.), (bank.letter(1), -2.)];
        let d = [(bank.letter(2), 1.), (bank.letter(3), -2.000000000000001)];
        let simple = reduced_ratio(&n, &d, |r| agrees(r, &cols, &y, 2e-12, 1e-13)).unwrap();
        assert_eq!(simple.eval_at(&[3., 4., 2., 1.]), 0.75);
        assert!(reduced_ratio(&n, &d, |r| agrees(r, &cols, &cols.eval(&parse("x0/(x1+x2)").unwrap()), 2e-12, 1e-13)).is_none());
    }

    #[test]
    fn a_bad_row_cannot_be_hidden_by_the_robust_fit() {
        let x = draw(753);
        let mut y = Columns::new(&x).eval(&parse("x0*x2+sqrt(x1)+x3/(11+x0*x1+x2*exp(-x3))").unwrap());
        y[106] += 0.04;
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn invalid_letters_do_not_exclude_a_signed_domain() {
        let panel = |seed| Mat::from_vec(128, 4, Generator::new(seed).uniform_vec(-2., 2., 512));
        let mut x = panel(922);
        x[(23, 1)] = 0.;
        let law = parse("11*x0*x1/17-5*x2*x3/7+x0/(37+2*x1*x3+x2*exp(-x0))").unwrap();
        let y = Columns::new(&x).eval(&law);
        let got = propose(&x, &y).unwrap();
        let test = Columns::new(&panel(127));
        assert!(agrees(&got, &test, &test.eval(&law), 1e-10, 1e-12));
    }
}
