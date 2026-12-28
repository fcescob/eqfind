use super::super::trial::{Effort, Normal, Stop, rehearsed};
use super::{Atom, Expr, Map, Mat, Model, Wave, axpy, dot, finish, max_abs};
use eqfind_linalg::inv;
use std::f64::consts::FRAC_PI_2;

fn cross(d: usize, i: usize, j: usize) -> usize {
    let h = i.max(j);
    d + 1 + h * (h + 1) / 2 + i.min(j)
}

#[derive(Clone)]
struct Line {
    phase: Vec<f64>,
    load: Option<usize>,
    index: [f64; 2],
}

impl Line {
    fn new(wave: Wave<'_>, units: &[f64], j: usize) -> Option<Self> {
        let d = units.len();
        let mut phase = vec![0.; (d + 1) * (d + 2) / 2];
        for r in [Some(wave.v), wave.u].into_iter().flatten() {
            match r.axis.map {
                Map::Power(Atom::Axis(j)) => phase[1 + j] += r.k * units[j],
                Map::Power(Atom::Product(i, j)) => phase[cross(d, i, j)] += r.k * units[i] * units[j],
                _ => return None,
            }
        }
        let load = match wave.g.map {
            Map::Power(Atom::Axis(i)) => Some(i),
            _ => None,
        };
        let mut index = [0.; 2];
        index[j] = 1.;
        Some(Self { phase, load, index })
    }

    fn width(&self, m: usize) -> usize {
        self.phase.len() + self.load.map_or(0, |_| self.phase.len() - m)
    }

    fn columns(&self, row: &[f64], m: usize, dst: &mut [f64]) {
        let (s, c) = dot(&self.phase, row).sin_cos();
        let (real, sine) = dst.split_at_mut(self.width(m));
        let higher = self.load.into_iter().flat_map(|j| row[m..].iter().map(move |t| row[j + 1] * t));
        for (k, t) in row.iter().copied().chain(higher).enumerate() {
            real[k] = t * c;
            sine[k] = t * s;
        }
    }

    fn differential(&self, row: &[f64], b: &[f64], grad: &mut [f64]) -> f64 {
        let m = grad.len() + 1;
        grad.copy_from_slice(&b[1..m]);
        let mut v = dot(&row[..m], &b[..m]);
        let mut k = m;
        for j in 0..grad.len() {
            for i in 0..=j {
                let mut a = b[k];
                if let Some(h) = self.load {
                    let extra = b[row.len() + k - m];
                    grad[h] += extra * row[k];
                    a += extra * row[h + 1];
                }
                v += a * row[k];
                grad[j] += a * row[i + 1];
                grad[i] += a * row[j + 1];
                k += 1;
            }
        }
        v
    }

    fn moments(&self, data: &Mat, m: usize, b: &[f64], gram: &mut Mat, rhs: &mut Mat) -> Vec<(f64, f64)> {
        let (c, s) = b.split_at(self.width(m));
        let mut quad = Vec::with_capacity(data.rows());
        let (mut dc, mut ds) = (vec![0.; m - 1], vec![0.; m - 1]);
        for row in data.row_iter() {
            let re = self.differential(row, c, &mut dc);
            let neg = self.differential(row, s, &mut ds);
            let weight = re * re + neg * neg;
            quad.push((re, neg));
            for (p, q) in dc.iter_mut().zip(&ds) {
                *p = neg * *p - re * q;
            }
            for (p, &a) in self.index.iter().enumerate().filter(|(_, a)| **a != 0.) {
                for j in 0..m {
                    let k = p * m + j;
                    let scale = row[j] * a;
                    axpy(scale, &dc, rhs.row_mut(k));
                    for (q, &h) in self.index.iter().enumerate().filter(|(_, h)| **h != 0.) {
                        axpy(scale * h * weight, &row[..m], &mut gram.row_mut(k)[q * m..(q + 1) * m]);
                    }
                }
            }
        }
        quad
    }

    fn transport(&mut self, data: &Mat, m: usize, field: &Mat, quad: Vec<(f64, f64)>) {
        let get = |a: usize, b: usize| (0..field.rows() / m).map(|p| self.index[p] * field[(p * m + a, b)]).sum::<f64>();
        let mut delta = vec![0.; self.phase.len()];
        for (i, v) in delta[1..m].iter_mut().enumerate() {
            *v = get(0, i);
        }
        let mut k = m;
        for j in 1..m {
            for i in 1..=j {
                let h = 0.5 * (get(j, i - 1) + get(i, j - 1));
                delta[k] = if i == j { h * 0.5 } else { h };
                k += 1;
            }
        }
        let (mut real, mut imag) = (0., 0.);
        for (row, (a, b)) in data.row_iter().zip(quad) {
            let (s, c) = dot(row, &delta).sin_cos();
            let u = a * c - b * s;
            let v = -a * s - b * c;
            real += u * u - v * v;
            imag += 2. * u * v;
        }
        delta[0] = 0.5 * imag.atan2(real);
        axpy(1., &delta, &mut self.phase);
    }

    fn design(&self, row: &[f64], out: &mut [f64], joined: bool) -> f64 {
        let (s, c) = dot(row, &self.phase).sin_cos();
        if joined {
            out.copy_from_slice(&[c, s]);
        } else {
            for (v, t) in out.iter_mut().zip(row) {
                *v = c * t;
            }
        }
        s
    }
}

fn gradients(data: &Mat, y: &[f64], lines: &mut [Line], m: usize, previous: f64, effort: Effort) -> Result<(), Stop> {
    let width = m + 2 * lines.iter().map(|line| line.width(m)).sum::<usize>();
    if width * 2 > y.len() {
        return Err(Stop::Reject);
    }
    let mut design = Mat::zeros(y.len() + width - m, width);
    for (i, row) in data.row_iter().enumerate() {
        let dst = design.row_mut(i);
        dst[..m].copy_from_slice(&row[..m]);
        let mut k = m;
        for line in &*lines {
            let p = 2 * line.width(m);
            line.columns(row, m, &mut dst[k..k + p]);
            k += p;
        }
    }
    let penalty = 0.1 * (y.len() as f64 * previous / dot(y, y)).min(0.25 * y.len() as f64).sqrt();
    for j in m..width {
        design[(y.len() + j - m, j)] = penalty;
    }
    let mut target = Vec::with_capacity(design.rows());
    target.extend_from_slice(y);
    target.resize(design.rows(), 0.);
    let beta = if effort == Effort::Trial {
        effort.solve(&mut design, &target)?
    } else {
        let fit = eqfind_core::linalg::lstsq_gelsy(&design, &target, Some(1e-11)).map_err(|_| Stop::Reject)?;
        if fit.rank != width {
            return Err(Stop::Reject);
        }
        fit.x
    };
    let mut loss = 0.;
    for (row, &v) in design.row_iter().zip(y) {
        loss += (v - dot(&beta, row)).powi(2);
        if loss > 0.41 * previous {
            return Err(Stop::Reject);
        }
    }
    if effort.above(loss, 0.4 * previous)? {
        return Err(Stop::Reject);
    }
    let mut k = m;
    let rows = m * lines.len().min(2);
    let mut gram = Mat::zeros(rows, rows);
    let mut rhs = Mat::zeros(rows, m - 1);
    let mut measures = Vec::with_capacity(lines.len());
    for line in &*lines {
        let p = 2 * line.width(m);
        measures.push(line.moments(data, m, &beta[k..k + p], &mut gram, &mut rhs));
        k += p;
    }
    let field = inv(&gram).map_err(|_| Stop::Reject)?.matmul(&rhs);
    for (line, quad) in lines.iter_mut().zip(measures) {
        line.transport(data, m, &field, quad);
    }
    Ok(())
}

type Cubic = [usize; 3];

struct Tangent<'a> {
    jac: &'a Mat,
    r: &'a [f64],
    a: &'a [f64],
}

fn promote(data: &Mat, m: usize, tangent: &Tangent<'_>, lines: &[Line], active: &[Cubic], effort: Effort) -> Result<Vec<Cubic>, Stop> {
    let &Tangent { jac, r, a } = tangent;
    let mut candidates = Vec::new();
    for i in 1..m {
        for j in i..m {
            for k in j..m {
                if !active.contains(&[i, j, k]) {
                    candidates.push([i, j, k]);
                }
            }
        }
    }
    if candidates.is_empty() {
        return Err(Stop::Reject);
    }
    let rank = lines.len().min(2);
    let count = rank * candidates.len();
    let mut features = Mat::zeros(r.len(), count);
    for (i, row) in data.row_iter().enumerate() {
        let mut slopes = [0.; 2];
        for (j, line) in lines.iter().enumerate() {
            let (s, c) = dot(row, &line.phase).sin_cos();
            let v = if lines.len() > 2 { a[m + 2 * j + 1] * c - a[m + 2 * j] * s } else { -s * dot(&row[..m], &a[(j + 1) * m..(j + 2) * m]) };
            axpy(v, &line.index, &mut slopes);
        }
        for (f, &[u, v, w]) in features.row_mut(i).chunks_exact_mut(rank).zip(&candidates) {
            let t = row[u] * row[v] * row[w];
            for (p, b) in f.iter_mut().zip(slopes) {
                *p = t * b;
            }
        }
    }
    let norm = features.col_norms();
    let (parallel, corr, energy) = if effort == Effort::Trial {
        let normal = Normal::new(jac)?;
        let mut left = features.t_matmul(jac);
        let mut own = jac.tmatvec(r);
        normal.reduce(&mut own);
        let mut corr = features.tmatvec(r);
        let mut parallel = vec![0.; count];
        for ((row, c), p) in left.as_mut_slice().chunks_exact_mut(jac.cols()).zip(&mut corr).zip(&mut parallel) {
            normal.reduce(row);
            *c -= dot(row, &own);
            *p = dot(row, row);
        }
        (parallel, corr, dot(r, r) - dot(&own, &own))
    } else {
        let q = eqfind_core::linalg::qr(jac).0;
        let parallel = q.t_matmul(&features).col_norms().into_iter().map(|p| p * p).collect();
        let mut normal = r.to_vec();
        axpy(-1., &q.matvec(&q.tmatvec(r)), &mut normal);
        (parallel, features.tmatvec(&normal), dot(&normal, &normal))
    };
    let score = |j: usize| {
        let left = norm[j] * norm[j] - parallel[j];
        if left > 1e-10 * norm[j] * norm[j] { corr[j].powi(2) / left } else { 0. }
    };
    let mut picks = Vec::new();
    for (j, term) in candidates.into_iter().enumerate() {
        let strength = (j * rank..(j + 1) * rank).map(score).fold(0., f64::max);
        if effort.above(strength, 0.09 * energy)? {
            picks.push((strength, term));
        }
    }
    picks.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    if effort == Effort::Trial && picks.windows(2).any(|p| p[0].0 - p[1].0 < 1e-6 * p[0].0) {
        return Err(Stop::Unsure);
    }
    if picks.is_empty() { Err(Stop::Reject) } else { Ok(picks.into_iter().take(6 - active.len()).map(|p| p.1).collect()) }
}

fn refine(data: &Mat, y: &[f64], lines: &mut [Line], m: usize, cubic: &mut Vec<Cubic>, effort: Effort) -> Result<Vec<f64>, Stop> {
    let joined = lines.len() > 2;
    let load = if joined { 2 } else { m };
    let skip = usize::from(joined);
    let directions = data.cols() - skip;
    let width = m + load * lines.len();
    let mut amp = Mat::zeros(y.len(), width);
    for (i, row) in data.row_iter().enumerate() {
        let dst = amp.row_mut(i);
        dst[..m].copy_from_slice(&row[..m]);
        for (out, line) in dst[m..].chunks_exact_mut(load).zip(&*lines) {
            line.design(row, out, joined);
        }
    }
    let mut a = effort.solve(&mut amp, y)?;
    let directions_total = directions * lines.len().min(2);
    let mut jac = Mat::zeros(y.len() + directions_total, width + directions_total);
    let mut r = vec![0.; jac.rows()];
    let mut last = f64::INFINITY;
    for _ in 0..18 {
        for (i, row) in data.row_iter().enumerate() {
            let dst = jac.row_mut(i);
            dst[..m].copy_from_slice(&row[..m]);
            dst[width..].fill(0.);
            for (j, line) in lines.iter().enumerate() {
                let k = m + j * load;
                let out = &mut dst[k..k + load];
                let s = line.design(row, out, joined);
                let h = if joined { a[k + 1] * out[0] - a[k] * s } else { -s * dot(&row[..m], &a[k..k + m]) };
                for (&w, block) in line.index.iter().zip(dst[width..].chunks_exact_mut(directions)) {
                    if w != 0. {
                        axpy(h * w, &row[skip..], block);
                    }
                }
            }
            r[i] = y[i] - dot(&dst[..width], &a);
        }
        let loss = dot(&r, &r);
        if loss == 0. {
            last = 0.;
            break;
        }
        if effort == Effort::Trial && ((loss - 0.999 * last).abs() < 1e-7 * loss || loss < 1e-12 * dot(y, y)) {
            return Err(Stop::Unsure);
        }
        if loss >= 0.999 * last {
            last = loss;
            break;
        }
        last = loss;
        let penalty = 0.5 * loss.sqrt();
        for i in 0..directions_total {
            jac[(y.len() + i, width + i)] = penalty;
        }
        let delta = if effort == Effort::Trial {
            let normal = Normal::new(&jac)?;
            let delta = normal.solve(jac.tmatvec(&r));
            for i in 0..directions_total {
                jac[(y.len() + i, width + i)] = penalty * normal.scale(width + i);
            }
            delta
        } else {
            effort.solve(&mut jac, &r)?
        };
        axpy(1., &delta[..width], &mut a);
        for line in &mut *lines {
            for (&w, step) in line.index.iter().zip(delta[width..].chunks_exact(directions)) {
                if w != 0. {
                    axpy(w, step, &mut line.phase[skip..]);
                }
            }
        }
    }
    if !(last < 1e-18 * dot(y, y)) {
        if cubic.len() >= 6 || !last.is_normal() {
            return Err(Stop::Reject);
        }
        let new = promote(data, m, &Tangent { jac: &jac, r: &r, a: &a }, lines, cubic, effort)?;
        let mut next = Mat::zeros(data.rows(), data.cols() + new.len());
        for (i, row) in data.row_iter().enumerate() {
            let (base, extra) = next.row_mut(i).split_at_mut(row.len());
            base.copy_from_slice(row);
            for (v, &[a, b, c]) in extra.iter_mut().zip(&new) {
                *v = row[a] * row[b] * row[c];
            }
        }
        cubic.extend(new);
        for line in &mut *lines {
            line.phase.resize(next.cols(), 0.);
        }
        return refine(&next, y, lines, m, cubic, effort);
    }
    if !joined {
        return Ok(a);
    }
    let mut amps = vec![0.; m * (1 + lines.len())];
    amps[..m].copy_from_slice(&a[..m]);
    for (j, (line, pair)) in lines.iter_mut().zip(a[m..].as_chunks::<2>().0).enumerate() {
        amps[(1 + j) * m] = pair[0].hypot(pair[1]);
        line.phase[0] -= pair[1].atan2(pair[0]);
    }
    Ok(amps)
}

fn closure(lines: &mut Vec<Line>, data: &Mat, residual: &[f64]) -> Option<()> {
    let energy = dot(residual, residual) * residual.len() as f64;
    let mut scores = [0.; 8];
    let indices = [[1., 1.], [1., -1.], [0.5, 0.5], [0.5, -0.5], [2., 1.], [2., -1.], [1., 2.], [1., -2.]];
    let combine = |[a, b]: [f64; 2]| lines[0].phase.iter().zip(&lines[1].phase).map(|(s, t)| a * s + b * t).collect::<Vec<_>>();
    for (score, index) in scores.iter_mut().zip(indices) {
        let phase = combine(index);
        let (mut real, mut imag) = (0., 0.);
        for (row, &y) in data.row_iter().zip(residual) {
            let (s, c) = dot(&phase, row).sin_cos();
            real += c * y;
            imag += s * y;
        }
        *score = real * real + imag * imag;
    }
    let frames = [[0, 1], [2, 3], [0, 4], [1, 5], [0, 6], [1, 7]];
    let merit = |[i, j]: [usize; 2]| scores[i] + scores[j];
    let pair = frames.into_iter().max_by(|a, b| merit(*a).total_cmp(&merit(*b)))?;
    if merit(pair) < 0.04 * energy {
        return None;
    }
    let extra = pair.map(|i| Line { phase: combine(indices[i]), load: None, index: indices[i] });
    for line in &mut *lines {
        line.load = None;
    }
    lines.extend(extra);
    Some(())
}

fn product(lines: &[Line], a: &[f64], m: usize) -> Option<(usize, usize, f64)> {
    if lines.len() != 4 {
        return None;
    }
    for i in 0..4 {
        for j in i + 1..4 {
            let mut sides = [None; 2];
            for (k, line) in lines.iter().enumerate() {
                if k == i || k == j {
                    continue;
                }
                for (p, sign) in [1., -1.].into_iter().enumerate() {
                    for direction in [-1., 1.] {
                        if (0..2).all(|r| direction * line.index[r] == lines[i].index[r] + sign * lines[j].index[r]) {
                            let gap = direction * line.phase[0] - lines[i].phase[0] - sign * lines[j].phase[0];
                            if gap.sin().abs() < 1e-10 {
                                sides[p] = Some(a[(k + 1) * m] * gap.cos());
                            }
                        }
                    }
                }
            }
            if let [Some(u), Some(v)] = sides
                && (u - v).abs() < 1e-10 * u.abs()
            {
                return Some((i, j, u + v));
            }
        }
    }
    None
}

pub(super) fn recover(model: &Model<'_>, residual: &[f64], loss: f64) -> Option<Expr> {
    let (x, y) = (model.x, model.y);
    let d = x.cols();
    let m = d + 1;
    let units: Vec<_> = (0..d).map(|j| x.col_iter(j).map(f64::abs).fold(0., f64::max)).collect();
    if units.iter().any(|u| !u.is_normal()) {
        return None;
    }
    let nominated = || model.waves.iter().enumerate().map(|(i, &w)| Line::new(w, &units, i)).collect::<Option<Vec<_>>>();
    let mut lines = nominated()?;
    let mut data = Mat::zeros(y.len(), m * (m + 1) / 2);
    for (i, r) in x.row_iter().enumerate() {
        let row = data.row_mut(i);
        row[0] = 1.;
        for j in 0..d {
            row[j + 1] = r[j] / units[j];
            for k in 0..=j {
                row[cross(d, k, j)] = row[k + 1] * row[j + 1];
            }
        }
    }
    let mut cubic = Vec::new();
    let mut fit = |lines: &mut Vec<Line>| {
        let start = lines.clone();
        rehearsed(|effort| {
            lines.clone_from(&start);
            cubic.clear();
            gradients(&data, y, lines, m, loss, effort)?;
            refine(&data, y, lines, m, &mut cubic, effort)
        })
    };
    let a = if let Some(a) = fit(&mut lines) {
        a
    } else {
        if lines.len() != 2 {
            return None;
        }
        lines = nominated()?;
        closure(&mut lines, &data, residual)?;
        fit(&mut lines)?
    };
    let size = max_abs(y);
    let emit = |factor: Option<(usize, usize, f64)>, num: fn(f64) -> Expr| {
        let affine = |b: &[f64]| {
            let mut out = if b[0].abs() > 1e-12 * size { num(b[0]) } else { Expr::zero() };
            for i in 0..d {
                if b[i + 1].abs() > 1e-12 * size {
                    out = out + num(b[i + 1] / units[i]) * Expr::sym(i);
                }
            }
            out
        };
        let wave = |p: &[f64]| {
            let q = (p[0] / FRAC_PI_2).round();
            let h = p[0] - q * FRAC_PI_2;
            let mut angle = if h.abs() > 1e-12 { num(h) } else { Expr::zero() };
            for j in 0..d {
                if p[j + 1].abs() > 1e-12 {
                    angle = angle + num(p[j + 1] / units[j]) * Expr::sym(j);
                }
                for i in 0..=j {
                    let v = p[cross(d, i, j)];
                    if v.abs() > 1e-12 {
                        angle = angle + num(v / (units[i] * units[j])) * Expr::sym(i) * Expr::sym(j);
                    }
                }
            }
            for (&v, axes) in p[data.cols()..].iter().zip(&cubic) {
                if v.abs() > 1e-12 {
                    let mut term = num(v / axes.iter().map(|&j| units[j - 1]).product::<f64>());
                    for &j in axes {
                        term = term * Expr::sym(j - 1);
                    }
                    angle = angle + term;
                }
            }
            match q.rem_euclid(4.) as i32 {
                0 => angle.cos(),
                1 => -angle.sin(),
                2 => -angle.cos(),
                _ => angle.sin(),
            }
        };
        if let Some((i, j, h)) = factor {
            let (u, v) = (a[(i + 1) * m], a[(j + 1) * m]);
            let mut trend = a[..m].to_vec();
            trend[0] -= u * v / h;
            return affine(&trend) + (wave(&lines[i].phase) + num(v / h)) * (num(u) + num(h) * wave(&lines[j].phase));
        }
        let mut law = affine(&a[..m]);
        for (line, b) in lines.iter().zip(a[m..].chunks_exact(m)) {
            law = law + affine(b) * wave(&line.phase);
        }
        law
    };
    product(&lines, &a, m).and_then(|f| finish(x, y, size, |num| emit(Some(f), num))).or_else(|| finish(x, y, size, |num| emit(None, num)))
}
