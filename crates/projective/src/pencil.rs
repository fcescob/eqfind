use std::cell::RefCell;
use std::sync::Arc;

use eqfind_core::Mat;
use eqfind_core::linalg::{det, norm, solve_mat, svd, svd_full, svdvals};
use eqfind_design::error;
use eqfind_optimize::{JacobianFn, LsqMethod, LsqOptions, LsqResult, TryLsqError, try_least_squares};

use crate::Failure;
use crate::chart::{Chart, Coordinate, Law, link_forward, links};

pub(crate) struct Views {
    rows: usize,
    k: usize,
    data: Vec<f64>,
}

impl Views {
    fn zeros(rows: usize, k: usize) -> Views {
        Views { rows, k, data: vec![0.; rows * 3 * k] }
    }

    fn vertex(&self, row: usize, vertex: usize) -> &[f64] {
        let at = (row * 3 + vertex) * self.k;
        &self.data[at..at + self.k]
    }

    fn vertex_mut(&mut self, row: usize, vertex: usize) -> &mut [f64] {
        let at = (row * 3 + vertex) * self.k;
        &mut self.data[at..at + self.k]
    }

    pub(crate) fn pairs(operands: &[f64]) -> Views {
        Views { rows: operands.len() / 3, k: 2, data: operands.iter().flat_map(|&u| [1., u]).collect() }
    }

    fn project(&self, w: &Mat) -> Views {
        let mut out = Views::zeros(self.rows, w.rows());
        for (source, image) in self.data.chunks_exact(self.k).zip(out.data.chunks_exact_mut(w.rows())) {
            for (value, row) in image.iter_mut().zip(w.row_iter()) {
                *value = source.iter().zip(row).fold(0., |sum, (a, b)| sum + a * b);
            }
        }
        out
    }
}

fn rows(data: &[f64], degree: usize) -> Views {
    let mut out = Views::zeros(data.len() / 3, degree + 1);
    for (&x, powers) in data.iter().zip(out.data.chunks_exact_mut(degree + 1)) {
        powers[0] = x * 0. + 1.;
        for i in 1..=degree {
            powers[i] = if i == 1 { x } else { powers[i - 1] * x };
        }
    }
    out
}

fn product(v: &Views) -> Mat {
    let k = v.k;
    let mut out = Mat::zeros(v.rows, k * k * k);
    for i in 0..v.rows {
        let (x, y, z) = (v.vertex(i, 0), v.vertex(i, 1), v.vertex(i, 2));
        let row = out.row_mut(i);
        let mut at = 0;
        for &c in z {
            for &a in x {
                let ca = c * a;
                for &b in y {
                    row[at] = ca * b;
                    at += 1;
                }
            }
        }
    }
    out
}

fn line(a: &Mat) -> Result<Option<(Vec<f64>, f64)>, Failure> {
    let (m, n) = a.shape();
    if m + 1 < n {
        return Ok(None);
    }
    let f = if m < n { svd_full(a)? } else { svd(a)? };
    if f.s[n - 2] < 1e-11 * f.s[0] {
        return Ok(None);
    }
    let ratio = if m >= n { f.s[n - 1] / f.s[n - 2] } else { 0. };
    Ok(Some((f.vt.row(n - 1).to_vec(), ratio)))
}

fn concise(c: &[f64]) -> Result<bool, Failure> {
    let a = |i: usize, j: usize, l: usize| c[4 * i + 2 * j + l];
    for axis in 0..3 {
        let flat = Mat::from_fn(2, 4, |m, rest| match axis {
            0 => a(m, rest / 2, rest % 2),
            1 => a(rest / 2, m, rest % 2),
            _ => a(rest / 2, rest % 2, m),
        });
        if !(svdvals(&flat)?[1] > 1e-7) {
            return Ok(false);
        }
    }
    Ok(true)
}

fn chebyshev(features: &Views) -> Views {
    let k = features.k;
    let mut out = Views::zeros(features.rows, k);
    for (source, v) in features.data.chunks_exact(k).zip(out.data.chunks_exact_mut(k)) {
        let x = source[1];
        v[0] = x * 0. + 1.;
        v[1] = x;
        let x2 = 2. * x;
        for i in 2..k {
            v[i] = v[i - 1] * x2 - v[i - 2];
        }
    }
    out
}

fn cheb2poly(c: &[f64]) -> Vec<f64> {
    let n = c.len();
    if n < 3 {
        return c.to_vec();
    }
    let (mut c0, mut c1) = (vec![0.; n], vec![0.; n]);
    c0[0] = c[n - 2];
    c1[0] = c[n - 1];
    let shifted = |poly: &[f64]| -> Vec<f64> {
        let mut out = vec![0.; n];
        out[1..].copy_from_slice(&poly[..n - 1]);
        out
    };
    for i in (2..n).rev() {
        let previous = c0;
        c0 = c1.iter().enumerate().map(|(j, &v)| if j == 0 { c[i - 2] - v } else { -v }).collect();
        c1 = previous.iter().zip(shifted(&c1)).map(|(&a, b)| a + b * 2.).collect();
    }
    c0.iter().zip(shifted(&c1)).map(|(&a, b)| a + b).collect()
}

fn lift(features: &Views) -> Result<Option<Vec<f64>>, Failure> {
    let k = features.k;
    if k == 2 || features.rows < k * k * k + 2 {
        return Ok(None);
    }
    let Some((c, gap)) = line(&product(&chebyshev(features)))? else { return Ok(None) };
    if gap > 1e-3 {
        return Ok(None);
    }
    let block = Mat::from_fn(k, 3 * k * k, |m, column| {
        let (axis, rest) = (column / (k * k), column % (k * k));
        let (a, b) = (rest / k, rest % k);
        match axis {
            0 => c[(m * k + a) * k + b],
            1 => c[(a * k + m) * k + b],
            _ => c[(a * k + b) * k + m],
        }
    });
    let f = svd(&block)?;
    if f.s[1] < 1e-7 * f.s[0] || f.s[2] > 1e-3 * f.s[1] {
        return Ok(None);
    }
    let basis = Mat::from_rows(&[cheb2poly(&f.u.col(0)), cheb2poly(&f.u.col(1))]);
    let head = basis.select_cols(&[0, 1]);
    if det(&head)?.abs() < 1e-7 {
        return Ok(None);
    }
    let tail = basis.select_cols(&(2..k).collect::<Vec<_>>());
    Ok(Some(solve_mat(&head, &tail)?.into_vec()))
}

fn basis(v: &[f64], k: usize) -> Mat {
    Mat::from_fn(2, k, |i, j| if j < 2 { f64::from(u8::from(i == j)) } else { v[i * (k - 2) + j - 2] })
}

fn normalized(mut views: Views) -> (Views, Vec<f64>) {
    let mut norms = Vec::with_capacity(views.rows * 3);
    for pair in views.data.as_chunks_mut::<2>().0 {
        let length = (pair[0] * pair[0] + pair[1] * pair[1]).sqrt();
        pair[0] /= length;
        pair[1] /= length;
        norms.push(length);
    }
    (views, norms)
}

fn core(views: Views) -> Result<Option<(Vec<f64>, f64)>, Failure> {
    line(&product(&normalized(views).0))
}

struct Saved {
    v: Vec<f64>,
    u: Views,
    norms: Vec<f64>,
    normal: Vec<(Mat, Vec<f64>)>,
}

struct Projection<'a> {
    a: &'a Views,
    sizes: &'a [usize],
    saved: RefCell<Option<Saved>>,
}

impl Projection<'_> {
    fn compute(&self, v: &[f64]) -> Result<Vec<f64>, Failure> {
        let (u, norms) = normalized(self.a.project(&basis(v, self.a.k)));
        let d = product(&u);
        let mut residual = Vec::with_capacity(self.a.rows);
        let mut normal = Vec::with_capacity(self.sizes.len());
        let mut offset = 0;
        for &size in self.sizes {
            let f = svd(&d.slice_rows(offset, offset + size))?;
            let last = f.s.len() - 1;
            residual.extend(f.u.col_iter(last).map(|x| x * f.s[last]));
            let span = f.u.select_cols(&(0..f.s.len().min(7)).collect::<Vec<_>>());
            normal.push((span, f.vt.row(last).to_vec()));
            offset += size;
        }
        *self.saved.borrow_mut() = Some(Saved { v: v.to_vec(), u, norms, normal });
        Ok(residual)
    }

    fn differential(&self, v: &[f64]) -> Result<Mat, Failure> {
        if self.saved.borrow().as_ref().is_none_or(|saved| saved.v != v) {
            self.compute(v)?;
        }
        let saved = self.saved.borrow();
        let Saved { u, norms, normal, .. } = saved.as_ref().expect("the residuals were just evaluated");
        let (n, k, half) = (self.a.rows, self.a.k, self.a.k - 2);
        let mut result = Mat::zeros(n, 2 * half);
        for j in 0..3 {
            let mut touch = Views { rows: n, k: 2, data: u.data.clone() };
            for i in 0..n {
                let pair = u.vertex(i, j);
                touch.vertex_mut(i, j).copy_from_slice(&[-pair[1], pair[0]]);
            }
            let d = product(&touch);
            let mut offset = 0;
            for (&size, (_, c)) in self.sizes.iter().zip(normal) {
                for i in offset..offset + size {
                    let weight = d.row(i).iter().zip(c).fold(0., |sum, (a, b)| sum + a * b) / norms[i * 3 + j];
                    let perp = touch.vertex(i, j);
                    let tail = &self.a.vertex(i, j)[2..k];
                    let row = result.row_mut(i);
                    for (side, &p) in perp.iter().enumerate() {
                        let direction = p * weight;
                        for (slot, &a) in row[side * half..(side + 1) * half].iter_mut().zip(tail) {
                            *slot += direction * a;
                        }
                    }
                }
                offset += size;
            }
        }
        let mut offset = 0;
        for (&size, (q, _)) in self.sizes.iter().zip(normal) {
            let block = result.slice_rows(offset, offset + size);
            let fitted = q.matmul(&q.t_matmul(&block));
            for i in 0..size {
                for (slot, f) in result.row_mut(offset + i).iter_mut().zip(fitted.row(i)) {
                    *slot -= f;
                }
            }
            offset += size;
        }
        Ok(result)
    }
}

fn minimize<'a>(
    residuals: impl FnMut(&[f64]) -> Result<Vec<f64>, Failure>,
    start: &[f64],
    jac: Box<JacobianFn<'a>>,
    max_nfev: usize,
) -> Result<LsqResult, Failure> {
    let options = LsqOptions {
        jac: Some(jac),
        method: LsqMethod::Lm,
        xtol: Some(2e-14),
        ftol: Some(2e-14),
        gtol: Some(2e-14),
        max_nfev: Some(max_nfev),
        ..LsqOptions::default()
    };
    try_least_squares(residuals, start, &options).map_err(|e| match e {
        TryLsqError::Fun(failure) => failure,
        TryLsqError::Lsq(e) => Failure::LeastSquares(e),
    })
}

type Refined = (Mat, Vec<Vec<f64>>);

fn refine(features: &[Views], start: &[f64], polynomial: bool) -> Result<Option<Refined>, Failure> {
    let k = features[0].k;
    let h = 2 * (k - 2);
    if h == 0 {
        let mut blocks = Vec::with_capacity(features.len());
        for a in features {
            blocks.push(core(Views { rows: a.rows, k, data: a.data.clone() })?);
        }
        let Some(blocks) = blocks.into_iter().collect::<Option<Vec<_>>>() else { return Ok(None) };
        if blocks.iter().any(|b| b.1 > 1e-6) {
            return Ok(None);
        }
        return Ok(Some((Mat::identity(2), blocks.into_iter().map(|b| b.0).collect())));
    }
    let n: usize = features.iter().map(|a| a.rows).sum();
    if n <= 7 * features.len() + h {
        return Ok(None);
    }
    let sizes: Vec<usize> = features.iter().map(|a| a.rows).collect();
    let joined;
    let a = if features.len() > 1 {
        joined = Views { rows: n, k, data: features.iter().flat_map(|a| a.data.iter().copied()).collect() };
        &joined
    } else {
        &features[0]
    };
    let problem = Projection { a, sizes: &sizes, saved: RefCell::new(None) };
    let differential = |v: &[f64]| problem.differential(v).expect("the residuals exist at this point");
    let mut start = start.to_vec();
    if polynomial {
        let fixed = start[..h / 2].to_vec();
        let inject = |v: &[f64]| [&fixed[..], v].concat();
        let tail = |v: &[f64]| differential(&inject(v)).select_cols(&(h / 2..h).collect::<Vec<_>>());
        let pilot = minimize(|v| problem.compute(&inject(v)), &start[h / 2..], Box::new(tail), 32)?;
        start = inject(&pilot.x);
    }
    let fit = minimize(|v| problem.compute(v), &start, Box::new(differential), if polynomial { 96 } else { 32 })?;
    if !(norm(&fit.fun) < 1e-8 * (n as f64).sqrt()) {
        return Ok(None);
    }
    let s = svdvals(&fit.jac)?;
    let (largest, smallest) = (s[0], s[s.len() - 1]);
    if smallest < 1e-10 * largest {
        return Ok(None);
    }
    let w = basis(&fit.x, k);
    let mut lines = Vec::with_capacity(features.len());
    for a in features {
        lines.push(core(a.project(&w))?);
    }
    let Some(lines) = lines.into_iter().collect::<Option<Vec<_>>>() else { return Ok(None) };
    if lines.iter().any(|b| b.1 > 1e-4) {
        return Ok(None);
    }
    Ok(Some((w, lines.into_iter().map(|b| b.0).collect())))
}

fn make(w: &Mat, cores: &[Vec<f64>], data: &[Mat], link: usize, center: f64, scale: f64, tolerance: f64) -> Result<Option<Vec<Law>>, Failure> {
    let chart = Arc::new(Coordinate::Pencil(Chart::new(link, center, scale, w.row(1).to_vec(), w.row(0).to_vec())?));
    let mut laws = Vec::with_capacity(cores.len());
    for (c, rows) in cores.iter().zip(data) {
        let length = norm(c);
        let c: Vec<f64> = c.iter().map(|v| v / length).collect();
        if !concise(&c)? {
            return Ok(None);
        }
        let law = Law::new(chart.clone(), c.try_into().expect("a 2x2x2 tensor"))?;
        if !(error(&law.apply(&rows.col(0), &rows.col(1))?, &rows.col(2)) <= tolerance) {
            return Ok(None);
        }
        laws.push(law);
    }
    Ok(Some(laws))
}

type Linked = (usize, f64, f64, Vec<Vec<f64>>);

pub(crate) fn fit_chart(data: &[Mat], degree: usize, tolerance: f64) -> Result<Option<Vec<Law>>, Failure> {
    if data.iter().any(|a| a.cols() != 3) {
        return Err(Failure::Value("expected triples of two operands and a result"));
    }
    let mut linked: Vec<Linked> = Vec::new();
    for link in 0..links() {
        let rows: Vec<Vec<f64>> = data.iter().map(|a| link_forward(link, a.as_slice())).collect();
        if !rows.iter().all(|a| a.iter().all(|v| v.is_finite())) {
            continue;
        }
        if rows.is_empty() || rows.iter().any(Vec::is_empty) {
            return Err(Failure::Value("expected at least one triple per operation"));
        }
        let all = || rows.iter().flatten().copied();
        let (lo, hi) = (all().fold(f64::INFINITY, f64::min), all().fold(f64::NEG_INFINITY, f64::max));
        let (center, scale) = (0.5 * lo + 0.5 * hi, 0.5 * hi - 0.5 * lo);
        if 0. < scale && scale < f64::INFINITY {
            let normalized = rows.iter().map(|a| a.iter().map(|v| (v - center) / scale).collect()).collect();
            linked.push((link, center, scale, normalized));
        }
    }
    for d in 1..=degree {
        for (link, center, scale, normalized) in &linked {
            let features: Vec<Views> = normalized.iter().map(|a| rows(a, d)).collect();
            let mut seeds: Vec<(Vec<f64>, bool)> = Vec::new();
            let mut richest: Vec<&Views> = features.iter().collect();
            richest.sort_by_key(|a| std::cmp::Reverse(a.rows));
            for a in richest {
                if let Some(seed) = lift(a)? {
                    seeds.push((seed, false));
                    break;
                }
            }
            let origin = vec![0.; 2 * (d - 1)];
            if d >= 3 {
                seeds.push((origin.clone(), true));
            }
            seeds.push((origin.clone(), false));
            if d >= 3 {
                for curvature in [0.5, -0.5 / d as f64] {
                    let mut v = origin.clone();
                    v[0] = 0.25;
                    v[2 * (d - 1) - 1] = curvature;
                    seeds.push((v, false));
                }
            }
            for (seed, polynomial) in seeds {
                let attempt = || -> Result<Option<Vec<Law>>, Failure> {
                    let Some((w, cores)) = refine(&features, &seed, polynomial)? else { return Ok(None) };
                    make(&w, &cores, data, *link, *center, *scale, tolerance)
                };
                if let Ok(Some(laws)) = attempt() {
                    return Ok(Some(laws));
                }
            }
        }
    }
    Ok(None)
}

pub(crate) fn read_law(chart: &Arc<Coordinate>, triples: &Mat, tolerance: f64) -> Result<Option<Law>, Failure> {
    if triples.cols() != 3 {
        return Err(Failure::Value("expected triples of two operands and a result"));
    }
    let operands = chart.encode(triples.as_slice())?;
    let Some((tensor, _)) = core(Views::pairs(&operands))? else { return Ok(None) };
    if !concise(&tensor)? {
        return Ok(None);
    }
    let law = Law::new(chart.clone(), tensor.try_into().expect("a 2x2x2 tensor"))?;
    let predicted = law.apply(&triples.col(0), &triples.col(1))?;
    Ok((error(&predicted, &triples.col(2)) <= tolerance).then_some(law))
}
