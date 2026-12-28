use eqfind_core::linalg::{LinAlgError, dot, lstsq, lstsq_gelsy, mean, norm, ptp, qr, solve};
use eqfind_core::{Expr, Mat};
use eqfind_observable::observables::{monomials, words};
use eqfind_ring::lm::{self, Residuals};
use eqfind_vector::vector::jet;

use crate::race::{Abandon, race};
use crate::support::{average_linkage, col_means, cut_tree, min_nan, row_null_space};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Hub {
    Saturate,
    Root,
    Sin,
    Tanh,
}

impl Hub {
    const ALL: [Hub; 4] = [Hub::Saturate, Hub::Root, Hub::Sin, Hub::Tanh];
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Gate {
    Tanh,
    Saturate,
    Atan,
    Exp,
    Sin,
}

impl Gate {
    const ALL: [Gate; 5] = [Gate::Tanh, Gate::Saturate, Gate::Atan, Gate::Exp, Gate::Sin];

    #[inline]
    fn image(self, x: f64) -> (f64, f64) {
        match self {
            Gate::Tanh => {
                let f = x.tanh();
                (f, 1. - f * f)
            }
            Gate::Saturate => {
                let h = 1f64.hypot(x);
                (x / h, 1. / h.powf(3.))
            }
            Gate::Atan => (x.atan(), 1. / (1. + x * x)),
            Gate::Exp => {
                let f = x.exp();
                (f, f)
            }
            Gate::Sin => (x.sin(), x.cos()),
        }
    }

    fn render(self, t: &Expr) -> Expr {
        match self {
            Gate::Tanh => t.tanh(),
            Gate::Saturate => t / (1 + t * t).sqrt(),
            Gate::Atan => t.atan(),
            Gate::Exp => t.exp(),
            Gate::Sin => t.sin(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Error {
    Value(&'static str),
    LinAlg(LinAlgError),
}

impl From<LinAlgError> for Error {
    fn from(e: LinAlgError) -> Self {
        Error::LinAlg(e)
    }
}

fn blocks(x: &Mat, t: &[f64]) -> Result<Option<[Vec<usize>; 3]>, Error> {
    let (n, d) = x.shape();
    if d == 3 {
        return Ok(Some([vec![0], vec![1], vec![2]]));
    }
    let r = if d <= 5 { 4 } else { 3 };
    let terms = words(d, r);
    let rows = n.min(128);
    let (a, grad) = jet(x, &terms, rows);
    let coef = lstsq(&a, t, Some(1e-9))?.x;
    let mut g = Mat::zeros(rows, d);
    for (row, slopes) in grad.iter().enumerate() {
        g.row_mut(row).copy_from_slice(&slopes.matvec(&coef));
    }
    let center = col_means(&g);
    for row in 0..rows {
        for (v, c) in g.row_mut(row).iter_mut().zip(&center) {
            *v -= c;
        }
    }
    let lengths = g.col_norms();
    let least = min_nan(&lengths);
    let most = lengths.iter().copied().reduce(|m, v| if v > m { v } else { m }).unwrap_or(0.);
    if least < 1e-7 * most {
        return Ok(None);
    }
    for row in 0..rows {
        for (v, l) in g.row_mut(row).iter_mut().zip(&lengths) {
            *v /= l;
        }
    }
    let gram = g.gram();
    let mut distance = Vec::with_capacity(d * (d - 1) / 2);
    for i in 0..d {
        for j in i + 1..d {
            distance.push((1. - gram[(i, j)].abs()).clamp(0., 1.));
        }
    }
    if !distance.iter().all(|v| v.is_finite()) {
        return Err(Error::Value("The condensed distance matrix must contain only finite values."));
    }
    let labels = cut_tree(&average_linkage(&distance, d), d, 3);
    let group = |k: usize| (0..d).filter(|&i| labels[i] == k).collect::<Vec<_>>();
    Ok(Some([group(0), group(1), group(2)]))
}

struct Proposal {
    loss: f64,
    axes: [Vec<usize>; 3],
    weights: [Vec<f64>; 3],
}

fn separators(x: &Mat, t: &[f64]) -> Result<Vec<Proposal>, Error> {
    let (n, d) = x.shape();
    let Some(groups) = blocks(x, t)? else { return Ok(Vec::new()) };
    let affine = Mat::from_fn(n, d + 1, |i, j| if j < d { x[(i, j)] } else { 1. });
    let slopes = lstsq(&affine, t, Some(1e-9))?.x;
    let mut proposals: Vec<Proposal> = Vec::new();
    for equal in [true, false] {
        let mut weights: Vec<Vec<f64>> = Vec::with_capacity(3);
        for g in &groups {
            let mut w: Vec<f64> = g.iter().map(|&i| slopes[i]).collect();
            if equal {
                for v in &mut w {
                    *v = if *v < 0. { -1. } else { 1. };
                }
            }
            let size: f64 = w.iter().map(|v| v.abs()).sum();
            if size < 1e-11 {
                return Ok(Vec::new());
            }
            for v in &mut w {
                *v /= size;
            }
            weights.push(w);
        }
        let z = Mat::from_fn(n, 3, |row, k| groups[k].iter().zip(&weights[k]).map(|(&i, w)| x[(row, i)] * w).sum());
        let pairs = [[0, 1], [1, 2], [2, 0]];
        let charts: Vec<Mat> = pairs.iter().map(|pair| monomials(&z.select_cols(pair), 5)).collect();
        for i in 0..3 {
            let h = Mat::hstack(&[&charts[i], &charts[(i + 2) % 3]]);
            let c = lstsq_gelsy(&h, t, Some(1e-10))?.x;
            let fitted = h.matvec(&c);
            let loss = norm(&fitted.iter().zip(t).map(|(f, t)| f - t).collect::<Vec<_>>());
            if loss < 0.04 {
                let order = [i, (i + 1) % 3, (i + 2) % 3];
                proposals.push(Proposal { loss, axes: order.map(|j| groups[j].clone()), weights: order.map(|j| weights[j].clone()) });
            }
        }
        if d == 3 {
            break;
        }
    }
    proposals.sort_by(|a, b| a.loss.partial_cmp(&b.loss).unwrap_or(std::cmp::Ordering::Equal));
    let mut distinct: Vec<Proposal> = Vec::new();
    for proposal in proposals {
        if !distinct.iter().any(|p| p.axes == proposal.axes) {
            distinct.push(proposal);
        }
        if distinct.len() == 2 {
            break;
        }
    }
    Ok(distinct)
}

struct Panel {
    base: Vec<f64>,
    extra: Mat,
    at: usize,
}

struct Model<'a> {
    panel: &'a [Panel; 3],
    t: &'a [f64],
    hub: Hub,
    gates: [Gate; 2],
    valid: bool,
    arg: [Vec<f64>; 3],
    z: Vec<f64>,
    dz: Vec<f64>,
    zp: Vec<f64>,
    slope: [Vec<f64>; 2],
    q: Mat,
    co: [f64; 3],
    theta: Vec<f64>,
    jac: Mat,
    initial: Option<Vec<f64>>,
    design: Mat,
}

impl<'a> Model<'a> {
    fn new(panel: &'a [Panel; 3], t: &'a [f64], hub: Hub, gates: [Gate; 2], width: usize) -> Model<'a> {
        let n = t.len();
        let blank = || vec![0.; n];
        Model {
            panel,
            t,
            hub,
            gates,
            valid: false,
            arg: [blank(), blank(), blank()],
            z: blank(),
            dz: blank(),
            zp: blank(),
            slope: [blank(), blank()],
            q: Mat::zeros(0, 0),
            co: [0.; 3],
            theta: vec![0.; width],
            jac: Mat::zeros(n, width),
            initial: None,
            design: Mat::zeros(n, 3),
        }
    }

    fn shared(&mut self, k: f64) -> bool {
        let p = &self.arg[0];
        match self.hub {
            Hub::Root => {
                let mut least = f64::INFINITY;
                let mut nan = false;
                for &v in p {
                    let s = 1. + k * v;
                    nan |= s.is_nan();
                    least = least.min(s);
                }
                if !nan && least <= 1e-9 {
                    return false;
                }
                for (((z, dz), zp), &v) in self.z.iter_mut().zip(&mut self.dz).zip(&mut self.zp).zip(p) {
                    let q = (1. + k * v).sqrt();
                    *z = 2. * v / (1. + q);
                    *dz = -*z * *z / (4. * q);
                    *zp = 1. / q;
                }
            }
            Hub::Saturate => {
                let mut least = f64::INFINITY;
                let mut nan = false;
                for &v in p {
                    let s = 1. + k * v * v;
                    nan |= s.is_nan();
                    least = least.min(s);
                }
                if !nan && least <= 1e-9 {
                    return false;
                }
                for (((z, dz), zp), &v) in self.z.iter_mut().zip(&mut self.dz).zip(&mut self.zp).zip(p) {
                    let q = (1. + k * v * v).sqrt();
                    *z = v / q;
                    *dz = -0.5 * z.powf(3.);
                    *zp = 1. / q.powf(3.);
                }
            }
            Hub::Sin | Hub::Tanh => {
                if k.abs() < 1e-6 {
                    return false;
                }
                let gate = if self.hub == Hub::Sin { Gate::Sin } else { Gate::Tanh };
                for (((z, dz), zp), &v) in self.z.iter_mut().zip(&mut self.dz).zip(&mut self.zp).zip(p) {
                    let (f, df) = gate.image(k * v);
                    *z = f / k;
                    *dz = (v * df - *z) / k;
                    *zp = df;
                }
            }
        }
        true
    }

    fn evaluate(&mut self, theta: &[f64], out: &mut [f64]) -> bool {
        self.valid = false;
        let n = self.t.len();
        for (arg, panel) in self.arg.iter_mut().zip(self.panel) {
            let tilt = &theta[panel.at..panel.at + panel.extra.cols()];
            for row in 0..n {
                arg[row] = panel.base[row] + dot(panel.extra.row(row), tilt);
            }
        }
        let (k, l, m, nn, h, r, s, u, v) = (theta[0], theta[1], theta[2], theta[3], theta[4], theta[5], theta[6], theta[7], theta[8]);
        if !self.shared(k) {
            return false;
        }
        let [f, g] = self.gates;
        let (bias_left, bias_right) = (if f != Gate::Exp { h } else { 0. }, if g != Gate::Exp { v } else { 0. });
        let design = &mut self.design;
        let (mut peak_left, mut peak_right) = (0f64, 0f64);
        let (mut nan_left, mut nan_right) = (false, false);
        for row in 0..n {
            let (a, b, z) = (self.arg[1][row], self.arg[2][row], self.z[row]);
            let left = l * a + (m + nn * a) * z + bias_left;
            let right = r * b + (s + u * b) * z + bias_right;
            nan_left |= left.is_nan();
            nan_right |= right.is_nan();
            peak_left = peak_left.max(left.abs());
            peak_right = peak_right.max(right.abs());
            self.slope[0][row] = left;
            self.slope[1][row] = right;
        }
        let peak_left = if nan_left { f64::NAN } else { peak_left };
        let peak_right = if nan_right { f64::NAN } else { peak_right };
        let peak = if peak_right > peak_left { peak_right } else { peak_left };
        if peak > 30. {
            return false;
        }
        for row in 0..n {
            let (value_left, slope_left) = f.image(self.slope[0][row]);
            let (value_right, slope_right) = g.image(self.slope[1][row]);
            let line = design.row_mut(row);
            line[0] = 1.;
            line[1] = value_left;
            line[2] = value_right;
            self.slope[0][row] = slope_left;
            self.slope[1][row] = slope_right;
        }
        let (q, upper) = qr(design);
        let mut least = upper[(0, 0)].abs();
        for i in 1..3 {
            let v = upper[(i, i)].abs();
            if v < least {
                least = v;
            }
        }
        if least < 1e-10 {
            return false;
        }
        let Ok(co) = solve(&upper, &q.tmatvec(self.t)) else { return false };
        for row in 0..n {
            out[row] = dot(design.row(row), &co) - self.t[row];
        }
        self.co = [co[0], co[1], co[2]];
        self.q = q;
        self.theta.copy_from_slice(theta);
        self.valid = true;
        true
    }

    fn differentiate(&mut self) {
        let n = self.t.len();
        let theta = &self.theta;
        let (l, m, nn, r, s, u) = (theta[1], theta[2], theta[3], theta[5], theta[6], theta[7]);
        let [f, g] = self.gates;
        for row in 0..n {
            let (a, b, z) = (self.arg[1][row], self.arg[2][row], self.z[row]);
            let dl = self.co[1] * self.slope[0][row];
            let dr = self.co[2] * self.slope[1][row];
            let joint = (m + nn * a) * dl + (s + u * b) * dr;
            let line = self.jac.row_mut(row);
            line[0] = joint * self.dz[row];
            line[1] = dl * a;
            line[2] = dl * z;
            line[3] = dl * a * z;
            line[4] = if f != Gate::Exp { dl } else { 0. };
            line[5] = dr * b;
            line[6] = dr * z;
            line[7] = dr * b * z;
            line[8] = if g != Gate::Exp { dr } else { 0. };
            let scales = [joint * self.zp[row], dl * (l + nn * z), dr * (r + u * z)];
            for (panel, scale) in self.panel.iter().zip(scales) {
                for (o, &e) in line[panel.at..].iter_mut().zip(panel.extra.row(row)) {
                    *o = scale * e;
                }
            }
        }
        let shadow = self.q.matmul(&self.q.t_matmul(&self.jac));
        for (v, s) in self.jac.as_mut_slice().iter_mut().zip(shadow.as_slice()) {
            *v -= s;
        }
    }
}

impl Residuals for Model<'_> {
    fn residuals(&mut self, x: &[f64], out: &mut [f64]) {
        if let Some(initial) = self.initial.take() {
            out.copy_from_slice(&initial);
        } else if !self.evaluate(x, out) {
            out.fill(2.);
        }
    }

    fn jacobian(&mut self, out: &mut [f64]) {
        if !self.valid {
            out.fill(0.);
            return;
        }
        self.differentiate();
        let n = self.t.len();
        for row in 0..n {
            for (c, &v) in self.jac.row(row).iter().enumerate() {
                out[row + n * c] = v;
            }
        }
    }
}

#[derive(Clone, Debug)]
struct Fit {
    loss: f64,
    hub: Hub,
    gates: [Gate; 2],
    theta: Vec<f64>,
    co: [f64; 3],
}

fn fit(panel: &[Panel; 3], t: &[f64], hub: Hub, gates: [Gate; 2], steps: usize, initial: Option<&[f64]>, width: usize) -> Result<Option<Fit>, Error> {
    let n = t.len();
    let start = match initial {
        Some(theta) => theta.to_vec(),
        None => {
            let mut theta = vec![0.; width];
            theta[..9].copy_from_slice(&[if hub == Hub::Root { 0.3 } else { 0.7 }, 1., 0.35, 0., 0., 1., 0.35, 0., 0.]);
            theta
        }
    };
    let mut model = Model::new(panel, t, hub, gates, width);
    let mut residual = vec![0.; n];
    if !model.evaluate(&start, &mut residual) {
        return Ok(None);
    }
    if !residual.iter().all(|v| v.is_finite()) {
        return Err(Error::Value("Residuals are not finite in the initial point."));
    }
    model.initial = Some(residual);
    let options = lm::Options { ftol: 1e-13, xtol: 1e-13, gtol: 1e-13, max_nfev: steps };
    let Some(solution) = lm::least_squares(&mut model, &start, n, &options) else {
        return Err(Error::Value("Residuals are not finite in the initial point."));
    };
    let mut residual = solution.fun;
    if (!model.valid || model.theta.iter().zip(&solution.x).any(|(a, b)| a.to_bits() != b.to_bits())) && !model.evaluate(&solution.x, &mut residual) {
        return Ok(None);
    }
    Ok(Some(Fit { loss: norm(&residual), hub, gates, theta: solution.x, co: model.co }))
}

fn number(v: f64) -> Expr {
    if v.abs() < 1e-12 { Expr::zero() } else { Expr::float(v) }
}

fn decode(axes: &[Vec<usize>; 3], weights: &[Vec<f64>; 3], frames: &[Mat; 3], panel: &[Panel; 3], fit: &Fit, center: f64, scale: f64) -> Option<Expr> {
    let letter = |i: usize| Expr::symbol(&format!("u{i}"));
    let (z, a1, b1) = (letter(0), letter(1), letter(2));
    let mut directions = Vec::with_capacity(3);
    for i in 0..3 {
        let tilt = &fit.theta[panel[i].at..panel[i].at + frames[i].cols()];
        let moved = frames[i].matvec(tilt);
        directions.push(Expr::sum(axes[i].iter().zip(weights[i].iter().zip(&moved)).map(|(&j, (w, t))| number(w + t) * Expr::sym(j))));
    }
    let (p, a, b) = (&directions[0], &directions[1], &directions[2]);
    let c: Vec<Expr> = fit.theta[..9].iter().map(|&v| number(v)).collect();
    let (k, l, m, n, h, r, s, u, v) = (&c[0], &c[1], &c[2], &c[3], &c[4], &c[5], &c[6], &c[7], &c[8]);
    let dead = |x: &Expr, y: &Expr| x.is_zero() && y.is_zero();
    if dead(l, n) || dead(r, u) || dead(m, n) || dead(s, u) {
        return None;
    }
    let hub = match fit.hub {
        Hub::Root => 2 * p / (1 + (1 + k * p).sqrt()),
        Hub::Saturate => p / (1 + k * p * p).sqrt(),
        Hub::Sin => (k * p).sin() / k,
        Hub::Tanh => (k * p).tanh() / k,
    };
    let [f, g] = fit.gates;
    let bias = |gate: Gate, value: &Expr| if gate != Gate::Exp { value.clone() } else { Expr::zero() };
    let left = f.render(&(l * a + (m + n * a) * &z + bias(f, h)));
    let right = g.render(&(r * b + (s + u * b) * &z + bias(g, v)));
    let readout = Expr::float(center) + Expr::float(scale) * (number(fit.co[0]) + number(fit.co[1]) * &a1 + number(fit.co[2]) * &b1);
    let branch_left = left.subs(&z, &hub);
    let branch_right = right.subs(&z, &hub);
    Some(readout.transform(&|e| {
        if *e == a1 {
            Some(branch_left.clone())
        } else if *e == b1 {
            Some(branch_right.clone())
        } else {
            None
        }
    }))
}

pub(crate) fn recover_within(x: &Mat, y: &[f64], abandoned: &Abandon) -> Result<Option<Expr>, Error> {
    let (n, d) = x.shape();
    if !(3..=8).contains(&d) || n < 140.max(32 * d) || ptp(y) == 0. {
        return Ok(None);
    }
    let center = mean(y);
    let centered: Vec<f64> = y.iter().map(|v| v - center).collect();
    let scale = norm(&centered);
    let t: Vec<f64> = centered.iter().map(|v| v / scale).collect();
    let letters: Vec<(Hub, [Gate; 2])> =
        Hub::ALL.iter().flat_map(|&hub| Gate::ALL.iter().flat_map(move |&f| Gate::ALL.iter().map(move |&g| (hub, [f, g])))).collect();
    for Proposal { axes, weights, .. } in separators(x, &t)? {
        let mut offset = 9;
        let mut frames = Vec::with_capacity(3);
        let mut panel = Vec::with_capacity(3);
        for (ids, w) in axes.iter().zip(&weights) {
            let frame = row_null_space(w);
            let sub = x.select_cols(ids);
            panel.push(Panel { base: sub.matvec(w), extra: sub.matmul(&frame), at: offset });
            offset += frame.cols();
            frames.push(frame);
        }
        let width = offset;
        let (Ok(frames), Ok(panel)) = (<[Mat; 3]>::try_from(frames), <[Panel; 3]>::try_from(panel)) else { unreachable!("three blocks") };
        let (fits, exact) = race::<_, Error>(letters.len(), abandoned, &|k, _| {
            let (hub, gates) = letters[k];
            let trial = fit(&panel, &t, hub, gates, 16, None, width)?;
            let exact = trial.as_ref().is_some_and(|fit| fit.loss < 1e-10);
            Ok((trial, exact))
        })?;
        let mut trials: Vec<Fit> = fits.into_iter().flatten().collect();
        if exact {
            let trial = trials.last().expect("the exact fit");
            return Ok(decode(&axes, &weights, &frames, &panel, trial, center, scale));
        }
        trials.sort_by(|a, b| a.loss.partial_cmp(&b.loss).unwrap_or(std::cmp::Ordering::Equal));
        let close = trials.iter().take(6).take_while(|seed| !(seed.loss > 0.02)).count();
        let (fits, exact) = race::<_, Error>(close, abandoned, &|k, _| {
            let seed = &trials[k];
            let trial = fit(&panel, &t, seed.hub, seed.gates, 80, Some(&seed.theta), width)?;
            let exact = trial.as_ref().is_some_and(|fit| fit.loss < 1e-10);
            Ok((trial, exact))
        })?;
        if exact {
            let trial = fits.into_iter().last().flatten().expect("the exact fit");
            return Ok(decode(&axes, &weights, &frames, &panel, &trial, center, scale));
        }
        if abandoned() {
            break;
        }
    }
    Ok(None)
}
