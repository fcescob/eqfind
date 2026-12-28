use std::f64::consts::FRAC_PI_2;
use std::rc::Rc;

use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::{max_abs, mean, median, ptp, std};
use eqfind_core::{Expr, Mat, Num};

use crate::support::{Cols, comb, max, min, min_abs};

fn count(k: usize) -> usize {
    (k + 1) * (k + 2) / 2
}

fn index(i: usize, j: usize) -> usize {
    let degree = i + j;
    degree * (degree + 1) / 2 + j
}

fn words(k: usize) -> Vec<(usize, usize)> {
    (0..=k).flat_map(|degree| (0..=degree).map(move |j| (degree - j, j))).collect()
}

fn powers_into(u: &[f64], v: &[f64], k: usize, out: &mut Cols) {
    let n = u.len();
    out.reshape(n, count(k));
    out.col_mut(0).fill(1.);
    for degree in 1..=k {
        let (base, below) = (count(degree - 1), count(degree - 1) - degree);
        for j in 0..=degree {
            let (source, by) = if j < degree { (below + j, u) } else { (below + j - 1, v) };
            let (before, column) = out.split(base + j);
            for ((o, &s), &b) in column.iter_mut().zip(&before[source * n..(source + 1) * n]).zip(by) {
                *o = b * s;
            }
        }
    }
}

pub(super) fn powers(u: &[f64], v: &[f64], k: usize) -> Cols {
    let mut out = Cols::default();
    powers_into(u, v, k, &mut out);
    out
}

fn product_into(out: &mut [f64], a: &[f64], b: &[f64]) {
    for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
        *o = x * y;
    }
}

fn derivatives(k: usize) -> [(Vec<usize>, Vec<f64>); 2] {
    let lower = if k == 0 { Vec::new() } else { words(k - 1) };
    [
        (lower.iter().map(|&(i, j)| index(i + 1, j)).collect(), lower.iter().map(|&(i, _)| i as f64 + 1.).collect()),
        (lower.iter().map(|&(i, j)| index(i, j + 1)).collect(), lower.iter().map(|&(_, j)| j as f64 + 1.).collect()),
    ]
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Link {
    Identity,
    Radical,
    NegativeRadical,
    SignedRadical,
    Exponential,
    NegativeExponential,
    ShiftedExponential,
    Logarithm,
    Atan,
    Tanh,
    Sine,
}

impl Link {
    pub(super) fn name(self) -> &'static str {
        match self {
            Link::Identity => "identity",
            Link::Radical => "radical",
            Link::NegativeRadical => "negative radical",
            Link::SignedRadical => "signed radical",
            Link::Exponential => "exponential",
            Link::NegativeExponential => "negative exponential",
            Link::ShiftedExponential => "log of shifted exponential",
            Link::Logarithm => "logarithm",
            Link::Atan => "atan",
            Link::Tanh => "tanh",
            Link::Sine => "sine",
        }
    }

    fn decode(self, h: Expr) -> Expr {
        match self {
            Link::Identity | Link::SignedRadical => h,
            Link::ShiftedExponential => (Expr::one() + h.exp()).log(),
            Link::NegativeExponential => -h.exp(),
            Link::NegativeRadical => -h.sqrt(),
            Link::Exponential => h.exp(),
            Link::Radical => h.sqrt(),
            Link::Logarithm => h.log(),
            Link::Atan => h.atan(),
            Link::Tanh => h.tanh(),
            Link::Sine => h.sin(),
        }
    }
}

#[derive(Debug)]
pub(super) struct Response {
    pub y: Vec<f64>,
    pub shift: f64,
    pub scale: f64,
    pub link: Link,
}

pub(super) fn response(y: &[f64], link: Link) -> Option<Response> {
    let mut scale = std(y);
    if !scale.is_finite() || scale <= 1e-13 * max_abs(y) {
        return None;
    }
    let mut center = mean(y);
    if link == Link::Identity {
        let middle = median(y);
        let spread = median(&y.iter().map(|v| (v - middle).abs()).collect::<Vec<_>>());
        if spread != 0. && scale > 3. * spread {
            (center, scale) = (middle, 2. * spread);
        }
    }
    Some(Response { y: y.iter().map(|v| (v - center) / scale).collect(), shift: center, scale, link })
}

pub(super) fn responses(y: &[f64]) -> Vec<Rc<Response>> {
    let mut out = Vec::new();
    let mut push = |values: Vec<f64>, link: Link| out.extend(response(&values, link).map(Rc::new));
    let (low, high, peak) = (min(y), max(y), max_abs(y));
    if y.iter().all(|v| *v >= 0.) || y.iter().all(|v| *v <= 0.) {
        let negative = high <= 0.;
        push(y.iter().map(|v| v * v).collect(), if negative { Link::NegativeRadical } else { Link::Radical });
        if min_abs(y) != 0. {
            push(y.iter().map(|v| v.abs().ln()).collect(), if negative { Link::NegativeExponential } else { Link::Exponential });
        }
        if low > 0. && high < 40. {
            push(y.iter().map(|v| v.exp_m1().ln()).collect(), Link::ShiftedExponential);
        }
    } else {
        push(y.iter().map(|v| v * v).collect(), Link::SignedRadical);
    }
    if ptp(y) < 40. {
        push(y.iter().map(|v| v.exp()).collect(), Link::Logarithm);
    }
    if peak < FRAC_PI_2 {
        push(y.iter().map(|v| v.tan()).collect(), Link::Atan);
    }
    if peak < 1. {
        push(y.iter().map(|v| v.atanh()).collect(), Link::Tanh);
        push(y.iter().map(|v| v.asin()).collect(), Link::Sine);
    }
    out
}

fn snapped(x: f64) -> Expr {
    if let Some(q) = limit_denominator(x, 96)
        && (q.to_f64() - x).abs() <= 5e-12 * x.abs()
    {
        return Expr::num(Num::Rat(q));
    }
    Expr::float(x)
}

pub(super) fn sum(beta: &[f64], terms: &[Expr], tol: f64) -> Expr {
    let cutoff = tol * max_abs(beta);
    Expr::sum(beta.iter().zip(terms).filter(|(c, _)| c.abs() > cutoff).map(|(&c, term)| snapped(c) * term))
}

pub(super) fn monomials(coords: &[Expr; 2], k: usize) -> Vec<Expr> {
    words(k).into_iter().map(|(i, j)| coords[0].powi(i as i64) * coords[1].powi(j as i64)).collect()
}

pub(super) fn translate(coeff: &[f64], k: usize, offsets: [f64; 2], factors: [f64; 2]) -> Vec<f64> {
    let mut out = vec![0.; count(k)];
    for (&(i, j), &c) in words(k).iter().zip(coeff) {
        for h in 0..=i {
            for l in 0..=j {
                out[index(h, l)] += c
                    * comb(i, h) as f64
                    * comb(j, l) as f64
                    * factors[0].powf(h as f64)
                    * factors[1].powf(l as f64)
                    * offsets[0].powf((i - h) as f64)
                    * offsets[1].powf((j - l) as f64);
            }
        }
    }
    out
}

#[derive(Default)]
pub(super) struct Design {
    pub a: Cols,
    m: Cols,
    f: Cols,
    df: Cols,
    g: Cols,
    dg: Cols,
    waves: [Vec<Vec<f64>>; 2],
}

pub(super) struct Pencil {
    pub response: Rc<Response>,
    pub top: usize,
    pub bottom: usize,
    pub width: usize,
    weight: Vec<f64>,
    rhs: Vec<f64>,
    slopes: [[(Vec<usize>, Vec<f64>); 2]; 2],
}

impl Pencil {
    pub(super) fn new(response: Rc<Response>, top: usize, bottom: usize) -> Pencil {
        let (weight, rhs) = if bottom == 0 {
            (Vec::new(), Vec::new())
        } else {
            let weight: Vec<f64> = response.y.iter().map(|t| 1. / 1f64.hypot(*t)).collect();
            let rhs = response.y.iter().zip(&weight).map(|(t, w)| t * w).collect();
            (weight, rhs)
        };
        Pencil { response, top, bottom, width: count(top), weight, rhs, slopes: [derivatives(top), derivatives(bottom)] }
    }

    fn rhs(&self) -> &[f64] {
        if self.bottom == 0 { &self.response.y } else { &self.rhs }
    }

    fn design(&self, u: &[f64], v: &[f64], out: &mut Design) {
        if self.bottom == 0 {
            return powers_into(u, v, self.top, &mut out.a);
        }
        let Design { a, m, .. } = out;
        powers_into(u, v, self.top.max(self.bottom), m);
        let tail = count(self.bottom) - 1;
        a.reshape(u.len(), self.width + tail);
        for c in 0..self.width {
            product_into(a.col_mut(c), m.col(c), &self.weight);
        }
        for c in 0..tail {
            for ((o, &x), &t) in a.col_mut(self.width + c).iter_mut().zip(m.col(1 + c)).zip(&self.rhs) {
                *o = -x * t;
            }
        }
    }

    fn jac(&self, design: &Design, beta: &[f64]) -> [Vec<f64>; 2] {
        let m = if self.bottom == 0 { &design.a } else { &design.m };
        [0, 1].map(|axis| {
            let (from, power) = &self.slopes[0][axis];
            let above: Vec<f64> = from.iter().zip(power).map(|(&i, w)| beta[i] * w).collect();
            let mut z = m.combine(0, &above);
            if self.bottom != 0 {
                let (from, power) = &self.slopes[1][axis];
                let below: Vec<f64> = from.iter().zip(power).map(|(&j, w)| beta[j + self.width - 1] * w).collect();
                let under = m.combine(0, &below);
                for (((z, &d), &w), &t) in z.iter_mut().zip(&under).zip(&self.weight).zip(&self.rhs) {
                    *z = *z * w - d * t;
                }
            }
            z
        })
    }

    pub(super) fn predict(&self, u: &[f64], v: &[f64], beta: &[f64]) -> Vec<f64> {
        let m = powers(u, v, self.top.max(self.bottom));
        let over = m.combine(0, &beta[..self.width]);
        let under = m.combine(1, &beta[self.width..]);
        over.iter().zip(&under).map(|(p, q)| p / (1. + q)).collect()
    }

    fn express(&self, coords: &[Expr; 2], offsets: [f64; 2], factors: [f64; 2], beta: &[f64], tol: f64) -> Expr {
        let k = self.top.max(self.bottom);
        let mut q = vec![1.];
        q.extend_from_slice(&beta[self.width..]);
        let q = translate(&q, k, offsets, factors);
        let p: Vec<f64> =
            translate(&beta[..self.width], k, offsets, factors).iter().zip(&q).map(|(p, q)| p * self.response.scale + q * self.response.shift).collect();
        let pivot = if q[0].abs() > 1e-4 * max_abs(&q) { q[0] } else { q[argmax_abs(&q)] };
        let terms = monomials(coords, k);
        let scaled = |c: &[f64]| c.iter().map(|v| v / pivot).collect::<Vec<_>>();
        self.response.link.decode(sum(&scaled(&p), &terms, tol) / sum(&scaled(&q), &terms, tol))
    }
}

pub(super) fn argmax_abs(v: &[f64]) -> usize {
    eqfind_core::linalg::argmax(&v.iter().map(|x| x.abs()).collect::<Vec<_>>())
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Kind {
    Poly,
    Trig,
    Exp,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Poly => "poly",
            Kind::Trig => "trig",
            Kind::Exp => "exp",
        }
    }

    fn frame(self, x: &[f64], k: Option<f64>, f: &mut Cols, g: &mut Cols) {
        let width = match self {
            Kind::Poly => 3,
            Kind::Trig => 5,
            Kind::Exp => 4,
        };
        f.reshape(x.len(), width);
        g.reshape(x.len(), width);
        f.col_mut(0).fill(1.);
        f.col_mut(1).copy_from_slice(x);
        g.col_mut(0).fill(0.);
        g.col_mut(1).fill(1.);
        let fill = |target: &mut Cols, column: usize, h: &dyn Fn(f64) -> f64| target.col_mut(column).iter_mut().zip(x).for_each(|(o, &t)| *o = h(t));
        fill(f, 2, &|t| t * t);
        fill(g, 2, &|t| 2. * t);
        let k = k.unwrap_or(0.);
        match self {
            Kind::Poly => {}
            Kind::Trig => {
                fill(f, 3, &|t| (k * t).cos());
                fill(f, 4, &|t| (k * t).sin());
                fill(g, 3, &|t| -k * (k * t).sin());
                fill(g, 4, &|t| k * (k * t).cos());
            }
            Kind::Exp => {
                fill(f, 3, &|t| (k * t).exp());
                fill(g, 3, &|t| k * (k * t).exp());
            }
        }
    }
}

pub(super) struct Characters {
    pub response: Rc<Response>,
    pub kinds: [Kind; 2],
    pub fraction: bool,
}

impl Characters {
    fn rates(&self, rates: &[f64]) -> [Option<f64>; 2] {
        let mut stored = rates.iter().copied();
        self.kinds.map(|kind| if kind == Kind::Poly { None } else { stored.next() })
    }

    fn design(&self, u: &[f64], v: &[f64], rates: &[f64], out: &mut Design) {
        let [k, l] = self.rates(rates);
        let Design { a, m, f, df, g, dg, .. } = out;
        self.kinds[0].frame(u, k, f, df);
        self.kinds[1].frame(v, l, g, dg);
        let wide = f.cols() * g.cols();
        a.reshape(u.len(), wide + if self.fraction { 5 } else { 0 });
        for i in 0..f.cols() {
            for j in 0..g.cols() {
                product_into(a.col_mut(i * g.cols() + j), f.col(i), g.col(j));
            }
        }
        if self.fraction {
            powers_into(u, v, 2, m);
            for c in 0..5 {
                for ((o, &w), &t) in a.col_mut(wide + c).iter_mut().zip(m.col(1 + c)).zip(&self.response.y) {
                    *o = -t * w;
                }
            }
        }
    }

    fn jac(&self, design: &Design, u: &[f64], v: &[f64], rates: &[f64], c: &[f64]) -> ([Vec<f64>; 2], Vec<Vec<f64>>) {
        let Design { f, df, g, dg, .. } = design;
        let (rows, left, right) = (u.len(), f.cols(), g.cols());
        let [k, l] = self.rates(rates);
        let (mut du, mut ku) = (vec![0.; rows], vec![0.; rows]);
        let (mut dv, mut lv) = (vec![0.; rows], vec![0.; rows]);
        let mut across = vec![0.; rows];
        let add = |slope: &mut [f64], moved: &mut [f64], derivative: &[f64], across: &[f64], free: bool| {
            for r in 0..rows {
                let term = derivative[r] * across[r];
                slope[r] += term;
                if free {
                    moved[r] += term;
                }
            }
        };
        for i in 0..left {
            across.fill(0.);
            g.accumulate(0, &c[i * right..(i + 1) * right], 0..rows, &mut across);
            add(&mut du, &mut ku, df.col(i), &across, i >= 3);
        }
        let mut weights = vec![0.; left];
        for j in 0..right {
            weights.iter_mut().enumerate().for_each(|(i, w)| *w = c[i * right + j]);
            across.fill(0.);
            f.accumulate(0, &weights, 0..rows, &mut across);
            add(&mut dv, &mut lv, dg.col(j), &across, j >= 3);
        }
        let mut extra = Vec::new();
        for (frequency, moved, field) in [(k, ku, u), (l, lv, v)] {
            if let Some(frequency) = frequency {
                extra.push(moved.iter().zip(field).map(|(t, z)| t * z / frequency).collect());
            }
        }
        if self.fraction {
            let [a, b, d, e, f] = c[c.len() - 5..] else { unreachable!("five denominator coefficients") };
            let y = &self.response.y;
            for r in 0..rows {
                du[r] -= y[r] * (a + 2. * d * u[r] + e * v[r]);
                dv[r] -= y[r] * (b + e * u[r] + 2. * f * v[r]);
            }
        }
        ([du, dv], extra)
    }

    fn express(&self, coords: &[Expr; 2], offsets: [f64; 2], factors: [f64; 2], beta: &[f64], rates: &[f64], tol: f64) -> Expr {
        let stored = self.rates(rates);
        let mut terms: Vec<Vec<Expr>> = Vec::new();
        let mut transforms: Vec<Mat> = Vec::new();
        for side in 0..2 {
            let (s, a, b) = (&coords[side], offsets[side], factors[side]);
            let mut basis = vec![Expr::one(), s.clone(), s * s];
            let width = 3 + match self.kinds[side] {
                Kind::Poly => 0,
                Kind::Trig => 2,
                Kind::Exp => 1,
            };
            let mut matrix = Mat::zeros(width, width);
            matrix[(0, 0)] = 1.;
            matrix.row_mut(1)[..2].copy_from_slice(&[a, b]);
            matrix.row_mut(2)[..3].copy_from_slice(&[a * a, 2. * a * b, b * b]);
            if let Some(k) = stored[side] {
                let phase = snapped(k * b) * s;
                if self.kinds[side] == Kind::Exp {
                    basis.push(phase.exp());
                    matrix[(3, 3)] = (k * a).exp();
                } else {
                    basis.extend([phase.cos(), phase.sin()]);
                    let (c, r) = ((k * a).cos(), (k * a).sin());
                    matrix.row_mut(3)[3..].copy_from_slice(&[c, -r]);
                    matrix.row_mut(4)[3..].copy_from_slice(&[r, c]);
                }
            }
            terms.push(basis);
            transforms.push(matrix);
        }
        let (left, right) = (&transforms[0], &transforms[1]);
        let inner = Mat::from_vec(left.rows(), right.rows(), beta[..left.rows() * right.rows()].to_vec());
        let mut c = left.t().matmul(&inner).matmul(right);
        c.scale(self.response.scale);
        let den = if self.fraction {
            let mut q = vec![1.];
            q.extend_from_slice(&beta[beta.len() - 5..]);
            let q = translate(&q, 2, offsets, factors);
            for (&w, (i, j)) in q.iter().zip(words(2)) {
                c[(i, j)] += w * self.response.shift;
            }
            let pivot = q[argmax_abs(&q)];
            c.as_mut_slice().iter_mut().for_each(|v| *v /= pivot);
            sum(&q.iter().map(|v| v / pivot).collect::<Vec<_>>(), &monomials(coords, 2), tol)
        } else {
            c[(0, 0)] += self.response.shift;
            Expr::one()
        };
        let products: Vec<Expr> = terms[0].iter().flat_map(|p| terms[1].iter().map(move |q| p * q)).collect();
        self.response.link.decode(sum(c.as_slice(), &products, tol) / den)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Wave {
    Trig,
    Exp,
    Log,
    Tanh,
}

pub(super) struct Mode {
    pub response: Rc<Response>,
    pub wave: Wave,
    pub width: usize,
}

impl Mode {
    fn design(&self, u: &[f64], v: &[f64], rates: &[f64], out: &mut Design) {
        let Design { a, m, waves, .. } = out;
        powers_into(u, v, 2, m);
        let phase = m.combine(1, &rates[..5]);
        let over = |h: &dyn Fn(f64) -> f64| phase.iter().map(|&p| h(p)).collect::<Vec<f64>>();
        let (f, g) = match self.wave {
            Wave::Trig => {
                let (c, s) = (over(&f64::cos), over(&f64::sin));
                (vec![c.clone(), s.clone()], vec![s.iter().map(|v| -v).collect(), c])
            }
            Wave::Exp => {
                let e = over(&f64::exp);
                (vec![e.clone()], vec![e])
            }
            Wave::Log => (vec![over(&f64::ln_1p)], vec![over(&|p| 1. / (1. + p))]),
            Wave::Tanh => {
                let t = over(&|p| (p + rates[5]).tanh());
                let slope = t.iter().map(|t| 1. - t * t).collect();
                (vec![t], vec![slope])
            }
        };
        a.reshape(u.len(), 6 + self.width * f.len());
        for c in 0..6 {
            a.col_mut(c).copy_from_slice(m.col(c));
        }
        for (w, z) in f.iter().enumerate() {
            for c in 0..self.width {
                product_into(a.col_mut(6 + w * self.width + c), m.col(c), z);
            }
        }
        *waves = [f, g];
    }

    fn jac(&self, design: &Design, u: &[f64], v: &[f64], rates: &[f64], beta: &[f64]) -> ([Vec<f64>; 2], Vec<Vec<f64>>) {
        let Design { m, waves: [f, g], .. } = design;
        let rows = u.len();
        let [a, b, c, d, e] = rates[..5] else { unreachable!("five phase coefficients") };
        let [p, q, r, s, t] = beta[1..6] else { unreachable!("six bypass coefficients") };
        let mut du: Vec<f64> = (0..rows).map(|i| p + 2. * r * u[i] + s * v[i]).collect();
        let mut dv: Vec<f64> = (0..rows).map(|i| q + s * u[i] + 2. * t * v[i]).collect();
        let mut drift = vec![0.; rows];
        for ((weights, z), dz) in beta[6..].chunks(self.width).zip(f).zip(g) {
            let modulation = m.combine(0, weights);
            for i in 0..rows {
                drift[i] += modulation[i] * dz[i];
                if self.width == 3 {
                    du[i] += weights[1] * z[i];
                    dv[i] += weights[2] * z[i];
                }
            }
        }
        for i in 0..rows {
            du[i] += drift[i] * (a + 2. * c * u[i] + d * v[i]);
            dv[i] += drift[i] * (b + d * u[i] + 2. * e * v[i]);
        }
        let mut extra: Vec<Vec<f64>> = (1..6).map(|col| m.col(col).iter().zip(&drift).map(|(x, d)| x * d).collect()).collect();
        if rates.len() == 6 {
            extra.push(drift);
        }
        ([du, dv], extra)
    }

    fn express(&self, coords: &[Expr; 2], offsets: [f64; 2], factors: [f64; 2], beta: &[f64], rates: &[f64], tol: f64) -> Expr {
        let terms = monomials(coords, 2);
        let mut phase = vec![if rates.len() == 6 { rates[5] } else { 0. }];
        phase.extend_from_slice(&rates[..5]);
        let z = sum(&translate(&phase, 2, offsets, factors), &terms, tol);
        let waves = match self.wave {
            Wave::Trig => vec![z.cos(), z.sin()],
            Wave::Log => vec![(Expr::one() + z).log()],
            Wave::Exp => vec![z.exp()],
            Wave::Tanh => vec![z.tanh()],
        };
        let mut c: Vec<f64> = beta.iter().map(|v| v * self.response.scale).collect();
        c[0] += self.response.shift;
        let mut expr = sum(&translate(&c[..6], 2, offsets, factors), &terms, tol);
        for (weights, wave) in c[6..].chunks(self.width).zip(waves) {
            expr = expr + sum(&translate(weights, 1, offsets, factors), &terms[..3], tol) * wave;
        }
        expr
    }
}

pub(super) enum Table {
    Pencil(Box<Pencil>),
    Characters(Characters),
    Mode(Mode),
}

impl Table {
    pub(super) fn pencil(response: &Rc<Response>, top: usize, bottom: usize) -> Rc<Table> {
        Rc::new(Table::Pencil(Box::new(Pencil::new(response.clone(), top, bottom))))
    }

    pub(super) fn response(&self) -> &Rc<Response> {
        match self {
            Table::Pencil(t) => &t.response,
            Table::Characters(t) => &t.response,
            Table::Mode(t) => &t.response,
        }
    }

    pub(super) fn rhs(&self) -> &[f64] {
        match self {
            Table::Pencil(t) => t.rhs(),
            Table::Characters(t) => &t.response.y,
            Table::Mode(t) => &t.response.y,
        }
    }

    pub(super) fn method(&self) -> String {
        match self {
            Table::Pencil(t) => format!("{} ({},{})", if t.bottom == 0 { "polynomial" } else { "rational" }, t.top, t.bottom),
            Table::Characters(t) => {
                format!("{} × {}{}", t.kinds[0].name(), t.kinds[1].name(), if t.fraction { " / quadratic" } else { "" })
            }
            Table::Mode(t) => format!(
                "quadratic phase {}",
                match t.wave {
                    Wave::Trig => "trig",
                    Wave::Exp => "exp",
                    Wave::Log => "log",
                    Wave::Tanh => "tanh",
                }
            ),
        }
    }

    pub(super) fn design(&self, u: &[f64], v: &[f64], rates: &[f64], out: &mut Design) {
        match self {
            Table::Pencil(t) => t.design(u, v, out),
            Table::Characters(t) => t.design(u, v, rates, out),
            Table::Mode(t) => t.design(u, v, rates, out),
        }
    }

    pub(super) fn jac(&self, design: &Design, u: &[f64], v: &[f64], rates: &[f64], beta: &[f64]) -> ([Vec<f64>; 2], Vec<Vec<f64>>) {
        match self {
            Table::Pencil(t) => (t.jac(design, beta), Vec::new()),
            Table::Characters(t) => t.jac(design, u, v, rates, beta),
            Table::Mode(t) => t.jac(design, u, v, rates, beta),
        }
    }

    pub(super) fn express(&self, coords: &[Expr; 2], offsets: [f64; 2], factors: [f64; 2], beta: &[f64], rates: &[f64], tol: f64) -> Expr {
        match self {
            Table::Pencil(t) => t.express(coords, offsets, factors, beta, tol),
            Table::Characters(t) => t.express(coords, offsets, factors, beta, rates, tol),
            Table::Mode(t) => t.express(coords, offsets, factors, beta, rates, tol),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monomial_order_and_positions_agree() {
        assert_eq!(words(2), [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]);
        for k in 0..6 {
            assert_eq!(words(k).len(), count(k));
            for (at, (i, j)) in words(k).into_iter().enumerate() {
                assert_eq!(index(i, j), at);
            }
        }
        let m = powers(&[2.], &[3.], 3);
        let expected: Vec<f64> = words(3).iter().map(|&(i, j)| 2f64.powi(i as i32) * 3f64.powi(j as i32)).collect();
        assert_eq!(m.as_slice(), expected);
    }

    #[test]
    fn translation_composes_with_evaluation() {
        let moved = translate(&[1., 2., 3., 0., 1., 0.], 2, [0.5, -1.], [2., 3.]);
        let (u, v) = (0.5 + 2. * 0.3, -1. + 3. * 0.7);
        let direct = 1. + 2. * u + 3. * v + u * v;
        let through = powers(&[0.3], &[0.7], 2).combine(0, &moved)[0];
        assert!((direct - through).abs() < 1e-14);
    }
}
