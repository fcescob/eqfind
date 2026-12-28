use super::{Mat, axpy, dot, max_abs, solve};
use eqfind_core::linalg::{cholesky, qr_r};

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Stop {
    Reject,
    Unsure,
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Effort {
    Trial,
    Full,
}

const PIVOT: f64 = 1e-13;
const SOUND: f64 = 1e-8;
pub(super) const CLOSED: f64 = 1e-13;
const DOUBT: f64 = 1e-4;

pub(super) fn above(value: f64, bound: f64) -> Result<bool, Stop> {
    if (value - bound).abs() > DOUBT * bound.abs() { Ok(value > bound) } else { Err(Stop::Unsure) }
}

impl Effort {
    pub fn solve(self, a: &mut Mat, y: &[f64]) -> Result<Vec<f64>, Stop> {
        match self {
            Self::Trial => Ok(Normal::new(a)?.fit(a, y)),
            Self::Full => solve(a, y).ok_or(Stop::Reject),
        }
    }

    pub fn above(self, value: f64, bound: f64) -> Result<bool, Stop> {
        if self == Self::Trial { above(value, bound) } else { Ok(value > bound) }
    }
}

pub(super) fn rehearsed<T>(mut fit: impl FnMut(Effort) -> Result<T, Stop>) -> Option<T> {
    if matches!(fit(Effort::Trial), Err(Stop::Reject)) {
        return None;
    }
    fit(Effort::Full).ok()
}

pub(super) struct Normal {
    factor: Mat,
    scales: Vec<f64>,
    pivot: f64,
}

impl Normal {
    pub fn new(a: &Mat) -> Result<Self, Stop> {
        Self::from_gram(a.gram())
    }

    pub fn from_gram(mut gram: Mat) -> Result<Self, Stop> {
        let n = gram.cols();
        let scales: Vec<_> = (0..n).map(|j| gram[(j, j)].sqrt().recip()).collect();
        if scales.iter().any(|s| !s.is_normal()) {
            return Err(Stop::Unsure);
        }
        for (row, &s) in gram.as_mut_slice().chunks_exact_mut(n).zip(&scales) {
            for (v, t) in row.iter_mut().zip(&scales) {
                *v *= s * t;
            }
        }
        let factor = cholesky(&gram).map_err(|_| Stop::Unsure)?;
        let pivot = (0..n).map(|j| factor[(j, j)].powi(2)).fold(1., f64::min);
        if pivot > PIVOT { Ok(Self { factor, scales, pivot }) } else { Err(Stop::Unsure) }
    }

    pub fn fit(&self, a: &Mat, y: &[f64]) -> Vec<f64> {
        let mut x = self.solve(a.tmatvec(y));
        if self.pivot < SOUND {
            let mut rest = a.matvec(&x);
            for (r, t) in rest.iter_mut().zip(y) {
                *r = t - *r;
            }
            axpy(1., &self.solve(a.tmatvec(&rest)), &mut x);
        }
        x
    }

    pub fn sound(&self) -> bool {
        self.pivot >= SOUND
    }

    pub fn scale(&self, j: usize) -> f64 {
        self.scales[j]
    }

    pub fn reduce(&self, b: &mut [f64]) {
        for (v, s) in b.iter_mut().zip(&self.scales) {
            *v *= s;
        }
        forward(&self.factor, b);
    }

    pub fn solve(&self, mut b: Vec<f64>) -> Vec<f64> {
        self.reduce(&mut b);
        backward(&self.factor, &mut b);
        for (v, s) in b.iter_mut().zip(&self.scales) {
            *v *= s;
        }
        b
    }
}

fn forward(l: &Mat, b: &mut [f64]) {
    for i in 0..b.len() {
        let row = l.row(i);
        b[i] = (b[i] - dot(&row[..i], &b[..i])) / row[i];
    }
}

fn backward(l: &Mat, b: &mut [f64]) {
    for i in (0..b.len()).rev() {
        let row = l.row(i);
        let t = b[i] / row[i];
        b[i] = t;
        for (v, h) in b[..i].iter_mut().zip(row) {
            *v -= t * h;
        }
    }
}

pub(super) struct Null {
    factor: Mat,
    pub value: f64,
    pub next: f64,
    pub vector: Vec<f64>,
}

impl Null {
    pub fn new(a: &Mat, scales: &[f64], ratio: f64, floor: f64) -> Result<Self, Stop> {
        let n = a.cols();
        let mut gram = a.gram();
        for (row, s) in gram.as_mut_slice().chunks_exact_mut(n).zip(scales) {
            for (v, t) in row.iter_mut().zip(scales) {
                *v *= s * t;
            }
        }
        let unit = (0..n).map(|j| gram[(j, j)]).fold(0., f64::max);
        let sound = |l: &Mat| (0..n).all(|j| l[(j, j)].powi(2) > 1e-6 * unit);
        let factor = if let Ok(l) = cholesky(&gram)
            && sound(&l)
        {
            l
        } else {
            let mut l = qr_r(a).t();
            for (row, s) in l.as_mut_slice().chunks_exact_mut(n).zip(scales) {
                for v in row {
                    *v *= s;
                }
            }
            l
        };
        let mut order: Vec<_> = (0..n).collect();
        order.sort_unstable_by(|&i, &j| factor[(i, i)].abs().total_cmp(&factor[(j, j)].abs()));
        let mut plane = [0, 1].map(|k| {
            let mut v = vec![0.; n];
            v[order[k]] = 1.;
            v
        });
        let mut image = [vec![0.; n], vec![0.; n]];
        let mut old = vec![0.; n];
        let mut last = f64::INFINITY;
        for step in 0..100 {
            old.copy_from_slice(&plane[0]);
            for v in &mut plane {
                forward(&factor, v);
                backward(&factor, v);
            }
            let [u, v] = &mut plane;
            normalize(u);
            normalize(v);
            for _ in 0..2 {
                axpy(-dot(u, v), u, v);
                normalize(v);
            }
            for (x, y) in plane.iter().zip(&mut image) {
                y.fill(0.);
                for (i, &t) in x.iter().enumerate() {
                    axpy(t, &factor.row(i)[..=i], &mut y[..=i]);
                }
            }
            let (aa, ab, bb) = (dot(&image[0], &image[0]), dot(&image[0], &image[1]), dot(&image[1], &image[1]));
            let (s, c) = (0.5 * (-2. * ab).atan2(bb - aa)).sin_cos();
            let [u, v] = &mut plane;
            for (p, q) in u.iter_mut().zip(v) {
                (*p, *q) = (c * *p + s * *q, c * *q - s * *p);
            }
            let value = aa * c * c + 2. * ab * s * c + bb * s * s;
            let next = aa * s * s - 2. * ab * s * c + bb * c * c;
            if !(value.is_finite() && next.is_finite()) {
                return Err(Stop::Unsure);
            }
            let settled = (last - value).abs() < 1e-6 * value;
            last = value;
            if next < 0.8 * floor * floor || settled && value > ratio * ratio * next * (1. + DOUBT) {
                return Err(Stop::Reject);
            }
            let sign = dot(&plane[0], &old).signum();
            let change = plane[0].iter().zip(&old).map(|(p, q)| (p - sign * q).abs()).fold(0., f64::max);
            let noise = 1e-15 / next.sqrt();
            if noise > 1e-4 && change < noise {
                return Err(Stop::Unsure);
            }
            if change < noise.max(if step < 12 { 1e-10 } else { 1e-8 }) {
                let [vector, _] = plane;
                return Ok(Self { factor, value: value.max(0.).sqrt(), next: next.sqrt(), vector });
            }
        }
        Err(Stop::Unsure)
    }

    pub fn release(&self, a: &Mat, scales: &[f64], g: &mut [f64]) -> f64 {
        let size = dot(g, g);
        let mut last = 0.;
        for pass in 0..2 {
            let mut x = a.tmatvec(g);
            for (t, s) in x.iter_mut().zip(scales) {
                *t *= s;
            }
            if pass == 0 {
                last = dot(&x, &self.vector) / self.value;
            }
            forward(&self.factor, &mut x);
            backward(&self.factor, &mut x);
            for (t, s) in x.iter_mut().zip(scales) {
                *t *= s;
            }
            axpy(-1., &a.matvec(&x), g);
            if dot(g, g) > 1e-6 * size {
                break;
            }
        }
        let u: Vec<_> = self.vector.iter().zip(scales).map(|(v, s)| v * s / self.value).collect();
        axpy(last, &a.matvec(&u), g);
        last
    }
}

fn normalize(v: &mut [f64]) {
    let peak = max_abs(v);
    let size = peak * v.iter().map(|t| (t / peak).powi(2)).sum::<f64>().sqrt();
    for t in v {
        *t /= size;
    }
}
