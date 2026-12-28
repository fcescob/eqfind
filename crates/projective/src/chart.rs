use std::sync::Arc;

use eqfind_core::linalg::LinAlgError;

use crate::Failure;
use crate::germ::Germ;
use crate::support::{polyval, regular_interval};

fn jet(coeff: &[f64], t: f64) -> (f64, f64) {
    let mut v: f64 = 0.;
    let mut d: f64 = 0.;
    for &a in coeff.iter().rev() {
        d = d.mul_add(t, v);
        v = v.mul_add(t, a);
    }
    (v, d)
}

fn solve(p: &[f64], q: &[f64], edge: f64, y: f64) -> Option<f64> {
    if y == 0. {
        return Some(0.);
    }
    let sign = y.signum();
    let mut a = 0.;
    let mut b = edge.abs().min(1.);
    let eval = |u: f64| {
        let t = sign * u;
        let (v, dv) = jet(p, t);
        let (w, dw) = jet(q, t);
        (sign * (-y).mul_add(w, v), (-y).mul_add(dw, dv))
    };
    for _ in 0..64 {
        let (r, _) = eval(b);
        if r >= 0. {
            break;
        }
        if b >= edge.abs() || !r.is_finite() {
            return None;
        }
        a = b;
        b = (2. * b).min(edge.abs());
    }
    if !(eval(b).0 >= 0.) {
        return None;
    }
    let mut x = y.abs().clamp(a, b);
    for _ in 0..96 {
        let (r, d) = eval(x);
        if !r.is_finite() {
            return None;
        }
        if r > 0. {
            b = x;
        } else if r < 0. {
            a = x;
        } else {
            return Some(sign * x);
        }
        let u = x - r / d;
        if b - a <= 4. * f64::EPSILON * b || (u == x && d > 0.) {
            return Some(sign * x);
        }
        x = if u > a && u < b && d > 0. { u } else { (a + b) * 0.5 };
    }
    None
}

fn invert_chart(p: &[f64], q: &[f64], lo: f64, hi: f64, values: &[f64]) -> Option<Vec<f64>> {
    if !(2..=8).contains(&p.len()) || q.len() != p.len() || !(lo < 0. && hi > 0.) {
        return None;
    }
    values
        .iter()
        .map(|&y| {
            if !y.is_finite() {
                return None;
            }
            let t = solve(p, q, if y < 0. { lo } else { hi }, y)?;
            (lo < t && t < hi).then_some(t)
        })
        .collect()
}

const LINKS: usize = 4;

fn forward(link: usize, x: f64) -> f64 {
    match link {
        0 => x,
        1 => x.ln(),
        2 => x.asinh(),
        _ => x.exp(),
    }
}

fn backward(link: usize, t: f64) -> f64 {
    match link {
        0 => t,
        1 => t.exp(),
        2 => t.sinh(),
        _ => t.ln(),
    }
}

pub(crate) fn link_forward(link: usize, data: &[f64]) -> Vec<f64> {
    data.iter().map(|&x| forward(link, x)).collect()
}

pub(crate) const fn links() -> usize {
    LINKS
}

fn finite(values: Vec<f64>) -> Result<Vec<f64>, Failure> {
    if values.iter().all(|v| v.is_finite()) { Ok(values) } else { Err(Failure::Value("outside the real domain of the chart")) }
}

#[derive(Clone, Debug)]
pub(crate) struct Chart {
    link: usize,
    center: f64,
    scale: f64,
    p: Vec<f64>,
    q: Vec<f64>,
    interval: Result<(f64, f64), LinAlgError>,
}

impl Chart {
    pub(crate) fn new(link: usize, center: f64, scale: f64, p: Vec<f64>, q: Vec<f64>) -> Result<Chart, Failure> {
        let valid = link < LINKS
            && 0. < scale
            && scale < f64::INFINITY
            && (2..=8).contains(&p.len())
            && p.len() == q.len()
            && p[..2] == [0., 1.]
            && q[..2] == [1., 0.]
            && center.is_finite()
            && p.iter().chain(&q).all(|v| v.is_finite());
        if !valid {
            return Err(Failure::Value("invalid projective gauge"));
        }
        let interval = regular_interval(&p, &q);
        Ok(Chart { link, center, scale, p, q, interval })
    }

    fn interval(&self) -> Result<(f64, f64), Failure> {
        self.interval.map_err(Failure::LinAlg)
    }

    fn encode(&self, x: &[f64]) -> Result<Vec<f64>, Failure> {
        let t = finite(x.iter().map(|&x| (forward(self.link, x) - self.center) / self.scale).collect())?;
        if self.p.len() == 2 {
            return Ok(t);
        }
        let (a, b) = self.interval()?;
        if t.iter().any(|&t| t <= a || t >= b) {
            return Err(Failure::Value("operands leave the regular branch"));
        }
        finite(t.iter().map(|&t| polyval(t, &self.p) / polyval(t, &self.q)).collect())
    }

    fn decode(&self, u: &[f64]) -> Result<Vec<f64>, Failure> {
        let inverted;
        let t = if self.p.len() > 2 && !u.is_empty() {
            let (lo, hi) = self.interval()?;
            inverted = invert_chart(&self.p, &self.q, lo, hi, u).ok_or(Failure::Value("no regular preimage"))?;
            &inverted
        } else {
            u
        };
        let x = finite(t.iter().map(|&t| backward(self.link, self.center + self.scale * t)).collect())?;
        if self.link == 1 && x.iter().any(|&x| x <= 0.) {
            return Err(Failure::Value("underflow in the logarithmic chart"));
        }
        Ok(x)
    }
}

#[derive(Clone, Debug)]
pub(crate) enum Coordinate {
    Pencil(Chart),
    Germ(Germ),
}

impl Coordinate {
    pub(crate) fn encode(&self, x: &[f64]) -> Result<Vec<f64>, Failure> {
        match self {
            Coordinate::Pencil(chart) => chart.encode(x),
            Coordinate::Germ(germ) => germ.encode(x),
        }
    }

    fn decode(&self, u: &[f64]) -> Result<Vec<f64>, Failure> {
        match self {
            Coordinate::Pencil(chart) => chart.decode(u),
            Coordinate::Germ(germ) => germ.decode(u),
        }
    }
}

fn evaluate(c: &[f64; 8], x: f64, y: f64) -> f64 {
    let [a, b, d, e, f, g, h, k] = *c;
    ((a + b * y) + (d + e * y) * x) / ((-f - g * y) - (h + k * y) * x)
}

#[derive(Clone, Debug)]
pub struct Law {
    chart: Arc<Coordinate>,
    tensor: [f64; 8],
}

impl Law {
    pub(crate) fn new(chart: Arc<Coordinate>, tensor: [f64; 8]) -> Result<Law, Failure> {
        if !tensor.iter().all(|v| v.is_finite()) {
            return Err(Failure::Value("invalid structure tensor"));
        }
        Ok(Law { chart, tensor })
    }

    pub fn apply(&self, x: &[f64], y: &[f64]) -> Result<Vec<f64>, Failure> {
        let (u, v) = (self.chart.encode(x)?, self.chart.encode(y)?);
        if u.len() != v.len() {
            return Err(Failure::Value("operands could not be broadcast together"));
        }
        let w: Vec<f64> = u.iter().zip(&v).map(|(&u, &v)| evaluate(&self.tensor, u, v)).collect();
        self.chart.decode(&w)
    }
}
