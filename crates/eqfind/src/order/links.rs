use eqfind_core::Expr;
use eqfind_core::constants::constant;

use super::Order;
use super::discovery::Feature;

#[derive(Clone, Copy, PartialEq)]
enum Link {
    Linear,
    Exp,
    Log,
    Reciprocal,
    Root,
    Square,
    Cube,
    CubeRoot,
}

impl Link {
    fn inverse(self, t: f64, p: f64) -> (f64, f64) {
        let z = t - p;
        match self {
            Self::Linear => (t, 0.),
            Self::Exp => (z.abs().ln(), -z.recip()),
            Self::Log => {
                let a = if p > 0. { t - 1. } else { t };
                let w = (p * a).exp();
                (w, a * w)
            }
            Self::Reciprocal => (z.recip(), z.recip().powi(2)),
            Self::Root => (z * z.abs(), -2. * z.abs()),
            Self::Square => {
                let w = z.abs().sqrt();
                (w.copysign(z), if w == 0. { 0. } else { -0.5 / w })
            }
            Self::Cube => {
                let w = z.cbrt();
                (w, if w == 0. { 0. } else { -1. / (3. * w * w) })
            }
            Self::CubeRoot => (z * z * z, -3. * z * z),
        }
    }
}

struct Probe {
    t: f64,
    a: f64,
    b: f64,
}

struct Plane<'a> {
    u: &'a Feature,
    v: Option<&'a Feature>,
    low: f64,
    high: f64,
    pivots: [f64; 3],
    du: f64,
    dv: f64,
    skew: f64,
    fraction: f64,
    probes: Vec<Probe>,
}

struct Trial {
    p: f64,
    error: f64,
    step: f64,
    values: [f64; 3],
}

impl<'a> Plane<'a> {
    fn new(order: &Order, u: &'a Feature, v: Option<&'a Feature>) -> Option<Self> {
        let n = order.y.len();
        let low = order.y[order.sorted[0]];
        let high = order.y[order.sorted[n - 1]];
        let t = |i: usize| (order.y[i] - low) / (high - low);
        let du = u.values[u.max] - u.values[u.min];
        let along = |i: usize| (u.values[i] - u.values[u.min]) / du;
        let dv = v.map_or(0., |v| v.values[u.max] - v.values[u.min]);
        let off = |i: usize| v.map_or(0., |v| (v.values[i] - v.values[u.min]) - dv * along(i));
        let mut third = u.min;
        let mut skew = 1.;
        if let Some(v) = v {
            skew = 0_f64;
            for i in 0..n {
                let d = off(i);
                if d.abs() > skew.abs() {
                    third = i;
                    skew = d;
                }
            }
            if !skew.is_finite() || skew.abs() <= 64. * f64::EPSILON * (v.values[v.max] - v.values[v.min]) {
                return None;
            }
        }
        let fraction = along(third);
        let pivots = [t(u.min), t(u.max), t(third)];
        let count = n.min(24);
        let probes = (0..count)
            .map(|k| {
                let i = order.sorted[k * (n - 1) / (count - 1)];
                let b = off(i) / skew;
                Probe { t: t(i), a: along(i) - b * fraction, b }
            })
            .collect();
        Some(Self { u, v, low, high, pivots, du, dv, skew, fraction, probes })
    }

    fn trial(&self, link: Link, p: f64) -> Option<Trial> {
        let f = |t| link.inverse(t, p);
        let (l, dl) = f(0.);
        let (h, dh) = f(1.);
        let width = h - l;
        if width == 0. || !width.is_finite() || (link == Link::Log && l.min(h) == 0.) {
            return None;
        }
        let [(x, dx), (y, dy), (z, dz)] = self.pivots.map(f);
        let (mut error, mut grad, mut curvature) = (0., 0., 0.);
        for &Probe { t, a, b } in &self.probes {
            let (w, dw) = f(t);
            let r = ((w - x) - a * (y - x) - b * (z - x)) / width;
            let d = ((dw - dx) - a * (dy - dx) - b * (dz - dx) - r * (dh - dl)) / width;
            error += r * r;
            grad += r * d;
            curvature += d * d;
        }
        let step = if curvature == 0. { 0. } else { -grad / curvature };
        error.is_finite().then_some(Trial { p, error, step, values: [x, y, z] })
    }

    fn search(&self, link: Link, seeds: impl Iterator<Item = f64>, valid: impl Fn(f64) -> bool) -> Option<Trial> {
        let mut best = seeds.filter(|&p| p.is_finite() && valid(p)).filter_map(|p| self.trial(link, p)).min_by(|a, b| a.error.total_cmp(&b.error))?;
        for _ in 0..20 {
            if best.error < 1e-29 || !best.step.is_finite() {
                break;
            }
            let mut step = best.step;
            let mut improved = false;
            for _ in 0..10 {
                let p = best.p + step;
                if p == best.p {
                    break;
                }
                if valid(p)
                    && let Some(next) = self.trial(link, p)
                    && next.error < best.error
                {
                    best = next;
                    improved = true;
                    break;
                }
                step *= 0.5;
            }
            if !improved {
                break;
            }
        }
        Some(best)
    }

    fn read(&self, link: Link, trial: &Trial, snap: bool) -> Option<Expr> {
        let span = self.high - self.low;
        let p = trial.p;
        let [x, y, z] = trial.values;
        let mut b = ((z - x) - self.fraction * (y - x)) / self.skew;
        let mut a = ((y - x) - b * self.dv) / self.du;
        let mut c = x - a * self.u.values[self.u.min] - b * self.v.map_or(0., |v| v.values[self.u.min]);
        let mut offset = span.mul_add(p, self.low);
        let mut gain = 1.;
        let scale = match link {
            Link::Linear => span,
            Link::Exp => {
                gain = c.exp() * if p < 0. { span } else { -span };
                c = 0.;
                1.
            }
            Link::Log => {
                gain = span / p;
                offset = if p > 0. { self.high } else { self.low };
                let shift = offset / gain;
                if shift.abs() < 600. {
                    offset = 0.;
                    shift.exp()
                } else {
                    1.
                }
            }
            Link::Reciprocal => span.recip(),
            Link::Root => span * span,
            Link::Square => span.sqrt(),
            Link::Cube => span.cbrt(),
            Link::CubeRoot => span * span * span,
        };
        a *= scale;
        b *= scale;
        c *= scale;
        if link == Link::Linear {
            c += self.low;
            offset = 0.;
        }
        if ![gain, offset, a, b, c].iter().all(|v| v.is_finite()) || gain == 0. {
            return None;
        }
        if snap {
            let eps = 128. * f64::EPSILON;
            if offset.abs() <= eps * self.low.abs().max(self.high.abs()) {
                offset = 0.;
            }
            if c.abs() <= eps * ((a * self.du).abs() + (b * self.skew).abs()) {
                c = 0.;
            }
        }
        let num = |x: f64| if snap || x == 0. || x == 1. { constant(x) } else { Expr::float(x) };
        if link == Link::Exp && (self.u.log || self.v.is_some_and(|v| v.log)) {
            let mut product = num(gain) * self.u.factor(num(a));
            if let Some(v) = self.v {
                product = product * v.factor(num(b));
            }
            return Some(num(offset) + product);
        }
        let mut inner = num(c) + num(a) * self.u.expression();
        if let Some(v) = self.v {
            inner = inner + num(b) * v.expression();
        }
        let value = match link {
            Link::Linear => inner,
            Link::Exp => inner.exp(),
            Link::Log => inner.log(),
            Link::Reciprocal => inner.recip(),
            Link::Cube => inner.powi(3),
            Link::Square | Link::Root | Link::CubeRoot => {
                let power = |t: &Expr| match link {
                    Link::Square => t.powi(2),
                    Link::Root => t.sqrt(),
                    _ => t.cbrt(),
                };
                if p <= 0. {
                    power(&inner)
                } else if p >= 1. {
                    -power(&(-inner))
                } else {
                    inner.sign() * power(&inner.abs())
                }
            }
        };
        Some(num(offset) + num(gain) * value)
    }
}

pub(super) fn fit(order: &Order, u: &Feature, v: Option<&Feature>, verify: &impl Fn(&Expr) -> bool) -> Option<Expr> {
    use Link::*;
    let plane = Plane::new(order, u, v)?;
    let span = plane.high - plane.low;
    let zero = -plane.low / span;
    let accept = |link: Link, trial: Option<Trial>| {
        let trial = trial?;
        if trial.error > 1e-18 {
            return None;
        }
        [true, false].into_iter().filter_map(|snap| plane.read(link, &trial, snap)).find(verify)
    };
    if let Some(e) = accept(Linear, plane.trial(Linear, 0.)) {
        return Some(e);
    }
    for link in [Exp, Log, Reciprocal, Root, Square, Cube, CubeRoot] {
        for s in [1., -1.] {
            let trial = if link == Log {
                let seeds = [span, 0.1, 1., 4., 16., 64., 256.].into_iter().map(|r| s * r);
                plane.search(link, seeds, |p| p * s > 0.)
            } else {
                let seeds = [1e-12, 1e-7, 1e-4, 0.01, 0.1, 1., 10.].into_iter().map(|r| if s > 0. { -r } else { 1. + r });
                plane.search(link, seeds.chain([zero]), |p| if s > 0. { p < 0. } else { p > 1. })
            };
            if let Some(e) = accept(link, trial) {
                return Some(e);
            }
        }
        if matches!(link, Root | Square | Cube | CubeRoot) {
            let knots = plane.probes.iter().filter(|_| matches!(link, Square | Cube)).map(|probe| probe.t);
            let seeds = (0..=8).map(|i| i as f64 / 8.).chain([zero]).chain(knots);
            let trial = plane.search(link, seeds, |p| (0.0..=1.0).contains(&p));
            if let Some(e) = accept(link, trial) {
                return Some(e);
            }
        }
    }
    None
}
