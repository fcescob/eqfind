use std::sync::LazyLock;

use eqfind_core::Expr;

use crate::law::Fun;

pub(crate) const PLUS: f64 = 1.2;
pub(crate) const TIMES: f64 = 1.0;
pub(crate) const NEGATIVE: f64 = 0.5;
pub(crate) const RECIPROCAL: f64 = 1.0;
const LEAF: f64 = 0.7;
const DIGITS: f64 = 3.;

pub(crate) fn variable(d: usize) -> f64 {
    LEAF + (d as f64).ln()
}

pub(crate) fn function(f: Fun) -> f64 {
    match f {
        Fun::Exp | Fun::Log => 2.2,
        Fun::Sin | Fun::Cos => 2.4,
        Fun::Abs => 3.5,
        Fun::Tan | Fun::Asin | Fun::Atan | Fun::Tanh => 4.5,
    }
}

pub(crate) fn power(p: f64) -> f64 {
    const KNOWN: [(f64, f64); 11] =
        [(1., 0.), (-1., 0.4), (2., 1.2), (0.5, 1.8), (3., 2.2), (-2., 1.8), (-0.5, 2.4), (4., 2.8), (1.5, 3.2), (-1.5, 3.6), (-3., 3.0)];
    match KNOWN.iter().find(|(q, _)| *q == p) {
        Some((_, cost)) => *cost,
        None => 2. + fraction(p.abs()).unwrap_or(9.),
    }
}

pub(crate) fn digits(value: f64, sd: f64) -> f64 {
    DIGITS + (1. + value.abs() / sd.max(1e-300)).ln()
}

#[derive(Clone, Copy, Debug)]
struct Constant {
    value: f64,
    cost: f64,
    p: u16,
    q: u16,
    turns: i8,
    root: bool,
}

impl Constant {
    fn expr(&self) -> Expr {
        let e = Expr::rat(i128::from(self.p), i128::from(self.q)) * Expr::pi().powi(i64::from(self.turns));
        if self.root { e.sqrt() } else { e }
    }
}

const LIMIT: f64 = 8.5;

fn gcd(a: u16, b: u16) -> u16 {
    if b == 0 { a } else { gcd(b, a % b) }
}

struct Table {
    by_value: Vec<Constant>,
    by_cost: Vec<Constant>,
    first: u64,
    starts: Vec<usize>,
}

static TABLE: LazyLock<Table> = LazyLock::new(|| {
    let mut all = Vec::new();
    for q in 1..=300u16 {
        for p in 1..=300u16 {
            if gcd(p, q) != 1 {
                continue;
            }
            let height = 1.2 + 1.3 * (f64::from(p) * f64::from(q)).ln();
            let mut add = |turns: i8, root: bool, extra: f64| {
                let cost = height + extra;
                if cost > LIMIT {
                    return;
                }
                let mut value = f64::from(p) / f64::from(q) * std::f64::consts::PI.powi(i32::from(turns));
                if root {
                    value = value.sqrt();
                }
                all.push(Constant { value, cost, p, q, turns, root });
            };
            add(0, false, 0.);
            add(1, false, 2.5);
            add(-1, false, 3.);
            add(2, false, 4.);
            add(-2, false, 4.5);
            let square = |v: u16| f64::from(v).sqrt().fract() == 0.;
            if !(square(p) && square(q)) {
                add(0, true, 2.);
            }
            add(1, true, 4.);
            add(-1, true, 4.);
        }
    }
    all.sort_by(|a, b| a.value.total_cmp(&b.value));
    let mut by_cost = all.clone();
    by_cost.sort_by(|a, b| a.cost.total_cmp(&b.cost));
    let first = bucket(all[0].value);
    let last = bucket(all[all.len() - 1].value);
    let starts = (first..=last).map(|b| all.partition_point(|c| bucket(c.value) < b)).collect();
    Table { by_value: all, by_cost, first, starts }
});

fn bucket(value: f64) -> u64 {
    value.to_bits() >> 45
}

const CROWD: usize = 64;

fn window(lo: f64, hi: f64) -> &'static [Constant] {
    let table = &*TABLE;
    let all = &table.by_value;
    let near = if lo > 0. { bucket(lo).saturating_sub(table.first) as usize } else { 0 };
    let mut start = table.starts.get(near).copied().unwrap_or(all.len());
    while start < all.len() && all[start].value < lo {
        start += 1;
    }
    // Wide windows switch to cost order. The first CROWD + 1 entries suffice
    // to detect this without walking the intervening constants.
    if all.get(start + CROWD).is_some_and(|c| c.value <= hi) {
        return &all[start..=start + CROWD];
    }
    let length = all[start..].iter().take_while(|c| c.value <= hi).count();
    &all[start..start + length]
}

const DECIMALS: i32 = 5;

fn decimal_cost(digits: i32) -> f64 {
    3.5 + std::f64::consts::LN_10 * f64::from(digits)
}

fn decimal(value: f64, exponent: i32, digits: i32) -> f64 {
    let place = digits - 1 - exponent;
    let unit = 10_f64.powi(place.abs());
    if place >= 0 { (value * unit).round() / unit } else { (value / unit).round() * unit }
}

pub(crate) fn constant(value: f64) -> Option<f64> {
    let closed = window(value * (1. - 1e-13), value * (1. + 1e-13)).iter().map(|c| c.cost).min_by(f64::total_cmp);
    closed.or_else(|| {
        let exponent = value.abs().log10().floor() as i32;
        (1..=DECIMALS).find(|&m| (decimal(value, exponent, m) - value).abs() <= 1e-13 * value).map(decimal_cost)
    })
}

pub(crate) fn fraction(value: f64) -> Option<f64> {
    window(value * (1. - 1e-13), value * (1. + 1e-13)).iter().filter(|c| c.turns == 0 && !c.root).map(|c| c.cost).min_by(f64::total_cmp)
}

pub(crate) fn closed(value: f64) -> Option<Expr> {
    if value == 0. {
        return Some(Expr::zero());
    }
    let size = value.abs();
    let known = window(size * (1. - 1e-13), size * (1. + 1e-13)).iter().min_by(|a, b| a.cost.total_cmp(&b.cost))?;
    Some(if value < 0. { -known.expr() } else { known.expr() })
}

pub(crate) fn symbol(value: f64) -> Expr {
    closed(value).unwrap_or_else(|| Expr::float(value))
}

pub(crate) fn nearest(mean: f64, reach: f64, mut limit: f64, fractions: bool, loss: impl Fn(f64, f64) -> f64) -> Option<(f64, f64)> {
    // Loss is nonnegative, and the table is ordered by increasing cost.
    if limit <= TABLE.by_cost[0].cost {
        return None;
    }
    let size = mean.abs();
    let sign = if mean < 0. { -1. } else { 1. };
    let mut best = None;
    if !fractions && size > 0. && limit > decimal_cost(1) {
        let exponent = size.log10().floor() as i32;
        for digits in 1..=DECIMALS {
            let cost = decimal_cost(digits);
            if cost >= limit {
                break;
            }
            let value = decimal(size, exponent, digits);
            let total = cost + loss(sign * value, limit - cost);
            if total < limit {
                limit = total;
                best = Some((sign * value, cost));
            }
        }
    }
    let mut visit = |c: &Constant| {
        if c.cost < limit && (!fractions || c.turns == 0 && !c.root) {
            let total = c.cost + loss(sign * c.value, limit - c.cost);
            if total < limit {
                limit = total;
                best = Some((sign * c.value, c.cost));
            }
        }
        limit
    };
    let near = window(size - reach, size + reach);
    if near.len() <= CROWD {
        for c in near {
            visit(c);
        }
    } else {
        for c in &TABLE.by_cost {
            if visit(c) <= c.cost {
                break;
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_constant_is_read_as_the_shortest_form_the_readings_allow() {
        let read = |mean: f64, sd: f64| nearest(mean, 5. * sd, digits(mean, sd), false, |v, _| 0.5 * ((v - mean) / sd).powi(2)).map(|(v, _)| v);
        assert_eq!(read(0.668, 0.01), Some(2. / 3.));
        assert_eq!(read(-1.4995, 0.004), Some(-1.5));
        assert_eq!(read(0.7075, 0.002), Some(0.5_f64.sqrt()));
        assert_eq!(read(0.0796, 0.0003), Some(0.25 / std::f64::consts::PI));
        assert_eq!(read(9.8099, 0.0004), Some(9.81));
        assert_eq!(read(1.234_567, 1e-6), None);
    }

    #[test]
    fn snapped_values_print_exactly() {
        assert_eq!(symbol(-2. / 3.).to_string(), "-2/3");
        assert_eq!(symbol(8_f64.sqrt()).to_string(), "2*sqrt(2)");
        assert!(symbol(1.234_567).is_float());
    }
}
