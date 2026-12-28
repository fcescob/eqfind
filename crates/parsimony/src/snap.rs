use std::cell::Cell;
use std::hash::Hasher;

use rustc_hash::FxHasher;

use crate::cost;
use crate::fit::{Code, Data, Fitted, Form, Kind, Slot, Square, Work, factor, fit, loss, solve};
use crate::law::Sum;

pub(crate) struct Reading {
    pub law: Sum,
    pub rss: f64,
    pub cost: f64,
    pub print: u64,
    pub floats: bool,
}

pub(crate) fn misfit(rss: f64, data: &Data) -> f64 {
    0.5 * data.rows() as f64 * rss.max(data.floor).ln()
}

fn inside(form: Form) -> f64 {
    match form {
        Form::Plain | Form::Root => 0.,
        Form::Square => 0.7,
        Form::Exponential => cost::PLUS - cost::TIMES,
        Form::Logarithm(_) => cost::TIMES - cost::PLUS,
    }
}

fn inward(form: Form, value: f64, partner: f64) -> Option<(f64, f64)> {
    let size = value.abs();
    match form {
        Form::Plain => None,
        Form::Root => Some((value * value, 2. * size)),
        Form::Square => Some((size.sqrt(), 0.5 / size.sqrt())),
        Form::Exponential => Some((size.ln(), 1. / size)),
        Form::Logarithm(_) => {
            let inner = (value / partner).exp();
            Some((inner, inner / partner.abs()))
        }
    }
}

fn outward(form: Form, inner: f64, sign: f64, partner: f64) -> f64 {
    match form {
        Form::Plain => inner,
        Form::Root => sign * inner.sqrt(),
        Form::Square => sign * inner * inner,
        Form::Exponential => sign * inner.exp(),
        Form::Logarithm(_) => partner * inner.ln(),
    }
}

fn simple(form: Form, value: f64, partner: f64) -> Option<f64> {
    let plain = cost::constant(value.abs());
    let within = inward(form, value, partner).and_then(|(inner, _)| {
        let sign = if inner < 0. { cost::NEGATIVE } else { 0. };
        Some(inside(form) + sign + cost::fraction(inner.abs())?)
    });
    match (plain, within) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

fn price(slot: &Slot, value: f64, float: Option<f64>, partner: f64) -> f64 {
    let size = || float.or_else(|| simple(slot.form, value, partner)).unwrap_or(12.);
    let sign = if value < 0. { cost::NEGATIVE } else { 0. };
    match slot.kind {
        Kind::Coefficient if value == 1. => 0.,
        Kind::Coefficient if value == -1. => sign,
        Kind::Coefficient => cost::TIMES + sign + size(),
        Kind::Offset if value == 0. => 0.,
        Kind::Offset => cost::PLUS + sign + size(),
        Kind::Power => float.map_or_else(|| cost::power(value), |digits| 2. + digits),
    }
}

const REACH: f64 = 5.;

#[derive(Clone)]
struct Belief {
    left: Vec<usize>,
    mean: Vec<f64>,
    cov: Square,
    rss: f64,
    noise: f64,
    half: f64,
}

struct Choice {
    gain: f64,
    at: usize,
    value: f64,
}

impl Belief {
    fn new(fitted: &Fitted, consts: &[f64], data: &Data) -> Option<Belief> {
        let p = fitted.ids.len();
        let mut h = fitted.hessian.clone();
        for i in 0..p {
            h[i][i] = h[i][i] * (1. + 1e-10) + 1e-300;
        }
        let l = factor(h)?;
        let mut cov = Square::zeros(p);
        for j in 0..p {
            cov[j][j] = 1.;
            solve(&l, &mut cov[j]);
        }
        let mean = fitted.ids.iter().map(|&id| consts[id]).collect();
        let rss = fitted.rss.max(data.floor);
        let n = data.rows() as f64;
        Some(Belief { left: (0..p).collect(), mean, cov, rss, noise: rss / (n - p as f64).max(1.), half: 0.5 * n })
    }

    fn variance(&self, k: usize) -> f64 {
        self.cov[k][k].max(1e-300)
    }

    fn sd(&self, k: usize) -> f64 {
        (self.noise * self.variance(k)).sqrt()
    }

    fn choice(&self, at: usize, slot: &Slot, partner: f64, banned: &[(usize, f64)]) -> Option<Choice> {
        let k = self.left[at];
        let (mean, sd, variance) = (self.mean[k], self.sd(k), self.variance(k));
        let unit = 1. / (variance * self.rss);
        let extra = |v: f64, room: f64| {
            let x = (v - mean) * (v - mean) * unit;
            if self.half * x >= room * (1. + x) { f64::INFINITY } else { self.half * x.ln_1p() }
        };
        let float = price(slot, mean, Some(cost::digits(mean, sd)), partner);
        let limit = Cell::new(float);
        let mut best = None;
        let mut offer = |value: f64, cost: f64| {
            if (value - mean).abs() <= REACH * sd && !banned.contains(&(k, value)) {
                let total = cost + extra(value, limit.get() - cost);
                if total < limit.get() {
                    limit.set(total);
                    best = Some(value);
                }
            }
        };
        let base = match slot.kind {
            Kind::Coefficient => {
                offer(0., -slot.saving);
                offer(1., 0.);
                offer(-1., cost::NEGATIVE);
                cost::TIMES
            }
            Kind::Offset => {
                offer(0., 0.);
                cost::PLUS
            }
            Kind::Power => {
                offer(0., -slot.saving);
                for p in [1., -1., 2., 0.5, 3., -2., -0.5, 4., 1.5, -1.5, -3.] {
                    offer(p, cost::power(p));
                }
                2.
            }
        } + if mean < 0. { cost::NEGATIVE } else { 0. };
        if let Some((value, _)) = cost::nearest(mean, REACH * sd, limit.get() - base, slot.kind == Kind::Power, extra) {
            offer(value, base + cost::constant(value.abs()).unwrap_or(12.));
        }
        if let Some((inner, slope)) = inward(slot.form, mean, partner)
            && inner.is_finite()
            && slope.is_finite()
        {
            let outer = |v: f64| outward(slot.form, v, mean.signum(), partner);
            let base = base + inside(slot.form);
            if let Some((value, _)) = cost::nearest(inner, REACH * sd * slope, limit.get() - base, true, |v, room| extra(outer(v), room)) {
                let sign = if value < 0. { cost::NEGATIVE } else { 0. };
                offer(outer(value), base + sign + cost::fraction(value.abs()).unwrap_or(12.));
            }
        }
        best.map(|value| Choice { gain: float - limit.get(), at, value })
    }

    fn best(&self, code: &Code, ids: &[usize], banned: &[(usize, f64)]) -> Option<Choice> {
        (0..self.left.len())
            .filter_map(|at| {
                let slot = &code.slots[ids[self.left[at]]];
                let partner = match slot.form {
                    Form::Logarithm(c) => ids.iter().position(|&i| i == c).filter(|k| self.left.contains(k)).map_or(code.consts[c], |k| self.mean[k]),
                    _ => 1.,
                };
                self.choice(at, slot, partner, banned)
            })
            .max_by(|a, b| a.gain.total_cmp(&b.gain))
    }

    fn after<'a>(&'a self, choice: &Choice, code: &Code, ids: &'a [usize]) -> impl Iterator<Item = (usize, f64)> + use<'a> {
        let k = self.left[choice.at];
        let by = (choice.value - self.mean[k]) / self.variance(k);
        let slot = &code.slots[ids[k]];
        let gone = if choice.value == 0. && slot.kind != Kind::Offset { ids[k]..slot.end } else { 0..0 };
        self.left.iter().filter(move |&&i| i != k && !gone.contains(&ids[i])).map(move |&i| (i, self.mean[i] + self.cov[k][i] * by))
    }

    fn fix(&mut self, at: usize, value: f64, code: &Code, ids: &[usize]) -> usize {
        let k = self.left.swap_remove(at);
        let variance = self.variance(k);
        let delta = value - self.mean[k];
        self.rss += delta * delta / variance;
        for &i in &self.left {
            let a = self.cov[k][i];
            self.mean[i] += a / variance * delta;
            for &j in &self.left {
                self.cov[i][j] -= a * self.cov[k][j] / variance;
            }
        }
        if value == 0. && code.slots[ids[k]].kind != Kind::Offset {
            self.left.retain(|&i| !(ids[k]..code.slots[ids[k]].end).contains(&ids[i]));
        }
        k
    }
}

fn total(code: &Code, floats: &[Option<f64>]) -> f64 {
    let mut cost = code.cost;
    let mut i = 0;
    while let Some(slot) = code.slots.get(i) {
        let value = code.consts[i];
        if value == 0. && slot.kind != Kind::Offset {
            cost -= slot.saving + slot.charged;
            i = slot.end;
            continue;
        }
        if slot.kind != Kind::Power || value != slot.start {
            let partner = if let Form::Logarithm(c) = slot.form { code.consts[c] } else { 1. };
            cost += price(slot, value, floats[i], partner) - slot.charged;
        }
        i += 1;
    }
    cost
}

fn finish(law: &Sum, code: &Code, digits: &[Option<f64>], data: &Data, work: &mut Work) -> Option<Reading> {
    let rss = loss(code, data, work)?;
    let print = print(code, data, work);
    let law = code.read(law).canonical();
    let floats = digits.iter().any(Option::is_some) || odd(&law);
    Some(Reading { law, rss, cost: total(code, digits), print, floats })
}

fn print(code: &Code, data: &Data, work: &Work) -> u64 {
    let mut hash = FxHasher::default();
    let unit = 1e7 / data.spread;
    for v in code.prediction(data.rows(), work).iter().take(12) {
        hash.write_i64((v * unit).round() as i64);
    }
    hash.finish()
}

fn odd(law: &Sum) -> bool {
    let code = Code::new(law, 1, false);
    code.slots.iter().zip(&code.consts).any(|(slot, &v)| {
        let partner = if let Form::Logarithm(c) = slot.form { code.consts[c] } else { 1. };
        v != 0. && slot.kind != Kind::Power && simple(slot.form, v, partner).is_none()
    })
}

fn near(slot: &Slot, old: f64, new: f64) -> bool {
    let limit = match slot.kind {
        _ if slot.outer => return true,
        Kind::Coefficient => 0.3 * old.abs(),
        Kind::Offset => 0.3 * old.abs().max(1.),
        Kind::Power => 0.3,
    };
    (new - old).abs() <= limit
}

fn settle(code: &mut Code, open: &[bool], data: &Data, work: &mut Work) -> Option<Fitted> {
    code.slots.iter_mut().zip(open).for_each(|(slot, open)| slot.free = *open);
    code.mark();
    if open.contains(&true) {
        fit(code, data, work, 5, 1e-4, |_| false)
    } else {
        loss(code, data, work).map(|rss| Fitted { rss, ids: Vec::new(), hessian: Square::zeros(0) })
    }
}

fn open_digits(belief: &Belief, ids: &[usize], len: usize) -> Vec<Option<f64>> {
    let mut digits = vec![None; len];
    belief.left.iter().for_each(|&k| digits[ids[k]] = Some(cost::digits(belief.mean[k], belief.sd(k))));
    digits
}

pub(crate) fn promise(code: &mut Code, fitted: &Fitted, data: &Data) -> Option<(f64, f64)> {
    let mut outlook = Belief::new(fitted, &code.consts, data)?;
    let start = code.consts.clone();
    while let Some(choice) = outlook.best(code, &fitted.ids, &[]) {
        let k = outlook.fix(choice.at, choice.value, code, &fitted.ids);
        code.consts[fitted.ids[k]] = choice.value;
    }
    outlook.left.iter().for_each(|&k| code.consts[fitted.ids[k]] = outlook.mean[k]);
    let cost = total(code, &open_digits(&outlook, &fitted.ids, code.consts.len()));
    code.consts.copy_from_slice(&start);
    Some((outlook.rss, cost))
}

pub(crate) fn read(law: &Sum, mut code: Code, fitted: Fitted, data: &Data, work: &mut Work) -> Option<Reading> {
    code.cache_fixed();
    let mut current = fitted;
    let mut belief = Belief::new(&current, &code.consts, data)?;
    let mut digits = open_digits(&belief, &current.ids, code.consts.len());
    let mut score = misfit(current.rss, data) + total(&code, &digits);

    let mut free: Vec<bool> = code.slots.iter().map(|s| s.free).collect();
    let mut banned: Vec<(usize, f64)> = Vec::new();
    let mut alone = false;
    let (mut before, mut kept) = (Vec::new(), Vec::new());
    let (mut known, mut fixed) = (Vec::new(), Vec::new());
    for _ in 0..2 * current.ids.len() + 4 {
        before.clone_from(&code.consts);
        known.clear();
        known.extend(banned.iter().filter_map(|&(id, v)| Some((current.ids.iter().position(|&i| i == id)?, v))));
        let mut next = belief.clone();
        fixed.clear();
        while let Some(choice) = next.best(&code, &current.ids, &known) {
            let id = current.ids[next.left[choice.at]];
            let close = near(&code.slots[id], before[id], choice.value)
                && next.after(&choice, &code, &current.ids).all(|(k, mean)| near(&code.slots[current.ids[k]], before[current.ids[k]], mean));
            if !close && !fixed.is_empty() {
                break;
            }
            next.fix(choice.at, choice.value, &code, &current.ids);
            code.consts[id] = choice.value;
            fixed.push((id, choice.value));
            if !close || alone {
                break;
            }
        }
        if fixed.is_empty() {
            break;
        }
        next.left.iter().for_each(|&k| code.consts[current.ids[k]] = next.mean[k]);
        kept.clone_from(&free);
        for &(id, value) in &fixed {
            free[id] = false;
            if value == 0. && code.slots[id].kind != Kind::Offset {
                free[id..code.slots[id].end].fill(false);
            }
        }
        let accepted = settle(&mut code, &free, data, work).and_then(|refit| {
            let belief = Belief::new(&refit, &code.consts, data)?;
            let digits = open_digits(&belief, &refit.ids, code.consts.len());
            let reached = misfit(refit.rss, data) + total(&code, &digits);
            (reached < score).then_some((reached, refit, belief, digits))
        });
        if let Some(state) = accepted {
            (score, current, belief, digits) = state;
            alone = false;
        } else {
            code.consts.copy_from_slice(&before);
            std::mem::swap(&mut free, &mut kept);
            if fixed.len() == 1 {
                banned.push(fixed[0]);
            }
            alone = fixed.len() > 1;
        }
    }
    finish(law, &code, &digits, data, work)
}

pub(crate) fn written(code: &Code, float: f64) -> f64 {
    let constants = code.slots.iter().zip(&code.consts);
    let floats: Vec<Option<f64>> = constants
        .map(|(slot, &v)| {
            let partner = if let Form::Logarithm(c) = slot.form { code.consts[c] } else { 1. };
            (v != 0. && simple(slot.form, v, partner).is_none()).then_some(float)
        })
        .collect();
    total(code, &floats)
}
