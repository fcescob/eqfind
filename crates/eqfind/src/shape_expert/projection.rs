use super::{Bank, Fit, LITERAL, ROWS, Rule, Shape, Shape::*, Span, TERMS, press, standardize};
use eqfind_core::linalg::{axpy, dot, mean, solve_pos};
use eqfind_core::{Expr, Mat};
use std::f64::consts::PI;

type Params = [f64; TERMS + 1];

struct Ridge<'a> {
    bank: &'a Bank,
    ids: &'a [usize],
    shape: Shape,
}

impl Ridge<'_> {
    fn span(&self, theta: &Params) -> Span {
        let shift = theta[self.ids.len()];
        let mut span = Span(shift, shift);
        for (&i, &weight) in self.ids.iter().zip(theta) {
            let f = self.bank.fields[i];
            let a = weight / f.norm;
            span = span.plus(f.span.affine(a, -a * f.center));
        }
        span
    }

    fn argument(&self, theta: &Params, z: &mut [f64]) {
        z.fill(theta[self.ids.len()]);
        for (&i, &weight) in self.ids.iter().zip(theta) {
            axpy(weight, self.bank.col(i), z);
        }
    }

    fn optimize(&self, y: &[f64], mut theta: Params, best: &mut f64) -> Option<Expr> {
        let n = y.len();
        let p = self.ids.len() + usize::from(matches!(self.shape, Sin | Tanh));
        let cost = self.ids.iter().map(|&i| self.bank.fields[i].cost).sum::<f64>() + (p + 1) as f64 * LITERAL + 1.;
        self.shape.range(self.span(&theta))?;
        let mut threshold = *best;
        let mut jac = Mat::zeros(p, n);
        let (mut arg, mut v, mut r) = ([0.; ROWS], [0.; ROWS], [0.; ROWS]);
        let (arg, v, r) = (&mut arg[..n], &mut v[..n], &mut r[..n]);
        let mut current = theta;
        let mut loss = f64::INFINITY;
        let mut damping = 1e-3;
        let mut answer = None;
        for _ in 0..18 {
            self.argument(&theta, arg);
            for (t, &z) in v.iter_mut().zip(&*arg) {
                *t = self.shape.apply(z);
            }
            let (offset, norm) = standardize(v)?;
            let slope = dot(v, y);
            for ((t, &a), &b) in r.iter_mut().zip(y).zip(&*v) {
                *t = a - slope * b;
            }
            let next = dot(r, r);
            if next >= loss {
                for i in 0..p {
                    theta[i] = 0.5 * (current[i] + theta[i]);
                }
                damping *= 2.;
                continue;
            }
            current = theta;
            let done = next < 1e-24 || loss - next < 1e-6 * loss;
            loss = next;
            let scale = slope / norm;
            for entry in &mut *arg {
                let t = *entry;
                *entry = scale
                    * match self.shape {
                        Sin => t.cos(),
                        Tanh => 1. - t.tanh().powi(2),
                        Log => t.recip(),
                        Inv => -1. / (t * t),
                        Exp => t.exp(),
                        Square => 2. * t,
                        Root => 0.5 / t.sqrt(),
                        _ => unreachable!(),
                    };
            }
            for j in 0..p {
                let d = jac.row_mut(j);
                d.copy_from_slice(arg);
                if j < self.ids.len() {
                    for (t, x) in d.iter_mut().zip(self.bank.col(self.ids[j])) {
                        *t *= x;
                    }
                }
                let mu = mean(d);
                d.iter_mut().for_each(|t| *t -= mu);
                axpy(-dot(d, v), v, d);
            }
            if 0.5 * n as f64 * loss.max(1e-24).ln() + cost < threshold {
                let mut q = Mat::zeros(p + 1, n);
                q.row_mut(0).copy_from_slice(v);
                for j in 0..p {
                    let (prev, rest) = q.as_mut_slice().split_at_mut((j + 1) * n);
                    let d = &mut rest[..n];
                    d.copy_from_slice(jac.row(j));
                    for u in prev.chunks_exact(n) {
                        axpy(-dot(d, u), u, d);
                    }
                    let len = dot(d, d).sqrt();
                    if len < 1e-8 {
                        return None;
                    }
                    d.iter_mut().for_each(|t| *t /= len);
                }
                let score = 0.5 * n as f64 * press(&q, r).max(1e-24).ln() + cost;
                if score < threshold {
                    threshold = score;
                    answer = Some((theta, scale, -scale * offset));
                }
            }
            if done {
                break;
            }
            let mut gram = Mat::from_fn(p, p, |i, j| dot(jac.row(i), jac.row(j)));
            let rhs = jac.matvec(r);
            let mut accepted = false;
            for _ in 0..6 {
                for i in 0..p {
                    gram[(i, i)] += damping;
                }
                let Ok(step) = solve_pos(&gram, &rhs) else { break };
                for i in 0..p {
                    theta[i] = current[i] + step[i];
                }
                if self.shape.range(self.span(&theta)).is_some() {
                    accepted = true;
                    damping *= 0.4;
                    break;
                }
                damping *= 5.;
            }
            if !accepted {
                break;
            }
        }
        let (t, scale, offset) = answer?;
        *best = threshold;
        let axis = self.bank.linear(self.ids, &t, t[self.ids.len()]);
        Some(Expr::float(offset) + Expr::float(scale) * self.shape.expr(axis))
    }

    fn wave(&self, y: &[f64], best: &mut f64) -> Option<Expr> {
        let mut gain = 0.45;
        let mut start = None;
        let mut scales = [0.; 2];
        for (u, &i) in scales.iter_mut().zip(self.ids) {
            let f = self.bank.fields[i];
            *u = PI * f.norm / (f.span.1 - f.span.0);
        }
        let pair = self.ids.len() == 2;
        for a in 1..=if pair { 5 } else { 14 } {
            for b in if pair { -5..=5 } else { 0..=0 } {
                if pair && b == 0 {
                    continue;
                }
                let mut t = [0.; TERMS + 1];
                t[0] = a as f64 * scales[0];
                t[1] = b as f64 * scales[1];
                let (mut s, mut c) = ([0.; ROWS], [0.; ROWS]);
                let (s, c) = (&mut s[..y.len()], &mut c[..y.len()]);
                self.argument(&t, s);
                for (u, v) in s.iter_mut().zip(&mut *c) {
                    (*u, *v) = u.sin_cos();
                }
                let Some((_, sn)) = standardize(s) else { continue };
                let proj = dot(s, c);
                axpy(-proj, s, c);
                let Some((_, cn)) = standardize(c) else { continue };
                let (u, v) = (dot(s, y), dot(c, y));
                let explained = u * u + v * v;
                if explained > gain {
                    gain = explained;
                    t[self.ids.len()] = (v / cn).atan2((u - proj * v / cn) / sn);
                    start = Some(t);
                }
            }
        }
        let start = start?;
        let result = self.optimize(y, start, best);
        let axes = &self.bank.axes;
        if pair && axes.len() > 2 && axes.len() + 3 <= y.len() / 4 {
            let mut extended = [0.; TERMS + 1];
            for (j, i) in axes.iter().enumerate() {
                if let Some(k) = self.ids.iter().position(|u| u == i) {
                    extended[j] = start[k];
                }
            }
            extended[axes.len()] = start[2];
            let ridge = Ridge { bank: self.bank, ids: axes, shape: Sin };
            return ridge.optimize(y, extended, best).or(result);
        }
        result
    }
}

impl Bank {
    pub(super) fn project(&self, y: &[f64], fit: &Fit, pair: &[usize], best: &mut f64) -> Option<Expr> {
        let mut winner = None;
        let logs: Vec<_> =
            self.fields.iter().enumerate().filter_map(|(i, f)| matches!(f.rule, Rule::Map(j,Log,1.,0.) if self.axes.contains(&j)).then_some(i)).collect();
        let parents: Vec<_> = pair
            .iter()
            .map(|&i| match self.fields[i].rule {
                Rule::Map(parent, ..) => parent,
                _ => i,
            })
            .collect();
        let inner = fit.ids.iter().find_map(|&i| {
            if let Rule::Map(j, ..) = self.fields[i].rule
                && let Rule::Sum(u, v, _) = self.fields[j].rule
            {
                Some([u, v])
            } else {
                None
            }
        });
        let spans = [fit.ids.as_slice(), pair, &self.axes, &logs, &parents, inner.as_ref().map_or(&[], |p| p.as_slice())];
        for (index, &support) in spans.iter().enumerate() {
            if support.is_empty() || support.len() + 3 > self.n / 4 || spans[..index].contains(&support) {
                continue;
            }
            let extra;
            let seed = if index == 0 {
                fit
            } else {
                let Some(linear) = self.fit(y, support) else { continue };
                extra = linear;
                &extra
            };
            if seed.loss > 0.65 {
                continue;
            }
            for shape in [Exp, Log, Inv, Square, Tanh, Root, Sin] {
                let ridge = Ridge { bank: self, ids: support, shape };
                let mut t = [0.; TERMS + 1];
                t[..support.len()].copy_from_slice(&seed.weights);
                let range = ridge.span(&t).peak();
                for sign in [1., -1.] {
                    if matches!(shape, Tanh | Sin) && sign < 0. {
                        continue;
                    }
                    let unit = matches!(shape, Inv | Log | Square | Root);
                    let step = sign * if unit { 0.7 } else { 1.5 } / range;
                    let mut start = t;
                    start[support.len()] = f64::from(unit);
                    start[..support.len()].iter_mut().for_each(|v| *v *= step);
                    if let Some(e) = ridge.optimize(y, start, best) {
                        winner = Some(e);
                    }
                }
            }
        }
        for (i, f) in self.fields.iter().enumerate() {
            if !matches!(f.rule, Rule::Input(_)) && !matches!(f.rule, Rule::Product(u,v) if self.axes.contains(&u) && self.axes.contains(&v)) {
                continue;
            }
            let ridge = Ridge { bank: self, ids: &[i], shape: Sin };
            if let Some(e) = ridge.wave(y, best) {
                winner = Some(e);
            }
        }
        for (i, &u) in self.axes.iter().enumerate() {
            for &v in &self.axes[..i] {
                let ridge = Ridge { bank: self, ids: &[u, v], shape: Sin };
                if let Some(e) = ridge.wave(y, best) {
                    winner = Some(e);
                }
            }
        }
        winner
    }
}
