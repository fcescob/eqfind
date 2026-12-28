use crate::bank::Bank;
use crate::cost;
use crate::fit::{Code, Work, dot};
use crate::law::{Fun, Sum, Term};
use crate::moves::{Change, FREE, Move, Shape, Site, affine, dressed, rewrite, shifted, shorter, sites};
use crate::scan::{Grids, Question, ask, extend, orthonormal, reject, spread};
use crate::search::{Effort, OPEN, Search, regress};

fn best_of_each<T>(proposals: &mut Vec<(usize, f64, T)>, share: usize) {
    proposals.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let mut run = (usize::MAX, 0);
    proposals.retain(|(parent, ..)| {
        run = if run.0 == *parent { (*parent, run.1 + 1) } else { (*parent, 1) };
        run.1 <= share
    });
}

struct Draft {
    law: Sum,
    near: Vec<(Sum, bool)>,
    outer: Option<(Question, Move)>,
    inner: Vec<(Question, Move)>,
    shorter: Vec<(Sum, Option<(Question, Move)>)>,
}

impl Search {
    pub(crate) fn round(&mut self, bank: &Bank, grids: &Grids, effort: &Effort) -> bool {
        let chosen = self.choose(effort.width);
        if chosen.is_empty() {
            return false;
        }
        let drafts = self.each(chosen, |search, (law, cost, level), work| search.draft(law, cost, level, effort.inner, work));
        let (mut laws, mut origin): (Vec<Sum>, Vec<usize>) = (Vec::new(), Vec::new());
        let (mut outer, mut inner) = (Vec::new(), Vec::new());
        let mut near = Vec::new();
        for (parent, draft) in drafts.into_iter().enumerate() {
            let about = |law: usize| move |(question, m): (Question, Move)| (question, Move { law, ..m });
            self.asked.insert(draft.law.key());
            outer.extend(draft.outer.map(about(laws.len())));
            inner.extend(draft.inner.into_iter().map(about(laws.len())));
            near.extend(draft.near);
            laws.push(draft.law);
            origin.push(parent);
            for (short, question) in draft.shorter {
                if !short.terms.is_empty() && self.asked.insert(short.key()) {
                    outer.extend(question.map(about(laws.len())));
                    laws.push(short.clone());
                    origin.push(parent);
                }
                near.push((short, false));
            }
        }
        self.consider(near);
        let scale = self.data.rows() as f64 / self.scan.rows() as f64;
        let asked = [(outer, &grids.plain, 16), (inner, &grids.mixed, 8)].map(|(asked, grid, top)| {
            let (questions, moves): (Vec<Question>, Vec<Move>) = asked.into_iter().unzip();
            (questions, moves, [(grid, top), (&grids.profiles, top / 2)])
        });
        let scans: Vec<_> = asked.iter().flat_map(|(questions, _, grids)| grids.iter().map(move |grid| (questions, grid))).collect();
        let mut answers = spread(self.threads, &scans, |(questions, (grid, top))| ask(grid, questions, *top)).into_iter();
        let mut proposals: Vec<(usize, f64, Sum)> = Vec::new();
        for (questions, moves, grids) in &asked {
            let mut ranked: Vec<(usize, f64, (usize, u32))> = Vec::new();
            for ((grid, _), answers) in grids.iter().zip(answers.by_ref()) {
                for (k, list) in answers.iter().enumerate() {
                    let (m, rss) = (&moves[k], questions[k].rss * scale);
                    let expected = |value: f32| self.pool.misfit(m.level, f64::from(value) * rss) + m.cost;
                    ranked.extend(list.iter().map(|a| (origin[m.law], expected(a.value), (k, grid.ids[a.at as usize]))));
                }
            }
            best_of_each(&mut ranked, effort.proposals);
            proposals.extend(ranked.into_iter().map(|(parent, expected, (k, id))| {
                let (c, _) = questions[k].answer(bank.row(id as usize));
                (parent, expected, moves[k].apply(&laws[moves[k].law], bank.term(id), c))
            }));
        }
        best_of_each(&mut proposals, effort.proposals);
        self.consider(proposals.into_iter().map(|(_, _, law)| (law, false)).collect());
        self.turn();
        true
    }

    fn draft(&self, law: Sum, cost: f64, level: usize, reach: usize, work: &mut Work) -> Draft {
        let outer = self.outside(&law, cost, level, usize::MAX, work);
        let inner = self.inside(&law, cost, level, work);
        let mut near = self.reshaped(&law, level, work);
        near.extend(shifted(&law));
        if level == 0 {
            near.extend(self.waves(&law, work));
        }
        let near = near.into_iter().map(|law| (law, false));
        let near = near.chain(dressed(&law, &self.positive).into_iter().map(|law| (law, true))).collect();
        let shorter = shorter(&law).into_iter().map(|short| {
            let short = short.canonical();
            let new = !short.terms.is_empty() && !self.asked.contains(&short.key());
            let cost = short.cost(self.d) + OPEN * short.terms.len() as f64;
            let question = new.then(|| self.outside(&short, cost, level, reach, work));
            (short, question.flatten())
        });
        let shorter = shorter.collect();
        Draft { law, near, outer, inner, shorter }
    }

    fn sweep(&self, law: &Sum, work: &mut Work) -> Option<(Code, Vec<f64>)> {
        let n = self.scan.rows();
        let code = Code::new(law, self.d, false);
        if !code.forward(&self.scan.cols, n, true, work) {
            return None;
        }
        code.backward(&self.scan.weight, true, work);
        let prediction = code.prediction(n, work);
        let residual = self.scan.y.iter().zip(prediction).zip(&self.scan.weight).map(|((y, p), w)| w * (y - p)).collect();
        Some((code, residual))
    }

    fn outside(&self, law: &Sum, cost: f64, level: usize, reach: usize, work: &mut Work) -> Option<(Question, Move)> {
        let n = self.scan.rows();
        let (code, residual) = self.sweep(law, work)?;
        let basis = orthonormal(code.columns(n, work).into_iter().map(|(_, v)| v));
        let question = Question::new(residual, &self.scan.weight, basis, reach)?;
        Some((question, Move { law: 0, level, node: None, change: Change::Add, cost: cost + cost::PLUS + OPEN }))
    }

    fn inside(&self, law: &Sum, cost: f64, level: usize, work: &mut Work) -> Vec<(Question, Move)> {
        let n = self.scan.rows();
        let mut out = Vec::new();
        let Some((code, residual)) = self.sweep(law, work) else { return out };
        let columns = code.columns(n, work);
        let basis = |skip: &dyn Fn(usize) -> bool, extra: Option<&[f64]>| {
            orthonormal(columns.iter().filter(|(c, _)| !skip(*c)).map(|(_, v)| v.clone()).chain(extra.map(<[f64]>::to_vec)))
        };
        let all = basis(&|_| false, None);
        for site in sites(law) {
            let (value, slope) = code.value(site.node, n, work);
            let product: Vec<f64> = value.iter().zip(slope).map(|(z, j)| z * j).collect();
            let whole: Vec<f64> = residual.iter().zip(&product).map(|(r, p)| r + p).collect();
            let own = |c: usize| Some(c) == site.coefficient;
            let bare = site.coefficient.is_none();
            let mut push = |question: Option<Question>, change: Change, extra: f64| {
                out.extend(question.map(|q| (q, Move { law: 0, level, node: Some(site.node), change, cost: cost + extra })));
            };
            if bare {
                push(Question::new(residual.clone(), slope, basis(&|_| false, Some(slope)), usize::MAX), Change::Add, cost::PLUS + OPEN);
            }
            push(Question::new(residual.clone(), &product, all.clone(), usize::MAX), Change::Grow, cost::TIMES + cost::PLUS + OPEN);
            push(Question::new(whole.clone(), &product, basis(&own, None), usize::MAX), Change::Times, cost::TIMES);
            let replaced = |c: usize| own(c) || site.slots.contains(&c);
            let extra = if bare { OPEN } else { 0. } - site.term.cost(self.d);
            push(Question::new(whole, slope, basis(&replaced, bare.then_some(slope)), usize::MAX), Change::Swap, extra);
        }
        out
    }

    pub(crate) fn waves(&self, law: &Sum, work: &mut Work) -> Vec<Sum> {
        const PEAKS: usize = 2;
        let n = self.scan.rows();
        let Some((code, mut residual)) = self.sweep(law, work) else { return Vec::new() };
        let basis = orthonormal(code.columns(n, work).into_iter().map(|(_, v)| v));
        reject(&mut residual, &basis);
        let mut out = Vec::new();
        let size = dot(&self.scan.weight, &self.scan.weight);
        for &j in &self.inputs {
            let x = &self.scan.cols[j];
            let (lo, hi) = range(x);
            if hi <= lo {
                continue;
            }
            let step = std::f64::consts::FRAC_PI_2 / (hi - lo);
            let mut gains = Vec::with_capacity(2 * n);
            let turn: Vec<(f64, f64)> = x.iter().map(|v| (step * v).sin_cos()).collect();
            let mut phase: Vec<(f64, f64)> = self.scan.weight.iter().map(|w| (0., *w)).collect();
            for k in 1..=2 * n {
                let rate = step * k as f64;
                for ((s, c), (ds, dc)) in phase.iter_mut().zip(&turn) {
                    (*s, *c) = (*s * dc + *c * ds, *c * dc - *s * ds);
                }
                let (mut s, mut c): (Vec<f64>, Vec<f64>) = phase.iter().copied().unzip();
                for v in [&mut s, &mut c] {
                    for q in &basis {
                        let along = dot(v, q);
                        v.iter_mut().zip(q).for_each(|(a, b)| *a -= along * b);
                    }
                }
                let (ss, cc, sc) = (dot(&s, &s), dot(&c, &c), dot(&s, &c));
                let (sr, cr) = (dot(&s, &residual), dot(&c, &residual));
                let det = ss * cc - sc * sc;
                if det > 1e-6 * size * size {
                    let (a, b) = ((cc * sr - sc * cr) / det, (ss * cr - sc * sr) / det);
                    gains.push((a * sr + b * cr, rate, a, b));
                } else {
                    gains.push((0., rate, 0., 0.));
                }
            }
            let mut peaks: Vec<usize> =
                (0..gains.len()).filter(|&k| (k == 0 || gains[k].0 > gains[k - 1].0) && (k + 1 == gains.len() || gains[k].0 >= gains[k + 1].0)).collect();
            peaks.sort_by(|&a, &b| gains[b].0.total_cmp(&gains[a].0));
            for (_, rate, a, b) in peaks.into_iter().take(PEAKS).map(|k| gains[k]) {
                let wave = Term::Fun(Fun::Sin, Box::new(affine(rate, Term::Var(j), b.atan2(a))));
                let mut law = law.clone();
                law.terms.push((a.hypot(b), wave));
                out.push(law);
            }
        }
        out
    }

    fn reshaped(&self, law: &Sum, level: usize, work: &mut Work) -> Vec<Sum> {
        const MOST: usize = 10;
        let n = self.scan.rows();
        let Some((code, residual)) = self.sweep(law, work) else { return Vec::new() };
        let columns = code.columns(n, work);
        let per_row = self.data.rows() as f64 / n as f64;
        let sites = sites(law);
        let mut found: Vec<(f64, usize, usize, Shape)> = Vec::new();
        let mut fresh = [vec![0.; n], vec![0.; n], vec![0.; n]];
        for (s, site) in sites.iter().enumerate() {
            let (value, slope) = code.value(site.node, n, work);
            let kept = |c: usize| Some(c) != site.coefficient && !site.slots.contains(&c);
            let mut basis = orthonormal(columns.iter().filter(|(c, _)| kept(*c)).map(|(_, v)| v.clone()));
            let mut goal: Vec<f64> = residual.iter().zip(value).zip(slope).map(|((r, z), j)| r + z * j).collect();
            reject(&mut goal, &basis);
            let (others, whole) = (basis.len(), dot(&goal, &goal));
            for (a, (own, arg, node)) in arguments(site).enumerate() {
                let (inner, _) = code.value(node, n, work);
                let (lo, hi) = range(inner);
                let price = arg.cost(self.d) - site.term.cost(self.d);
                for shape in Shape::ALL.into_iter().filter(|s| Some(*s) != own && hi > lo) {
                    let (scale, shift) = shape.frame(lo, hi);
                    let mut sound = true;
                    for i in 0..n {
                        let x = scale * inner[i] + shift;
                        let f = shape.apply(x);
                        let tilt = slope[i] * shape.slope(x, f);
                        fresh[0][i] = slope[i] * f;
                        fresh[1][i] = tilt;
                        fresh[2][i] = tilt * inner[i];
                        sound &= fresh[0][i].is_finite() && fresh[2][i].is_finite();
                    }
                    if !sound {
                        continue;
                    }
                    basis.truncate(others);
                    fresh.iter().for_each(|v| extend(&mut basis, v.clone()));
                    let gained: f64 = basis[others..].iter().map(|q| dot(&goal, q).powi(2)).sum();
                    found.push((self.pool.misfit(level, (whole - gained) * per_row) + shape.cost() + price, s, a, shape));
                }
            }
        }
        found.sort_by(|a, b| a.0.total_cmp(&b.0));
        let build = |&(_, s, a, shape): &(f64, usize, usize, Shape)| {
            let site = &sites[s];
            let (value, slope) = code.value(site.node, n, work);
            let (_, arg, node) = arguments(site).nth(a)?;
            let (inner, _) = code.value(node, n, work);
            let (lo, hi) = range(inner);
            let (scale, shift) = shape.frame(lo, hi);
            let b = regress(n, 2, |k, i| if k == 0 { shape.apply(scale * inner[i] + shift) } else { 1. }, value, slope)?;
            let term = shape.term(affine(scale, arg.clone(), if shift == 0. { FREE } else { shift }));
            let term = affine(b[0], term, if site.coefficient.is_some() { b[1] } else { 0. });
            Some(rewrite(law, site.node, &mut |_| term.clone()))
        };
        found.iter().take(MOST).filter_map(build).collect()
    }
}

fn range(values: &[f64]) -> (f64, f64) {
    values.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), v| (l.min(*v), h.max(*v)))
}

fn arguments<'a>(site: &Site<'a>) -> impl Iterator<Item = (Option<Shape>, &'a Term, usize)> + use<'a> {
    let within = match site.term {
        Term::Fun(f, a) => Some((Some(Shape::Fun(*f)), a.as_ref(), site.node - 1)),
        Term::Prod(f) if f.len() == 1 => Some((Some(Shape::Power(f[0].1)), &f[0].0, site.node - 1)),
        _ => None,
    };
    std::iter::once((None, site.term, site.node)).chain(within)
}
