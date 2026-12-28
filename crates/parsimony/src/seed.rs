use eqfind_core::linalg::median;

use crate::bank::Bank;
use crate::cost;
use crate::fit::PARAMS;
use crate::law::{Fun, Sum, Term};
use crate::scan::{Grid, Grids, Question, ask, orthonormal, pairs, reject, spread};
use crate::search::{Effort, OPEN, Search, regress};
use crate::view::{Carrier, View};

const PAIRS: usize = 60;
const BEAM: usize = 6;

impl Search {
    pub(crate) fn seed_sums(&mut self, bank: &Bank, grids: &[&Grid], effort: &Effort, views: Vec<View>) -> bool {
        let (grid, d) = (grids[0], self.d);
        let rate = 2. / self.data.rows() as f64;
        let short: Vec<(u32, &[f32], f32)> = grid.ids.iter().take(effort.pairs).map(|&id| (id, bank.row(id as usize), bank.cost[id as usize])).collect();
        let paid = |v: usize, ids: &[u32]| ids.iter().map(|&id| f64::from(bank.cost[id as usize]) + cost::PLUS + OPEN).sum::<f64>() + views[v].cost(d);
        let state = |v: usize, ids: &[u32]| {
            let view = &views[v];
            let weighted = |id: &u32| bank.row(*id as usize).iter().zip(&view.weight).map(|(x, w)| f64::from(*x) * w).collect::<Vec<f64>>();
            let goal: Vec<f64> = view.target.iter().zip(&view.weight).map(|(t, w)| t * w).collect();
            (goal, orthonormal(std::iter::once(view.weight.clone()).chain(ids.iter().map(weighted))))
        };
        let doubles = self.each((0..views.len()).collect(), |search, v, _| {
            let view = &views[v];
            let (reach, top) = if view.plain() && view.bare() { (effort.pairs, PAIRS) } else { (effort.pairs / 3, PAIRS / 4) };
            let (mut goal, basis) = state(v, &[]);
            let found = pairs(&short[..reach.min(short.len())], &goal, &view.weight, &basis, rate, top, search.threads);
            reject(&mut goal, &basis);
            let rss: f64 = goal.iter().map(|g| g * g).sum();
            let paid = view.cost(d) + 2. * (cost::PLUS + OPEN);
            let expected = |value: f32| search.pool.misfit(0, f64::from(value) * rss) + paid;
            found.into_iter().map(|(a, b, value)| (expected(value), v, vec![a, b])).collect::<Vec<_>>()
        });
        let mut doubles: Vec<(f64, usize, Vec<u32>)> = doubles.into_iter().flatten().collect();
        let mut sums: Vec<(usize, Vec<u32>)> = doubles.iter().map(|(_, v, ids)| (*v, ids.clone())).collect();
        let inputs: Vec<u32> = grid.ids.iter().copied().filter(|&id| matches!(bank.term(id), Term::Var(_))).collect();
        let mut beam: Vec<(usize, Vec<u32>)> =
            (0..views.len()).flat_map(|v| [Some((v, Vec::new())), views[v].bare().then(|| (v, inputs.clone()))]).flatten().collect();
        for depth in 0..4 {
            let (reach, top, keep) = if depth == 0 { (usize::MAX, 16, 200) } else { (grid.ids.len() / 2, 8, 120) };
            let (questions, owners): (Vec<_>, Vec<_>) = beam
                .iter()
                .filter_map(|(v, ids)| {
                    let (goal, basis) = state(*v, ids);
                    Some((Question::new(goal, &views[*v].weight, basis, reach)?, (*v, ids)))
                })
                .unzip();
            let answers = spread(self.threads, grids, |grid| ask(grid, &questions, top));
            let mut next: Vec<(f64, usize, Vec<u32>)> = Vec::new();
            for (grid, answers) in grids.iter().zip(&answers) {
                for ((list, q), (v, ids)) in answers.iter().zip(&questions).zip(&owners) {
                    let paid = paid(*v, ids) + cost::PLUS + OPEN;
                    for a in list {
                        let ids = ids.iter().copied().chain([grid.ids[a.at as usize]]).collect();
                        next.push((self.pool.misfit(0, f64::from(a.value) * q.rss) + paid, *v, ids));
                    }
                }
            }
            if depth == 1 {
                next.append(&mut doubles);
            }
            next.sort_by(|a, b| a.0.total_cmp(&b.0));
            next.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1);
            sums.extend(next.iter().take(keep).map(|(_, v, ids)| (*v, ids.clone())));
            let laws = sums.drain(..).filter_map(|(v, ids)| self.combine(bank, &views[v], &ids)).collect();
            if self.sift(laws, false) {
                return true;
            }
            let mut count = vec![0; views.len()];
            let mut rank = 0;
            next.retain(|(_, v, _)| {
                count[*v] += 1;
                rank += 1;
                count[*v] <= if views[*v].bare() { BEAM } else { 1 } || rank <= 40
            });
            beam = next.into_iter().map(|(_, v, ids)| (v, ids)).collect();
        }
        false
    }

    pub(crate) fn carriers(&self) -> Vec<Carrier> {
        let logarithm = Logarithm::new(self);
        let cols = &self.scan.cols;
        let mut found: Vec<Vec<(usize, f64)>> = Vec::new();
        let mut clean = logarithm.whole_powers();
        clean.truncate(6);
        for k in 1..=clean.len() {
            found.push(clean[..k].iter().map(|&(j, p, _)| (j, p)).collect());
        }
        let nonzero: Vec<usize> = self.inputs.iter().copied().filter(|&j| cols[j].iter().all(|v| *v != 0.)).collect();
        if nonzero.len() <= 6 {
            for &j in &nonzero {
                found.extend([1., -1.].map(|p| vec![(j, p)]));
            }
        }
        if nonzero.len() <= 3 {
            for (k, &i) in nonzero.iter().enumerate() {
                found.extend([2., -2.].map(|p| vec![(i, p)]));
                for &j in &nonzero[k + 1..] {
                    found.extend([(1., 1.), (1., -1.), (-1., 1.), (-1., -1.)].map(|(p, q)| vec![(i, p), (j, q)]));
                }
            }
        }
        for powers in &mut found {
            powers.sort_by_key(|(j, _)| *j);
        }
        let mut out: Vec<Carrier> = Vec::new();
        for powers in found {
            if !out.iter().any(|c| c.powers == powers) {
                out.extend(Carrier::new(powers, cols));
            }
        }
        out
    }

    fn combine(&self, bank: &Bank, view: &View, ids: &[u32]) -> Option<(f64, Sum)> {
        let column = |k: usize, i: usize| if k == 0 { 1. } else { f64::from(bank.row(ids[k - 1] as usize)[i]) };
        let b = regress(self.scan.rows(), ids.len() + 1, column, &view.target, &view.weight)?;
        let cost = ids.iter().map(|&id| f64::from(bank.cost[id as usize]) + cost::PLUS + OPEN).sum::<f64>() + view.cost(self.d);
        let left = |i: usize| ((0..=ids.len()).map(|k| b[k] * column(k, i)).sum::<f64>() - view.target[i]) * view.weight[i];
        let law = Sum { terms: ids.iter().zip(&b[1..]).map(|(&id, &c)| (c, bank.term(id))).collect(), offset: b[0] };
        Some((self.expected(left, cost), view.law(law)))
    }

    pub(crate) fn seed_products(&mut self, bank: &Bank, grids: &Grids, effort: &Effort) {
        let (grid, logs) = (&grids.plain, &grids.logs);
        let logarithm = Logarithm::new(self);
        if logarithm.inputs.len() + 3 > PARAMS {
            return;
        }
        let mut laws = vec![logarithm.law(self, true, &[])];
        let short: Vec<(u32, Vec<f32>)> =
            logs.ids.iter().take(effort.pairs / 2).map(|&id| (id, bank.row(id as usize).iter().map(|v| v.abs().ln()).collect())).collect();
        let short: Vec<(u32, &[f32], f32)> = short.iter().map(|(id, v)| (*id, v.as_slice(), bank.cost[*id as usize])).collect();
        let rate = 2. / self.data.rows() as f64;
        let goal = logarithm.weighted(&logarithm.target);
        let found = self.each(vec![false, true], |search, inputs, _| {
            let powers = logarithm.inputs.iter().filter(|_| inputs).map(|f| logarithm.weighted(&f.column));
            let basis = orthonormal(std::iter::once(logarithm.weight.clone()).chain(powers));
            let found = pairs(&short, &goal, &logarithm.weight, &basis, rate, PAIRS, search.threads);
            let law = |(a, b, _)| logarithm.law(search, inputs, &[&Factor::new(bank, a, false), &Factor::new(bank, b, false)]);
            found.into_iter().map(law).collect::<Vec<_>>()
        });
        laws.extend(found.into_iter().flatten());
        let found = self.each(vec![(false, false), (true, false), (true, true)], |search, (inputs, exponents), _| {
            let grid = if exponents { grid } else { logs };
            let first: Vec<Factor> =
                logarithm.best(grid, inputs, &[None], if inputs { 24 } else { 2 * BEAM }).into_iter().map(|(_, id)| Factor::new(bank, id, exponents)).collect();
            let mut laws = Vec::new();
            if inputs {
                laws.extend(first.iter().map(|f| logarithm.law(search, true, &[f])));
            }
            let held: Vec<Option<&Factor>> = first.iter().take(2 * BEAM).map(Some).collect();
            for (owner, id) in logarithm.best(logs, inputs, &held, BEAM) {
                laws.push(logarithm.law(search, inputs, &[&first[owner], &Factor::new(bank, id, false)]));
            }
            laws
        });
        laws.extend(found.into_iter().flatten());
        self.sift(laws.into_iter().flatten().collect(), true);
    }
}

struct Factor {
    column: Vec<f64>,
    term: Term,
    sound: bool,
    cost: f64,
}

impl Factor {
    fn new(bank: &Bank, id: u32, exponential: bool) -> Factor {
        let row = bank.row(id as usize);
        let cost = f64::from(bank.cost[id as usize]);
        if exponential {
            let term = Term::Fun(Fun::Exp, Box::new(bank.term(id)));
            return Factor { column: row.iter().map(|v| f64::from(*v)).collect(), term, sound: true, cost: cost + cost::function(Fun::Exp) };
        }
        Factor { column: row.iter().map(|v| f64::from(v.abs()).ln()).collect(), term: bank.term(id), sound: row.iter().all(|v| *v > 0.), cost }
    }

    fn power(&self, p: f64) -> f64 {
        match (&self.term, self.sound) {
            (_, true) => p,
            (Term::Var(_), _) => p.round(),
            _ if p.abs() < 1. => p.signum(),
            _ => p.round(),
        }
    }
}

pub(crate) struct Logarithm {
    target: Vec<f64>,
    weight: Vec<f64>,
    inputs: Vec<Factor>,
}

impl Logarithm {
    pub fn new(search: &Search) -> Logarithm {
        let scan = &search.scan;
        Logarithm {
            target: scan.y.iter().map(|v| v.abs().max(1e-300).ln()).collect(),
            weight: scan.y.iter().zip(&scan.weight).map(|(v, w)| (v * w).abs()).collect(),
            inputs: search
                .inputs
                .iter()
                .map(|&j| (j, &scan.cols[j]))
                .filter(|(_, x)| x.iter().all(|v| *v != 0.))
                .map(|(j, x)| Factor {
                    column: x.iter().map(|v| v.abs().ln()).collect(),
                    term: Term::Var(j),
                    sound: x.iter().all(|v| *v > 0.),
                    cost: cost::variable(search.d),
                })
                .collect(),
        }
    }

    fn weighted(&self, column: &[f64]) -> Vec<f64> {
        column.iter().zip(&self.weight).map(|(a, w)| a * w).collect()
    }

    pub fn whole_powers(&self) -> Vec<(usize, f64, f64)> {
        let (n, p) = (self.target.len(), self.inputs.len() + 1);
        let column = |k: usize, i: usize| if k == 0 { 1. } else { self.inputs[k - 1].column[i] };
        let level = 0.3 * median(&self.weight);
        let weight: Vec<f64> = self.weight.iter().map(|w| w / (w + level)).collect();
        let Some(b) = regress(n, p, column, &self.target, &weight) else { return Vec::new() };
        let rss: f64 = (0..n).map(|i| (((0..p).map(|k| b[k] * column(k, i)).sum::<f64>() - self.target[i]) * weight[i]).powi(2)).sum();
        let columns: Vec<Vec<f64>> = (0..p).map(|k| (0..n).map(|i| column(k, i) * weight[i]).collect()).collect();
        let mut out = Vec::new();
        for (k, factor) in self.inputs.iter().enumerate() {
            let Term::Var(j) = factor.term else { continue };
            let others = orthonormal(columns.iter().enumerate().filter(|(c, _)| *c != k + 1).map(|(_, v)| v.clone()));
            let mut own = columns[k + 1].clone();
            reject(&mut own, &others);
            let error = (rss / (n - p).max(1) as f64 / own.iter().map(|v| v * v).sum::<f64>()).sqrt();
            let whole = b[k + 1].round();
            let off = (b[k + 1] - whole).abs();
            if whole != 0. && whole.abs() <= 4. && off < 2.5 * error + 1e-6 && error < 0.25 {
                out.push((j, whole, off + 0.5 * error));
            }
        }
        out.sort_by(|a, b| a.2.total_cmp(&b.2));
        out
    }

    fn best(&self, grid: &Grid, inputs: bool, held: &[Option<&Factor>], top: usize) -> Vec<(usize, u32)> {
        let shared = orthonormal(std::iter::once(self.weight.clone()).chain(self.inputs.iter().filter(|_| inputs).map(|f| self.weighted(&f.column))));
        let (questions, owners): (Vec<_>, Vec<_>) = held
            .iter()
            .enumerate()
            .filter_map(|(k, factor)| {
                let basis = orthonormal(shared.iter().cloned().chain(factor.map(|f| self.weighted(&f.column))));
                Some((Question::new(self.weighted(&self.target), &self.weight, basis, usize::MAX)?, k))
            })
            .unzip();
        let answers = ask(grid, &questions, top);
        answers.iter().zip(owners).flat_map(|(list, k)| list.iter().map(move |a| (k, grid.ids[a.at as usize]))).collect()
    }

    fn law(&self, search: &Search, inputs: bool, extra: &[&Factor]) -> Option<(f64, Sum)> {
        let factors: Vec<&Factor> = self.inputs.iter().filter(|_| inputs).chain(extra.iter().copied()).collect();
        let column = |k: usize, i: usize| if k == 0 { 1. } else { factors[k - 1].column[i] };
        let b = regress(self.target.len(), factors.len() + 1, column, &self.target, &self.weight)?;
        let left = |i: usize| ((0..=factors.len()).map(|k| b[k] * column(k, i)).sum::<f64>() - self.target[i]) * self.weight[i];
        let cost = factors.iter().map(|f| f.cost + cost::TIMES + 1.).sum();
        let term = Term::Prod(factors.iter().zip(&b[1..]).map(|(f, &p)| (f.term.clone(), f.power(p))).collect());
        Some((search.expected(left, cost), Sum { terms: vec![(b[0].exp(), term)], offset: 0. }))
    }
}
