use eqfind_core::linalg::{all_finite, dot, mean, solve_pos};
use eqfind_core::{Expr, Fun, Mat, Node};
use eqfind_npyrand::Generator;

const BINS: usize = 64;
const ROUNDS: usize = 56;
const NODES: usize = 31;
const TAIL: f64 = 1e-40;

struct Axis {
    j: usize,
    cuts: Vec<f64>,
    unit: f64,
    center: f64,
    slope: f64,
    weight: f64,
}

impl Axis {
    fn fit(x: &Mat, rows: &[usize], j: usize) -> Option<Self> {
        let n = rows.len();
        let mut v: Vec<_> = rows.iter().map(|&r| x[(r, j)]).collect();
        v.sort_unstable_by(f64::total_cmp);
        if v[0] == v[n - 1] {
            return None;
        }
        let discrete = v.windows(2).filter(|a| a[0] != a[1]).nth(BINS - 1).is_none();
        let mut cuts = Vec::new();
        let mut next = 1;
        for i in 1..n {
            if (discrete || i * BINS >= next * n) && v[i - 1] < v[i] {
                let c = v[i - 1].midpoint(v[i]);
                cuts.push(if c == v[i] { v[i - 1] } else { c });
                next = i * BINS / n + 1;
            }
        }
        let peak = v[0].abs().max(v[n - 1].abs());
        let unit = f64::from_bits(peak.to_bits() & (0x7ff_u64 << 52)).max(f64::MIN_POSITIVE);
        let anchor = v[0] / unit;
        let center = anchor + v.iter().map(|a| a / unit - anchor).sum::<f64>() / n as f64;
        let sd = (v.iter().map(|a| (a / unit - center).powi(2)).sum::<f64>() / n as f64).sqrt();
        Some(Self { j, cuts, unit, center, slope: 0.25 / sd, weight: 0. })
    }

    fn trend(&self, x: f64) -> f64 {
        let scaled = x / (self.unit + TAIL * x.abs());
        4. * ((scaled - self.center) * self.slope).atan()
    }
}

#[derive(Clone, Copy)]
enum Branch {
    Leaf(f64),
    Split(usize, usize),
}

struct Tree([Branch; NODES]);

impl Tree {
    fn predict(&self, right: impl Fn(usize, usize) -> bool) -> f64 {
        let mut i = 0;
        loop {
            match self.0[i] {
                Branch::Leaf(v) => return v,
                Branch::Split(j, k) => i = i * 2 + 1 + usize::from(right(j, k)),
            }
        }
    }
}

struct Column {
    bins: Vec<u8>,
    cuts: usize,
}

struct Grow<'a> {
    columns: &'a [Column],
    residual: &'a [f64],
    rng: &'a mut Generator,
}

impl Grow<'_> {
    fn node(&mut self, tree: &mut Tree, i: usize, ids: &mut [usize]) {
        let n = ids.len();
        let total: f64 = ids.iter().map(|&r| self.residual[r]).sum();
        let score = |s: f64, count: usize| s * s / (count as f64 + 1.5);
        let mut best = score(total, n);
        let mut split = None;
        if n > 1 && 2 * i + 1 < NODES {
            let fraction = (24. / self.columns.len() as f64).min(0.85);
            for (j, col) in self.columns.iter().enumerate() {
                if self.rng.random() > fraction {
                    continue;
                }
                let mut hist = [(0., 0usize); BINS];
                for &r in ids.iter() {
                    let h = &mut hist[col.bins[r] as usize];
                    h.0 += self.residual[r];
                    h.1 += 1;
                }
                let (mut sum, mut count) = (0., 0);
                for (k, &(s, m)) in hist[..col.cuts].iter().enumerate() {
                    if m == 0 {
                        continue;
                    }
                    count += m;
                    if count == n {
                        break;
                    }
                    sum += s;
                    let gain = score(sum, count) + score(total - sum, n - count);
                    if gain > best {
                        best = gain;
                        split = Some((j, k));
                    }
                }
            }
        }
        let Some((j, k)) = split else {
            tree.0[i] = Branch::Leaf(0.125 * total / (n as f64 + 1.5));
            return;
        };
        let mut left = 0;
        let mut upper = self.columns[j].cuts;
        for r in 0..n {
            let bin = self.columns[j].bins[ids[r]] as usize;
            if bin <= k {
                ids.swap(left, r);
                left += 1;
            } else {
                upper = upper.min(bin);
            }
        }
        tree.0[i] = Branch::Split(j, (k + upper - 1) / 2);
        self.node(tree, 2 * i + 1, &mut ids[..left]);
        self.node(tree, 2 * i + 2, &mut ids[left..]);
    }
}

fn boost(columns: &[Column], residual: &mut [f64]) -> Vec<Tree> {
    let n = residual.len();
    let m = (n * 3 / 4).min(2048);
    let mut ids: Vec<_> = (0..n).collect();
    let mut rng = Generator::new(487);
    let mut trees = Vec::with_capacity(ROUNDS);
    let (mut score, mut best, mut keep) = (0., 0., 0);
    for _ in 0..ROUNDS {
        rng.shuffle(&mut ids);
        let mut tree = Tree([Branch::Leaf(0.); NODES]);
        Grow { columns, residual, rng: &mut rng }.node(&mut tree, 0, &mut ids[..m]);
        let mut improve = |rows: &[usize]| {
            let mut gain = 0.;
            for &r in rows {
                let step = tree.predict(|j, k| columns[j].bins[r] as usize > k);
                gain += step * (2. * residual[r] - step);
                residual[r] -= step;
            }
            gain / rows.len() as f64
        };
        score += 3. * improve(&ids[m..]) + improve(&ids[..m]);
        trees.push(tree);
        if score > best {
            best = score;
            keep = trees.len();
        }
    }
    trees.truncate(keep);
    trees
}

struct Model {
    unit: f64,
    bias: f64,
    axes: Vec<Axis>,
    trees: Vec<Tree>,
}

impl Model {
    fn train(x: &Mat, y: &[f64], rows: &[usize]) -> Option<Self> {
        let n = rows.len();
        let constant = |bias| Self { unit: 0., bias, axes: Vec::new(), trees: Vec::new() };
        if rows.iter().all(|&r| y[r] == y[rows[0]]) {
            return Some(constant(y[rows[0]]));
        }
        let peak = rows.iter().map(|&r| y[r].abs()).fold(0., f64::max);
        let unit = 4. * peak.min(f64::MAX / 4.);
        let mut axes: Vec<_> = (0..x.cols()).filter_map(|j| Axis::fit(x, rows, j)).collect();
        if axes.is_empty() {
            let avg = rows.iter().map(|&r| y[r] / peak).sum::<f64>() / n as f64;
            return Some(constant(peak * avg.clamp(-1., 1.)));
        }
        let limit = 1. - f64::EPSILON;
        let mut residual: Vec<_> = rows.iter().map(|&r| (y[r] / unit).clamp(-limit, limit).atanh()).collect();
        let mut bias = mean(&residual);
        for v in &mut residual {
            *v -= bias;
        }
        let d = axes.len();
        let mut z = Mat::from_fn(n, d, |i, j| axes[j].trend(x[(rows[i], axes[j].j)]));
        let mut offsets = vec![0.; d];
        for j in 0..d {
            offsets[j] = (0..n).map(|i| z[(i, j)]).sum::<f64>() / n as f64;
            for i in 0..n {
                z[(i, j)] -= offsets[j];
            }
        }
        let mut gram = z.gram();
        for j in 0..d {
            gram[(j, j)] += 0.25 * d as f64;
        }
        let weights = solve_pos(&gram, &z.tmatvec(&residual)).ok()?;
        for (r, row) in residual.iter_mut().zip(z.row_iter()) {
            *r -= dot(row, &weights);
        }
        for ((a, w), m) in axes.iter_mut().zip(weights).zip(offsets) {
            a.weight = w;
            bias -= m * w;
        }
        let columns: Vec<_> = axes
            .iter()
            .map(|a| Column { cuts: a.cuts.len(), bins: rows.iter().map(|&r| a.cuts.partition_point(|&v| x[(r, a.j)] > v) as u8).collect() })
            .collect();
        let trees = boost(&columns, &mut residual);
        Some(Self { unit, bias, axes, trees })
    }

    fn predict(&self, row: &[f64]) -> f64 {
        if self.axes.is_empty() {
            return self.bias;
        }
        let mut value = self.bias;
        for a in &self.axes {
            value += a.weight * a.trend(row[a.j]);
        }
        for t in &self.trees {
            value += t.predict(|j, k| row[self.axes[j].j] > self.axes[j].cuts[k]);
        }
        self.unit * value.tanh()
    }
}

fn add(a: Expr, b: Expr) -> Expr {
    Expr::raw(Node::Add([a, b].into()))
}
fn mul(a: Expr, b: Expr) -> Expr {
    Expr::raw(Node::Mul([a, b].into()))
}
fn fun(f: Fun, a: Expr) -> Expr {
    Expr::raw(Node::Fun(f, a))
}

impl Tree {
    fn expression(&self, axes: &[Axis], i: usize, scale: f64) -> Expr {
        let c = Expr::float;
        let (j, k) = match self.0[i] {
            Branch::Leaf(v) => return c(scale * v),
            Branch::Split(j, k) => (j, k),
        };
        let mut x = Expr::sym(axes[j].j);
        let mut cut = axes[j].cuts[k];
        if cut.abs() >= f64::MAX * (0.25 * f64::EPSILON) {
            x = mul(c(0.5), x);
            cut *= 0.5;
        }
        let gate = fun(Fun::Sign, add(fun(Fun::Sign, add(x, c(-cut))), c(-0.5)));
        let l = 2 * i + 1;
        let h = 0.5 * scale;
        if let (Branch::Leaf(a), Branch::Leaf(b)) = (self.0[l], self.0[l + 1]) {
            return add(c(h * (a + b)), mul(c(h * (b - a)), gate));
        }
        let left = mul(add(Expr::one(), -gate.clone()), self.expression(axes, l, h));
        let right = mul(add(Expr::one(), gate), self.expression(axes, l + 1, h));
        add(left, right)
    }
}

impl Model {
    fn expression(&self) -> Expr {
        let c = Expr::float;
        if self.axes.is_empty() {
            return c(self.bias);
        }
        let mut terms = vec![c(self.bias)];
        for a in &self.axes {
            if a.weight == 0. {
                continue;
            }
            let x = Expr::sym(a.j);
            let divisor = add(c(a.unit), mul(c(TAIL), fun(Fun::Abs, x.clone())));
            let u = mul(x, Expr::raw(Node::Pow(divisor, Expr::int(-1))));
            let arg = mul(add(u, c(-a.center)), c(a.slope));
            terms.push(mul(c(4. * a.weight), fun(Fun::Atan, arg)));
        }
        terms.extend(self.trees.iter().map(|t| t.expression(&self.axes, 0, 1.)));
        if terms.len() == 1 {
            return c(self.unit * self.bias.tanh());
        }
        mul(c(self.unit), fun(Fun::Tanh, Expr::raw(Node::Add(terms.into_boxed_slice()))))
    }
}

pub(super) fn fit(x: &Mat, y: &[f64]) -> Option<(Expr, Vec<f64>)> {
    let (n, d) = x.shape();
    if n < 24 || n != y.len() || !(1..=crate::blackbox::MAX_INPUTS).contains(&d) || !x.is_finite() || !all_finite(y) {
        return None;
    }
    let mut rows = Generator::new(7823).permutation(n);
    let mut oof = vec![0.; n];
    for fold in 0..4 {
        let held = n / 4 + usize::from(fold < n % 4);
        let (train, test) = rows.split_at(n - held);
        let model = Model::train(x, y, train)?;
        for &r in test {
            oof[r] = model.predict(x.row(r));
        }
        rows.rotate_right(held);
    }
    for (i, r) in rows.iter_mut().enumerate() {
        *r = i;
    }
    Some((Model::train(x, y, &rows)?.expression(), oof))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::{check::fvu, values};

    #[test]
    fn sparse_regime_changes_transfer_to_unseen_rows() {
        let mut rng = Generator::new(1719);
        let panel = Mat::from_fn(880, 16, |_, _| rng.uniform(-1., 1.));
        let x = panel.slice_rows(0, 560);
        let check = panel.slice_rows(560, 880);
        let signal = |r: &[f64]| {
            let regime = r[12] > -0.5 && r[7] > 0. && r[3] < 0.7;
            4. + 2. * f64::from(regime) + 0.8 * f64::from(r[7] > 0.3)
        };
        let y: Vec<_> = x.row_iter().map(|r| signal(r) + 0.16 * rng.standard_normal()).collect();
        let truth: Vec<_> = check.row_iter().map(signal).collect();
        let (law, oof) = fit(&x, &y).unwrap();
        assert!(fvu(&oof, &y).unwrap() < 0.25);
        assert!(fvu(&values(&law, &check), &truth).unwrap() < 0.18);
        assert!(law.to_string().len() <= 125_000);
    }

    #[test]
    fn excluded_label_cannot_affect_its_prediction() {
        let x = Mat::from_fn(97, 5, |i, j| ((i * (j + 1)) % 13) as f64);
        let mut y: Vec<_> = x.row_iter().map(|r| r[1] + r[4].sin()).collect();
        let (_, oof) = fit(&x, &y).unwrap();
        y[12] = f64::MAX;
        let (_, changed) = fit(&x, &y).unwrap();
        assert_eq!(oof[12], changed[12]);
    }

    #[test]
    fn repeated_levels_and_remote_inputs_stay_finite() {
        let x = Mat::from_fn(96, 3, |i, j| match j {
            0 => (i % 3) as f64 * 1e-310,
            1 => f64::MAX * (0.5 * (i % 3) as f64 - 1.),
            _ => 1.,
        });
        let y: Vec<_> = (0..96).map(|i| [1., -1., 0.5][i % 3] * f64::MAX).collect();
        let (law, oof) = fit(&x, &y).unwrap();
        for (&v, &prediction) in y.iter().zip(&oof) {
            assert!((v / f64::MAX - prediction / f64::MAX).abs() < 0.08);
        }
        for a in [-f64::MAX, f64::MAX] {
            assert!(law.eval_at(&[a, -a, 1.]).is_finite());
        }
    }
}
