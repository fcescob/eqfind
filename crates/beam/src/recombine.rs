use eqfind_core::linalg::mean;
use eqfind_core::{Columns, Expr, Mat, Node};

use crate::coordinate::number;
use crate::kernel::length;
use crate::sparsify::{Fit, Frame};
use crate::supports::{Bank, supports};

const NODES: usize = 36;

fn kernel(t: &Expr) -> Expr {
    let rest = match t.node() {
        Node::Add(args) if args[0].is_num() => Expr::sum(args[1..].iter().cloned()),
        _ => t.clone(),
    };
    if rest.is_mul() { rest.coeff_rest().1 } else { rest }
}

fn subgraphs(d: usize, candidates: &[Expr]) -> Vec<Expr> {
    let mut terms = Expr::inputs(d);
    'collect: for expr in candidates {
        let mut pending = vec![expr.clone()];
        while let Some(t) = pending.pop() {
            if terms.len() == NODES {
                break 'collect;
            }
            if t.is_atom() || t.is_constant() {
                continue;
            }
            let children: Vec<Expr> = t.children().cloned().collect();
            pending.extend(children.into_iter().rev());
            let node = kernel(&t);
            if !node.is_constant() && node.count_ops() <= 10 && !terms.contains(&node) {
                terms.push(node);
            }
        }
    }
    terms
}

pub fn recombine(x: &Mat, y: &[f64], candidates: &[Expr], sink: &mut dyn FnMut(Expr) -> bool) -> bool {
    let (n, d) = x.shape();
    if n == 0 {
        return false;
    }
    let terms = subgraphs(d, candidates);
    if terms.len() == d {
        return false;
    }
    let columns = Columns::new(x);
    let factors: Vec<Vec<f64>> = terms.iter().map(|t| columns.eval(t)).collect();
    let count = terms.len();
    let pairs: Vec<(usize, usize)> = (0..count).flat_map(|a| (a..count).map(move |b| (a, b))).collect();
    let fill = |j: usize, out: &mut [f64]| {
        if j < count {
            out.copy_from_slice(&factors[j]);
            return;
        }
        let (a, b) = pairs[(j - count) % pairs.len()];
        let (u, v) = (&factors[a], &factors[b]);
        match (j - count) / pairs.len() {
            0 => out.iter_mut().zip(u).zip(v).for_each(|((o, u), v)| *o = u * v),
            1 => out.iter_mut().zip(u).zip(v).for_each(|((o, u), v)| *o = u / v),
            _ => out.iter_mut().zip(u).zip(v).for_each(|((o, u), v)| *o = v / u),
        }
    };
    let rows = count + 3 * pairs.len();
    let (mut live, mut scale, mut store) = (Vec::new(), Vec::new(), Vec::with_capacity(rows * n));
    let mut row = vec![0.; n];
    for j in 0..rows {
        fill(j, &mut row);
        let center = mean(&row);
        let at = store.len();
        store.extend(row.iter().map(|v| v - center));
        let size = length(&store[at..]);
        if size.is_finite() && size > 1e-10 * center.abs() {
            live.push(j);
            scale.push(size);
        } else {
            store.truncate(at);
        }
    }
    if live.is_empty() {
        return false;
    }
    let mut bank = Bank::explicit(store.chunks_exact(n).collect(), &scale);
    let center = mean(y);
    let signal: Vec<f64> = y.iter().map(|v| v - center).collect();
    let size = length(&signal);
    let unit: Vec<f64> = signal.iter().map(|v| v / size).collect();
    let corr = bank.times(&[&unit]).remove(0);
    let graph = |j: usize| {
        if j < count {
            return terms[j].clone();
        }
        let (a, b) = pairs[(j - count) % pairs.len()];
        match (j - count) / pairs.len() {
            0 => &terms[a] * &terms[b],
            1 => &terms[a] / &terms[b],
            _ => &terms[b] / &terms[a],
        }
    };
    let mut frame = None;
    for (support, _) in supports(&mut bank, &unit, corr, n - 1) {
        let chosen: Vec<usize> = support.iter().map(|&b| live[b]).collect();
        let raw: Vec<Vec<f64>> = chosen
            .iter()
            .map(|&j| {
                fill(j, &mut row);
                row.clone()
            })
            .collect();
        let extra: Vec<&[f64]> = raw.iter().map(Vec::as_slice).collect();
        let frame = frame.get_or_insert_with(|| Frame::from_columns(&[vec![1.; n]]));
        let Some(Fit { ids, weights, loss }) = frame.sparsify(&extra, y) else { continue };
        if !weights.iter().all(|w| w.is_finite()) {
            continue;
        }
        let exact = loss < 1e-17;
        let parts = ids.iter().zip(&weights).map(|(&j, &w)| {
            let feature = if j == 0 { Expr::one() } else { graph(chosen[j - 1]) };
            number(w, exact) * feature
        });
        if sink(Expr::sum(parts)) {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;

    #[test]
    fn kernels_drop_affine_constants_only() {
        for (text, expected) in
            [("3*x0*x1 + 2", "x0*x1"), ("x0 + x1 + 1", "x0 + x1"), ("2.5*sin(x0)", "sin(x0)"), ("sin(x0)", "sin(x0)"), ("2*x0 + 3*x1", "2*x0 + 3*x1")]
        {
            assert_eq!(kernel(&parse(text).unwrap()), parse(expected).unwrap(), "{text}");
        }
    }

    #[test]
    fn an_exact_product_of_subgraphs_is_recombined() {
        let n = 60;
        let x = Mat::from_fn(n, 2, |i, j| 0.5 + ((i * (j + 3) + 7 * j) % 17) as f64 / 5. + 0.01 * i as f64);
        let y: Vec<f64> = (0..n).map(|i| 3. * x[(i, 0)].sin() * (x[(i, 1)] + 1.).ln() + 0.5).collect();
        let candidates = [parse("sin(x0) + 0.3*x1").unwrap(), parse("2*log(x1 + 1) - x0").unwrap()];
        let mut found = Vec::new();
        recombine(&x, &y, &candidates, &mut |e| {
            found.push(e);
            false
        });
        let want = parse("3*sin(x0)*log(x1 + 1) + 1/2").unwrap();
        assert!(found.contains(&want), "{found:?}");
        let none: [Expr; 0] = [];
        assert!(!recombine(&x, &y, &none, &mut |_| panic!("no subgraph beyond the inputs")));
    }
}
