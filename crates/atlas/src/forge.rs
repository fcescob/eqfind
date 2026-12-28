use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex};

use eqfind_core::Mat;
use eqfind_core::iter::combinations_with_replacement;
use eqfind_core::linalg::{dot, lstsq, max_abs, norm, pairwise_sum, ptp, solve};

use crate::policy::{Nuisance, nuisance, scale_row, scale_table};
use crate::screen::screen;
use crate::support::{argsort, maximum};
use crate::terms::{BINARY, Binding, Op, Tree, Vocabulary};

type Word = Vec<Op>;

fn word(mut t: &Tree) -> (Word, &Tree) {
    let mut out = Vec::new();
    while let Tree::Unary(op, a) = t {
        out.push(*op);
        t = a;
    }
    (out, t)
}

fn wrap(word: &[Op], term: Tree) -> Tree {
    word.iter().rev().fold(term, |t, &op| Tree::unary(op, t))
}

fn apply(word: &[Op], x: &mut [f64]) {
    for op in word.iter().rev() {
        for v in x.iter_mut() {
            *v = op.unary(*v);
        }
    }
}

struct Form {
    op: Op,
    left: usize,
    right: usize,
    root: Tree,
}

struct Fragments {
    words: Vec<Word>,
    outer: Vec<Word>,
    forms: Vec<Form>,
}

fn names(w: &Word) -> Vec<&'static str> {
    w.iter().map(|op| op.name()).collect()
}

fn select(counter: &[(Word, usize)]) -> Vec<Word> {
    let mut rest: Vec<&(Word, usize)> = counter.iter().filter(|(w, _)| !w.is_empty()).collect();
    rest.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.len().cmp(&b.0.len())).then_with(|| names(&a.0).cmp(&names(&b.0))));
    std::iter::once(Vec::new()).chain(rest.into_iter().take(16).map(|(w, _)| w.clone())).collect()
}

fn count(counter: &mut Vec<(Word, usize)>, w: Word) {
    match counter.iter_mut().find(|(k, _)| *k == w) {
        Some(entry) => entry.1 += 1,
        None => counter.push((w, 1)),
    }
}

fn build_fragments(vocab: &[Tree]) -> Fragments {
    let (mut incoming, mut outgoing) = (Vec::new(), Vec::new());
    let mut joins = [0usize; 4];
    for t in vocab {
        let mut seen: Vec<&Tree> = Vec::new();
        for sub in t.nodes() {
            if seen.contains(&sub) {
                continue;
            }
            seen.push(sub);
            let (outer, root) = word(sub);
            let Tree::Binary(op, a, b) = root else {
                if outer.len() <= 2 {
                    count(&mut incoming, outer);
                }
                continue;
            };
            let (left, x) = word(a);
            let (right, y) = word(b);
            if let (Tree::Slot(x), Tree::Slot(y)) = (x, y)
                && x != y
            {
                joins[op.index()] += 1;
                if outer.len() <= 2 {
                    count(&mut outgoing, outer);
                }
                for w in [left, right] {
                    if w.len() <= 2 {
                        count(&mut incoming, w);
                    }
                }
            }
        }
    }
    let (words, outer) = (select(&incoming), select(&outgoing));
    let mut forms: Vec<(f64, String, Form)> = Vec::new();
    for op in BINARY {
        for i in 0..words.len() {
            for j in 0..words.len() {
                if joins[op.index()] == 0 || words[i].len() + words[j].len() > 3 {
                    continue;
                }
                let root = Tree::binary(op, wrap(&words[i], Tree::Slot(0)), wrap(&words[j], Tree::Slot(1)));
                let weight = ((1 + i) * (1 + j)) as f64 / (joins[op.index()].max(1) as f64).powf(0.25);
                forms.push((weight, root.repr(), Form { op, left: i, right: j, root }));
            }
        }
    }
    forms.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let forms = forms.into_iter().take(384).map(|(_, _, form)| form).collect();
    Fragments { words, outer, forms }
}

fn fragments(vocab: Vocabulary) -> Arc<Fragments> {
    type Cache = Mutex<HashMap<Vocabulary, Arc<Fragments>>>;
    static CACHE: LazyLock<Cache> = LazyLock::new(|| Mutex::new(HashMap::new()));
    let mut cache = CACHE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    cache.entry(vocab).or_insert_with(|| Arc::new(build_fragments(vocab.trees()))).clone()
}

fn supports(x: &[Vec<f64>], t: &[f64], n: usize, old: &Nuisance) -> Vec<(f64, usize, usize)> {
    let d = x.len();
    let m = t.len();
    let residual = old.residual(t);
    let energy = dot(&residual[n..], &residual[n..]);
    if energy < 1e-18 {
        return Vec::new();
    }
    let mut scores = Vec::new();
    for i in 0..d {
        for j in i + 1..d {
            let (a, b) = (&x[i], &x[j]);
            let width = (d + 1) * 7;
            let mut terms = Mat::zeros(m, width);
            for r in 0..m {
                let (a, b) = (a[r], b[r]);
                let monomials = [a * a, a * b, b * b, a.powf(3.), a * a * b, a * b * b, b.powf(3.)];
                let row = terms.row_mut(r);
                for u in 0..=d {
                    let context = old.b[(r, u)];
                    for (k, mono) in monomials.iter().enumerate() {
                        row[u * 7 + k] = context * mono;
                    }
                }
            }
            let fitted = old.b.matmul(&old.inv.matmul(&terms.slice_rows(0, n)));
            let mut v = terms;
            for (dst, f) in v.as_mut_slice().iter_mut().zip(fitted.as_slice()) {
                *dst -= f;
            }
            let head = v.slice_rows(0, n);
            let mut gram = head.gram();
            for k in 0..width {
                gram[(k, k)] += n as f64 * 1e-5;
            }
            let rhs = head.tmatvec(&residual[..n]);
            let score = match solve(&gram, &rhs) {
                Ok(w) => {
                    let mut total = 0.;
                    for (r, target) in residual.iter().enumerate().skip(n) {
                        let e = dot(v.row(r), &w) - target;
                        total += e * e;
                    }
                    total / energy
                }
                Err(_) => f64::NAN,
            };
            scores.push((score, i, j));
        }
    }
    scores.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    scores
}

struct Key<'a> {
    outer: &'a Word,
    root: &'a Tree,
    flip: bool,
}

fn candidate_bank<'a>(a: &[f64], b: &[f64], fragments: &'a Fragments) -> (Vec<Key<'a>>, Mat) {
    let m = a.len();
    let data: Vec<[Vec<f64>; 2]> = fragments
        .words
        .iter()
        .map(|w| {
            let (mut left, mut right) = (a.to_vec(), b.to_vec());
            apply(w, &mut left);
            apply(w, &mut right);
            [left, right]
        })
        .collect();
    let mut keys = Vec::with_capacity(fragments.forms.len() * fragments.outer.len() * 2);
    let mut blocks: Vec<(Vec<&Form>, Vec<Option<usize>>)> = Vec::new();
    for op in BINARY {
        let rows: Vec<&Form> = fragments.forms.iter().filter(|f| f.op == op).collect();
        if rows.is_empty() {
            continue;
        }
        let mut starts = Vec::with_capacity(fragments.outer.len());
        for outer in &fragments.outer {
            starts.push(Some(keys.len()));
            for form in &rows {
                if outer.is_empty() && form.left == 0 && form.right == 0 {
                    continue;
                }
                for flip in [false, true] {
                    keys.push(Key { outer, root: &form.root, flip });
                }
            }
        }
        blocks.push((rows, starts));
    }
    let mut values = Mat::zeros(keys.len(), m);
    let mut joined = vec![0.; m];
    let mut inner: Vec<(Op, Vec<f64>)> = Vec::new();
    for (rows, starts) in &blocks {
        let mut cursor: Vec<usize> = starts.iter().map(|s| s.unwrap_or(0)).collect();
        for form in rows {
            for flip in [false, true] {
                let (first, second) = if flip { (1, 0) } else { (0, 1) };
                form.op.binary_into(&data[form.left][first], &data[form.right][second], &mut joined);
                let mut computed = 0;
                for (w, outer) in fragments.outer.iter().enumerate() {
                    if outer.is_empty() && form.left == 0 && form.right == 0 {
                        continue;
                    }
                    let dst = values.row_mut(cursor[w]);
                    cursor[w] += 1;
                    let Some(&last) = outer.last() else {
                        dst.copy_from_slice(&joined);
                        continue;
                    };
                    let at = match inner[..computed].iter().position(|(op, _)| *op == last) {
                        Some(at) => at,
                        None => {
                            if computed == inner.len() {
                                inner.push((last, vec![0.; m]));
                            }
                            inner[computed].0 = last;
                            last.unary_into(&joined, &mut inner[computed].1);
                            computed += 1;
                            computed - 1
                        }
                    };
                    match outer.len() {
                        1 => dst.copy_from_slice(&inner[at].1),
                        2 => outer[0].unary_into(&inner[at].1, dst),
                        _ => {
                            dst.copy_from_slice(&inner[at].1);
                            apply(&outer[..outer.len() - 1], dst);
                        }
                    }
                }
            }
        }
    }
    (keys, values)
}

fn verify(w: &[f64], x: &[Vec<f64>], t: &[f64], b: &Mat, n: usize) -> f64 {
    let (m, p, d) = (t.len(), b.cols(), x.len());
    let mut z = Mat::zeros(m, p + 2 + d);
    for i in 0..m {
        let row = z.row_mut(i);
        row[..p].copy_from_slice(b.row(i));
        row[p] = w[i];
        row[p + 1] = w[i] * w[i];
        for (j, column) in x.iter().enumerate() {
            row[p + 2 + j] = column[i] * w[i];
        }
    }
    for j in 0..z.cols() {
        let column: Vec<f64> = (0..n).map(|i| z[(i, j)]).collect();
        let scale = maximum(norm(&column), 1e-12);
        for i in 0..m {
            z[(i, j)] /= scale;
        }
    }
    let Ok(fit) = lstsq(&z.slice_rows(0, n), &t[..n], Some(1e-10)) else { return f64::NAN };
    let residual: Vec<f64> = z.matvec(&fit.x).iter().zip(t).map(|(a, b)| a - b).collect();
    let mean_square = |v: &[f64]| pairwise_sum(&v.iter().map(|e| e * e).collect::<Vec<_>>()) / v.len() as f64;
    let (inside, outside) = (mean_square(&residual[..n]), mean_square(&residual[n..]));
    if outside > inside { outside } else { inside }
}

pub(crate) fn invent(x: &[&[f64]], y: &[f64], vocab: Vocabulary, limit: usize) -> Vec<Binding> {
    ranked(x, y, vocab).into_iter().take(limit).map(|(_, op)| op).collect()
}

fn ranked(x: &[&[f64]], y: &[f64], vocab: Vocabulary) -> Vec<(f64, Binding)> {
    let m = y.len().min(224);
    let d = x.len();
    if !(2..=8).contains(&d) || m < 96 {
        return Vec::new();
    }
    let n = 3 * m / 4;
    let xs = scale_table(x, m, n);
    let mut t = y[..m].to_vec();
    scale_row(&mut t, n);
    let Some(old) = nuisance(&xs, n) else { return Vec::new() };
    let supports = supports(&xs, &t, n, &old);
    if supports.is_empty() {
        return Vec::new();
    }
    let mut wider = None;
    if d <= 5 {
        let triples = combinations_with_replacement(d, 3);
        let p = old.b.cols();
        let width = p + triples.len() + p - 1;
        if (width as f64) < n as f64 * 0.68 {
            let r = Mat::from_fn(m, width, |i, j| {
                if j < p {
                    old.b[(i, j)]
                } else if j < p + triples.len() {
                    let w = &triples[j - p];
                    xs[w[0]][i] * xs[w[1]][i] * xs[w[2]][i]
                } else {
                    old.b[(i, j - p - triples.len() + 1)] * t[i]
                }
            });
            wider = Nuisance::of(r, n, 1e-9);
            if wider.is_none() {
                return Vec::new();
            }
        }
    }
    let spaces: Vec<&Nuisance> = std::iter::once(&old).chain(wider.as_ref()).collect();
    let fragments = fragments(vocab);
    let library = vocab.trees();
    let mut winners: Vec<(Tree, f64, Binding)> = Vec::new();
    for &(_, i, j) in supports.iter().take(2) {
        let (keys, head) = candidate_bank(&x[i][..n], &x[j][..n], &fragments);
        let mut ids: Vec<usize> = (0..head.rows()).filter(|&k| max_abs(head.row(k)) < 1e25 && ptp(head.row(k)) > 0.).collect();
        if ids.is_empty() {
            continue;
        }
        let mut w = head.select_rows(&ids);
        for row in w.as_mut_slice().chunks_exact_mut(n) {
            scale_row(row, n);
        }
        let mut gains = Vec::with_capacity(spaces.len());
        let quiet = spaces.iter().all(|space| {
            let gain = screen(&w, d, &t[..n], &space.head, &space.inv);
            let quiet = gain.iter().all(|g| *g < 8.);
            gains.push(gain);
            quiet
        });
        if quiet {
            continue;
        }
        let (_, tail) = candidate_bank(&x[i][n..m], &x[j][n..m], &fragments);
        let keep: Vec<usize> = (0..ids.len()).filter(|&r| tail.row(ids[r]).iter().all(|v| v.abs() < 1e25)).collect();
        if keep.is_empty() {
            continue;
        }
        if keep.len() != w.rows() {
            gains.clear();
            w = w.select_rows(&keep);
            ids = keep.iter().map(|&r| ids[r]).collect();
        }
        let mut values = Vec::with_capacity(m);
        let mut gains = gains.into_iter();
        for space in &spaces {
            let gain = gains.next().unwrap_or_else(|| screen(&w, d, &t[..n], &space.head, &space.inv));
            let negated: Vec<f64> = gain.iter().map(|g| -g).collect();
            for &k in argsort(&negated).iter().take(16) {
                if gain[k] < 8. {
                    break;
                }
                let key = &keys[ids[k]];
                let tree = wrap(key.outer, key.root.clone());
                if library.contains(&tree.canonical()) {
                    continue;
                }
                values.clear();
                values.extend_from_slice(head.row(ids[k]));
                values.extend_from_slice(tail.row(ids[k]));
                scale_row(&mut values, n);
                let defect = verify(&values, &xs, &t, &space.b, n);
                if defect > 1e-7 {
                    continue;
                }
                let operands = if key.flip { vec![j, i] } else { vec![i, j] };
                let floor = if defect > 1e-21 { defect } else { 1e-21 };
                let loss = floor * (1 + tree.distinct_nodes()) as f64;
                let physical = tree.replace(&operands).ordered();
                let op = Binding { tree, operands, parameters: None };
                match winners.iter_mut().find(|(k, _, _)| *k == physical) {
                    Some(entry) => {
                        if loss < entry.1 {
                            entry.1 = loss;
                            entry.2 = op;
                        }
                    }
                    None => winners.push((physical, loss, op)),
                }
            }
        }
    }
    winners.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    winners.into_iter().map(|(_, loss, op)| (loss, op)).collect()
}
