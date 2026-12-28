//! A product of two short polynomials in a few nonlinear generators has
//! a sparse expansion, even when neither factor is identifiable on its own.
//! Factor the common block once, then extend and rewind the QR at each fork.
use super::{Atom, Bank, Expr, Mat, ONE, Span, Term, Y, polynomials};
use eqfind_core::Fun;

mod frames;

fn map(f: Fun, x: f64) -> f64 {
    if f == Fun::Log { x.abs().ln() } else { f.apply(x) }
}

fn feature(bank: &mut Bank, axis: usize, f: Fun, outer: Option<Fun>) -> Option<usize> {
    let j = bank.atoms.len();
    let start = bank.data.len();
    for x in bank.x.col_iter(axis) {
        let t = map(f, x);
        let v = outer.map_or(t, |g| map(g, t));
        if !v.is_finite() || v.abs() > 1e60 {
            bank.data.truncate(start);
            return None;
        }
        bank.data.push(v);
    }
    bank.atoms.push(Atom::Feature { axis, f, outer });
    Some(j)
}

// A pencil of binary forms in two features is a rational function of
// their ratio. Keeping both sides homogeneous avoids divisions at nodes.
fn homogeneous(bank: &Bank, qr: &mut Span, basis: &[Term], features: &[usize]) -> Option<Expr> {
    for &u in basis {
        for &f in features {
            qr.truncate(0);
            let mut u2 = u;
            for i in 0..u.degree as usize {
                u2 = u2.times(u.ids[i] as usize);
            }
            let uf = u.times(f);
            let f2 = ONE.times(f).times(f);
            // Separate the two ends of the pencil before adding the mixed
            // columns. Near an oblique asymptote, u² ≈ y*u*f to many digits.
            for t in [u2, f2.other(), uf.other(), f2, u2.other(), uf] {
                if let Some(law) = qr.push(bank, t) {
                    return Some(law);
                }
            }
        }
    }
    None
}

fn extend(bank: &Bank, qr: &mut Span, basis: &[Term], f: usize) -> Option<Expr> {
    let start = qr.terms.len();
    for &t in basis {
        if let Some(law) = qr.push(bank, t.times(f)) {
            return Some(law);
        }
    }
    // Select the mixed products by degree, not by the order of the axes.
    for j in 0..start {
        let t = qr.terms[j];
        if t.degree <= 2
            && t.ids.iter().any(|&v| v as usize > bank.x.cols())
            && let Some(law) = qr.push(bank, t.times(f))
        {
            return Some(law);
        }
    }
    None
}

fn towers(bank: &Bank, qr: &mut Span, basis: &[Term], chains: &[(usize, Option<usize>)]) -> Option<Expr> {
    qr.truncate(0);
    for &t in basis {
        qr.add(bank, t, false);
    }
    for &t in basis {
        if let Some(e) = qr.push(bank, t.other()) {
            return Some(e);
        }
    }
    let rank = qr.terms.len();
    for &(f, link) in chains {
        qr.truncate(rank);
        for &t in basis {
            if let Some(e) = qr.push(bank, t.times(f)) {
                return Some(e);
            }
            if t.degree <= 1
                && let Some(e) = qr.push(bank, t.times(f).other())
            {
                return Some(e);
            }
        }
        if let Some(g) = link {
            for &t in basis {
                if let Some(e) = qr.push(bank, t.times(g)) {
                    return Some(e);
                }
                if t.degree <= 1
                    && let Some(e) = qr.push(bank, t.times(g).times(f))
                {
                    return Some(e);
                }
            }
        }
    }
    None
}

fn radical(bank: &mut Bank, source: usize) -> Option<usize> {
    let atom = match bank.atoms[source] {
        Atom::Axis(j) => Atom::Root(j),
        Atom::Feature { axis, f, outer: None } => Atom::RootOf(axis, f),
        _ => return None,
    };
    if bank.row(source).iter().any(|&v| v < 0.) {
        return None;
    }
    let id = bank.atoms.len();
    bank.atoms.push(atom);
    let n = bank.y.len();
    bank.data.reserve(n);
    for i in source * n..(source + 1) * n {
        bank.data.push(bank.data[i].sqrt());
    }
    Some(id)
}

// Keep the raw coordinate linear on the axis carrying the nonlinear
// generator. On a narrow interval, its higher powers would span almost
// the same columns as the link and suppress a genuine cubic dependence.
fn fibers(bank: &Bank, links: &[Vec<usize>]) -> Option<Expr> {
    let mut qr = Span::new(bank.x.rows().min(64), 32, false);
    for (i, features) in links.iter().enumerate() {
        for j in 0..links.len() {
            if j == i {
                continue;
            }
            let mut list = polynomials(&[j, i], 3);
            list.retain(|t| t.ids[0] as usize != i + 1 || t.ids[1] as usize != i + 1);
            qr.truncate(0);
            for &t in &list {
                qr.add(bank, t, false);
            }
            for &t in &list {
                if t.degree <= 2
                    && let Some(e) = qr.push(bank, t.other())
                {
                    return Some(e);
                }
            }
            let rank = qr.terms.len();
            for &f in features {
                qr.truncate(rank);
                for &t in &list {
                    if t.degree <= 2
                        && let Some(e) = qr.push(bank, t.times(f))
                    {
                        return Some(e);
                    }
                }
                for &t in &list {
                    if t.degree <= 1
                        && let Some(e) = qr.push(bank, t.times(f).times(f))
                    {
                        return Some(e);
                    }
                }
            }
        }
    }
    None
}

// Use the mixed cubic block for the numerator and pairwise biquadratic
// blocks for the denominator. The rank test is shared by all extensions.
fn graded(bank: &mut Bank, axes: &[usize], links: &[Vec<usize>]) -> Option<Expr> {
    let mut qr = Span::new(bank.x.rows().min(128), 96, false);
    let mut raw = polynomials(axes, 3);
    raw.retain(|t| t.degree < 3 || t.ids[0] != t.ids[2]);
    for &t in &raw {
        qr.add(bank, t, false);
    }
    for &t in &raw {
        if (t.degree <= 2 || t.ids[0] == t.ids[1] || t.ids[1] == t.ids[2])
            && let Some(e) = qr.push(bank, t.other())
        {
            return Some(e);
        }
    }
    for (i, &j) in axes.iter().enumerate() {
        for &k in &axes[..i] {
            if let Some(e) = qr.push(bank, Term::powers(j + 1, 2, k + 1, 2).other()) {
                return Some(e);
            }
        }
    }
    let rank = qr.terms.len();
    raw.retain(|t| t.degree <= 2);
    for (i, features) in links.iter().enumerate() {
        let root = radical(bank, i + 1);
        let mut generators = Vec::with_capacity(2 * features.len() + 1);
        generators.extend(root);
        for &f in features {
            generators.push(f);
            if matches!(bank.atoms[f], Atom::Feature { f: Fun::Sin | Fun::Cos, .. }) {
                generators.extend(radical(bank, f));
            }
        }
        for f in generators {
            qr.truncate(rank);
            for &t in &raw {
                if let Some(e) = qr.push(bank, t.times(f)) {
                    return Some(e);
                }
                if let Some(e) = qr.push(bank, t.times(f).other()) {
                    return Some(e);
                }
            }
            if Some(f) == root {
                continue;
            }
            for &t in raw.iter().filter(|t| t.degree <= 1) {
                let square = t.times(f).times(f);
                if let Some(e) = qr.push(bank, square) {
                    return Some(e);
                }
                if matches!(bank.atoms[f], Atom::RootOf(..))
                    && let Some(e) = qr.push(bank, square.times(f))
                {
                    return Some(e);
                }
            }
        }
    }
    None
}

pub(crate) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let d = x.cols();
    if !(1..=4).contains(&d) || x.rows() != y.len() || x.rows() < 72 {
        return None;
    }
    // Apply the bound inside support selection, so an approximate
    // smaller relation can't prevent a better resolved extension.
    let mut bank = Bank { max_fvu: 1e-24, ..Bank::new(x, y) };
    let mut qr = Span::new(x.rows().min(88), 72, false);
    let mut features = Vec::new();
    let mut logs = [None; 4];
    let mut periodic = Vec::new();
    let mut chains = Vec::new();
    let mut links = vec![Vec::new(); d];
    for (i, group) in links.iter_mut().enumerate() {
        logs[i] = feature(&mut bank, i, Fun::Log, None);
        features.extend(logs[i]);
        group.extend(logs[i]);
        for trig in [Fun::Sin, Fun::Cos] {
            let t = feature(&mut bank, i, trig, None)?;
            group.push(t);
            periodic.push((i, t));
            features.push(t);
            let outer = feature(&mut bank, i, trig, Some(Fun::Log));
            features.extend(outer);
            features.extend(feature(&mut bank, i, Fun::Log, Some(trig)));
            chains.push((t, outer));
            if let Some(l) = logs[i] {
                chains.push((l, Some(t)));
            }
        }
        if let Some(id) = feature(&mut bank, i, Fun::Exp, None) {
            features.push(id);
            group.push(id);
        }
    }
    let axes: Vec<_> = (0..d).collect();
    let basis = polynomials(&axes, 2);
    if let Some(law) = homogeneous(&bank, &mut qr, &basis, &features).or_else(|| towers(&bank, &mut qr, &basis, &chains)) {
        return Some(law);
    }
    for i in 0..d {
        for j in 0..i {
            let axes = [j, i];
            let raw = polynomials(&axes, 2);
            qr.truncate(0);
            for &t in &raw {
                qr.add(&bank, t, false);
            }
            for &t in &raw {
                if let Some(law) = qr.push(&bank, t.other()) {
                    return Some(law);
                }
            }
            for f in [logs[i], logs[j]].into_iter().flatten() {
                if let Some(law) = extend(&bank, &mut qr, &raw, f) {
                    return Some(law);
                }
                for &t in raw.iter().filter(|t| t.degree <= 1) {
                    if let Some(law) = qr.push(&bank, t.times(f).times(f)) {
                        return Some(law);
                    }
                }
                if let Some(law) = qr.push(&bank, ONE.times(f).times(f).times(f)) {
                    return Some(law);
                }
            }
            let rank = qr.terms.len();
            for &(axis, f) in &periodic {
                if !axes.contains(&axis) {
                    continue;
                }
                qr.truncate(rank);
                if let Some(law) = extend(&bank, &mut qr, &raw, f) {
                    return Some(law);
                }
                if let Some(law) = qr.push(&bank, Y.times(f)) {
                    return Some(law);
                }
                for t in [ONE, Y] {
                    if let Some(law) = qr.push(&bank, t.times(f).times(f)) {
                        return Some(law);
                    }
                }
            }
        }
    }
    if d < 2 {
        return None;
    }
    fibers(&bank, &links).or_else(|| graded(&mut bank, &axes, &links)).or_else(|| frames::search(&mut bank, &mut qr, &basis))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::{check::fvu, values};
    use eqfind_npyrand::Generator;

    #[test]
    fn a_radical_shared_across_the_fraction_survives_rescaling() {
        let mut rng = Generator::new(612);
        let draw = |rng: &mut Generator, n, hi| {
            let x = Mat::from_vec(n, 4, rng.uniform_vec(0.3, hi, n * 4));
            let y = x
                .row_iter()
                .map(|v| {
                    let (u, w, t) = (v[2], v[0], v[3]);
                    (0.76 * u * u * t + w.sqrt() * u * t - 0.8 * t) / (1. + 0.43 * u * u * t * t + t * w.sqrt())
                })
                .collect::<Vec<_>>();
            (x, y)
        };
        let (x, mut y) = draw(&mut rng, 310, 1.8);
        let law = propose(&x, &y).unwrap();
        let (fresh, truth) = draw(&mut rng, 113, 7.);
        assert!(fvu(&values(&law, &fresh), &truth).unwrap() < 1e-20, "{law}");
        y[232] *= -1.;
        assert!(propose(&x, &y).is_none());
    }
}
