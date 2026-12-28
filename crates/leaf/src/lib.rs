mod fit;
mod library;
pub mod numpy;
mod sketch;
pub mod sort;

use eqfind_core::linalg::{all_finite, argmax, argmin};
use eqfind_core::{Expr, Mat};
use eqfind_npyrand::Generator;

use fit::{Fitter, Number, charts};
use library::Library;

fn rows(n: usize) -> Vec<usize> {
    Generator::new(42).choice(n, n.min(80), false)
}

pub fn finish(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    if !(1..=4).contains(&d) || n != y.len() || y.is_empty() || !x.is_finite() || !all_finite(y) {
        return None;
    }
    if y.iter().all(|v| *v == y[0]) {
        return Some(Number::snap(y[0]).expr());
    }
    if n < 5 {
        return None;
    }
    let lib = Library::get(d);
    let mut ix = rows(n);
    let pick = |ix: &[usize]| -> Vec<f64> { ix.iter().map(|&i| y[i]).collect() };
    let sample = pick(&ix);
    let (low, mut high) = (argmin(&sample), argmax(&sample));
    if sample[low] == sample[high] {
        return None;
    }
    ix.swap(0, low);
    if high == 0 {
        high = low;
    }
    ix.swap(1, high);
    let sample = pick(&ix);
    let values = lib.evaluate(x, &ix);
    let count = values.rows();
    let mut fitter = Fitter::new(lib, x, y);
    let mut found = None;

    let (mut num, mut den) = (Vec::new(), Vec::new());
    let stopped = sketch::rays(&values, &sample, &mut |support| {
        num.clear();
        den.clear();
        num.push(0);
        den.push(0);
        for &i in support {
            if i < count { num.push(i) } else { den.push(i - count) }
        }
        found = fitter.fit(&num, &den, None);
        found.is_some()
    });
    if stopped {
        return found;
    }

    let charts = charts(y);
    let targets: Vec<Vec<f64>> = charts.iter().map(|c| ix.iter().map(|&i| c.t[i]).collect()).collect();
    let stopped = sketch::dense(lib, &values, &targets, &mut |num, den, chart| {
        found = fitter.fit(num, den, Some(&charts[chart]));
        found.is_some()
    });
    if stopped {
        return found;
    }

    sketch::pursue(values, &sample, &mut |support| {
        num.clear();
        num.push(0);
        num.extend_from_slice(support);
        found = fitter.fit(&num, &[0], None);
        found.is_some()
    });
    found
}
