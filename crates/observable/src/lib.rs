mod completion;
mod diagonal;
pub mod fibers;
mod moments;
pub mod observables;
mod orbits;
mod screen;
mod space_decode;
pub mod spectrum;
mod support;

use eqfind_core::check::matched;
use eqfind_core::linalg::ptp;
use eqfind_core::{Expr, Formula, Mat};

#[derive(Clone, Debug)]
pub struct Evidence;

pub fn fit(x: &Mat, y: &[f64]) -> Option<(Formula, Evidence)> {
    if y.len() < 96 || x.cols() < 1 || ptp(y) == 0. {
        return None;
    }
    let routes: [(&str, &dyn Fn() -> Option<Expr>); 3] =
        [("cross", &|| spectrum::from_rows(x, y, 1e-8)), ("sections", &|| diagonal::learn(x, y)), ("fiber", &|| fibers::recover(x, y))];
    for (name, infer) in routes {
        let Some(expression) = infer() else { continue };
        if let Some(model) = matched(&expression, &format!("observable:{name}"), x, y) {
            return Some((model, Evidence));
        }
    }
    None
}
