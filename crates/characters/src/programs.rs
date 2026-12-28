use eqfind_core::expr::{Special, add_all, fun, mul_all, pow};
use eqfind_core::{Expr, Fun, Node, Num};

use crate::Failure;
use crate::read::read;
use crate::support::{absolute, count_ops, round2_decimal};

const LONGEST: usize = 8000;
const LARGE: usize = 190;

fn coarse(v: f64, threshold: f64) -> Option<Expr> {
    if v.abs() > 1000. {
        return None;
    }
    if v.abs() < threshold {
        return Some(Expr::zero());
    }
    let whole = v.round_ties_even();
    if (v - whole).abs() <= 0.015 {
        return Some(Expr::int(whole as i128));
    }
    if (v - round2_decimal(v)).abs() <= 0.002 {
        return Some(Expr::rat((v * 100.).round_ties_even() as i128, 100));
    }
    None
}

fn invalid(e: &Expr) -> bool {
    e.has_special() && e.any(&|node| matches!(node.node(), Node::Special(Special::Nan | Special::Zoo | Special::Inf | Special::I)))
}

fn replaced(e: &Expr, rule: &dyn Fn(f64) -> Option<Expr>) -> (Expr, bool) {
    match e.node() {
        Node::Num(Num::Float(v)) => rule(*v).map_or_else(|| (e.clone(), false), |new| (new, true)),
        Node::Add(args) | Node::Mul(args) => {
            let mut changed = false;
            let new: Vec<Expr> = args
                .iter()
                .map(|a| {
                    let (a, hit) = replaced(a, rule);
                    changed |= hit;
                    a
                })
                .collect();
            match (changed, e.is_add()) {
                (false, _) => (e.clone(), false),
                (true, true) => (add_all(new), true),
                (true, false) => (mul_all(new), true),
            }
        }
        Node::Pow(base, exponent) => {
            let ((base, first), (exponent, second)) = (replaced(base, rule), replaced(exponent, rule));
            if first || second { (pow(&base, &exponent), true) } else { (e.clone(), false) }
        }
        Node::Fun(f, a) => match replaced(a, rule) {
            (_, false) => (e.clone(), false),
            (a, true) if *f == Fun::Abs => (absolute(&a), true),
            (a, true) => (fun(*f, &a), true),
        },
        _ => (e.clone(), false),
    }
}

pub(crate) fn programs(text: Option<&str>) -> Result<Vec<Expr>, Failure> {
    let Some(text) = text.filter(|t| !t.is_empty() && t.chars().count() <= LONGEST) else {
        return Ok(Vec::new());
    };
    let expr = read(&text.replace('\n', "")).map_err(Failure::Syntax)?;
    let mut candidates: Vec<Expr> = Vec::new();
    if count_ops(&expr) < LARGE {
        for threshold in [0.1, 0.005] {
            let (e, changed) = replaced(&expr, &|v| coarse(v, threshold));
            if changed && !candidates.contains(&e) && !invalid(&e) {
                candidates.push(e);
            }
        }
    }
    candidates.push(expr);
    Ok(candidates)
}
