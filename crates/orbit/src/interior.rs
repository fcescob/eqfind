use std::rc::Rc;

use eqfind_core::linalg::{all_finite, std};
use eqfind_core::{Expr, Mat, Node};
use eqfind_repair::{Hole, Mode, Path, Values, eval, holes};

use crate::Failure;
use crate::join::join;
use crate::student::Reader;
use crate::support::{constant, round_scale};

fn snapped(student: &Expr, reader: &Reader) -> Expr {
    student.map_floats(&|literal| {
        let x = reader.float(literal);
        if !(0.02 < x.abs() && x.abs() < 1e4) {
            return None;
        }
        [1, 2, 3, 4, 10, 100].into_iter().find_map(|d| {
            let scaled = d as f64 * x;
            let k = scaled.round_ties_even();
            (k != 0. && (scaled - k).abs() < 0.05).then(|| Expr::rat(k as i128, d))
        })
    })
}

fn inverts_zero_power(node: &Expr, path: &Path) -> bool {
    match node.node() {
        Node::Pow(base, exponent) => path.len() < 9 && !base.is_constant() && exponent.is_constant() && constant(exponent) == Some(0.),
        _ => false,
    }
}

fn restore(written: &Expr, hole: &Hole, candidate: Expr) -> Expr {
    let mut positions: Vec<usize> = hole.path.steps().map(|step| step.index).collect();
    positions.reverse();
    fn rebuild(at: &Expr, positions: &[usize], mode: Mode, candidate: Expr) -> Expr {
        let Some((&index, rest)) = positions.split_first() else {
            return match mode {
                Mode::Replace => candidate,
                Mode::Plus => Expr::raw(Node::Add([at.clone(), candidate].into())),
                Mode::Times => Expr::raw(Node::Mul([at.clone(), candidate].into())),
            };
        };
        let replaced = |args: &[Expr], candidate: Expr| -> Box<[Expr]> {
            let mut new = args.to_vec();
            new[index] = rebuild(&args[index], rest, mode, candidate);
            new.into()
        };
        Expr::raw(match at.node() {
            Node::Add(args) => Node::Add(replaced(args, candidate)),
            Node::Mul(args) => Node::Mul(replaced(args, candidate)),
            Node::Pow(base, exponent) if index == 0 => Node::Pow(rebuild(base, rest, mode, candidate), exponent.clone()),
            Node::Pow(base, exponent) => Node::Pow(base.clone(), rebuild(exponent, rest, mode, candidate)),
            Node::Fun(f, argument) => Node::Fun(*f, rebuild(argument, rest, mode, candidate)),
            _ => unreachable!("a path leads through sums, products, powers and functions"),
        })
    }
    rebuild(written, &positions, hole.mode, candidate)
}

pub(crate) fn interior(student: &Expr, reader: &Reader, x: &Mat, symbols: &[Expr], y: &[f64], sink: &mut dyn FnMut(Expr) -> bool) -> Result<bool, Failure> {
    let snapped = reader.order(&snapped(student, reader));
    if !snapped.has_symbols() || snapped.has_special() {
        return Ok(false);
    }
    let numeric = reader.numeric(&snapped);
    let mut values = Values::new(x);
    if eval(&numeric, &mut values).is_err() {
        return Ok(false);
    }
    let mut targets: Vec<[u64; 12]> = Vec::new();
    let (mut stopped, mut failure) = (false, None);
    holes(&numeric, &mut values, &Rc::from(y), &Path::default(), &mut |hole| {
        let node = hole.node.as_ref().expect("a hole of a student sits at a node");
        if hole.mode == Mode::Times {
            if inverts_zero_power(node, &hole.path) {
                failure = Some(Failure::ZeroDivision);
                return true;
            }
            return false;
        }
        if hole.path.is_empty() || node.is_sym() {
            return false;
        }
        if hole.path.steps().any(|step| step.parent.children().enumerate().any(|(j, sibling)| j != step.index && sibling.has_float())) {
            return false;
        }
        let z = &hole.target;
        let spread = std(z);
        if !all_finite(z) || !(1e-10 < spread && spread < 1e10) {
            return false;
        }
        let mut key = [0; 12];
        key.iter_mut().zip(z.iter()).for_each(|(k, v)| *k = round_scale(*v, 1e10).to_bits());
        if targets.contains(&key) {
            return false;
        }
        targets.push(key);
        if let Some(candidate) = join(x, symbols, z, false)
            && sink(restore(&snapped, &hole, candidate))
        {
            stopped = true;
            return true;
        }
        targets.len() == 3
    });
    match failure {
        Some(failure) => Err(failure),
        None => Ok(stopped),
    }
}
