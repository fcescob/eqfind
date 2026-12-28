use eqfind_evolve::{NODES, Op, PARAMS, Tree};

use crate::support::{lhs, trim, valid};

fn integer_power(a: &Tree, k: i32) -> Tree {
    if k < 0 {
        return integer_power(a, -k).unary(Op::Inv, 1.0);
    }
    if k == 1 {
        return *a;
    }
    if k % 3 == 0 {
        return integer_power(a, k / 3).unary(Op::Cube, 1.0);
    }
    if k % 2 == 0 {
        return integer_power(a, k / 2).unary(Op::Square, 1.0);
    }
    a.binary(&integer_power(a, k - 1), Op::Mul, 1.0)
}

fn put(compact: &mut Tree, op: Op, k: f64) {
    compact.push(op, k).expect("pulling gains outwards never lengthens a program");
}

fn factor(t: &Tree, j: usize, compact: &mut Tree) -> f64 {
    let gene = t.genes()[j];
    if gene.op == Op::Var {
        put(compact, Op::Var, gene.k);
        return 1.0;
    }
    let a = if gene.op.is_binary() { factor(t, lhs(t, j), compact) } else { 1.0 };
    let b = factor(t, j - 1, compact);
    let mut put = |op: Op, k: f64| put(compact, op, k);
    match gene.op {
        Op::Gain => return gene.k * b,
        Op::Shift => {
            put(Op::Shift, gene.k / b);
            return b;
        }
        Op::Add => {
            put(Op::Add, gene.k * b / a);
            return a;
        }
        Op::Mul => {
            put(Op::Mul, 1.0);
            return a * b;
        }
        Op::Div => {
            put(Op::Div, 1.0);
            return a / b;
        }
        Op::Square => {
            put(Op::Square, 1.0);
            return b * b;
        }
        Op::Cube => {
            put(Op::Cube, 1.0);
            return b * b * b;
        }
        Op::Abs => {
            put(Op::Abs, 1.0);
            return b.abs();
        }
        Op::Inv => {
            put(Op::Inv, 1.0);
            return 1.0 / b;
        }
        Op::Root if b > 0.0 => {
            put(Op::Root, 1.0);
            return b.sqrt();
        }
        _ => {}
    }
    if b != 1.0 {
        put(Op::Gain, b);
    }
    put(gene.op, gene.k);
    1.0
}

pub(crate) fn compact(t: &Tree) -> Option<Tree> {
    let mut out = Tree::new();
    let gain = factor(t, t.len() - 1, &mut out);
    (gain != 0.0 && gain.is_finite()).then(|| trim(out))
}

pub(crate) fn decode_seeds(seeds: &[Tree], inputs: usize) -> Vec<Tree> {
    let mut trees = Vec::new();
    for seed in seeds {
        if seed.roots() != 1 || seed.genes().iter().any(|gene| gene.op == Op::Var && gene.k as usize >= inputs) {
            continue;
        }
        let mut t = Tree::new();
        for gene in seed.genes() {
            let k = gene.k;
            if gene.op == Op::Power && k != 0.0 && k.abs() <= 64.0 && k == k.round() {
                let last = t.len() - 1;
                t = t.replace(last, &integer_power(&t.branch(last), k as i32));
                if t.is_empty() {
                    break;
                }
            } else if t.len() == NODES {
                t = Tree::new();
                break;
            } else {
                t.push(gene.op, k).expect("a seed is a well-formed postfix program");
            }
        }
        t = trim(t);
        if t.params() > PARAMS
            && let Some(shorter) = compact(&t)
        {
            t = shorter;
        }
        if valid(&t) {
            trees.push(t);
        }
    }
    trees
}
