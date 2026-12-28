use crate::fault::{Fault, Outcome};
use crate::numpy::{self, ScalarPower};
use crate::pyexpr::{self, BinaryOp, Node, NodeId, Number, Tree, UnaryOp};

pub(crate) const MAX_LENGTH: usize = 250_000;

pub(crate) const REPLAY_DEPTH: usize = 995;
pub(crate) const FIT_DEPTH: usize = 994;

#[derive(Clone, Debug)]
enum Operand {
    Scalar(f64),
    Rows(Vec<f64>),
}

impl Operand {
    fn map(self, f: impl Fn(f64) -> f64) -> Operand {
        match self {
            Operand::Scalar(x) => Operand::Scalar(f(x)),
            Operand::Rows(mut rows) => {
                for x in &mut rows {
                    *x = f(*x);
                }
                Operand::Rows(rows)
            }
        }
    }

    fn zip(self, other: Operand, f: impl Fn(f64, f64) -> f64) -> Operand {
        match (self, other) {
            (Operand::Scalar(a), Operand::Scalar(b)) => Operand::Scalar(f(a, b)),
            (Operand::Scalar(a), Operand::Rows(mut rows)) => {
                for b in &mut rows {
                    *b = f(a, *b);
                }
                Operand::Rows(rows)
            }
            (Operand::Rows(mut rows), Operand::Scalar(b)) => {
                for a in &mut rows {
                    *a = f(*a, b);
                }
                Operand::Rows(rows)
            }
            (Operand::Rows(mut rows), Operand::Rows(other)) => {
                for (a, b) in rows.iter_mut().zip(other) {
                    *a = f(*a, b);
                }
                Operand::Rows(rows)
            }
        }
    }
}

fn function(name: &str) -> Option<fn(f64) -> f64> {
    Some(match name {
        "sin" => f64::sin,
        "cos" => f64::cos,
        "tan" => f64::tan,
        "exp" => f64::exp,
        "log" => f64::ln,
        "tanh" => numpy::tanh,
        "sinh" => f64::sinh,
        "cosh" => f64::cosh,
        "sqrt" => f64::sqrt,
        "acos" => f64::acos,
        "asin" => f64::asin,
        "atan" => f64::atan,
        "sign" => numpy::sign,
        "acosh" => f64::acosh,
        "asinh" => f64::asinh,
        "atanh" => numpy::atanh,
        "Abs" => f64::abs,
        "floor" => f64::floor,
        "ceiling" => f64::ceil,
        _ => return None,
    })
}

struct Evaluator<'a> {
    tree: &'a Tree,
    columns: &'a [Vec<f64>],
    depth_limit: usize,
}

fn unsupported() -> Fault {
    Fault::value("unsupported operation or input in the saved equation")
}

impl Evaluator<'_> {
    fn column(&self, name: &str) -> Option<&Vec<f64>> {
        let digits = name.strip_prefix('x')?;
        let canonical = digits == "0" || (!digits.starts_with('0') && !digits.is_empty());
        if !canonical || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        self.columns.get(digits.parse::<usize>().ok()?)
    }

    fn visit(&self, id: NodeId, depth: usize) -> Outcome<Operand> {
        if depth > self.depth_limit {
            return Err(Fault::recursion("maximum recursion depth exceeded"));
        }
        match self.tree.node(id) {
            Node::Name(name) => match name.as_str() {
                "pi" => Ok(Operand::Scalar(std::f64::consts::PI)),
                "E" => Ok(Operand::Scalar(std::f64::consts::E)),
                name => self.column(name).map(|column| Operand::Rows(column.clone())).ok_or_else(unsupported),
            },
            Node::Number(Number::Finite(value)) => Ok(Operand::Scalar(*value)),
            Node::Number(Number::TooLarge) => Err(Fault::overflow("int too large to convert to float")),
            Node::Number(Number::Infinite | Number::Complex) => Err(unsupported()),
            Node::Binary(op, left, right) => {
                let left = self.visit(*left, depth + 1)?;
                let right = self.visit(*right, depth + 1)?;
                Ok(match op {
                    BinaryOp::Add => left.zip(right, |a, b| a + b),
                    BinaryOp::Sub => left.zip(right, |a, b| a - b),
                    BinaryOp::Mul => left.zip(right, |a, b| a * b),
                    BinaryOp::Div => left.zip(right, |a, b| a / b),
                    BinaryOp::Pow => match right {
                        Operand::Scalar(exponent) => {
                            let power = ScalarPower::of(exponent);
                            left.map(|a| power.apply(a))
                        }
                        rows => left.zip(rows, numpy::pow),
                    },
                })
            }
            Node::Unary(op, operand) => {
                let operand = self.visit(*operand, depth + 1)?;
                Ok(match op {
                    UnaryOp::Pos => operand,
                    UnaryOp::Neg => operand.map(|a| -a),
                })
            }
            Node::Call { function: name, arguments, keywords } => {
                let f = function(name).filter(|_| !keywords && arguments.len() == 1).ok_or_else(unsupported)?;
                Ok(self.visit(arguments[0], depth + 1)?.map(f))
            }
            Node::Other => Err(unsupported()),
        }
    }
}

pub(crate) fn evaluate(text: &str, columns: &[Vec<f64>], rows: usize, depth_limit: usize) -> Outcome<Vec<f64>> {
    if text.is_empty() || text.chars().count() > MAX_LENGTH {
        return Err(Fault::value("invalid saved equation"));
    }
    let tree = pyexpr::parse(text).map_err(|_| Fault::value("malformed scalar expression"))?;
    let evaluator = Evaluator { tree: &tree, columns, depth_limit };
    let values = match evaluator.visit(tree.root(), 1)? {
        Operand::Scalar(value) => vec![value; rows],
        Operand::Rows(values) => values,
    };
    if values.iter().any(|v| !v.is_finite()) {
        return Err(Fault::value("prediction outside the finite real domain of this equation"));
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::{Expr, Node, Program};

    #[test]
    fn frozen_phase_replays_the_fitted_sum_without_symbolic_reordering() {
        let phase = Expr::raw(Node::Add([Expr::sym(0), -Expr::sym(1), Expr::sym(2)].into()));
        let law = (Expr::float(1.7) * phase).cos();
        let mut fit = eqfind::Formula::new(law.clone(), 3, "numeric", 2);
        fit.numerical_source = Some(law.clone());
        let columns = [vec![1e17, 3.], vec![1e17, 2.], vec![1., 0.5]];
        let expected = Program::new(&law).run(&columns.each_ref().map(Vec::as_slice), 2, &[]);
        for robust in [false, true] {
            let (text, _) = eqfind::prediction_text(&fit, robust).unwrap();
            assert_eq!(evaluate(&text, &columns, 2, REPLAY_DEPTH).unwrap(), expected);
        }
    }

    #[test]
    fn exported_integer_powers_and_floating_powers_keep_their_distinct_rounding() {
        let column: Vec<_> = (1..=191).map(|k| k as f64 / 97. - 1.).collect();
        let x = Expr::sym(0) + Expr::float(1.11);
        let check = |expr: Expr| {
            let program = Program::new(&expr);
            let text = program.numeric_text(MAX_LENGTH).unwrap();
            let replay = evaluate(&text, std::slice::from_ref(&column), column.len(), REPLAY_DEPTH).unwrap();
            let expected = program.run(&[&column], column.len(), &[]);
            assert_eq!(replay, expected, "{text}");
        };
        for k in [-63, -11, -4, -3, -2, -1, 0, 1, 2, 3, 7, 10, 16, 63, 64] {
            let t = Expr::raw(Node::Pow(x.clone(), Expr::int(k)));
            check(Expr::raw(Node::Mul([Expr::float(1.3), Expr::raw(Node::Pow(t.clone(), Expr::int(-1)))].into())));
            check(t);
        }
        for exponent in [Expr::int(3), Expr::float(3.)] {
            let cube = Expr::raw(Node::Pow(x.clone(), exponent));
            check((Expr::float(643.93) * cube).tan().sin());
        }
    }
}
