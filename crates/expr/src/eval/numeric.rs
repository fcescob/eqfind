use super::{Arg, Op, Program};
use std::fmt::Write;

struct Writer<'a> {
    program: &'a Program,
    limit: usize,
    out: String,
}

const SUM: u8 = 1;
const PRODUCT: u8 = 2;
const POWER: u8 = 3;
const ATOM: u8 = 4;

impl Writer<'_> {
    fn integer_power(&mut self, a: Arg, k: i32, depth: usize) -> Option<()> {
        let mut bits = k.unsigned_abs();
        if bits == 0 {
            self.out.push_str("1.0");
            return Some(());
        }
        if k < 0 {
            self.out.push_str("1.0/(");
        }
        while bits != 0 {
            let squares = bits.trailing_zeros() as usize;
            for _ in 1..squares {
                self.out.push('(');
            }
            self.argument(a, ATOM, depth + squares + bits.count_ones() as usize)?;
            if squares > 0 {
                self.out.push_str("**2");
                for _ in 1..squares {
                    self.out.push_str(")**2");
                }
            }
            bits &= bits - 1;
            if bits != 0 {
                self.out.push('*');
            }
        }
        if k < 0 {
            self.out.push(')');
        }
        Some(())
    }

    fn argument(&mut self, a: Arg, min: u8, depth: usize) -> Option<()> {
        if self.out.len() > self.limit || depth > 990 {
            return None;
        }
        let op = match a {
            Arg::Reg(index) => self.program.ops[index as usize],
            Arg::Var(i) => return write!(self.out, "x{i}").ok(),
            Arg::Const(x) if x.is_finite() => {
                let wrap = min >= POWER && x.is_sign_negative();
                if wrap {
                    self.out.push('(');
                }
                write!(self.out, "{x:?}").ok()?;
                if wrap {
                    self.out.push(')');
                }
                return Some(());
            }
            _ => return None,
        };
        let priority = match op {
            Op::Add(..) | Op::Sub(..) => SUM,
            Op::Mul(..) | Op::Div(..) | Op::Powi(..) => PRODUCT,
            Op::Pow(..) | Op::Square(_) => POWER,
            Op::Load(x) => return self.argument(x, min, depth),
            _ => ATOM,
        };
        if priority < min {
            self.out.push('(');
        }
        let mut binary = |a, op: &str, b| {
            self.argument(a, priority, depth + 1)?;
            self.out.push_str(op);
            self.argument(b, priority + 1, depth + 1)
        };
        match op {
            Op::Add(a, b) => binary(a, "+", b)?,
            Op::Sub(a, b) => binary(a, "-", b)?,
            Op::Mul(a, b) => binary(a, "*", b)?,
            Op::Div(a, b) => binary(a, "/", b)?,
            Op::Pow(a, b) => {
                self.argument(a, ATOM, depth + 1)?;
                self.out.push_str("**");
                self.argument(b, POWER, depth + 1)?;
            }
            Op::Powi(x, k) => self.integer_power(x, k, depth + 1)?,
            Op::Square(x) => {
                self.argument(x, ATOM, depth + 1)?;
                self.out.push_str("**2");
            }
            Op::Sqrt(x) | Op::Fun(_, x) => {
                self.out.push_str(if let Op::Fun(f, _) = op { f.name() } else { "sqrt" });
                self.out.push('(');
                self.argument(x, 0, depth + 1)?;
                self.out.push(')');
            }
            Op::Load(_) => unreachable!(),
        }
        if priority < min {
            self.out.push(')');
        }
        Some(())
    }
}

impl Program {
    pub fn numeric_text(&self, limit: usize) -> Option<String> {
        let mut writer = Writer { program: self, limit, out: String::new() };
        writer.argument(Arg::Reg((self.ops.len() - 1) as u32), 0, 0)?;
        (writer.out.len() <= limit).then_some(writer.out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Expr, Node};

    #[test]
    fn preserves_right_nested_cancellation_and_constant_bases() {
        let sum = |a, b| Expr::raw(Node::Add([a, b].into()));
        let small = Expr::raw(Node::Pow(Expr::float(-1.), Expr::sym(0)));
        let diff = sum(Expr::sym(1), sum(Expr::sym(2), small));
        let p = Program::new(&diff);
        let text = p.numeric_text(500).unwrap();
        assert_eq!(p.at(&[2., 1e17, -1e17], &[]), 0.);
        assert!(p.numeric_text(text.len() - 1).is_none());
        assert!(p.numeric_text(text.len()).is_some());
        let parsed = crate::parse(&text).unwrap();
        assert_eq!(parsed.eval_at(&[2., 1., 1.]), 3.);
        assert!(Program::parametric(&diff).0.numeric_text(500).is_none());
    }
}
