mod kernel;

use std::fmt;

use eqfind_core::{Expr, Fun, Mat};
use rustc_hash::FxHashSet;

use crate::token::{Token, parse_float, parse_int};
use kernel::{Instr, NODES, Op, PARAMS, fit_programs};

pub const SEED: u64 = 1771;
pub const LIMIT: usize = 12;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FitError {
    Shape,
    NotFinite,
}

impl fmt::Display for FitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            FitError::Shape => "Expected X[n,d] and y[n] with n > 0",
            FitError::NotFinite => "Expected finite X and y",
        })
    }
}

impl std::error::Error for FitError {}

fn operator(token: &Token) -> Option<Op> {
    Some(match token {
        Token::Add => Op::Add,
        Token::Sub => Op::Sub,
        Token::Mul => Op::Mul,
        Token::Div => Op::Div,
        Token::Pow => Op::Pow,
        Token::Rootn => Op::Root,
        Token::Neg => Op::Neg,
        Token::Inv => Op::Inv,
        Token::Abs => Op::Abs,
        Token::Sin => Op::Sin,
        Token::Cos => Op::Cos,
        Token::Tan => Op::Tan,
        Token::Asin => Op::Asin,
        Token::Acos => Op::Acos,
        Token::Atan => Op::Atan,
        Token::Sinh => Op::Sinh,
        Token::Cosh => Op::Cosh,
        Token::Tanh => Op::Tanh,
        Token::Asinh => Op::Asinh,
        Token::Acosh => Op::Acosh,
        Token::Atanh => Op::Atanh,
        Token::Exp => Op::Exp,
        Token::Log => Op::Log,
        _ => return None,
    })
}

struct Compiler<'a> {
    tokens: &'a [Token],
    inputs: usize,
    pos: usize,
    slots: usize,
    code: Vec<Instr>,
}

impl Compiler<'_> {
    fn emit(&mut self, op: Op, a: u32, b: u32, value: f64) -> u32 {
        self.code.push(Instr { op, a, b, value });
        (self.code.len() - 1) as u32
    }

    fn parse(&mut self) -> Option<u32> {
        let tokens = self.tokens;
        let token = tokens.get(self.pos)?;
        self.pos += 1;
        match token {
            Token::Var(k) if (1..=self.inputs).contains(&(*k as usize)) => {
                return Some(self.emit(Op::Var, 0, 0, f64::from(*k - 1)));
            }
            Token::AddOpen | Token::MulOpen => {
                let (section, close) = token.group()?;
                let (direct, inverse, unary) = if *token == Token::AddOpen { (Op::Add, Op::Sub, Op::Neg) } else { (Op::Mul, Op::Div, Op::Inv) };
                let mut members = Vec::new();
                loop {
                    let next = tokens.get(self.pos)?;
                    if *next == section || *next == close {
                        break;
                    }
                    members.push(self.parse()?);
                }
                let mut n = members.len();
                let mut result = members.pop();
                while let Some(member) = members.pop() {
                    result = Some(self.emit(direct, member, result?, 0.));
                }
                if tokens[self.pos] == section {
                    self.pos += 1;
                    if *tokens.get(self.pos)? == close {
                        return None;
                    }
                    while *tokens.get(self.pos)? != close {
                        let member = self.parse()?;
                        result = Some(match result {
                            None => self.emit(unary, member, 0, 0.),
                            Some(left) => self.emit(inverse, left, member, 0.),
                        });
                        n += 1;
                    }
                }
                self.pos += 1;
                return if n < 2 { None } else { result };
            }
            Token::Constant => {
                self.slots += 1;
                return Some(self.emit(Op::Param, 0, 0, (self.slots - 1) as f64));
            }
            Token::Pi => return Some(self.emit(Op::Pi, 0, 0, std::f64::consts::PI)),
            Token::E => return Some(self.emit(Op::E, 0, 0, std::f64::consts::E)),
            _ => {}
        }
        if let Some(op) = operator(token) {
            let a = self.parse()?;
            let b = if op < Op::Neg { self.parse()? } else { 0 };
            return Some(self.emit(op, a, b, 0.));
        }
        let Token::Literal(literal) = token else {
            return None;
        };
        let text = literal.as_str();
        let number = match text.split_once('/') {
            Some((numerator, denominator)) => {
                let numerator = parse_float(numerator)?;
                let denominator = parse_int(denominator)?;
                if denominator.is_zero() {
                    return None;
                }
                numerator / denominator.to_f64()
            }
            None => parse_float(text)?,
        };
        number.is_finite().then(|| self.emit(Op::Literal, 0, 0, number))
    }
}

fn compile(tokens: &[Token], inputs: usize) -> Option<Vec<Instr>> {
    let mut compiler = Compiler { tokens, inputs, pos: 0, slots: 0, code: Vec::new() };
    compiler.parse()?;
    if compiler.pos != tokens.len() || compiler.code.len() > NODES || compiler.slots > PARAMS {
        return None;
    }
    Some(compiler.code)
}

fn number(x: f64) -> Expr {
    if x.fract() == 0. && x.abs() <= 1e6 { Expr::int(x as i128) } else { Expr::float(x) }
}

#[derive(Default)]
struct OpenRoots {
    roots: Vec<(Expr, Expr)>,
}

impl OpenRoots {
    fn placeholder(&mut self, a: &Expr, degree: &Expr) -> Expr {
        let known = self.roots.iter().position(|(b, n)| b == a && n == degree);
        let at = known.unwrap_or_else(|| {
            self.roots.push((a.clone(), degree.clone()));
            self.roots.len() - 1
        });
        Expr::symbol(&format!("_real_root{at}"))
    }

    fn open(expr: &Expr) -> bool {
        expr.free_symbols().iter().any(|symbol| symbol.input().is_none())
    }
}

fn real_root(a: &Expr, degree: &Expr, open: &mut OpenRoots) -> Expr {
    if !degree.is_constant() {
        return open.placeholder(a, degree);
    }
    let n = degree.to_f64();
    let odd = n.is_finite() && n.rem_euclid(2.) == 1.;
    if n.abs() != 1. && odd { a.sign() * a.abs().pow(&degree.recip()) } else { a.pow(&degree.recip()) }
}

fn decode(code: &[Instr], params: &[f64], open: &mut OpenRoots) -> Expr {
    const FUNCTIONS: [Fun; 15] = [
        Fun::Abs,
        Fun::Sin,
        Fun::Cos,
        Fun::Tan,
        Fun::Asin,
        Fun::Acos,
        Fun::Atan,
        Fun::Sinh,
        Fun::Cosh,
        Fun::Tanh,
        Fun::Asinh,
        Fun::Acosh,
        Fun::Atanh,
        Fun::Exp,
        Fun::Log,
    ];
    let mut values: Vec<Expr> = Vec::with_capacity(code.len());
    for row in code {
        let (i, j) = (row.a as usize, row.b as usize);
        let z = match row.op {
            Op::Var => Expr::sym(row.value as usize),
            Op::Param => number(params[row.value as usize]),
            Op::Literal => number(row.value),
            Op::Pi => Expr::pi(),
            Op::E => Expr::e(),
            Op::Add => &values[i] + &values[j],
            Op::Sub => &values[i] - &values[j],
            Op::Mul => &values[i] * &values[j],
            Op::Div => &values[i] / &values[j],
            Op::Pow => values[i].pow(&values[j]),
            Op::Root => {
                let (a, degree) = (&values[i], &values[j]);
                match degree.as_rat().filter(|r| r.is_integer()) {
                    None => real_root(a, degree, open),
                    Some(r) if r.numer() % 2 != 0 && r.numer().abs() > 1 => a.sign() * a.abs().pow(&degree.recip()),
                    Some(_) => a.pow(&degree.recip()),
                }
            }
            Op::Neg => -&values[i],
            Op::Inv => values[i].recip(),
            op => values[i].apply(FUNCTIONS[op as usize - Op::Abs as usize]),
        };
        values.push(z);
    }
    values.pop().unwrap_or_else(Expr::zero)
}

pub fn fit(x: &Mat, y: &[f64], programs: &[Vec<Token>], seed: u64, limit: usize) -> Result<Vec<Expr>, FitError> {
    let (n, d) = x.shape();
    if n == 0 || y.len() != n {
        return Err(FitError::Shape);
    }
    if !x.is_finite() || y.iter().any(|v| !v.is_finite()) {
        return Err(FitError::NotFinite);
    }
    if limit == 0 {
        return Ok(Vec::new());
    }
    let mut compiled: Vec<Vec<Instr>> = Vec::new();
    let mut seen: FxHashSet<&[Token]> = FxHashSet::default();
    for program in programs {
        if program.is_empty() || program.len() > 2 * NODES {
            continue;
        }
        if program.iter().any(|token| token.chars() > 64) || !seen.insert(program) {
            continue;
        }
        if let Some(code) = compile(program, d) {
            compiled.push(code);
        }
    }
    if compiled.is_empty() {
        return Ok(Vec::new());
    }
    let columns = x.t();
    let code: Vec<&[Instr]> = compiled.iter().map(Vec::as_slice).collect();
    let output = fit_programs(columns.as_slice(), y, &code, seed, limit.min(code.len()));
    let mut ranked: Vec<usize> = (0..output.len()).collect();
    ranked.sort_by(|&a, &b| output[a].loss.partial_cmp(&output[b].loss).unwrap_or(std::cmp::Ordering::Equal));
    let mut open = OpenRoots::default();
    let mut models: Vec<Expr> = Vec::new();
    for k in ranked {
        if !output[k].loss.is_finite() {
            break;
        }
        let expr = decode(&compiled[k], &output[k].params, &mut open);
        if expr.has_special() || models.contains(&expr) {
            continue;
        }
        models.push(expr);
        if models.len() >= limit {
            break;
        }
    }
    models.retain(|expr| !OpenRoots::open(expr));
    Ok(models)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::token::parse_program;

    fn shape(text: &str, inputs: usize) -> Option<Vec<(Op, u32, u32, f64)>> {
        let tokens: Vec<&str> = text.split_whitespace().collect();
        compile(&parse_program(&tokens), inputs).map(|code| code.iter().map(|r| (r.op, r.a, r.b, r.value)).collect())
    }

    #[test]
    fn groups_associate_correctly() {
        let code = shape("<add> x1 x2 <constant> <sub> 2 x1 </add>", 2).unwrap();
        let ops: Vec<Op> = code.iter().map(|r| r.0).collect();
        assert_eq!(ops, [Op::Var, Op::Var, Op::Param, Op::Add, Op::Add, Op::Literal, Op::Sub, Op::Var, Op::Sub]);
        assert_eq!((code[3].1, code[3].2), (1, 2));
        assert_eq!((code[4].1, code[4].2), (0, 3));
        assert_eq!((code[6].1, code[6].2), (4, 5));
        assert_eq!((code[8].1, code[8].2), (6, 7));
        let code = shape("<mul> <div> x1 x2 </mul>", 2).unwrap();
        assert_eq!(code.iter().map(|r| r.0).collect::<Vec<_>>(), [Op::Var, Op::Inv, Op::Var, Op::Div]);
    }

    #[test]
    fn malformed_programs_do_not_compile() {
        for text in
            ["<add> x1 </add>", "<add> x1 x2 <sub> </add>", "+ x1", "x1 x2", "x3", "x0", "</add>", "<add> x1 x2", "1/0", "inf", "nan", "abc", "<sub>", "pow x1"]
        {
            assert!(shape(text, 2).is_none(), "{text}");
        }
        assert_eq!(shape("3/4", 1).unwrap(), [(Op::Literal, 0, 0, 0.75)]);
        assert_eq!(shape("neg 1e-3", 1).unwrap()[0], (Op::Literal, 0, 0, 1e-3));
    }

    #[test]
    fn limits_on_size() {
        let mut chain = vec!["neg"; 255];
        chain.push("x1");
        assert!(compile(&parse_program(&chain), 1).is_some());
        chain.insert(0, "neg");
        assert!(compile(&parse_program(&chain), 1).is_none());
        let mut sum = vec!["<add>"];
        sum.extend(["<constant>"; 25]);
        sum.push("</add>");
        assert!(compile(&parse_program(&sum), 1).is_none());
    }
}
