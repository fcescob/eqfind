use crate::assume::Fact;
use crate::build::{add_all, div, mul_all, neg, sub};
use crate::expr::{Expr, Fun, Node};
use crate::funcs::fun;
use crate::num::{Num, Rat, exact_root};
use crate::power::{expand_power_base, pow};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Hint {
    Log,
    Mul,
    Multinomial,
    PowerBase,
    PowerExp,
}

fn perfect_power(n: i128) -> Option<(i128, u32)> {
    if n < 4 {
        return None;
    }
    let bits = 128 - n.leading_zeros();
    (2..=bits).rev().find_map(|e| exact_root(n, e).filter(|r| *r > 1).map(|r| (r, e)))
}

fn expand_log(e: &Expr, arg: &Expr) -> Expr {
    let log = |x: &Expr| fun(Fun::Log, x);
    let again = |x: &Expr| match x.node() {
        Node::Fun(Fun::Log, inner) => expand_log(x, inner),
        _ => x.clone(),
    };
    match arg.node() {
        Node::Num(Num::Rat(r)) if r.is_integer() => {
            if let Some((b, k)) = perfect_power(r.numer()) {
                return mul_all([Expr::int(i128::from(k)), log(&Expr::int(b))]);
            }
        }
        Node::Num(Num::Rat(r)) => return sub(&log(&Expr::int(r.numer())), &log(&Expr::int(r.denom()))),
        Node::Mul(args) => {
            let (mut terms, mut rest): (Vec<Expr>, Vec<Expr>) = (Vec::new(), Vec::new());
            for x in args.iter() {
                if x.ask(Fact::Positive) == Some(true) {
                    terms.push(again(&log(x)));
                } else if x.ask(Fact::Negative) == Some(true) {
                    terms.push(log(&neg(x)));
                    rest.push(Expr::int(-1));
                } else {
                    rest.push(x.clone());
                }
            }
            return add_all([add_all(terms), log(&mul_all(rest))]);
        }
        Node::Pow(b, x) => {
            let small = || {
                add_all([x.clone(), Expr::one()]).ask(Fact::Positive) == Some(true) && add_all([x.clone(), Expr::int(-1)]).ask(Fact::Nonpositive) == Some(true)
            };
            if x.ask(Fact::ExtendedReal) == Some(true) && (b.ask(Fact::Positive) == Some(true) || small()) {
                return mul_all([x.clone(), again(&log(b))]);
            }
        }
        _ => {}
    }
    e.clone()
}

fn expand_sums(sums: &[Expr]) -> Vec<Expr> {
    if sums.len() == 1 {
        return sums[0].add_args().to_vec();
    }
    let (left, right) = sums.split_at(sums.len() / 2);
    let (left, right) = (expand_sums(left), expand_sums(right));
    let mut terms = Vec::with_capacity(left.len() * right.len());
    for a in &left {
        for b in &right {
            terms.push(mul_all([a.clone(), b.clone()]));
        }
    }
    add_all(terms).add_args().to_vec()
}

fn expand_mul(e: &Expr) -> Expr {
    let (mut n, mut d) = e.fraction();
    if d.is_mul() {
        if n.is_mul() {
            n = expand_mul(&n);
        }
        d = expand_mul(&d);
    }
    let expr = div(&n, &d);
    let Node::Mul(args) = expr.node() else { return expr };
    let (sums, plain): (Vec<Expr>, Vec<Expr>) = args.iter().cloned().partition(Expr::is_add);
    if sums.is_empty() {
        return expr;
    }
    let plain = mul_all(plain);
    add_all(expand_sums(&sums).into_iter().map(|term| mul_all([plain.clone(), term])))
}

fn multinomial(m: usize, n: u32) -> Option<Vec<(Vec<u32>, i128)>> {
    let coefficient = |powers: &[u32]| -> Option<i128> {
        let (mut c, mut left) = (1i128, n);
        for &k in powers {
            for step in 0..k {
                c = c.checked_mul(i128::from(left - step))? / i128::from(step + 1);
            }
            left -= k;
        }
        Some(c)
    };
    let mut out: Vec<(Vec<u32>, i128)> = Vec::new();
    if m == 2 {
        let mut push = |a: u32, b: u32| -> Option<()> {
            if !out.iter().any(|(k, _)| k[0] == a) {
                out.push((vec![a, b], coefficient(&[a, b])?));
            }
            Some(())
        };
        push(0, n)?;
        push(n, 0)?;
        for k in 1..=n / 2 {
            push(k, n - k)?;
            push(n - k, k)?;
        }
        return Some(out);
    }
    let mut t = vec![0u32; m];
    t[0] = n;
    out.push((t.clone(), 1));
    let mut j = if n > 0 { 0 } else { m };
    while j + 1 < m {
        let tj = t[j];
        if j > 0 {
            t[j] = 0;
            t[0] = tj;
        }
        if tj > 1 {
            t[j + 1] += 1;
            j = 0;
        } else {
            j += 1;
            t[j] += 1;
        }
        t[0] -= 1;
        out.push((t.clone(), coefficient(&t)?));
    }
    Some(out)
}

fn expand_multinomial(e: &Expr, base: &Expr, exp: &Expr) -> Expr {
    if let (Some(r), Node::Add(terms)) = (exp.as_rat(), base.node()) {
        if r.is_positive() {
            if !r.is_integer() {
                let whole = r.numer().div_euclid(r.denom());
                if whole == 0 {
                    return e.clone();
                }
                let radical = pow(base, &Expr::num(Num::Rat(r.checked_sub(Rat::int(whole)).unwrap_or(r))));
                let power = pow(base, &Expr::int(whole));
                let expanded = match power.node() {
                    Node::Pow(b, x) => expand_multinomial(&power, b, x),
                    _ => power,
                };
                return add_all(expanded.add_args().iter().map(|term| mul_all([term.clone(), radical.clone()])));
            }
            let Some(table) = u32::try_from(r.numer()).ok().filter(|n| *n <= 64).and_then(|n| multinomial(terms.len(), n)) else {
                return e.clone();
            };
            return add_all(table.into_iter().map(|(powers, coeff)| {
                let mut factors = Vec::with_capacity(terms.len() + 1);
                factors.push(Expr::int(coeff));
                for (g, m) in terms.iter().zip(powers) {
                    if m != 0 {
                        factors.push(pow(g, &Expr::int(i128::from(m))));
                    }
                }
                mul_all(factors)
            }));
        }
        if r.numer().abs() > r.denom() {
            let positive = pow(base, &Expr::num(Num::Rat(-r)));
            let expanded = match positive.node() {
                Node::Pow(b, x) => expand_multinomial(&positive, b, x),
                _ => positive,
            };
            return pow(&expanded, &Expr::int(-1));
        }
        return e.clone();
    }
    if let (Node::Add(terms), Some(b)) = (exp.node(), base.as_num())
        && (!b.is_zero() || all_one_sign(terms))
    {
        let (numbers, tail): (Vec<Expr>, Vec<Expr>) = terms.iter().cloned().partition(Expr::is_num);
        let rest = match tail.len() {
            0 => Expr::zero(),
            1 => tail[0].clone(),
            _ => Expr::raw(Node::Add(tail.into())),
        };
        let mut factors: Vec<Expr> = numbers.iter().map(|t| pow(base, t)).collect();
        factors.push(pow(base, &rest));
        return mul_all(factors);
    }
    e.clone()
}

fn all_one_sign(terms: &[Expr]) -> bool {
    let (mut up, mut down) = (false, false);
    for a in terms {
        if a.ask(Fact::Nonnegative) == Some(true) {
            if down {
                return false;
            }
            up = true;
        } else if a.ask(Fact::Nonpositive) == Some(true) {
            if up {
                return false;
            }
            down = true;
        } else {
            return false;
        }
    }
    true
}

fn apply(e: &Expr, hint: Hint) -> Expr {
    match (hint, e.node()) {
        (Hint::Log, Node::Fun(Fun::Log, a)) => expand_log(e, a),
        (Hint::Mul, Node::Mul(_)) => expand_mul(e),
        (Hint::Multinomial, Node::Pow(b, x)) => expand_multinomial(e, b, x),
        (Hint::PowerBase, Node::Pow(b, x)) => match b.node() {
            Node::Mul(args) if x.ask(Fact::Integer) == Some(true) => mul_all(args.iter().map(|a| Expr::raw(Node::Pow(a.clone(), x.clone())))),
            Node::Mul(args) => expand_power_base(args, x),
            _ => e.clone(),
        },
        (Hint::PowerExp, Node::Pow(b, x)) => match x.node() {
            Node::Add(terms) if b.ask(Fact::Zero) == Some(false) || all_one_sign(terms) => mul_all(terms.iter().map(|t| pow(b, t))),
            _ => e.clone(),
        },
        (Hint::PowerExp, Node::Fun(Fun::Exp, a)) => match a.node() {
            Node::Add(terms) => mul_all(terms.iter().map(|t| fun(Fun::Exp, t))),
            _ => e.clone(),
        },
        _ => e.clone(),
    }
}

fn expand_hint(e: &Expr, hint: Hint) -> Expr {
    let rebuilt = match e.node() {
        Node::Add(args) | Node::Mul(args) => {
            let new: Vec<Expr> = args.iter().map(|a| expand_hint(a, hint)).collect();
            if new.iter().zip(args.iter()).all(|(a, b)| a == b) {
                e.clone()
            } else if e.is_add() {
                add_all(new)
            } else {
                mul_all(new)
            }
        }
        Node::Pow(b, x) => {
            let (nb, nx) = (expand_hint(b, hint), expand_hint(x, hint));
            if nb == *b && nx == *x { e.clone() } else { pow(&nb, &nx) }
        }
        Node::Fun(f, a) => {
            let na = expand_hint(a, hint);
            if na == *a { e.clone() } else { fun(*f, &na) }
        }
        _ => return e.clone(),
    };
    apply(&rebuilt, hint)
}

pub(crate) fn expand_products(e: &Expr) -> Expr {
    let mut e = e.clone();
    loop {
        let next = expand_hint(&e, Hint::Mul);
        if next == e {
            return e;
        }
        e = next;
    }
}

impl Expr {
    pub fn expand(&self) -> Expr {
        if self.has_special() {
            return self.clone();
        }
        let mut e = self.clone();
        for hint in [Hint::Log, Hint::Multinomial, Hint::Mul, Hint::PowerBase, Hint::PowerExp] {
            e = expand_hint(&e, hint);
        }
        loop {
            let was = e.clone();
            for hint in [Hint::Multinomial, Hint::Mul, Hint::Log] {
                e = expand_hint(&e, hint);
            }
            if e == was {
                return e;
            }
        }
    }
}
