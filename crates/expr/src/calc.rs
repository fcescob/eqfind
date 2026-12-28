use rustc_hash::{FxHashMap, FxHashSet};

use crate::assume::Fact;
use crate::build::{add_all, keep_coeff, mul_all, neg, split_power};
use crate::expr::{Expr, Fun, Node, Sym, sympy_cmp};
use crate::funcs::fun;
use crate::num::{Num, Rat};
use crate::power::pow;

fn gcd(mut a: i128, mut b: i128) -> i128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.abs()
}

fn primitive(e: &Expr, args: &[Expr]) -> (Rat, Expr) {
    let mut terms: Vec<(Rat, Expr)> = Vec::with_capacity(args.len());
    let (mut top, mut bottom) = (0i128, 1i128);
    for a in args {
        let (c, m) = match a.coeff_rest() {
            (Num::Rat(c), m) => (c, m),
            _ => (Rat::ONE, a.clone()),
        };
        top = gcd(top, c.numer());
        bottom = match bottom.checked_mul(c.denom() / gcd(bottom, c.denom())) {
            Some(v) => v,
            None => return (Rat::ONE, e.clone()),
        };
        terms.push((c, m));
    }
    if top == 1 && bottom == 1 {
        return (Rat::ONE, e.clone());
    }
    let mut out: Vec<Expr> = Vec::with_capacity(terms.len());
    for (c, m) in terms {
        let Some(scaled) = (c.numer() / top).checked_mul(bottom / c.denom()) else { return (Rat::ONE, e.clone()) };
        out.push(keep_coeff(Num::int(scaled), &m));
    }
    let lead = usize::from(out[0].is_num());
    out[lead..].sort_by(sympy_cmp);
    (Rat::new(top, bottom).unwrap_or(Rat::ONE), Expr::raw(Node::Add(out.into())))
}

impl Expr {
    pub fn subexpressions(&self) -> Vec<Expr> {
        let mut seen = FxHashSet::default();
        let mut out = Vec::new();
        let mut stack = vec![self.clone()];
        while let Some(e) = stack.pop() {
            if seen.insert(e.clone()) {
                let mut kids: Vec<Expr> = e.children().cloned().collect();
                kids.reverse();
                stack.extend(kids);
                out.push(e);
            }
        }
        out
    }

    pub fn preorder(&self) -> Vec<Expr> {
        let mut out = Vec::new();
        let mut stack = vec![self.clone()];
        while let Some(e) = stack.pop() {
            let at = stack.len();
            stack.extend(e.children().cloned());
            stack[at..].reverse();
            out.push(e);
        }
        out
    }

    pub fn has(&self, needle: &Expr) -> bool {
        match needle.node() {
            Node::Add(parts) | Node::Mul(parts) => {
                let sum = needle.is_add();
                self.any(&|e| match e.node() {
                    Node::Add(args) | Node::Mul(args) if e.is_add() == sum => e == needle || parts.iter().all(|p| args.contains(p)),
                    _ => false,
                })
            }
            _ => self.any(&|e| e == needle),
        }
    }

    pub fn any(&self, test: &dyn Fn(&Expr) -> bool) -> bool {
        test(self) || self.children().any(|c| c.any(test))
    }

    pub fn has_fun(&self, f: Fun) -> bool {
        self.any(&|e| matches!(e.node(), Node::Fun(g, _) if *g == f))
    }

    pub fn free_symbols(&self) -> Vec<Sym> {
        if !self.has_symbols() {
            return Vec::new();
        }
        let mut set = FxHashSet::default();
        for e in self.subexpressions() {
            if let Node::Sym(s) = e.node() {
                set.insert(*s);
            }
        }
        let mut out: Vec<Sym> = set.into_iter().collect();
        out.sort_unstable();
        out
    }

    pub fn inputs_used(&self) -> Vec<usize> {
        self.free_symbols().into_iter().filter_map(Sym::input).collect()
    }

    pub fn is_constant(&self) -> bool {
        !self.has_symbols()
    }

    pub fn floats(&self) -> Vec<f64> {
        if !self.has_float() {
            return Vec::new();
        }
        self.subexpressions()
            .iter()
            .filter_map(|e| match e.node() {
                Node::Num(Num::Float(x)) => Some(*x),
                _ => None,
            })
            .collect()
    }

    pub fn rationals(&self) -> Vec<Rat> {
        self.subexpressions().iter().filter_map(Expr::as_rat).collect()
    }

    pub fn add_args(&self) -> &[Expr] {
        match self.node() {
            Node::Add(args) => args,
            _ => std::slice::from_ref(self),
        }
    }

    pub fn mul_args(&self) -> &[Expr] {
        match self.node() {
            Node::Mul(args) => args,
            _ => std::slice::from_ref(self),
        }
    }

    pub fn as_coeff_mul(&self) -> (Expr, Expr) {
        let (c, rest) = self.coeff_rest();
        (Expr::num(c), rest)
    }

    pub fn as_coeff_add(&self) -> (Expr, Expr) {
        match self.node() {
            Node::Num(_) => (self.clone(), Expr::zero()),
            Node::Add(args) if args[0].is_num() => {
                let rest = if args.len() == 2 { args[1].clone() } else { Expr::raw(Node::Add(args[1..].into())) };
                (args[0].clone(), rest)
            }
            _ => (Expr::zero(), self.clone()),
        }
    }

    pub fn base_exp(&self) -> (Expr, Expr) {
        match self.node() {
            Node::Mul(args) => {
                let mut shared: Option<Expr> = None;
                let mut bases = Vec::with_capacity(args.len());
                for m in args.iter() {
                    let (b, e) = m.base_exp();
                    match &shared {
                        None => shared = Some(e),
                        Some(first) if *first != e || !e.as_rat().is_some_and(Rat::is_integer) => {
                            return (self.clone(), Expr::one());
                        }
                        Some(_) => {}
                    }
                    bases.push(b);
                }
                (mul_all(bases), shared.unwrap_or_else(Expr::one))
            }
            _ => split_power(self),
        }
    }

    pub fn as_independent(&self, x: Sym) -> (Expr, Expr) {
        if matches!(self.node(), Node::Num(Num::Rat(r)) if r.is_zero()) {
            return (self.clone(), self.clone());
        }
        let depends = |e: &Expr| e.any(&|n| n.as_sym() == Some(x));
        let args = match self.node() {
            Node::Add(args) | Node::Mul(args) => args,
            _ => return if depends(self) { (Expr::one(), self.clone()) } else { (self.clone(), Expr::one()) },
        };
        let (dependent, independent): (Vec<Expr>, Vec<Expr>) = args.iter().cloned().partition(depends);
        let sum = self.is_add();
        let mut number = if sum { Num::ZERO } else { Num::ONE };
        let mut held: Vec<Expr> = Vec::with_capacity(dependent.len());
        let mut pending = dependent;
        while let Some(a) = pending.pop() {
            match a.node() {
                Node::Add(inner) if sum => pending.extend(inner.iter().cloned()),
                Node::Mul(inner) if !sum => pending.extend(inner.iter().cloned()),
                Node::Num(n) => {
                    let folded = if sum { number.checked_add(*n) } else { number.checked_mul(*n) };
                    match folded {
                        Some(v) => number = v,
                        None => return (Expr::nan(), Expr::nan()),
                    }
                }
                _ => held.push(a),
            }
        }
        held.sort_by(sympy_cmp);
        if (sum && !number.is_zero()) || (!sum && !number.is_one()) {
            held.insert(0, Expr::num(number));
        }
        let rest = match held.len() {
            0 => {
                if sum {
                    Expr::zero()
                } else {
                    Expr::one()
                }
            }
            1 => held.pop().unwrap(),
            _ => Expr::raw(if sum { Node::Add(held.into()) } else { Node::Mul(held.into()) }),
        };
        (if sum { add_all(independent) } else { mul_all(independent) }, rest)
    }

    pub fn transform(&self, f: &dyn Fn(&Expr) -> Option<Expr>) -> Expr {
        fn walk(e: &Expr, f: &dyn Fn(&Expr) -> Option<Expr>, memo: &mut FxHashMap<Expr, Expr>) -> Expr {
            if let Some(new) = f(e) {
                return new;
            }
            if e.is_atom() {
                return e.clone();
            }
            if let Some(hit) = memo.get(e) {
                return hit.clone();
            }
            let out = match e.node() {
                Node::Add(args) | Node::Mul(args) => {
                    let new: Vec<Expr> = args.iter().map(|a| walk(a, f, memo)).collect();
                    if new.iter().zip(args.iter()).all(|(a, b)| a.ptr_eq(b)) {
                        e.clone()
                    } else if e.is_add() {
                        add_all(new)
                    } else {
                        mul_all(new)
                    }
                }
                Node::Pow(b, x) => {
                    let (nb, nx) = (walk(b, f, memo), walk(x, f, memo));
                    if nb.ptr_eq(b) && nx.ptr_eq(x) { e.clone() } else { pow(&nb, &nx) }
                }
                Node::Fun(g, a) => {
                    let na = walk(a, f, memo);
                    if na.ptr_eq(a) { e.clone() } else { fun(*g, &na) }
                }
                _ => e.clone(),
            };
            memo.insert(e.clone(), out.clone());
            out
        }
        walk(self, f, &mut FxHashMap::default())
    }

    pub(crate) fn transform_up(&self, f: &dyn Fn(&Expr) -> Option<Expr>) -> Expr {
        let rebuilt = match self.node() {
            Node::Add(args) | Node::Mul(args) => {
                let new: Vec<Expr> = args.iter().map(|a| a.transform_up(f)).collect();
                if new.iter().zip(args.iter()).all(|(a, b)| a.ptr_eq(b)) {
                    self.clone()
                } else if self.is_add() {
                    add_all(new)
                } else {
                    mul_all(new)
                }
            }
            Node::Pow(b, x) => {
                let (nb, nx) = (b.transform_up(f), x.transform_up(f));
                if nb.ptr_eq(b) && nx.ptr_eq(x) { self.clone() } else { pow(&nb, &nx) }
            }
            Node::Fun(g, a) => {
                let na = a.transform_up(f);
                if na.ptr_eq(a) { self.clone() } else { fun(*g, &na) }
            }
            _ => self.clone(),
        };
        f(&rebuilt).unwrap_or(rebuilt)
    }

    pub fn xreplace(&self, map: &FxHashMap<Expr, Expr>) -> Expr {
        if map.is_empty() {
            return self.clone();
        }
        self.transform(&|e| map.get(e).cloned())
    }

    pub fn subs(&self, old: &Expr, new: &Expr) -> Expr {
        if old == new {
            return self.clone();
        }
        self.transform(&|e| (e == old).then(|| new.clone()))
    }

    pub fn substitute_inputs(&self, values: &[Expr]) -> Expr {
        self.transform(&|e| e.as_sym().and_then(Sym::input).and_then(|i| values.get(i).cloned()))
    }

    pub fn map_floats(&self, f: &dyn Fn(f64) -> Option<Expr>) -> Expr {
        self.transform(&|e| match e.node() {
            Node::Num(Num::Float(x)) => f(*x),
            _ => None,
        })
    }

    pub fn numer_denom(&self) -> (Expr, Expr) {
        match self.node() {
            Node::Num(Num::Rat(r)) => (Expr::int(r.numer()), Expr::int(r.denom())),
            Node::Mul(args) => {
                let parts: Vec<(Expr, Expr)> = args.iter().map(Expr::numer_denom).collect();
                (mul_all(parts.iter().map(|p| p.0.clone())), mul_all(parts.iter().map(|p| p.1.clone())))
            }
            Node::Add(args) => {
                let (content, primitive) = primitive(self, args);
                let (ncon, dcon) = (Num::int(content.numer()), Num::int(content.denom()));
                let mut groups: Vec<(Expr, Vec<Expr>)> = Vec::new();
                for f in primitive.add_args() {
                    let (n, d) = f.numer_denom();
                    match groups.iter_mut().find(|(den, _)| *den == d) {
                        Some((_, list)) => list.push(n),
                        None => groups.push((d, vec![n])),
                    }
                }
                if groups.len() == 1 {
                    let (d, n) = groups.pop().unwrap();
                    return (add_all(n.iter().map(|ni| keep_coeff(ncon, ni))), keep_coeff(dcon, &d));
                }
                let denominators: Vec<Expr> = groups.iter().map(|(d, _)| d.clone()).collect();
                let numerators: Vec<Expr> = groups.into_iter().map(|(_, n)| add_all(n)).collect();
                let numerator = add_all(
                    (0..numerators.len())
                        .map(|i| mul_all(denominators.iter().enumerate().map(|(j, d)| if i == j { numerators[i].clone() } else { d.clone() }))),
                );
                (keep_coeff(ncon, &numerator), keep_coeff(dcon, &mul_all(denominators)))
            }
            Node::Pow(..) => {
                let (base, mut exp) = split_power(self);
                let (mut n, mut d) = base.numer_denom();
                let mut negative = exp.ask(Fact::Negative) == Some(true);
                if exp.is_mul() && !negative && exp.ask(Fact::Positive) != Some(true) {
                    negative = exp.leading_negative();
                }
                let integer = exp.ask(Fact::Integer) == Some(true);
                if !(d.ask(Fact::ExtendedReal) == Some(true) || integer) {
                    (n, d) = (base.clone(), Expr::one());
                }
                match d.ask(Fact::Nonpositive) {
                    Some(true) => (n, d) = (neg(&n), neg(&d)),
                    None if !integer => (n, d) = (base.clone(), Expr::one()),
                    _ => {}
                }
                if negative {
                    (n, d) = (d, n);
                    exp = neg(&exp);
                }
                (pow(&n, &exp), pow(&d, &exp))
            }
            Node::Fun(Fun::Exp, a) => {
                let mut negative = a.ask(Fact::Negative) == Some(true);
                if !negative && neg(a).ask(Fact::Negative) != Some(true) {
                    negative = a.leading_negative();
                }
                if negative { (Expr::one(), fun(Fun::Exp, &neg(a))) } else { (self.clone(), Expr::one()) }
            }
            _ => (self.clone(), Expr::one()),
        }
    }

    pub fn fraction(&self) -> (Expr, Expr) {
        let (mut numer, mut denom) = (Vec::new(), Vec::new());
        for term in self.mul_args() {
            match term.node() {
                Node::Pow(..) | Node::Fun(Fun::Exp, _) => {
                    let (b, ex) = split_power(term);
                    if ex.ask(Fact::Negative) == Some(true) {
                        denom.push(if ex.as_rat() == Some(Rat::NEG_ONE) { b } else { pow(&b, &neg(&ex)) });
                    } else if ex.ask(Fact::Positive) == Some(true) {
                        numer.push(term.clone());
                    } else if ex.is_mul() {
                        let (n, d) = term.numer_denom();
                        if !n.is_one() {
                            numer.push(n);
                        }
                        denom.push(d);
                    } else {
                        numer.push(term.clone());
                    }
                }
                Node::Num(Num::Rat(r)) if !r.is_integer() => {
                    if r.numer() != 1 {
                        numer.push(Expr::int(r.numer()));
                    }
                    denom.push(Expr::int(r.denom()));
                }
                _ => numer.push(term.clone()),
            }
        }
        (mul_all(numer), mul_all(denom))
    }

    pub fn count_ops(&self) -> usize {
        let negative = |e: &Expr| e.mul_args()[0].as_num().is_some_and(Num::is_negative);
        let mut ops = 0isize;
        let mut stack = vec![self.clone()];
        while let Some(mut a) = stack.pop() {
            match a.node() {
                Node::Num(Num::Rat(r)) => {
                    if !r.is_one() {
                        ops += isize::from(r.is_negative()) + isize::from(r.denom() != 1);
                    }
                    continue;
                }
                Node::Mul(args) => {
                    if negative(&a) {
                        ops += 1;
                        a = if args[0].as_rat() == Some(Rat::NEG_ONE) {
                            if args.len() == 2 { args[1].clone() } else { Expr::raw(Node::Mul(args[1..].into())) }
                        } else {
                            neg(&a)
                        };
                    }
                    let (n, d) = a.fraction();
                    if let Some(whole) = n.as_rat().filter(|r| r.is_integer()) {
                        ops += 1 + isize::from(whole.is_negative());
                        stack.push(d);
                        continue;
                    }
                    if !d.is_one() {
                        if !d.as_rat().is_some_and(Rat::is_integer) {
                            stack.push(d);
                        }
                        ops += 1;
                        stack.push(n);
                        continue;
                    }
                }
                Node::Add(args) => {
                    let mut negatives = 0;
                    for (i, t) in args.iter().enumerate() {
                        if negative(t) {
                            negatives += 1;
                            stack.push(neg(t));
                        } else {
                            stack.push(t.clone());
                        }
                        ops += isize::from(i > 0);
                    }
                    if negatives == args.len() {
                        ops += 1;
                    }
                    continue;
                }
                _ => {}
            }
            match a.node() {
                Node::Pow(b, x) if x.as_rat() == Some(Rat::NEG_ONE) => {
                    ops += 1;
                    stack.push(b.clone());
                }
                Node::E => ops += 1,
                Node::Mul(args) => {
                    ops += args.len() as isize - 1;
                    stack.extend(args.iter().cloned());
                }
                Node::Pow(b, x) => {
                    ops += 1;
                    stack.push(b.clone());
                    stack.push(x.clone());
                }
                Node::Fun(_, x) => {
                    ops += 1;
                    stack.push(x.clone());
                }
                _ => {}
            }
        }
        ops.max(0) as usize
    }
}
