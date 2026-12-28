use eqfind_core::expr::{Node, Num, Rat, fun, pow, sympy_cmp};
use eqfind_core::{Expr, Fun};

fn raw_mul(mut args: Vec<Expr>) -> Expr {
    match args.len() {
        0 => Expr::one(),
        1 => args.pop().unwrap(),
        _ => Expr::product(args),
    }
}

fn raw_add(mut args: Vec<Expr>) -> Expr {
    match args.len() {
        0 => Expr::zero(),
        1 => args.pop().unwrap(),
        _ => Expr::sum(args),
    }
}

fn rational(r: Rat) -> Expr {
    Expr::num(Num::Rat(r))
}

fn is_integer(e: &Expr) -> bool {
    e.as_rat().is_some_and(Rat::is_integer)
}

fn is_one(e: &Expr) -> bool {
    e.as_rat().is_some_and(Rat::is_one)
}

pub(crate) fn args(e: &Expr) -> Vec<Expr> {
    match e.node() {
        Node::Add(a) | Node::Mul(a) => a.to_vec(),
        Node::Pow(b, x) => vec![b.clone(), x.clone()],
        Node::Fun(_, a) => vec![a.clone()],
        _ => Vec::new(),
    }
}

pub(crate) fn add_args(e: &Expr) -> Vec<Expr> {
    match e.node() {
        Node::Add(a) => a.to_vec(),
        _ => vec![e.clone()],
    }
}

fn as_coeff_mul(e: &Expr, rational_only: bool) -> (Expr, Expr) {
    match e.node() {
        Node::Num(n) => {
            if (rational_only && n.is_float()) || n.is_zero() {
                (Expr::one(), e.clone())
            } else {
                (e.clone(), Expr::one())
            }
        }
        Node::Mul(a) => match a[0].as_num() {
            Some(c) if !rational_only || !c.is_float() => (a[0].clone(), raw_mul(a[1..].to_vec())),
            Some(c) if c.is_negative() => {
                let mut rest = a.to_vec();
                rest[0] = -&a[0];
                (Expr::int(-1), raw_mul(rest))
            }
            _ => (Expr::one(), e.clone()),
        },
        _ => (Expr::one(), e.clone()),
    }
}

fn coeff_and_factors(e: &Expr) -> (Rat, Vec<Expr>) {
    let split = |first: &Expr, rest: &[Expr]| match first.as_num() {
        Some(Num::Rat(r)) => Some((r, rest.to_vec())),
        Some(c) if c.is_negative() => {
            let mut factors = vec![-first];
            factors.extend_from_slice(rest);
            Some((Rat::NEG_ONE, factors))
        }
        _ => None,
    };
    match e.node() {
        Node::Num(_) => split(e, &[]).unwrap_or_else(|| (Rat::ONE, vec![e.clone()])),
        Node::Mul(a) => split(&a[0], &a[1..]).unwrap_or_else(|| (Rat::ONE, a.to_vec())),
        _ => (Rat::ONE, vec![e.clone()]),
    }
}

fn as_coeff_add(e: &Expr) -> (Expr, Expr) {
    match e.node() {
        Node::Num(_) => (e.clone(), Expr::zero()),
        Node::Add(a) if a[0].is_num() => (a[0].clone(), raw_add(a[1..].to_vec())),
        _ => (Expr::zero(), e.clone()),
    }
}

fn as_base_exp(e: &Expr) -> (Expr, Expr) {
    match e.node() {
        Node::Pow(b, x) => match b.as_rat() {
            Some(r) if r.numer() == 1 && r.denom() != 1 => (Expr::int(r.denom()), -x),
            _ => (b.clone(), x.clone()),
        },
        Node::Fun(Fun::Exp, a) => (Expr::e(), a.clone()),
        Node::Mul(a) => {
            let mut shared: Option<Expr> = None;
            let mut bases = Vec::with_capacity(a.len());
            for m in a.iter() {
                let (b, x) = as_base_exp(m);
                match &shared {
                    None => shared = Some(x),
                    Some(first) if x != *first || !is_integer(&x) => return (e.clone(), Expr::one()),
                    Some(_) => {}
                }
                bases.push(b);
            }
            (Expr::product(bases), shared.unwrap_or_else(Expr::one))
        }
        _ => (e.clone(), Expr::one()),
    }
}

fn keep_coeff(coeff: &Expr, factors: &Expr, sign: bool) -> Expr {
    let (coeff, factors) = if coeff.is_num() {
        (coeff, factors)
    } else if factors.is_num() {
        (factors, coeff)
    } else {
        return coeff * factors;
    };
    if is_one(factors) {
        return coeff.clone();
    }
    if is_one(coeff) {
        return factors.clone();
    }
    if coeff.as_rat() == Some(Rat::NEG_ONE) && !sign {
        return -factors;
    }
    match factors.node() {
        Node::Add(terms) => {
            if coeff.as_rat().is_some_and(|r| !r.is_integer()) {
                let scaled: Vec<(Expr, Expr)> = terms
                    .iter()
                    .map(|term| {
                        let (c, m) = as_coeff_mul(term, false);
                        (&c * coeff, m)
                    })
                    .collect();
                if scaled.iter().any(|(c, _)| is_integer(c)) {
                    return raw_add(scaled.into_iter().map(|(c, m)| if c == Expr::one() { m } else { raw_mul(vec![c, m]) }).collect());
                }
            }
            raw_mul(vec![coeff.clone(), factors.clone()])
        }
        Node::Mul(margs) => {
            let mut margs = margs.to_vec();
            if margs[0].is_num() {
                margs[0] = &margs[0] * coeff;
                if margs[0] == Expr::one() {
                    margs.remove(0);
                }
            } else {
                margs.insert(0, coeff.clone());
            }
            raw_mul(margs)
        }
        _ => {
            let m = coeff * factors;
            if m.is_num() && !factors.is_num() { raw_mul(vec![coeff.clone(), factors.clone()]) } else { m }
        }
    }
}

fn gcd(a: i128, b: i128) -> i128 {
    let (mut a, mut b) = (a.abs(), b.abs());
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn lcm(a: i128, b: i128) -> Option<i128> {
    if a == 0 || b == 0 {
        return Some(0);
    }
    (a / gcd(a, b)).checked_mul(b).map(i128::abs)
}

fn primitive(sum: &Expr) -> Option<(Rat, Expr)> {
    let Node::Add(terms) = sum.node() else {
        if sum.is_zero() {
            return Some((Rat::ONE, Expr::zero()));
        }
        let (c, r) = as_coeff_mul(sum, true);
        let c = c.as_rat()?;
        return Some(if c.is_negative() { (-c, -&r) } else { (c, r) });
    };
    let mut parts = Vec::with_capacity(terms.len());
    let (mut ngcd, mut dlcm) = (0, 1);
    for a in terms.iter() {
        let (c, m) = as_coeff_mul(a, false);
        let (c, m) = match c.as_rat() {
            Some(r) => (r, m),
            None => (Rat::ONE, a.clone()),
        };
        ngcd = gcd(ngcd, c.numer());
        dlcm = lcm(dlcm, c.denom())?;
        parts.push((c, m));
    }
    if ngcd == 1 && dlcm == 1 {
        return Some((Rat::ONE, sum.clone()));
    }
    let mut scaled = Vec::with_capacity(parts.len());
    for (c, m) in parts {
        let k = (c.numer() / ngcd).checked_mul(dlcm / c.denom())?;
        scaled.push(keep_coeff(&Expr::int(k), &m, false));
    }
    let lead = if scaled[0].is_num() { Some(scaled.remove(0)) } else { None };
    scaled.sort_by(sympy_cmp);
    if let Some(lead) = lead {
        scaled.insert(0, lead);
    }
    Some((Rat::new(ngcd, dlcm)?, raw_add(scaled)))
}

fn content_primitive(expr: &Expr) -> Option<(Rat, Expr)> {
    match expr.node() {
        Node::Num(Num::Rat(r)) => Some(if r.is_zero() {
            (Rat::ONE, expr.clone())
        } else if r.is_positive() {
            (*r, Expr::one())
        } else {
            (-*r, Expr::int(-1))
        }),
        Node::Add(terms) => {
            let mut parts = Vec::with_capacity(terms.len());
            for a in terms.iter() {
                let (c, p) = content_primitive(a)?;
                parts.push(keep_coeff(&rational(c), &p, false));
            }
            let (mut con, mut prim) = primitive(&Expr::sum(parts))?;
            if !con.is_integer() && prim.is_add() {
                let divided = &prim / &Expr::int(con.denom());
                if args(&divided).iter().any(|a| is_integer(&as_coeff_mul(a, false).0)) {
                    prim = divided;
                    con = Rat::int(con.numer());
                }
            }
            Some((con, prim))
        }
        Node::Mul(factors) => {
            let mut coef = Rat::ONE;
            let mut kept = Vec::with_capacity(factors.len());
            for a in factors.iter() {
                let (c, p) = content_primitive(a)?;
                coef = coef.checked_mul(c)?;
                if !is_one(&p) {
                    kept.push(p);
                }
            }
            Some((coef, Expr::product(kept)))
        }
        Node::Pow(..) => {
            let (b, e) = as_base_exp(expr);
            let (cb, pb) = content_primitive(&b)?;
            let b = keep_coeff(&rational(cb), &pb, false);
            let (ce, pe) = content_primitive(&e)?;
            let ce_expr = rational(ce);
            if let Some(base) = b.as_rat() {
                let (h, t) = as_coeff_add(&pe);
                if let (Some(h), false) = (h.as_rat(), base.is_zero()) {
                    let ceh = ce.checked_mul(h)?;
                    let mut c = pow(&b, &rational(ceh));
                    let mut r = 0;
                    if c.as_rat().is_none() {
                        let whole = ceh.numer().div_euclid(ceh.denom());
                        r = ceh.numer().rem_euclid(ceh.denom());
                        c = pow(&b, &Expr::int(whole));
                    }
                    let shift = rational(Rat::new(r, ceh.denom())?.checked_div(ce)?);
                    return Some((c.as_rat()?, pow(&b, &keep_coeff(&ce_expr, &(&t + &shift), false))));
                }
            }
            let e = keep_coeff(&ce_expr, &pe, false);
            if e.as_rat().is_some() && b.is_mul() {
                let (h, t) = content_primitive(&b)?;
                let (c, m) = as_coeff_mul(&pow(&rational(h), &e), false);
                let (m, me) = as_base_exp(&m);
                if is_one(&m) || me == e {
                    return Some((c.as_rat()?, pow(&keep_coeff(&m, &t, false), &e)));
                }
            }
            Some((Rat::ONE, pow(&b, &e)))
        }
        _ => Some((Rat::ONE, expr.clone())),
    }
}

fn decompose_power(expr: &Expr) -> Option<(Expr, i64)> {
    let (base, exp) = as_base_exp(expr);
    let small = |n: i128| i64::try_from(n).ok();
    Some(match exp.as_num() {
        Some(Num::Rat(r)) => {
            let base = if r.is_integer() { base } else { pow(&base, &rational(Rat::new(1, r.denom())?)) };
            (base, small(r.numer())?)
        }
        Some(_) => (expr.clone(), 1),
        None => {
            let (c, tail) = as_coeff_mul(&exp, true);
            let c = c.as_rat()?;
            if c == Rat::NEG_ONE {
                (pow(&base, &tail), -1)
            } else if !c.is_one() {
                let tail = keep_coeff(&rational(Rat::new(1, c.denom())?), &tail, false);
                (pow(&base, &tail), small(c.numer())?)
            } else {
                (expr.clone(), 1)
            }
        }
    })
}

#[derive(Clone)]
struct Power {
    base: Expr,
    exp: i64,
    normalized: bool,
}

#[derive(Clone, Default)]
struct Factors(Vec<Power>);

impl Factors {
    fn get(&self, base: &Expr) -> Option<&Power> {
        self.0.iter().find(|f| f.base == *base)
    }

    fn bump(&mut self, base: Expr, exp: i64) {
        match self.0.iter_mut().find(|f| f.base == base) {
            Some(f) => f.exp += exp,
            None => self.0.push(Power { base, exp, normalized: false }),
        }
    }

    fn mul(&self, other: &Factors) -> Factors {
        let mut out = self.clone();
        for f in &other.0 {
            match out.0.iter().position(|g| g.base == f.base) {
                Some(at) => {
                    let exp = out.0[at].exp + f.exp;
                    if exp == 0 {
                        out.0.remove(at);
                    } else {
                        out.0[at].exp = exp;
                        out.0[at].normalized |= f.normalized;
                    }
                }
                None => out.0.push(f.clone()),
            }
        }
        out
    }

    fn normal(&self, other: &Factors) -> (Factors, Factors) {
        let (mut mine, mut theirs) = (self.clone(), other.clone());
        for f in &self.0 {
            let Some(g) = other.get(&f.base) else { continue };
            let exp = f.exp - g.exp;
            let normalized = f.normalized || g.normalized;
            let drop = |factors: &mut Factors| factors.0.retain(|h| h.base != f.base);
            let set = |factors: &mut Factors, exp: i64| {
                let slot = factors.0.iter_mut().find(|h| h.base == f.base).unwrap();
                slot.exp = exp;
                slot.normalized = normalized;
            };
            if exp == 0 {
                drop(&mut mine);
                drop(&mut theirs);
            } else if exp > 0 {
                set(&mut mine, exp);
                drop(&mut theirs);
            } else {
                drop(&mut mine);
                set(&mut theirs, -exp);
            }
        }
        (mine, theirs)
    }

    fn gcd(&self, other: &Factors) -> Factors {
        let mut out = Vec::new();
        for f in &self.0 {
            if let Some(g) = other.get(&f.base) {
                out.push(if f.exp < g.exp { Power { base: f.base.clone(), exp: f.exp, normalized: true } } else { g.clone() });
            }
        }
        Factors(out)
    }

    fn as_expr(&self) -> Expr {
        Expr::product(self.0.iter().map(|f| {
            if f.exp == 1 {
                f.base.clone()
            } else if f.normalized {
                let (b, e) = as_base_exp(&f.base);
                pow(&b, &keep_coeff(&Expr::int(i128::from(f.exp)), &e, false))
            } else {
                f.base.powi(f.exp)
            }
        }))
    }
}

#[derive(Clone)]
struct Term {
    coeff: Rat,
    numer: Factors,
    denom: Factors,
}

impl Term {
    fn new(term: &Expr) -> Option<Term> {
        let (mut coeff, factors) = coeff_and_factors(term);
        let (mut numer, mut denom) = (Factors::default(), Factors::default());
        for factor in &factors {
            let (mut base, exp) = decompose_power(factor)?;
            if base.is_add() {
                let (cont, prim) = primitive(&base)?;
                base = prim;
                coeff = coeff.checked_mul(cont.checked_powi(exp)?)?;
            }
            if exp > 0 {
                numer.bump(base, exp);
            } else {
                denom.bump(base, -exp);
            }
        }
        Some(Term { coeff, numer, denom })
    }

    fn gcd(&self, other: &Term) -> Option<Term> {
        let coeff = Rat::new(gcd(self.coeff.numer(), other.coeff.numer()), lcm(self.coeff.denom(), other.coeff.denom())?)?;
        Some(Term { coeff, numer: self.numer.gcd(&other.numer), denom: self.denom.gcd(&other.denom) })
    }

    fn quo(&self, other: &Term) -> Option<Term> {
        let (numer, denom) = self.numer.mul(&other.denom).normal(&self.denom.mul(&other.numer));
        Some(Term { coeff: self.coeff.checked_div(other.coeff)?, numer, denom })
    }

    fn as_expr(&self) -> Expr {
        &rational(self.coeff) * &(&self.numer.as_expr() / &self.denom.as_expr())
    }
}

fn gcd_terms(terms: &[Expr]) -> Option<Expr> {
    let mut parts = Vec::with_capacity(terms.len());
    for t in terms.iter().filter(|t| !t.is_zero()) {
        parts.push(Term::new(t)?);
    }
    let (cont, mut numer, denom) = match parts.len() {
        0 => (Expr::zero(), Expr::zero(), Expr::one()),
        1 => (rational(parts[0].coeff), parts[0].numer.as_expr(), parts[0].denom.as_expr()),
        _ => {
            let mut cont = parts[0].clone();
            for term in &parts[1..] {
                cont = cont.gcd(term)?;
            }
            let mut numers = Vec::with_capacity(parts.len());
            for term in &parts {
                numers.push(term.quo(&cont)?.as_expr());
            }
            (cont.as_expr(), Expr::sum(numers), Expr::one())
        }
    };
    let (mut coeff, factors) = as_coeff_mul(&cont, false);
    if !is_integer(&coeff) && !coeff.is_zero() && numer.is_add() {
        let (n, d) = match coeff.as_rat() {
            Some(r) => (Expr::int(r.numer()), Expr::int(r.denom())),
            None => (coeff.clone(), Expr::one()),
        };
        let divided = &numer / &d;
        if args(&divided).iter().any(|a| is_integer(&as_coeff_mul(a, false).0)) {
            numer = divided;
            coeff = n;
        }
    }
    Some(keep_coeff(&coeff, &(&(&factors * &numer) / &denom), false))
}

fn walk(expr: &Expr) -> Option<Expr> {
    match expr.node() {
        Node::Pow(b, e) => {
            let (nb, ne) = (walk(b)?, walk(e)?);
            Some(if nb == *b && ne == *e { expr.clone() } else { pow(&nb, &ne) })
        }
        Node::Fun(f, a) => {
            let na = walk(a)?;
            Some(if na == *a { expr.clone() } else { fun(*f, &na) })
        }
        Node::Add(_) | Node::Mul(_) => {
            let (cont, p) = content_primitive(expr)?;
            let mut cont = cont;
            let p = match p.node() {
                Node::Add(terms) => {
                    let mut list = Vec::with_capacity(terms.len());
                    for a in terms.iter() {
                        list.push(walk(a)?);
                    }
                    if !list.iter().any(|a| as_coeff_mul(a, false).0.as_num().is_some_and(Num::is_positive)) {
                        cont = -cont;
                        list = list.iter().map(|a| -a).collect();
                    }
                    let mut special: Vec<(Expr, Expr)> = Vec::new();
                    for (i, a) in list.iter_mut().enumerate() {
                        let (_, e) = as_base_exp(a);
                        if let Node::Mul(factors) = e.node()
                            && e != Expr::product(factors.iter().cloned())
                        {
                            let dummy = Expr::symbol(&format!("_factor_terms_{i}"));
                            special.push((dummy.clone(), std::mem::replace(a, dummy)));
                        }
                    }
                    let joined = gcd_terms(&list)?;
                    if special.is_empty() { joined } else { joined.transform(&|node| special.iter().find(|(dummy, _)| dummy == node).map(|(_, a)| a.clone())) }
                }
                Node::Mul(factors) => {
                    let mut done = Vec::with_capacity(factors.len());
                    for a in factors.iter() {
                        done.push(walk(a)?);
                    }
                    Expr::product(done)
                }
                Node::Pow(b, e) => pow(&walk(b)?, &walk(e)?),
                Node::Fun(f, a) => fun(*f, &walk(a)?),
                _ => p.clone(),
            };
            Some(keep_coeff(&rational(cont), &p, true))
        }
        _ => Some(expr.clone()),
    }
}

pub(crate) fn factor_terms(expr: &Expr) -> Expr {
    walk(expr).unwrap_or_else(|| expr.clone())
}
