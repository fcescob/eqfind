use super::*;

#[derive(Debug)]
pub struct Cancellation {
    pub weights: Vec<BigRational>,
    pub quotient: Poly,
}

struct Row {
    remainder: Poly,
    relation: Cancellation,
}

impl Row {
    fn eliminate(&mut self, pivot: &Row, scale: &BigRational) {
        self.remainder = self.remainder.sub(&pivot.remainder.scale(scale));
        self.relation.quotient = self.relation.quotient.sub(&pivot.relation.quotient.scale(scale));
        for (v, p) in self.relation.weights.iter_mut().zip(&pivot.relation.weights) {
            *v -= scale * p;
        }
    }
}

pub fn basis(numerators: &[Poly], divisor: &Poly) -> Option<Vec<Cancellation>> {
    let (leading, coefficient) = divisor.terms.last_key_value()?;
    if numerators.iter().any(|p| p.gens != divisor.gens) {
        return None;
    }
    let mut pivots = BTreeMap::<Vec<u32>, Row>::new();
    let mut kernel = Vec::new();
    for (i, p) in numerators.iter().enumerate() {
        let mut weights = vec![BigRational::zero(); numerators.len()];
        weights[i] = BigRational::one();
        let mut row = Row { remainder: p.clone(), relation: Cancellation { weights, quotient: Poly::zero(&divisor.gens) } };
        loop {
            let Some((head, scalar)) = row.remainder.terms.last_key_value() else {
                kernel.push(row.relation);
                break;
            };
            if head.iter().zip(leading).all(|(a, b)| a >= b) {
                let power: Vec<_> = head.iter().zip(leading).map(|(a, b)| a - b).collect();
                let factor = scalar / coefficient;
                for (monomial, c) in &divisor.terms {
                    let product = monomial.iter().zip(&power).map(|(a, b)| a.checked_add(*b)).collect::<Option<Vec<_>>>()?;
                    row.remainder.accumulate(product, -c * &factor);
                }
                row.relation.quotient.accumulate(power, factor);
            } else if let Some(pivot) = pivots.get(head) {
                let scale = scalar / &pivot.remainder.terms[head];
                row.eliminate(pivot, &scale);
            } else {
                pivots.insert(head.clone(), row);
                break;
            }
        }
    }
    Some(kernel)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;

    #[test]
    fn both_orders_of_a_double_pole_must_cancel() {
        let polynomial = |s| Poly::from_expr(&parse(s).unwrap(), &[Sym(0), Sym(1)]).unwrap();
        let q = polynomial("(x0-x1)**2");
        let p = [polynomial("x0**2"), polynomial("x0*x1"), polynomial("x1**2"), polynomial("x0-x1")];
        let solutions = basis(&p, &q).unwrap();
        assert_eq!(solutions.len(), 1);
        let s = &solutions[0];
        assert_eq!(s.quotient, polynomial("1"));
        assert_eq!(s.weights, [1, -2, 1, 0].map(|v| BigRational::from_integer(v.into())));
    }

    #[test]
    fn reduction_carries_nonconstant_quotients() {
        let p = |s| Poly::from_expr(&parse(s).unwrap(), &[Sym(0)]).unwrap();
        let kernel = basis(&[p("x0**3"), p("x0"), p("1")], &p("x0-1")).unwrap();
        assert_eq!(kernel.len(), 2);
        assert_eq!(kernel[0].quotient, p("-x0**2-x0"));
        assert_eq!(kernel[1].quotient, p("-x0**2-x0-1"));
    }
}
