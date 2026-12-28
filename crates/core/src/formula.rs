use eqfind_expr::Expr;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Exact,
    Approximate,
}

impl Kind {
    pub fn of(expr: &Expr) -> Kind {
        if expr.has_float() { Kind::Approximate } else { Kind::Exact }
    }

    pub fn name(self) -> &'static str {
        match self {
            Kind::Exact => "exact",
            Kind::Approximate => "approximate",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Hypothesis {
    pub expression: Expr,
    pub method: String,
    pub probability: f64,
}

#[derive(Clone, Debug)]
pub struct Formula {
    pub expression: Expr,
    pub numerical_source: Option<Expr>,
    pub dimension: usize,
    pub kind: Kind,
    pub method: String,
    pub measurements: usize,
    pub estimated_rmse: Option<f64>,
    pub posterior: Vec<Hypothesis>,
}

impl Formula {
    pub fn new(expression: Expr, dimension: usize, method: impl Into<String>, measurements: usize) -> Formula {
        let kind = Kind::of(&expression);
        Formula { expression, numerical_source: None, dimension, kind, method: method.into(), measurements, estimated_rmse: None, posterior: Vec::new() }
    }
}
