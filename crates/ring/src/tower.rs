use eqfind_core::Expr;

#[derive(Clone, Debug, PartialEq)]
pub enum Diagnostic {
    Int(i64),
    Real(f64),
    Text(String),
    List(Vec<Diagnostic>),
}

impl Diagnostic {
    pub fn ints(values: impl IntoIterator<Item = usize>) -> Diagnostic {
        Diagnostic::List(values.into_iter().map(|v| Diagnostic::Int(v as i64)).collect())
    }

    pub fn texts<S: Into<String>>(values: impl IntoIterator<Item = S>) -> Diagnostic {
        Diagnostic::List(values.into_iter().map(|v| Diagnostic::Text(v.into())).collect())
    }
}

#[derive(Clone, Debug)]
pub struct Tower {
    pub expression: Expr,
    pub coordinates: Vec<Expr>,
    pub definitions: Vec<Expr>,
    pub diagnostics: Vec<(&'static str, Diagnostic)>,
}

pub(crate) fn letter(i: usize) -> Expr {
    Expr::symbol(&format!("u{i}"))
}
