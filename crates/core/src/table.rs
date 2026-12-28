use eqfind_expr::{Expr, Program};
use eqfind_linalg::Mat;

#[derive(Clone, Debug)]
pub struct Columns {
    rows: usize,
    data: Vec<Vec<f64>>,
}

impl Columns {
    pub fn new(x: &Mat) -> Columns {
        Columns { rows: x.rows(), data: x.columns() }
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn dimension(&self) -> usize {
        self.data.len()
    }

    pub fn col(&self, j: usize) -> &[f64] {
        &self.data[j]
    }

    pub fn slices(&self) -> Vec<&[f64]> {
        self.data.iter().map(Vec::as_slice).collect()
    }

    pub fn eval(&self, expr: &Expr) -> Vec<f64> {
        Program::new(expr).run(&self.slices(), self.rows, &[])
    }

    pub fn run(&self, program: &Program, params: &[f64]) -> Vec<f64> {
        program.run(&self.slices(), self.rows, params)
    }
}

pub fn values(expr: &Expr, x: &Mat) -> Vec<f64> {
    Columns::new(x).eval(expr)
}
