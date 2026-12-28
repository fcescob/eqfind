#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Prior {
    pub add: f64,
    pub mul: f64,
    pub div: f64,
    pub sqrt: f64,
    pub log: f64,
    pub exp: f64,
    pub trig: f64,
    pub power: f64,
}

impl Prior {
    pub const OPS: [&'static str; 8] = ["add", "mul", "div", "sqrt", "log", "exp", "trig", "power"];

    pub fn from_probabilities(p: [f64; 8]) -> Prior {
        let [add, mul, div, sqrt, log, exp, trig, power] = p;
        Prior { add, mul, div, sqrt, log, exp, trig, power }
    }

    pub fn values(&self) -> [f64; 8] {
        [self.add, self.mul, self.div, self.sqrt, self.log, self.exp, self.trig, self.power]
    }

    pub fn get(&self, op: &str) -> Option<f64> {
        Self::OPS.iter().position(|&name| name == op).map(|i| self.values()[i])
    }

    pub fn iter(&self) -> impl Iterator<Item = (&'static str, f64)> {
        Self::OPS.into_iter().zip(self.values())
    }
}
