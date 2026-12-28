use eqfind_core::check::fvu;
use eqfind_core::linalg::ptp;
use eqfind_core::{Expr, Mat};
use eqfind_cross::ScatteredCross;
use eqfind_design::{partitions, predict};
use eqfind_projective::{Coordinates, Structure};

use crate::intervention::Recovered;
use crate::structure::Growth;
use crate::support::select;
use crate::{Failure, class_repair, intervention, structure};

const ELIGIBLE: f64 = 1e-14;
const ACCEPT: f64 = 1.0 / 67_108_864.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Structure,
    Observable,
    Passive,
    Hypothesis,
}

impl Stage {
    pub(crate) const ORDER: [Stage; 4] = [Stage::Structure, Stage::Observable, Stage::Passive, Stage::Hypothesis];

    pub fn name(self) -> &'static str {
        match self {
            Stage::Structure => "structure",
            Stage::Observable => "observable",
            Stage::Passive => "passive",
            Stage::Hypothesis => "hypothesis",
        }
    }
}

#[derive(Clone, Debug)]
pub enum Model {
    Formula { expression: Expr, text: String },
    Structure(Box<Structure>),
    Cross(Box<ScatteredCross>),
}

impl Model {
    fn formula(expression: Expr) -> Model {
        let text = expression.to_string();
        Model::Formula { expression, text }
    }

    fn text(&self) -> Option<&str> {
        match self {
            Model::Formula { text, .. } => Some(text),
            Model::Structure(_) | Model::Cross(_) => None,
        }
    }

    fn predict(&self, x: &Mat) -> Result<Vec<f64>, Failure> {
        match self {
            Model::Formula { text, .. } => predict(text, x).map_err(Failure::from_error),
            Model::Structure(system) => system.laws()[0].apply(&x.col(0), &x.col(1)).map_err(Failure::from_error),
            Model::Cross(chart) => chart.predict(x).map_err(Failure::from_error),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Submission {
    pub model: Model,
    pub method: String,
    pub train_fvu: f64,
}

#[derive(Clone, Debug)]
pub enum Status {
    Resolved,
    Degenerate,
    Abstain,
    Vetoed,
    Failed(String),
    Submitted(Submission),
}

impl Status {
    pub fn name(&self) -> &'static str {
        match self {
            Status::Resolved => "resolved",
            Status::Degenerate => "degenerate",
            Status::Abstain => "abstain",
            Status::Vetoed => "support veto",
            Status::Failed(_) => "numerical failure",
            Status::Submitted(_) => "submitted",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Decision {
    pub stage: Stage,
    pub status: Status,
}

pub fn extend(x: &Mat, y: &[f64], text: Option<&str>, train_fvu: Option<f64>) -> Vec<Decision> {
    let (mut student, mut previous) = (text.map(str::to_owned), train_fvu);
    let mut decisions = Vec::with_capacity(Stage::ORDER.len());
    let mut growth = Growth::default();
    for stage in Stage::ORDER {
        let status = decide_with(stage, x, y, student.as_deref(), previous, &mut growth);
        if let Status::Submitted(submission) = &status {
            student = submission.model.text().map(str::to_owned);
            previous = Some(submission.train_fvu);
        }
        decisions.push(Decision { stage, status });
    }
    decisions
}

fn decide_with(stage: Stage, x: &Mat, y: &[f64], student: Option<&str>, previous: Option<f64>, growth: &mut Growth) -> Status {
    if previous.is_some_and(|fvu| fvu <= ELIGIBLE) {
        return Status::Resolved;
    }
    if ptp(y) == 0.0 || (0..x.cols()).any(|j| ptp(&x.col(j)) == 0.0) {
        return Status::Degenerate;
    }
    let limit = previous.map_or(ACCEPT, |fvu| ACCEPT.min(0.1 * fvu));
    let proposal = match stage {
        Stage::Structure => structural(x, y, student, limit, false, growth),
        Stage::Observable => structural(x, y, student, limit, true, growth),
        Stage::Passive => passive(x, y, student, limit),
        Stage::Hypothesis => {
            class_repair::recover(x, y, limit.sqrt(), student).map(|found| found.map(|(expression, method)| (Model::formula(expression), method)))
        }
    };
    let (model, method) = match proposal {
        Ok(Some(found)) => found,
        Ok(None) => return Status::Abstain,
        Err(failure) => return Status::Failed(failure.to_string()),
    };
    match model.predict(x) {
        Ok(values) => match fvu(&values, y) {
            Some(train_fvu) if train_fvu <= limit => Status::Submitted(Submission { model, method, train_fvu }),
            _ => Status::Vetoed,
        },
        Err(failure) => Status::Failed(failure.to_string()),
    }
}

type Proposal = Result<Option<(Model, String)>, Failure>;

fn structural(x: &Mat, y: &[f64], student: Option<&str>, limit: f64, invent: bool, growth: &mut Growth) -> Proposal {
    if x.cols() == 2 {
        let (fit, _) = partitions(x.rows());
        let task = (x.select_rows(&fit), select(y, &fit));
        let coordinates = if invent { Coordinates::Invent } else { Coordinates::Auto };
        if let Some(system) = eqfind_projective::learn(&[task], 5, 1e-8, coordinates).map_err(Failure::from_error)? {
            let method = if invent { "observable:germ" } else { "structure:shared chart" };
            return Ok(Some((Model::Structure(Box::new(system)), method.to_owned())));
        }
    }
    let Some((expression, method)) = structure::repair_with(x, y, student, limit.sqrt(), invent, growth)? else {
        return Ok(None);
    };
    let method = if invent { "observable:growth".to_owned() } else { method };
    Ok(Some((Model::formula(expression), method)))
}

fn passive(x: &Mat, y: &[f64], student: Option<&str>, limit: f64) -> Proposal {
    Ok(intervention::recover(x, y, limit.sqrt(), student)?.map(|found| match found {
        Recovered::Chart(chart) => (Model::Cross(chart), "intervene:scattered".to_owned()),
        Recovered::Program(expression, method) => (Model::formula(expression), method),
    }))
}
