use eqfind_core::{Expr, Mat};
use eqfind_vector::{Diagnostics, VectorState, blocks, virtual_state};

use crate::imitation::matched;
use crate::inverse;
use eqfind_core::schedule::Schedule;

pub(crate) fn passive(x: &Mat, y: &[f64]) -> Option<Expr> {
    let mut state = virtual_state::learn(x, y, true).ok().flatten();
    if let Some(expr) = state.as_mut().and_then(|s| s.expression.take()) {
        return Some(expr);
    }
    if let Some(pair) = eqfind_passive::passive::learn(x, y, None).into_iter().next() {
        let [u, v] = pair.coordinates;
        state = Some(VectorState::new(pair.axes, [1, 1], [vec![u], vec![v]], pair.expression, Diagnostics::Chart { chart: pair.method }));
    }
    if state.is_none() && (5..=8).contains(&x.cols()) && y.len() >= 320 {
        state = blocks::learn(x, y, false, None).ok().flatten();
    }
    let mut state = state?;
    if state.expression.is_none()
        && let Ok((left, right)) = state.predict_latents(x)
    {
        let z = Mat::hstack(&[&left, &right]);
        let child = inverse::recover(&z, y, &[], Schedule::Sequential)
            .or_else(|| eqfind_compositum::learn(&z, y).into_iter().next().map(|tower| (tower.expression, tower.method)));
        if let Some((reading, route)) = child {
            let coordinates: Vec<Expr> = state.coordinates.iter().flatten().cloned().collect();
            let expr = reading.substitute_inputs(&coordinates);
            if matched(&expr, &format!("passive:{route}"), x, y).is_some() {
                state.expression = Some(expr);
            }
        }
    }
    state.expression
}
