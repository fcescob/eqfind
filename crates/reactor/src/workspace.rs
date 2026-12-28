use std::ops::{Deref, DerefMut};
use std::sync::{Mutex, PoisonError};

use eqfind_evolve::{Data, Model};
use rayon::prelude::*;

use crate::island::{Probe, Trials};

pub(crate) struct Workspace<'a> {
    pub(crate) data: Data<'a>,
    pub(crate) work: Vec<f64>,
    pub(crate) weight: Vec<f64>,
    pub(crate) probe: Probe,
    pub(crate) trials: Trials,
}

impl<'a> Workspace<'a> {
    fn new(y: &'a [f64], x: &'a [Vec<f64>]) -> Self {
        let rows = y.len();
        Self { data: Data::new(y, x), work: vec![0.0; 5 * rows], weight: vec![0.0; rows], probe: Probe::default(), trials: Trials::default() }
    }
}

type Rack<'a> = Mutex<Vec<Box<Workspace<'a>>>>;

pub(crate) struct Workspaces<'a> {
    y: &'a [f64],
    x: &'a [Vec<f64>],
    yy: f64,
    racks: Box<[Rack<'a>]>,
}

pub(crate) struct Lease<'p, 'a> {
    workspace: Option<Box<Workspace<'a>>>,
    rack: &'p Rack<'a>,
}

impl<'a> Workspaces<'a> {
    pub(crate) fn new(y: &'a [f64], x: &'a [Vec<f64>]) -> Self {
        let first = Box::new(Workspace::new(y, x));
        let yy = first.data.target_square();
        let racks: Box<[Rack<'a>]> = (0..rayon::current_num_threads()).map(|_| Mutex::new(Vec::new())).collect();
        let pool = Self { y, x, yy, racks };
        pool.rack().lock().unwrap_or_else(PoisonError::into_inner).push(first);
        pool
    }

    pub(crate) fn rows(&self) -> usize {
        self.y.len()
    }

    pub(crate) fn target(&self) -> &'a [f64] {
        self.y
    }

    pub(crate) fn target_square(&self) -> f64 {
        self.yy
    }

    pub(crate) fn columns(&self) -> &'a [Vec<f64>] {
        self.x
    }

    fn rack(&self) -> &Rack<'a> {
        &self.racks[rayon::current_thread_index().unwrap_or(0)]
    }

    pub(crate) fn take(&self) -> Lease<'_, 'a> {
        let rack = self.rack();
        let idle = rack.lock().unwrap_or_else(PoisonError::into_inner).pop();
        Lease { workspace: Some(idle.unwrap_or_else(|| Box::new(Workspace::new(self.y, self.x)))), rack }
    }

    pub(crate) fn refine(&self, models: &mut [Model], iterations: usize) {
        models.par_iter_mut().with_max_len(1).for_each_init(|| self.take(), |workspace, model| workspace.data.refine(model, iterations));
    }
}

impl<'a> Deref for Lease<'_, 'a> {
    type Target = Workspace<'a>;

    fn deref(&self) -> &Workspace<'a> {
        self.workspace.as_ref().expect("a lease holds its workspace until it is dropped")
    }
}

impl<'a> DerefMut for Lease<'_, 'a> {
    fn deref_mut(&mut self) -> &mut Workspace<'a> {
        self.workspace.as_mut().expect("a lease holds its workspace until it is dropped")
    }
}

impl Drop for Lease<'_, '_> {
    fn drop(&mut self) {
        if let Some(workspace) = self.workspace.take() {
            self.rack.lock().unwrap_or_else(PoisonError::into_inner).push(workspace);
        }
    }
}
