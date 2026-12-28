use rustc_hash::FxHashMap;

use crate::fit::Data;
use crate::law::Sum;
use crate::snap::Reading;

const NOISE: [f64; LEVELS] = [0., 1e-4, 1e-3, 1e-2, 6e-2];
pub(crate) const LEVELS: usize = 5;
const KEEP: usize = 60;

pub(crate) type Scores = [f64; LEVELS];

#[derive(Clone)]
pub(crate) struct Entry {
    pub law: Sum,
    pub rss: f64,
    pub cost: f64,
    pub scores: Scores,
    pub floats: bool,
    pub print: u64,
    pub expanded: bool,
}

#[derive(Clone)]
pub(crate) struct Pool {
    half: f64,
    noise: [f64; LEVELS],
    pub entries: Vec<Entry>,
    prints: FxHashMap<u64, f64>,
    worst: Scores,
    full: usize,
}

impl Pool {
    pub fn new(data: &Data) -> Pool {
        let n = data.rows() as f64;
        let variance = data.spread * data.spread;
        Pool {
            half: 0.5 * n,
            noise: NOISE.map(|f| data.floor + f * n * variance),
            entries: Vec::new(),
            prints: FxHashMap::default(),
            worst: [f64::INFINITY; LEVELS],
            full: 0,
        }
    }

    pub fn misfits(&self, rss: f64) -> Scores {
        self.noise.map(|extra| self.half * (rss + extra).ln())
    }

    pub fn misfit(&self, level: usize, rss: f64) -> f64 {
        self.half * (rss.max(0.) + self.noise[level]).ln()
    }

    pub fn open(&self, rss: f64, cost: f64) -> bool {
        self.misfits(rss).iter().zip(&self.worst).any(|(m, w)| m + cost < *w)
    }

    pub fn best(&self) -> Option<&Entry> {
        self.entries.iter().min_by(|a, b| a.scores[0].total_cmp(&b.scores[0]))
    }

    pub fn insert(&mut self, reading: Reading) {
        let print = reading.print;
        let scores = self.misfits(reading.rss).map(|m| m + reading.cost);
        if !scores[0].is_finite() || !scores.iter().zip(&self.worst).any(|(s, w)| s < w) {
            return;
        }
        if let Some(known) = self.prints.get_mut(&print) {
            if *known <= reading.cost + 1e-9 {
                return;
            }
            *known = reading.cost;
            if let Some(i) = self.entries.iter().position(|e| e.print == print) {
                self.entries.swap_remove(i);
            }
        } else {
            self.prints.insert(print, reading.cost);
        }
        let Reading { law, rss, cost, floats, .. } = reading;
        self.entries.push(Entry { law, rss, cost, scores, floats, print, expanded: false });
        if self.entries.len() >= self.full {
            self.settle();
        }
    }

    pub fn settle(&mut self) {
        let mut keep = vec![false; self.entries.len()];
        for level in 0..LEVELS {
            let mut order = self.order(level);
            order.truncate(KEEP);
            if order.len() == KEEP {
                self.worst[level] = self.entries[order[KEEP - 1]].scores[level];
            }
            order.into_iter().for_each(|i| keep[i] = true);
        }
        let mut keep = keep.into_iter();
        self.entries.retain(|_| keep.next().unwrap_or(false));
        self.full = self.entries.len() + 64;
    }

    fn order(&self, level: usize) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.entries.len()).collect();
        order.sort_by(|&a, &b| self.entries[a].scores[level].total_cmp(&self.entries[b].scores[level]));
        order
    }

    pub fn leading(&self, count: usize) -> Vec<usize> {
        let mut order = self.order(0);
        order.truncate(count);
        order
    }

    pub fn next(&self, level: usize, width: usize) -> Vec<usize> {
        self.order(level).into_iter().take(KEEP).filter(|&i| !self.entries[i].expanded).take(width).collect()
    }
}
