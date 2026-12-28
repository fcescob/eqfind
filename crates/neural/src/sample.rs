use crate::Sampling;
use crate::expression::{END, FIRST_OP, FIRST_VARIABLE, OPS};
use crate::model::{Cross, Network, Scratch, Track, VOCABULARY};
use crate::random::{Bits, InverseCdf, Key, categorical_gumbel, key, split};
use rayon::prelude::*;

const PREFIX: [u16; 3] = [1, 15, 9];

#[derive(Default)]
struct Members {
    slots: Vec<u32>,
    drawn: Vec<u16>,
}

struct Sampler<'a> {
    vocabulary: usize,
    temperature: f32,
    mask: Option<&'a [f32]>,
}

impl Sampler<'_> {
    fn prepare(&self, logits: &[f32]) -> Vec<f32> {
        let cut = &logits[..self.vocabulary];
        match self.mask {
            Some(mask) => cut.iter().zip(mask).map(|(l, m)| (l + m) / self.temperature).collect(),
            None => cut.iter().map(|l| l / self.temperature).collect(),
        }
    }

    fn draw(&self, logits: &[f32], key: Key, rows: usize, single: bool, slots: &[u32], out: &mut Vec<u16>) {
        let logits = self.prepare(logits);
        out.clear();
        if single {
            let (table, bits) = (InverseCdf::new(&logits), Bits::new(key, rows));
            out.extend(slots.iter().map(|&slot| table.sample(bits.word(slot as usize)) as u16));
        } else {
            let bits = Bits::new(key, rows * logits.len());
            out.extend(slots.iter().map(|&slot| categorical_gumbel(&logits, &bits, slot as usize) as u16));
        }
    }
}

fn elementary_mask() -> Vec<f32> {
    let mut mask = vec![0f32; VOCABULARY];
    let at = |name: &str| usize::from(FIRST_OP) + OPS.iter().position(|op| *op == name).expect("operator of the vocabulary");
    for name in ["tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh"] {
        mask[at(name)] = f32::NEG_INFINITY;
    }
    mask[at("abs")] = -1.5;
    mask
}

fn header(network: &Network, cross: &Cross) -> (Track, Vec<f32>) {
    let mut track = [Track::default()];
    let mut scratch = Scratch::new();
    let mut logits = Vec::new();
    for (pos, token) in PREFIX.into_iter().enumerate() {
        track[0].token = token;
        network.step(cross, pos, &mut track, &mut scratch, |_, row| {
            logits.clear();
            logits.extend_from_slice(row);
        });
    }
    let [track] = track;
    (track, logits)
}

fn tile(tracks: usize) -> usize {
    if crate::kernel::SYSTEM {
        return Network::TILE;
    }
    tracks.div_ceil(rayon::current_num_threads()).clamp(4, Network::TILE)
}

pub(crate) fn sample(network: &Network, cross: &Cross, inputs: usize, sampling: &Sampling) -> Vec<Vec<u16>> {
    let Sampling { draws, seed, temperature, length, elementary, .. } = *sampling;
    let (start, logits) = header(network, cross);
    let keys = split(key(seed), length);
    let mask = elementary.then(elementary_mask);
    let sampler = Sampler { vocabulary: usize::from(FIRST_VARIABLE) + inputs, temperature: temperature as f32, mask: mask.as_deref() };

    let mut sequences = vec![Vec::new(); draws];
    let mut owner: Vec<u32> = (0..draws as u32).collect();
    let mut done = vec![false; draws];
    let mut tracks = vec![start];
    let mut drawn = Vec::new();
    sampler.draw(&logits, keys[PREFIX.len()], draws, true, &owner, &mut drawn);
    let mut members = vec![Members { slots: owner.clone(), drawn }];

    for pos in PREFIX.len()..length {
        let mut next_tracks = Vec::with_capacity(tracks.len());
        let mut next_members: Vec<Members> = Vec::with_capacity(tracks.len());
        for (track, group) in tracks.into_iter().zip(&members) {
            let mut order: Vec<(u16, u32)> = Vec::with_capacity(group.slots.len());
            for (&slot, &token) in group.slots.iter().zip(&group.drawn) {
                sequences[owner[slot as usize] as usize].push(token);
                if token == END {
                    done[slot as usize] = true;
                } else {
                    order.push((token, slot));
                }
            }
            order.sort_by_key(|&(token, _)| token);
            for run in order.chunk_by(|a, b| a.0 == b.0) {
                next_tracks.push(Track { token: run[0].0, cache: track.cache.clone() });
                next_members.push(Members { slots: run.iter().map(|&(_, slot)| slot).collect(), drawn: Vec::new() });
            }
        }
        (tracks, members) = (next_tracks, next_members);

        let last = pos + 1 == length;
        if last || (pos >= 26 && (pos - 26) % 10 == 0) {
            let keep = done.iter().filter(|&&d| !d).count();
            if last || (keep as f64) < 0.8 * done.len() as f64 {
                if keep == 0 || last {
                    break;
                }
                let mut renumbered = vec![u32::MAX; done.len()];
                let mut kept = Vec::with_capacity(keep);
                for (slot, _) in done.iter().enumerate().filter(|&(_, &d)| !d) {
                    renumbered[slot] = kept.len() as u32;
                    kept.push(owner[slot]);
                }
                for slot in members.iter_mut().flat_map(|group| &mut group.slots) {
                    *slot = renumbered[*slot as usize];
                }
                owner = kept;
                done = vec![false; keep];
            }
        }
        if tracks.is_empty() {
            break;
        }

        let (rows, key) = (done.len(), keys[pos + 1]);
        let size = tile(tracks.len());
        tracks.par_chunks_mut(size).zip(members.par_chunks_mut(size)).for_each_init(Scratch::new, |scratch, (tracks, members)| {
            network.step(cross, pos, tracks, scratch, |i, logits| {
                let Members { slots, drawn } = &mut members[i];
                sampler.draw(logits, key, rows, rows == 1, slots, drawn);
            });
        });
    }
    sequences
}
