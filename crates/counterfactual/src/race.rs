use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;

pub(crate) type Abandon<'a> = dyn Fn() -> bool + Sync + 'a;

pub(crate) type Job<'a, T, E> = dyn Fn(usize, &Abandon) -> Result<(T, bool), E> + Sync + 'a;

pub(crate) fn never() -> bool {
    false
}

pub(crate) fn race<T: Send, E: Send>(count: usize, abandoned: &Abandon, job: &Job<T, E>) -> Result<(Vec<T>, bool), E> {
    let winner = AtomicUsize::new(usize::MAX);
    let outcomes: Vec<Option<Result<(T, bool), E>>> = (0..count)
        .into_par_iter()
        .map(|i| {
            let beaten = || winner.load(Ordering::Relaxed) < i || abandoned();
            if beaten() {
                return None;
            }
            let outcome = job(i, &beaten);
            if !matches!(outcome, Ok((_, false))) {
                winner.fetch_min(i, Ordering::Relaxed);
            }
            Some(outcome)
        })
        .collect();
    let mut done = Vec::with_capacity(count);
    for outcome in outcomes {
        match outcome {
            None => break,
            Some(Err(e)) => return Err(e),
            Some(Ok((value, true))) => {
                done.push(value);
                return Ok((done, true));
            }
            Some(Ok((value, false))) => done.push(value),
        }
    }
    Ok((done, false))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn keeps_the_sequential_prefix() {
        let started = AtomicUsize::new(0);
        let (done, won) = race::<usize, ()>(40, &never, &|i, _| {
            started.fetch_add(1, Ordering::Relaxed);
            Ok((i * i, i == 7 || i == 23))
        })
        .unwrap();
        assert!(won);
        assert_eq!(done, (0..=7).map(|i| i * i).collect::<Vec<_>>());
        assert!(started.load(Ordering::Relaxed) >= 8);
    }

    #[test]
    fn reports_the_first_failure_before_a_later_success() {
        let outcome = race::<usize, &str>(12, &never, &|i, _| if i == 3 { Err("third") } else { Ok((i, i == 5)) });
        assert_eq!(outcome, Err("third"));
        let outcome = race::<usize, &str>(12, &never, &|i, _| if i == 6 { Err("sixth") } else { Ok((i, i == 5)) });
        assert_eq!(outcome, Ok((vec![0, 1, 2, 3, 4, 5], true)));
    }

    #[test]
    fn runs_everything_without_a_success() {
        let (done, won) = race::<usize, ()>(9, &never, &|i, _| Ok((i, false))).unwrap();
        assert!(!won);
        assert_eq!(done, (0..9).collect::<Vec<_>>());
    }
}
