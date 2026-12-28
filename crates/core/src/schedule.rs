use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError, channel};
use std::time::Duration;

static LIVE: AtomicUsize = AtomicUsize::new(0);

struct Live;

impl Live {
    fn start() -> Live {
        LIVE.fetch_add(1, Ordering::AcqRel);
        Live
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        LIVE.fetch_sub(1, Ordering::AcqRel);
    }
}

pub fn settle() {
    while LIVE.load(Ordering::Acquire) != 0 {
        if !matches!(rayon::yield_now(), Some(rayon::Yield::Executed)) {
            std::thread::sleep(Duration::from_micros(200));
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Schedule {
    #[default]
    Sequential,
    Concurrent,
}

pub struct Speculation {
    stop: Arc<AtomicBool>,
}

pub struct Pending<T>(Receiver<T>);

impl Speculation {
    pub fn new() -> Speculation {
        Speculation { stop: Arc::new(AtomicBool::new(false)) }
    }

    pub fn spawn<T: Send + 'static>(&self, search: impl FnOnce() -> T + Send + 'static) -> Pending<T> {
        let (sender, receiver) = channel();
        let stop = Arc::clone(&self.stop);
        let live = Live::start();
        let aside = crate::check::aside();
        rayon::spawn_fifo(move || {
            let _live = live;
            if !stop.load(Ordering::Acquire) {
                let _ = sender.send(crate::check::setting_aside(aside, search));
            }
        });
        Pending(receiver)
    }
}

impl Default for Speculation {
    fn default() -> Speculation {
        Speculation::new()
    }
}

impl Drop for Speculation {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
    }
}

impl<T> Pending<T> {
    pub fn wait(self) -> T {
        loop {
            match self.0.try_recv() {
                Ok(value) => return value,
                Err(TryRecvError::Disconnected) => panic!("a speculative search ended without a result"),
                Err(TryRecvError::Empty) => {}
            }
            match rayon::yield_now() {
                Some(rayon::Yield::Executed) => {}
                Some(rayon::Yield::Idle) => std::thread::sleep(Duration::from_micros(50)),
                None => match self.0.recv() {
                    Ok(value) => return value,
                    Err(_) => panic!("a speculative search ended without a result"),
                },
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use super::*;

    fn first(answers: &[Option<u32>]) -> Option<(usize, u32)> {
        answers.iter().enumerate().find_map(|(i, a)| a.map(|v| (i, v)))
    }

    #[test]
    fn answers_are_taken_in_order_whatever_finishes_first() {
        let cases: [&[Option<u32>]; 5] = [&[None, Some(7), Some(9), None], &[None, None, None], &[Some(1), Some(2)], &[None, None, Some(5)], &[]];
        for answers in cases {
            let slow = answers.iter().position(Option::is_some);
            let speculation = Speculation::new();
            let pending: Vec<Pending<Option<u32>>> = answers
                .iter()
                .enumerate()
                .map(|(i, &answer)| {
                    speculation.spawn(move || {
                        if Some(i) == slow {
                            std::thread::sleep(Duration::from_millis(30));
                        }
                        answer
                    })
                })
                .collect();
            let found = pending.into_iter().enumerate().find_map(|(i, p)| p.wait().map(|v| (i, v)));
            assert_eq!(found, first(answers), "{answers:?}");
        }
    }

    #[test]
    fn waiting_inside_the_pool_runs_the_queued_searches() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let total = pool.install(|| {
            let speculation = Speculation::new();
            let pending: Vec<Pending<usize>> = (0..20usize).map(|i| speculation.spawn(move || i * i)).collect();
            pending.into_iter().map(Pending::wait).sum::<usize>()
        });
        assert_eq!(total, (0..20usize).map(|i| i * i).sum::<usize>());
    }

    #[test]
    fn searches_not_yet_started_stay_idle_after_the_answer() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let ran = Arc::new(AtomicUsize::new(0));
        pool.install(|| {
            let speculation = Speculation::new();
            let first = speculation.spawn(|| 1);
            let queued: Vec<Pending<()>> = (0..50)
                .map(|_| {
                    let ran = Arc::clone(&ran);
                    speculation.spawn(move || {
                        ran.fetch_add(1, Ordering::AcqRel);
                    })
                })
                .collect();
            assert_eq!(first.wait(), 1);
            drop(speculation);
            drop(queued);
        });
        pool.install(|| while matches!(rayon::yield_now(), Some(rayon::Yield::Executed)) {});
        assert!(ran.load(Ordering::Acquire) < 50, "every queued search ran after the answer was known");
    }
}
