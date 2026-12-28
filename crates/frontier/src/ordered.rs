use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

pub(crate) type Task<'a, T> = Box<dyn FnOnce() -> T + Send + 'a>;

struct Queue<T, B, F> {
    next: usize,
    ready: Vec<Option<T>>,
    consume: F,
    outcome: Option<B>,
}

fn run<T, B, F>(mut tasks: std::vec::IntoIter<Task<'_, T>>, index: usize, stop: &AtomicBool, queue: &Mutex<Queue<T, B, F>>)
where
    T: Send,
    B: Send,
    F: FnMut(usize, T) -> Option<B> + Send,
{
    let Some(task) = tasks.next() else { return };
    rayon::join(
        || {
            if stop.load(Ordering::Acquire) {
                return;
            }
            let value = task();
            let mut queue = queue.lock().unwrap();
            queue.ready[index] = Some(value);
            while queue.outcome.is_none() && queue.next < queue.ready.len() {
                let at = queue.next;
                let Some(value) = queue.ready[at].take() else { break };
                queue.next += 1;
                if let Some(outcome) = (queue.consume)(at, value) {
                    queue.outcome = Some(outcome);
                    stop.store(true, Ordering::Release);
                }
            }
        },
        || run(tasks, index + 1, stop, queue),
    );
}

pub(crate) fn ordered<T, B>(tasks: Vec<Task<'_, T>>, consume: impl FnMut(usize, T) -> Option<B> + Send) -> Option<B>
where
    T: Send,
    B: Send,
{
    let stop = AtomicBool::new(false);
    let queue = Mutex::new(Queue { next: 0, ready: tasks.iter().map(|_| None).collect(), consume, outcome: None });
    run(tasks.into_iter(), 0, &stop, &queue);
    queue.into_inner().unwrap().outcome
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    use super::*;

    #[test]
    fn results_arrive_in_task_order_whatever_finishes_first() {
        let tasks: Vec<Task<usize>> = (0..12usize)
            .map(|i| {
                Box::new(move || {
                    std::thread::sleep(Duration::from_millis(2 * (12 - i as u64)));
                    i * i
                }) as Task<usize>
            })
            .collect();
        let mut seen = Vec::new();
        let outcome: Option<()> = ordered(tasks, |i, v| {
            seen.push((i, v));
            None
        });
        assert_eq!(outcome, None);
        assert_eq!(seen, (0..12).map(|i| (i, i * i)).collect::<Vec<_>>());
    }

    #[test]
    fn nothing_is_consumed_after_the_stop() {
        let tasks: Vec<Task<usize>> = (0..20usize).map(|i| Box::new(move || i) as Task<usize>).collect();
        let mut seen = Vec::new();
        let outcome = ordered(tasks, |i, v| {
            seen.push(v);
            (i == 7).then_some("settled")
        });
        assert_eq!(outcome, Some("settled"));
        assert_eq!(seen, (0..=7).collect::<Vec<_>>());
    }

    #[test]
    fn a_single_thread_does_no_work_beyond_the_stop() {
        let started = AtomicUsize::new(0);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let outcome = pool.install(|| {
            let tasks: Vec<Task<usize>> = (0..10usize)
                .map(|i| {
                    let started = &started;
                    Box::new(move || {
                        started.fetch_add(1, Ordering::Relaxed);
                        i
                    }) as Task<usize>
                })
                .collect();
            ordered(tasks, |i, _| (i == 3).then_some(i))
        });
        assert_eq!(outcome, Some(3));
        assert_eq!(started.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn an_empty_sequence_consumes_nothing() {
        let outcome: Option<()> = ordered(Vec::<Task<()>>::new(), |_, _| panic!("no result to consume"));
        assert_eq!(outcome, None);
    }
}
