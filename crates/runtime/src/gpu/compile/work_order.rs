//! Order work within a short first-use horizon; execution still prepares the real spec.
use std::collections::VecDeque;

#[derive(Clone, Copy, Default)]
pub(super) struct Hint {
    /// Needed at an observed wait, scanned near-future work, or an optional variant.
    pub need: u8,
    pub measured_ms: u32,
    pub words: usize,
}

pub(super) fn pop<T>(jobs: &mut VecDeque<T>, boosted: bool, hint: impl Fn(&T) -> Hint) -> Option<T> {
    if !boosted { return jobs.pop_front(); }
    let need = jobs.iter().map(|j| hint(j).need).min()?;
    let mut best = None;
    for (i, j) in jobs.iter().enumerate().filter(|(_, j)| hint(j).need == need).take(16) {
        let h = hint(j);
        let cost = (h.measured_ms, h.words);
        if best.is_none_or(|(_, c)| cost > c) { best = Some((i, cost)); }
    }
    jobs.remove(best?.0)
}

pub(super) fn rewind(whole: bool, valid: bool, boosted: bool) -> bool {
    whole && valid && boosted
}

#[cfg(test)]
mod tests {
    use super::*;
    fn item(id: u32, need: u8, ms: u32, words: usize) -> (u32, Hint) {
        (id, Hint { need, measured_ms: ms, words })
    }
    #[test]
    fn play_preserves_the_existing_queue_order() {
        let mut q = VecDeque::from([item(0, 2, 0, 1), item(1, 0, 900, 999)]);
        assert_eq!(pop(&mut q, false, |j| j.1).unwrap().0, 0);
    }
    #[test]
    fn a_waited_stage_precedes_an_optional_and_a_scanned_stage() {
        let mut q = VecDeque::from([item(0, 2, 9000, 999), item(1, 1, 1000, 100), item(2, 0, 1, 1)]);
        assert_eq!(pop(&mut q, true, |j| j.1).unwrap().0, 2);
    }
    #[test]
    fn long_known_work_is_started_early_within_the_near_window() {
        let mut q = VecDeque::from([item(0, 1, 10, 10), item(1, 1, 900, 99), item(2, 1, 50, 50)]);
        assert_eq!(pop(&mut q, true, |j| j.1).unwrap().0, 1);
        assert_eq!(q.iter().map(|j|j.0).collect::<Vec<_>>(), [0,2]);
    }
    #[test]
    fn a_far_long_program_cannot_jump_the_first_use_horizon() {
        let mut q:VecDeque<_>=(0..17).map(|i|item(i, 1, if i==16 {99999}else{1},1)).collect();
        assert_eq!(pop(&mut q, true, |j|j.1).unwrap().0,0);
    }
    #[test]
    fn without_history_code_size_is_only_an_order_hint() {
        let mut q=VecDeque::from([item(0,1,0,10),item(1,1,0,500),item(2,1,0,20)]);
        assert_eq!(pop(&mut q,true,|j|j.1).unwrap().0,1);
    }
    #[test]
    fn rewind_requires_a_pause_and_valid_published_commands() {
        assert!(rewind(true,true,true));
        assert!(!rewind(true,true,false),"reference mode keeps the old scan boundary");
        assert!(!rewind(true,false,true));
        assert!(!rewind(false,true,true));
    }
}
