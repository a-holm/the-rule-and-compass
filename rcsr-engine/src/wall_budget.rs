//! #1019: `--wall-budget` and `--final-reserve`, a stop on the process clock.
//!
//! `--time-budget` counts from the start of the search loop. The wall budget
//! counts from the process clock origin, so preparation and finalization are
//! inside it. Both settings are execution settings: not saved, not hashed.

use std::time::Instant;

/// The process-clock budget of one chunk.
#[derive(Clone, Copy, Debug)]
pub struct WallBudget {
    origin: Instant,
    seconds: f64,
    final_reserve: Option<f64>,
}

/// What a chunk reports about its wall budget. All false without the flags.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WallReport {
    /// The stop on `time_budget` came from `--wall-budget`.
    pub process_clock_stop: bool,
    /// The preparation alone used the whole budget before the first generation.
    pub exceeded_in_prep: bool,
    /// The chunk reached the generation limit and left the final refit to the next resume.
    pub final_deferred: bool,
}

impl WallReport {
    /// `budget_clock` of run.json and the dev log: `process` or `null`.
    pub fn budget_clock(&self) -> Option<&'static str> {
        self.process_clock_stop.then_some("process")
    }
}

/// The predictive stop: the next generation and checkpoint would not fit.
pub fn stop_due(elapsed: f64, w_gen: f64, w_ckpt: f64, budget: f64) -> bool {
    elapsed + w_gen + w_ckpt >= budget
}

/// The decision at a generation boundary on a given elapsed wall. At the last
/// generation of an interim chunk with a reserve that fits, the chunk
/// finalizes instead of stopping.
pub fn boundary_stop(
    elapsed: f64,
    w_gen: f64,
    w_ckpt: f64,
    budget: f64,
    final_reserve: Option<f64>,
    last_generation: bool,
    interim: bool,
) -> bool {
    stop_due(elapsed, w_gen, w_ckpt, budget)
        && !(last_generation
            && interim
            && final_reserve.map_or(false, |r| !reserve_short(elapsed, budget, r)))
}

/// Less of the budget is left than the final refit needs.
pub fn reserve_short(elapsed: f64, budget: f64, reserve: f64) -> bool {
    budget - elapsed < reserve
}

impl WallBudget {
    pub fn new(origin: Instant, seconds: f64, final_reserve: Option<f64>) -> Self {
        WallBudget { origin, seconds, final_reserve }
    }

    /// A budget whose process clock starts now (library callers and tests).
    pub fn starting_now(seconds: f64, final_reserve: Option<f64>) -> Self {
        Self::new(Instant::now(), seconds, final_reserve)
    }

    pub fn elapsed(&self) -> f64 {
        self.origin.elapsed().as_secs_f64()
    }

    /// The budget is already used up before the first generation.
    pub fn exceeded_in_prep(&self) -> bool {
        self.elapsed() >= self.seconds
    }

    /// The decision at a generation boundary. `w_gen` is the wall of the
    /// generation that just ended, `w_ckpt` the wall of the last checkpoint
    /// write. At the last generation of an interim chunk with a reserve that
    /// fits, the chunk finalizes instead of stopping.
    pub fn stops_at(&self, w_gen: f64, w_ckpt: f64, last_generation: bool, interim: bool) -> bool {
        boundary_stop(self.elapsed(), w_gen, w_ckpt, self.seconds, self.final_reserve, last_generation, interim)
    }

    /// The generation that just ended was the last one of an interim chunk and the final refit does
    /// not fit in what is left: the chunk defers it whatever stopped it at this boundary.
    pub fn defers_at_limit(&self, last_generation: bool, interim: bool) -> bool {
        last_generation && interim && self.defers_final()
    }

    /// At the generation limit: the final refit does not fit in what is left.
    pub fn defers_final(&self) -> bool {
        self.final_reserve.map_or(false, |r| reserve_short(self.elapsed(), self.seconds, r))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stop_rule_fires_at_equal_and_above_not_below() {
        assert!(!stop_due(90.0, 4.0, 5.0, 100.0));
        assert!(stop_due(91.0, 4.0, 5.0, 100.0));
        assert!(stop_due(95.0, 4.0, 5.0, 100.0));
        assert!(!stop_due(0.0, 0.0, 0.0, 1.0));
        assert!(stop_due(0.0, 0.0, 0.0, 0.0));
    }

    #[test]
    fn the_stop_rule_counts_both_the_generation_and_the_checkpoint() {
        assert!(stop_due(50.0, 30.0, 20.0, 100.0));
        assert!(!stop_due(50.0, 30.0, 19.0, 100.0));
        assert!(!stop_due(50.0, 29.0, 20.0, 100.0));
    }

    #[test]
    fn the_last_generation_finalizes_when_the_reserve_fits() {
        // 50 + 30 + 20 reaches 100, and 50 of 100 is left against a reserve of 40.
        assert!(boundary_stop(50.0, 30.0, 20.0, 100.0, None, true, true));
        assert!(boundary_stop(50.0, 30.0, 20.0, 100.0, Some(60.0), true, true));
        assert!(!boundary_stop(50.0, 30.0, 20.0, 100.0, Some(40.0), true, true));
        assert!(boundary_stop(50.0, 30.0, 20.0, 100.0, Some(40.0), false, true));
        assert!(boundary_stop(50.0, 30.0, 20.0, 100.0, Some(40.0), true, false));
    }

    #[test]
    fn the_reserve_is_short_only_when_less_than_the_reserve_is_left() {
        assert!(!reserve_short(60.0, 100.0, 40.0));
        assert!(reserve_short(61.0, 100.0, 40.0));
        assert!(reserve_short(120.0, 100.0, 1.0));
    }
}
