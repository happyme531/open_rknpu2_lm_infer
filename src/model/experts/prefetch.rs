//! Adaptive LES prefetch depth and uncached-cap controller.
use serde::Serialize;
use std::collections::VecDeque;

#[derive(Debug, Clone)]
pub(crate) struct AdaptivePrefetchConfig {
    pub enabled: bool,
    pub window_steps: usize,
    pub min_residency_pct: f64,
    pub down_cooldown: usize,
    pub up_cooldown: usize,
    pub up_min_samples: usize,
    pub prefill_reset_rows: usize,
    pub pack_bytes_per_expert: usize,
    pub top_k: usize,
    pub initial_residency_pct: f64,
}

impl Default for AdaptivePrefetchConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            window_steps: 4,
            min_residency_pct: 60.0,
            down_cooldown: 4,
            up_cooldown: 2,
            up_min_samples: 2,
            prefill_reset_rows: 256,
            pack_bytes_per_expert: 0,
            top_k: 8,
            initial_residency_pct: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct AdaptivePrefetchSample {
    pub unique_experts: u64,
    pub cold_experts: u64,
    pub pf_enqueued: u64,
    pub pf_hit: u64,
    pub residency_pct: f64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub(crate) struct AdaptivePrefetchStats {
    pub enabled: bool,
    pub configured_depth: usize,
    pub effective_depth: usize,
    pub uncached_cap: Option<usize>,
    pub tier_index: usize,
    pub transitions_down: u64,
    pub transitions_up: u64,
    pub prefill_resets: u64,
    pub skipped_les_routers: u64,
    pub total_steps: u64,
    pub total_pf_enqueued: u64,
    pub total_pf_hit: u64,
}

fn build_tiers(top_k: usize) -> Vec<usize> {
    let configured_depth = top_k.max(1);
    if configured_depth >= 6 {
        vec![configured_depth, 4, 0]
    } else {
        vec![configured_depth, 0]
    }
}

pub(crate) struct AdaptivePrefetchController {
    config: AdaptivePrefetchConfig,
    tiers: Vec<usize>,
    tier_index: usize,
    uncached_cap: Option<usize>,
    window: VecDeque<AdaptivePrefetchSample>,
    steps_since_change: usize,
    last_residency_pct: f64,
    transitions_down: u64,
    transitions_up: u64,
    prefill_resets: u64,
    skipped_les_routers: u64,
    total_steps: u64,
    total_pf_enqueued: u64,
    total_pf_hit: u64,
}

impl AdaptivePrefetchController {
    pub fn new(config: AdaptivePrefetchConfig) -> Self {
        let tiers = build_tiers(config.top_k);
        let last_residency_pct = config.initial_residency_pct;
        let mut ctrl = Self {
            config,
            tiers,
            tier_index: 0,
            uncached_cap: None,
            window: VecDeque::new(),
            steps_since_change: 0,
            last_residency_pct,
            transitions_down: 0,
            transitions_up: 0,
            prefill_resets: 0,
            skipped_les_routers: 0,
            total_steps: 0,
            total_pf_enqueued: 0,
            total_pf_hit: 0,
        };
        ctrl.reset_uncached_cap();
        ctrl
    }

    pub fn set_top_k(&mut self, top_k: usize) {
        self.config.top_k = top_k;
        self.tiers = build_tiers(top_k);
        self.reset();
    }

    pub fn reset(&mut self) {
        self.tier_index = 0;
        self.window.clear();
        self.steps_since_change = 0;
        self.last_residency_pct = self.config.initial_residency_pct;
        self.reset_uncached_cap();
        self.transitions_down = 0;
        self.transitions_up = 0;
        self.prefill_resets = 0;
        self.skipped_les_routers = 0;
        self.total_steps = 0;
        self.total_pf_enqueued = 0;
        self.total_pf_hit = 0;
    }

    fn reset_uncached_cap(&mut self) {
        if !self.config.enabled {
            self.uncached_cap = None;
            return;
        }
        let depth = self.effective_depth();
        if depth == 0 {
            self.uncached_cap = Some(0);
            return;
        }
        let scale = (self.config.top_k / 8).max(1);
        let res = self.last_residency_pct;
        let pack_bytes = self.config.pack_bytes_per_expert;
        let cap = if res > 0.0 && res <= 20.0 {
            3 * scale
        } else if pack_bytes >= 1536 * 1024 || (res > 0.0 && res <= 40.0) {
            4 * scale
        } else if pack_bytes >= 1228 * 1024 {
            6 * scale
        } else if pack_bytes > 0 {
            8 * scale
        } else {
            depth
        };
        self.uncached_cap = Some(cap.min(depth));
    }

    pub fn enabled(&self) -> bool {
        self.config.enabled
    }

    pub fn effective_depth(&self) -> usize {
        self.tiers[self.tier_index]
    }

    pub fn uncached_cap(&self) -> Option<usize> {
        self.uncached_cap
    }

    pub fn record_skipped_les(&mut self) {
        self.skipped_les_routers += 1;
    }

    pub fn stats(&self) -> AdaptivePrefetchStats {
        AdaptivePrefetchStats {
            enabled: self.config.enabled,
            configured_depth: self.tiers[0],
            effective_depth: self.effective_depth(),
            uncached_cap: self.uncached_cap,
            tier_index: self.tier_index,
            transitions_down: self.transitions_down,
            transitions_up: self.transitions_up,
            prefill_resets: self.prefill_resets,
            skipped_les_routers: self.skipped_les_routers,
            total_steps: self.total_steps,
            total_pf_enqueued: self.total_pf_enqueued,
            total_pf_hit: self.total_pf_hit,
        }
    }

    pub fn on_prefill(&mut self, rows: usize) {
        if !self.enabled() {
            return;
        }
        if rows >= self.config.prefill_reset_rows && self.effective_depth() == 0 {
            self.tier_index = self.tiers.len().saturating_sub(2);
            self.window.clear();
            self.steps_since_change = 0;
            self.transitions_up += 1;
            self.prefill_resets += 1;
            self.reset_uncached_cap();
        }
    }

    pub fn observe_decode_step(&mut self, sample: AdaptivePrefetchSample) {
        self.total_steps += 1;
        self.total_pf_enqueued += sample.pf_enqueued;
        self.total_pf_hit += sample.pf_hit;

        if !self.enabled() || sample.unique_experts == 0 {
            return;
        }

        self.last_residency_pct = sample.residency_pct;
        let max_len = self.config.window_steps.max(1);
        if self.window.len() == max_len {
            self.window.pop_front();
        }
        self.window.push_back(sample);
        self.steps_since_change += 1;

        // Step UP recovery on sustained miss spike.
        if self.tier_index > 0
            && self.window.len() >= self.config.up_min_samples
            && self.steps_since_change >= self.config.up_cooldown
        {
            let from_zero = self.effective_depth() == 0;
            let up_thresh = if from_zero { 8.0 } else { 16.0 };
            let recent_all_high = self
                .window
                .iter()
                .rev()
                .take(self.config.up_min_samples)
                .all(|s| step_miss_pct(s) >= up_thresh);
            if recent_all_high {
                self.tier_index -= 1;
                self.window.clear();
                self.steps_since_change = 0;
                self.transitions_up += 1;
                self.reset_uncached_cap();
                return;
            }
        }

        // Continuous utility-based uncached_cap update.
        if self.window.len() >= 2 {
            let r_pub: u64 = self.window.iter().map(|s| s.pf_enqueued).sum();
            let r_use: u64 = self.window.iter().map(|s| s.pf_hit).sum();
            if r_pub >= 16 {
                let r_pf_hit = 100.0 * (r_use.min(r_pub) as f64) / r_pub as f64;
                let scale = (self.config.top_k / 8).max(1);
                let res = self.last_residency_pct;
                let pack_bytes = self.config.pack_bytes_per_expert;
                let cap = if res <= 20.0 {
                    if r_pf_hit < 42.0 {
                        2 * scale
                    } else if r_pf_hit < 62.0 {
                        3 * scale
                    } else {
                        4 * scale
                    }
                } else if pack_bytes >= 1536 * 1024 || res <= 40.0 {
                    if r_pf_hit < 38.0 {
                        2 * scale
                    } else if r_pf_hit < 52.0 {
                        3 * scale
                    } else {
                        4 * scale
                    }
                } else if pack_bytes >= 1228 * 1024 {
                    if r_pf_hit < 38.0 {
                        3 * scale
                    } else if r_pf_hit < 50.0 {
                        4 * scale
                    } else {
                        6 * scale
                    }
                } else if r_pf_hit < 35.0 {
                    4 * scale
                } else if r_pf_hit < 48.0 {
                    6 * scale
                } else {
                    8 * scale
                };
                self.uncached_cap = Some(cap.min(self.effective_depth()));
            }
        }

        // Step DOWN when cache hit rate is high or prefetch utility is poor.
        if self.tier_index + 1 < self.tiers.len()
            && self.window.len() >= self.config.window_steps
            && self.steps_since_change >= self.config.down_cooldown
        {
            let sum_unique: u64 = self.window.iter().map(|s| s.unique_experts).sum();
            let sum_cold: u64 = self.window.iter().map(|s| s.cold_experts).sum();
            let sum_pf_pub: u64 = self.window.iter().map(|s| s.pf_enqueued).sum();
            let sum_pf_use: u64 = self.window.iter().map(|s| s.pf_hit).sum();

            // `cold` counts experts that missed the hot NPU slots, while `pf_hit`
            // counts the subset of those cold experts covered by prefetch.
            let hits = sum_unique.saturating_sub(sum_cold);
            let hit_pct = 100.0 * (hits as f64) / (sum_unique as f64);
            let self_hit_pct = hit_pct;
            let clamped_pf_use = sum_pf_use.min(sum_cold).min(sum_unique);
            let pf_hit_pct = if sum_pf_pub > 0 {
                100.0 * (sum_pf_use.min(sum_pf_pub) as f64) / (sum_pf_pub as f64)
            } else {
                0.0
            };
            let pf_share_pct = 100.0 * (clamped_pf_use as f64) / (sum_unique as f64);

            let next_depth = self.tiers[self.tier_index + 1];
            let step_down = if next_depth > 0 {
                let tight = self.config.pack_bytes_per_expert >= 1536 * 1024
                    || self.last_residency_pct <= 40.0;
                let severe_thresh = if tight { 38.0 } else { 28.0 };
                let severe_min_hit = if tight { 88.0 } else { 0.0 };
                (hit_pct >= 90.0
                    && (sum_pf_pub == 0
                        || pf_hit_pct < 42.0
                        || (self_hit_pct >= 93.5 && pf_share_pct < 1.5)))
                    || (sum_pf_pub >= 16 && pf_hit_pct < severe_thresh && hit_pct >= severe_min_hit)
            } else {
                let res_ok =
                    sample.residency_pct >= self.config.min_residency_pct || self_hit_pct >= 97.5;
                let pf_dispensable = sum_pf_pub == 0 || pf_hit_pct < 35.0 || pf_share_pct < 1.5;
                res_ok && self_hit_pct >= 93.5 && pf_dispensable
            };

            if step_down {
                self.tier_index += 1;
                self.window.clear();
                self.steps_since_change = 0;
                self.transitions_down += 1;
                self.reset_uncached_cap();
            }
        }
    }
}

fn step_miss_pct(sample: &AdaptivePrefetchSample) -> f64 {
    if sample.unique_experts == 0 {
        0.0
    } else {
        100.0 * (sample.cold_experts.min(sample.unique_experts) as f64)
            / (sample.unique_experts as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enabled_cfg(top_k: usize, pack_bytes_per_expert: usize) -> AdaptivePrefetchConfig {
        AdaptivePrefetchConfig {
            enabled: true,
            top_k,
            pack_bytes_per_expert,
            initial_residency_pct: 70.0,
            ..AdaptivePrefetchConfig::default()
        }
    }

    #[test]
    fn builds_expected_tiers_and_rebuilds_on_set_top_k() {
        let mut ctrl = AdaptivePrefetchController::new(enabled_cfg(8, 0));
        assert_eq!(ctrl.tiers, vec![8, 4, 0]);
        assert_eq!(ctrl.effective_depth(), 8);
        assert_eq!(ctrl.uncached_cap(), Some(8));

        ctrl.set_top_k(4);
        assert_eq!(ctrl.tiers, vec![4, 0]);
        assert_eq!(ctrl.effective_depth(), 4);
        assert_eq!(ctrl.uncached_cap(), Some(4));

        ctrl.set_top_k(16);
        assert_eq!(ctrl.tiers, vec![16, 4, 0]);
        assert_eq!(ctrl.effective_depth(), 16);
    }

    #[test]
    fn disabled_controller_reports_no_uncached_cap() {
        let mut ctrl = AdaptivePrefetchController::new(AdaptivePrefetchConfig {
            enabled: false,
            top_k: 16,
            pack_bytes_per_expert: 1400 * 1024,
            initial_residency_pct: 8.0,
            ..AdaptivePrefetchConfig::default()
        });
        assert_eq!(ctrl.uncached_cap(), None);
        assert_eq!(ctrl.stats().uncached_cap, None);
        ctrl.observe_decode_step(AdaptivePrefetchSample {
            unique_experts: 100,
            cold_experts: 50,
            pf_enqueued: 16,
            pf_hit: 4,
            residency_pct: 8.0,
        });
        assert_eq!(ctrl.uncached_cap(), None);
        assert_eq!(ctrl.stats().uncached_cap, None);
    }

    #[test]
    fn scales_uncached_cap_for_top_k_8_and_16() {
        let mut ctrl8 = AdaptivePrefetchController::new(enabled_cfg(8, 1024 * 1024));
        for _ in 0..2 {
            ctrl8.observe_decode_step(AdaptivePrefetchSample {
                unique_experts: 100,
                cold_experts: 15,
                pf_enqueued: 10,
                pf_hit: 3, // 30% < 35% -> 4 * 1 = 4
                residency_pct: 70.0,
            });
        }
        assert_eq!(ctrl8.uncached_cap(), Some(4));

        let mut ctrl16 = AdaptivePrefetchController::new(enabled_cfg(16, 1024 * 1024));
        for _ in 0..2 {
            ctrl16.observe_decode_step(AdaptivePrefetchSample {
                unique_experts: 100,
                cold_experts: 15,
                pf_enqueued: 10,
                pf_hit: 4, // 40% in [35%, 48%) -> 6 * 2 = 12
                residency_pct: 70.0,
            });
        }
        assert_eq!(ctrl16.uncached_cap(), Some(12));

        // Low residency tightens cap.
        let mut ctrl_low_res = AdaptivePrefetchController::new(enabled_cfg(8, 1024 * 1024));
        for _ in 0..2 {
            ctrl_low_res.observe_decode_step(AdaptivePrefetchSample {
                unique_experts: 100,
                cold_experts: 15,
                pf_enqueued: 10,
                pf_hit: 4, // 40% < 42% at res <= 20% -> 2
                residency_pct: 15.0,
            });
        }
        assert_eq!(ctrl_low_res.uncached_cap(), Some(2));
    }

    #[test]
    fn steps_down_high_to_mid_to_zero() {
        let mut ctrl = AdaptivePrefetchController::new(enabled_cfg(8, 1024 * 1024));
        for _ in 0..4 {
            ctrl.observe_decode_step(AdaptivePrefetchSample {
                unique_experts: 100,
                cold_experts: 2,
                pf_enqueued: 10,
                pf_hit: 1, // 10% utility, 98% hot-slot hit rate
                residency_pct: 70.0,
            });
        }
        assert_eq!(ctrl.effective_depth(), 4);
        assert_eq!(ctrl.stats().transitions_down, 1);

        for _ in 0..4 {
            ctrl.observe_decode_step(AdaptivePrefetchSample {
                unique_experts: 100,
                cold_experts: 2,
                pf_enqueued: 10,
                pf_hit: 1,
                residency_pct: 70.0,
            });
        }
        assert_eq!(ctrl.effective_depth(), 0);
        assert_eq!(ctrl.uncached_cap(), Some(0));
        assert_eq!(ctrl.stats().transitions_down, 2);
    }

    #[test]
    fn self_hit_rate_does_not_double_subtract_prefetch_hits() {
        let mut ctrl = AdaptivePrefetchController::new(enabled_cfg(8, 1024 * 1024));
        // First step down from 8 -> 4.
        for _ in 0..4 {
            ctrl.observe_decode_step(AdaptivePrefetchSample {
                unique_experts: 100,
                cold_experts: 5,
                pf_enqueued: 16,
                pf_hit: 3, // 95% hot-slot hit, 18.75% prefetch hit
                residency_pct: 70.0,
            });
        }
        assert_eq!(ctrl.effective_depth(), 4);

        // Next 4 steps should step down 4 -> 0 because self_hit_pct is 95% >= 93.5%.
        for _ in 0..4 {
            ctrl.observe_decode_step(AdaptivePrefetchSample {
                unique_experts: 100,
                cold_experts: 5,
                pf_enqueued: 16,
                pf_hit: 3,
                residency_pct: 70.0,
            });
        }
        assert_eq!(ctrl.effective_depth(), 0);
        assert_eq!(ctrl.uncached_cap(), Some(0));
        assert_eq!(ctrl.stats().transitions_down, 2);
    }

    #[test]
    fn anti_oscillation_guard_blocks_severe_drop_on_low_residency() {
        let mut ctrl = AdaptivePrefetchController::new(enabled_cfg(8, 1600 * 1024));
        for _ in 0..4 {
            ctrl.observe_decode_step(AdaptivePrefetchSample {
                unique_experts: 100,
                cold_experts: 20, // 80% hit rate < 88% severe_min_hit
                pf_enqueued: 10,
                pf_hit: 2, // 20% < 38% severe_thresh
                residency_pct: 30.0,
            });
        }
        assert_eq!(ctrl.effective_depth(), 8);
        assert_eq!(ctrl.stats().transitions_down, 0);
    }

    #[test]
    fn steps_up_on_sustained_miss_spike() {
        let mut ctrl = AdaptivePrefetchController::new(enabled_cfg(8, 1024 * 1024));
        // Step down to 4 then 0.
        for _ in 0..8 {
            ctrl.observe_decode_step(AdaptivePrefetchSample {
                unique_experts: 100,
                cold_experts: 1,
                pf_enqueued: 0,
                pf_hit: 0,
                residency_pct: 70.0,
            });
        }
        assert_eq!(ctrl.effective_depth(), 0);

        // Sustained >= 8% miss rate recovers to mid tier (4).
        for _ in 0..2 {
            ctrl.observe_decode_step(AdaptivePrefetchSample {
                unique_experts: 100,
                cold_experts: 10,
                pf_enqueued: 0,
                pf_hit: 0,
                residency_pct: 70.0,
            });
        }
        assert_eq!(ctrl.effective_depth(), 4);
        assert_eq!(ctrl.stats().transitions_up, 1);

        // Sustained >= 16% miss rate recovers to full tier (8).
        for _ in 0..2 {
            ctrl.observe_decode_step(AdaptivePrefetchSample {
                unique_experts: 100,
                cold_experts: 18,
                pf_enqueued: 0,
                pf_hit: 0,
                residency_pct: 70.0,
            });
        }
        assert_eq!(ctrl.effective_depth(), 8);
        assert_eq!(ctrl.stats().transitions_up, 2);
    }

    #[test]
    fn prefill_reset_recovers_from_zero_depth() {
        let mut ctrl = AdaptivePrefetchController::new(enabled_cfg(8, 1024 * 1024));
        for _ in 0..8 {
            ctrl.observe_decode_step(AdaptivePrefetchSample {
                unique_experts: 100,
                cold_experts: 1,
                pf_enqueued: 0,
                pf_hit: 0,
                residency_pct: 70.0,
            });
        }
        assert_eq!(ctrl.effective_depth(), 0);

        ctrl.on_prefill(128);
        assert_eq!(ctrl.effective_depth(), 0);
        assert_eq!(ctrl.stats().prefill_resets, 0);

        ctrl.on_prefill(256);
        assert_eq!(ctrl.effective_depth(), 4);
        assert_eq!(ctrl.stats().prefill_resets, 1);
        assert_eq!(ctrl.stats().transitions_up, 1);
    }
}
