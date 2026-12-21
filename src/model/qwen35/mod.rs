//! Shared Qwen3.5 decoder architecture, also used by MiniCPM-V 4.7 text.
//! Model-family availability is controlled by the registry, independently of reuse.
mod attention;
mod cache;
pub mod config;
mod decoder;
mod execution;
mod features;
mod gates;
mod head;
mod load;
mod minicpm5;
mod moe;
mod mtp;
mod multimodal;
mod prefill;
mod recurrent_checkpoint;
mod rope;
mod runtime;
mod stats;
mod step;
mod timings;
mod transaction;
pub mod weights;

pub use runtime::Qwen35;

#[cfg(all(test, feature = "model-minicpmv47"))]
mod minicpm_spec_tests;
#[cfg(all(
    test,
    any(feature = "model-minicpmv47", feature = "model-minicpm5-moe")
))]
mod minicpm_tests;
#[cfg(all(test, feature = "model-minicpmv47"))]
mod paging_tests;
