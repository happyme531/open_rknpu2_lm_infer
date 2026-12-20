mod cache;
mod tune;
use crate::{
    engine::{Engine, GenerationEvent, GenerationRequest, Prompt},
    model::{ModelOptions, SpeculativeConfig, SpeculativeType, VisionDtype},
    sampling::{DEFAULT_MAX_TOKENS, DEFAULT_TEMPERATURE, DraftSampling, SamplingParams},
    text::TextCodec,
};
use anyhow::{Context, Result, bail, ensure};
use clap::{Args, Parser, Subcommand};
use std::{
    io::{self, Read},
    path::PathBuf,
};

#[derive(Parser)]
#[command(
    name = crate::PROJECT_NAME,
    bin_name = crate::PROJECT_NAME,
    version,
    about = "Local LLM inference on the RK3588 NPU",
    subcommand_required = true
)]
pub struct Cli {
    #[command(flatten)]
    pub model: ModelArgs,
    #[command(subcommand)]
    pub command: Command,
}
#[derive(Args)]
pub struct ModelArgs {
    #[arg(
        long,
        global = true,
        default_value_t = 1,
        help = "Fixed sequence slots for serve and tune; 1 uses the single-request engine; also accepts -np"
    )]
    pub parallel: usize,
    #[arg(
        short = 'm',
        long,
        global = true,
        env = "RKNPU_MODEL",
        help = "Native safetensors model directory"
    )]
    pub model: Option<PathBuf>,
    #[arg(
        short = 'c',
        long = "ctx-size",
        global = true,
        env = "LLAMA_ARG_CTX_SIZE",
        default_value_t = 4096,
        help = "Maximum context tokens per request; with --parallel 1, 0 selects bench capacity or model limit"
    )]
    pub context: usize,
    #[arg(
        long = "ubatch-size",
        global = true,
        env = "LLAMA_ARG_UBATCH",
        default_value_t = 128,
        help = "Physical prefill batch size and total token limit per continuous batching step; also accepts -ub"
    )]
    pub chunk: usize,
    #[arg(long, global = true, default_value_t = 1, value_parser = parse_prefill_ubatches,
        help = "Concurrent prefill ubatches (1 or 2); 2 uses additional workspace memory")]
    pub prefill_ubatches: usize,
    #[arg(
        long = "ctx-checkpoints",
        visible_alias = "swa-checkpoints",
        global = true,
        env = "LLAMA_ARG_CTX_CHECKPOINTS",
        allow_hyphen_values = true,
        value_parser = parse_checkpoint_capacity,
        overrides_with = "ctx_checkpoints",
        help = "Maximum SSM checkpoints (default: 32 for --parallel 1, 8 shared slots otherwise); 0 or a negative value disables checkpoints; also accepts -ctxcp"
    )]
    pub ctx_checkpoints: Option<usize>,
    #[arg(
        long = "checkpoint-min-step",
        global = true,
        env = "LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT",
        default_value_t = 8192,
        value_parser = parse_checkpoint_min_step,
        overrides_with = "checkpoint_min_step",
        help = "Minimum checkpoint spacing for --parallel 1 in tokens; 0 = no minimum; also accepts -cms"
    )]
    pub checkpoint_min_step: usize,
    #[arg(short = 't', long, global = true, default_value_t = 4)]
    pub threads: usize,
    #[arg(long, global = true, default_value = "7", value_parser = parse_u32)]
    pub npu_mask: u32,
    #[arg(short = 'C', long, global = true, default_value = "0xf0", value_parser = parse_u64)]
    pub cpu_mask: u64,
    #[arg(
        long,
        global = true,
        help = "Directory containing tuning profiles; use the same path for tune and inference"
    )]
    pub tune_cache: Option<PathBuf>,
    #[arg(
        long,
        global = true,
        help = "Use built-in strategies instead of reading the tuning cache"
    )]
    pub no_tune: bool,
    #[arg(
        long,
        global = true,
        help = "Losslessly compress all W8A8 linear weights; keep tiles raw unless they shrink. Reduces memory usage but greatly increases weight loading time. Preserves accuracy; inference may be slightly faster or slower"
    )]
    pub compress_w8a8: bool,
    #[arg(
        long,
        global = true,
        help = "Attention KV tile size (default: 128 with --parallel > 1, 512 with --parallel 1)"
    )]
    pub attention_tile: Option<usize>,
    #[arg(
        long,
        global = true,
        help = "Paged KV capacity for parallel serve or tune, in whole attention tiles (default: ctx-size times parallel, rounded up)"
    )]
    pub kv_pool_tokens: Option<usize>,
    #[arg(
        long,
        global = true,
        value_enum,
        default_value = "fp16",
        help = "ViT intermediate tensor dtype; NPU matmul remains FP16"
    )]
    pub vision_dtype: VisionDtype,
    #[arg(long, global = true, value_enum, default_value = "resident")]
    pub expert_storage: crate::model::experts::Storage,
    #[arg(
        long,
        global = true,
        required_if_eq("expert_storage", "stream"),
        value_name = "DIR",
        help = "Directory for prepared native expert weight records on disk"
    )]
    pub expert_store: Option<PathBuf>,
    #[arg(
        long,
        global = true,
        default_value_t = crate::model::experts::DEFAULT_CACHE_PERCENT,
        value_parser = crate::model::experts::parse_cache_percent,
        help = "Percentage of routed experts kept in NPU cache per layer (0 < P <= 100; at least top-k)"
    )]
    pub expert_cache_percent: f64,
    #[arg(
        long,
        global = true,
        default_value_t = 0.,
        value_parser = crate::model::experts::pruning::parse,
        help = "Approximate MoE: skip top-k normalized weights below this threshold (0 disables; best always kept; no renormalization)"
    )]
    pub expert_min_weight: f32,
    #[arg(long, global = true)]
    pub no_expert_prefetch: bool,
    #[arg(
        long,
        global = true,
        help = "Disable residency- and utility-aware adaptive LES prefetch cap/depth"
    )]
    pub no_expert_adaptive_prefetch: bool,
    #[arg(long, global = true, help = "Allow the OS page cache for expert reads")]
    pub expert_buffered_io: bool,
    #[arg(
        long,
        global = true,
        value_enum,
        default_value = "none",
        help = "Speculative decoder: none, draft-mtp, draft-dflash or draft-dspark"
    )]
    pub spec_type: SpeculativeType,
    #[arg(
        long,
        visible_alias = "model-draft",
        global = true,
        help = "DFlash/DSpark draft model directory; also accepts -md"
    )]
    pub spec_draft_model: Option<PathBuf>,
    #[arg(
        long,
        global = true,
        default_value_t = 3,
        help = "Maximum proposals (0..7, DSpark up to 15); 0 disables"
    )]
    pub spec_draft_n_max: usize,
    #[arg(
        long,
        visible_alias = "draft-p-min",
        global = true,
        default_value_t = 0.,
        help = "Minimum draft candidate probability (0..1); discard below it and stop"
    )]
    pub spec_draft_p_min: f64,
    #[arg(long, global = true, value_enum, default_value = "greedy")]
    pub spec_draft_sampling: DraftSampling,
    #[arg(
        long,
        global = true,
        help = "Disable lossless adaptive speculative length and intra-step confidence truncation"
    )]
    pub no_spec_adaptive: bool,
    #[arg(
        long,
        global = true,
        default_value_t = 2,
        help = "Minimum draft length for adaptive speculative decoding (>= 1)"
    )]
    pub spec_adaptive_min: usize,
    #[arg(
        long,
        global = true,
        default_value_t = 0.10,
        help = "Marginal per-row verify cost ratio alpha for adaptive speculative decoding (0..2)"
    )]
    pub spec_adaptive_row_cost: f64,
    #[arg(
        long,
        global = true,
        default_value_t = 0.08,
        help = "Cumulative survival probability floor for adaptive speculative decoding (0..1)"
    )]
    pub spec_adaptive_p_surv_min: f64,
}
fn parse_checkpoint_capacity(s: &str) -> std::result::Result<usize, String> {
    s.parse::<i32>()
        .map(|n| n.max(0) as usize)
        .map_err(|e| e.to_string())
}
fn parse_checkpoint_min_step(s: &str) -> std::result::Result<usize, String> {
    let n = s.parse::<i32>().map_err(|e| e.to_string())?;
    usize::try_from(n).map_err(|_| "checkpoint-min-step must be non-negative".into())
}
fn parse_u64(s: &str) -> std::result::Result<u64, String> {
    if let Some(s) = s.strip_prefix("0x") {
        u64::from_str_radix(s, 16)
    } else {
        s.parse()
    }
    .map_err(|e| e.to_string())
}
fn parse_prefill_ubatches(s: &str) -> std::result::Result<usize, String> {
    let value = s.parse::<usize>().map_err(|e| e.to_string())?;
    if (1..=2).contains(&value) {
        Ok(value)
    } else {
        Err("prefill-ubatches must be 1 or 2".into())
    }
}
fn parse_u32(s: &str) -> std::result::Result<u32, String> {
    u32::try_from(parse_u64(s)?).map_err(|e| e.to_string())
}
impl ModelArgs {
    fn validate_command(&self, command: &Command) -> Result<()> {
        ensure!(self.parallel > 0, "parallel must be positive");
        ensure!(
            self.parallel > 1 || self.kv_pool_tokens.is_none(),
            "kv-pool-tokens requires parallel > 1"
        );
        if self.parallel > 1 {
            ensure!(
                self.context > 0,
                "parallel inference requires a positive ctx-size"
            );
            ensure!(
                matches!(
                    command,
                    Command::Serve { .. } | Command::Tune { vision: false, .. }
                ),
                "parallel inference is available for serve and text tuning"
            );
            ensure!(
                self.prefill_ubatches == 1 && self.spec_type == SpeculativeType::None,
                "parallel inference requires prefill-ubatches=1 and spec-type=none"
            );
            ensure!(
                self.parallel <= self.chunk && self.chunk <= 256,
                "parallel must be <= ubatch-size <= 256"
            );
        }
        if self.spec_type == SpeculativeType::DraftMtp
            && self.spec_draft_n_max > 0
            && matches!(command, Command::Tune { .. })
        {
            bail!("use --spec-type none for MTP target tuning");
        }
        if self.spec_type != SpeculativeType::None
            && self.spec_draft_n_max > 0
            && matches!(
                command,
                Command::Bench(_) | Command::Eval { .. } | Command::Ppl { .. }
            )
        {
            bail!(
                "speculative decoding applies to run, chat and serve; use --spec-type none for fixed-token evaluation"
            );
        }
        Ok(())
    }

    fn batch_config(
        &self,
        options: &ModelOptions,
    ) -> Result<Option<crate::model::batch::BatchConfig>> {
        if self.parallel == 1 {
            return Ok(None);
        }
        let kv_pool_tokens = match self.kv_pool_tokens {
            Some(tokens) => tokens,
            None => options
                .context
                .saturating_mul(self.parallel)
                .checked_next_multiple_of(options.attention_tile)
                .context("automatic KV pool capacity exceeds the supported range")?,
        };
        let config = crate::model::batch::BatchConfig {
            slots: self.parallel,
            max_rows: self.chunk,
            kv_pool_tokens,
            ssm_checkpoints: options.checkpoints.capacity,
        };
        config.validate(options)?;
        Ok(Some(config))
    }

    pub fn options(&self) -> Result<ModelOptions> {
        let speculation = SpeculativeConfig {
            kind: self.spec_type,
            model: self.spec_draft_model.clone(),
            max_draft: self.spec_draft_n_max,
            p_min: self.spec_draft_p_min,
            sampling: self.spec_draft_sampling,
            adaptive: !self.no_spec_adaptive,
            adaptive_min_draft: self.spec_adaptive_min,
            adaptive_row_cost: self.spec_adaptive_row_cost,
            adaptive_p_surv_min: self.spec_adaptive_p_surv_min,
        };
        speculation.validate(self.chunk)?;
        let path = self
            .model
            .clone()
            .context("provide --model or set RKNPU_MODEL")?;
        let attention_tile =
            self.attention_tile
                .unwrap_or(if self.parallel > 1 { 128 } else { 512 });
        ensure!(
            self.chunk > 0 && self.threads > 0,
            "ubatch-size and threads must be positive"
        );
        if self.parallel > 1 {
            ensure!(
                matches!(attention_tile, 128 | 256 | 512),
                "parallel attention-tile must be 128, 256 or 512"
            );
        } else {
            ensure!(
                matches!(attention_tile, 256 | 512 | 1024 | 2048 | 4096),
                "single-slot attention-tile must be 256, 512, 1024, 2048 or 4096"
            );
        }
        let context = if self.context == 0 {
            let config: serde_json::Value =
                serde_json::from_slice(&std::fs::read(path.join("config.json"))?)?;
            crate::model::metadata::context_limit(&config)?
        } else {
            self.context
        };
        if self.npu_mask == 0 || self.npu_mask > 7 {
            bail!("npu-mask must select one or more of the three NPU cores (1..7)");
        }
        let tune_cache = self
            .tune_cache
            .clone()
            .unwrap_or_else(|| cache::default(&path));
        let options = ModelOptions {
            path,
            context,
            chunk: self.chunk,
            prefill_ubatches: self.prefill_ubatches,
            threads: self.threads,
            npu_mask: self.npu_mask,
            cpu_mask: self.cpu_mask,
            tune: !self.no_tune,
            tune_search: false,
            compress_w8a8: self.compress_w8a8,
            tune_cache,
            attention_tile,
            vision_dtype: self.vision_dtype,
            checkpoints: crate::model::CheckpointOptions {
                capacity: self
                    .ctx_checkpoints
                    .unwrap_or(if self.parallel > 1 { 8 } else { 32 }),
                min_step: self.checkpoint_min_step,
            },
            experts: crate::model::experts::Options {
                storage: self.expert_storage,
                cache: self.expert_store.clone(),
                cache_percent: self.expert_cache_percent,
                prefetch: !self.no_expert_prefetch,
                direct: !self.expert_buffered_io,
                min_weight: self.expert_min_weight,
                adaptive_prefetch: !self.no_expert_adaptive_prefetch,
            },
            speculation,
        };
        Ok(options)
    }
}
#[derive(Subcommand)]
pub enum Command {
    /// Generate text; read the prompt from stdin when omitted.
    Run {
        input: Option<String>,
        #[arg(short = 'p', long, conflicts_with = "input")]
        prompt: Option<String>,
        #[arg(short = 'f', long = "file", conflicts_with_all = ["input", "prompt"])]
        prompt_file: Option<PathBuf>,
        /// Attach PNG/JPEG images to a templated user message; repeat for multiple images.
        #[arg(long = "image")]
        images: Vec<PathBuf>,
        #[arg(
            long = "conversation",
            help = "Apply the model chat template; also accepts -cnv"
        )]
        chat_template: bool,
        #[arg(long)]
        thinking: bool,
        #[arg(long)]
        stats: bool,
        #[command(flatten)]
        generation: GenerationArgs,
    },
    /// Open an interactive terminal conversation.
    Chat {
        #[arg(long = "system-prompt", help = "System message; also accepts -sys")]
        system: Option<String>,
        #[arg(long)]
        thinking: bool,
        #[command(flatten)]
        generation: GenerationArgs,
    },
    /// List the model families and capabilities compiled into this executable.
    Models,
    /// Serve the OpenAI chat and text completion endpoints.
    Serve {
        #[command(flatten)]
        cache: CachePromptArgs,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        #[arg(long, env = "OPEN_RKNPU_API_KEY")]
        api_key: Option<String>,
        /// Tool output protocol; does not change the chat template.
        #[arg(long, value_enum, default_value = "tool-call-json")]
        tool_call_parser: crate::api::ToolCallParser,
    },
    /// Inspect model metadata without opening the NPU.
    Inspect,
    /// Encode text or decode token IDs without opening the NPU.
    Tokenize {
        input: Option<String>,
        #[arg(short = 'p', long, conflicts_with = "input")]
        prompt: Option<String>,
        #[arg(
            long = "conversation",
            help = "Apply the model chat template; also accepts -cnv"
        )]
        chat_template: bool,
        #[arg(long)]
        thinking: bool,
        #[arg(long, value_delimiter = ',', num_args = 1.., conflicts_with_all = ["input", "prompt"])]
        decode: Vec<u32>,
        #[arg(long, conflicts_with_all = ["input", "prompt", "decode"])]
        tokens_file: Option<PathBuf>,
    },
    /// Evaluate supplied token sequences and export logits for reference comparison.
    Eval {
        #[arg(long)]
        tokens_file: PathBuf,
        #[arg(long)]
        continuation_file: Option<PathBuf>,
        #[arg(long)]
        dump_logits: PathBuf,
        #[arg(long)]
        report: Option<PathBuf>,
    },
    /// Evaluate next-token perplexity on independent complete token windows.
    Ppl {
        #[arg(long)]
        tokens_file: PathBuf,
        #[arg(long, default_value_t = 257)]
        score_start: usize,
        #[arg(long)]
        report: PathBuf,
    },
    /// Benchmark independent pp/tg tests or a consecutive prefill+decode test (-pg).
    #[command(alias = "perf")]
    Bench(BenchArgs),
    /// Explicitly search missing strategies and save them for later inference.
    Tune {
        /// Tune the vision encoder; default input presets are 256x256, 384x256 and 512x512.
        #[arg(long, conflicts_with = "batches")]
        vision: bool,
        /// Tune for the actual resized dimensions of these PNG/JPEG images.
        #[arg(long = "image", requires = "vision")]
        images: Vec<PathBuf>,
        #[arg(long, value_delimiter = ',', num_args = 1..,
            help = "Decoder and output-head batch lengths to tune; default: 1 and --ubatch-size")]
        batches: Vec<usize>,
        #[arg(long, help = "Write final statistics as JSON")]
        report: Option<PathBuf>,
    },
}
#[derive(Args)]
pub struct BenchArgs {
    #[arg(
        short = 'p',
        long = "n-prompt",
        value_delimiter = ',',
        default_value = "512",
        help = "Independent prefill lengths; 0 skips prefill tests"
    )]
    pub n_prompt: Vec<usize>,
    #[arg(
        short = 'n',
        long = "n-gen",
        value_delimiter = ',',
        default_value = "128",
        help = "Independent decode lengths; 0 skips decode tests"
    )]
    pub n_gen: Vec<usize>,
    #[arg(
        short = 'd',
        long = "n-depth",
        value_delimiter = ',',
        default_value = "0",
        help = "Untimed KV prefix lengths before each test"
    )]
    pub n_depth: Vec<usize>,
    #[arg(long = "n-prompt-gen", value_name = "PP,TG", value_parser = parse_prompt_gen,
        help = "Consecutive prefill+decode pair; also accepts -pg PP,TG; repeat for multiple pairs")]
    pub n_prompt_gen: Vec<PromptGen>,
    #[arg(short = 'r', long, default_value_t = 3)]
    pub repetitions: usize,
    #[arg(long, conflicts_with_all = ["n_prompt", "n_gen", "n_depth", "n_prompt_gen"])]
    pub suite: Option<String>,
    #[arg(long)]
    pub report: Option<PathBuf>,
}
#[derive(Clone, Debug)]
pub struct PromptGen(pub usize, pub usize);
fn parse_prompt_gen(value: &str) -> std::result::Result<PromptGen, String> {
    let (prompt, generate) = value
        .split_once(',')
        .ok_or("-pg requires two token counts: PP,TG")?;
    Ok(PromptGen(
        prompt.parse().map_err(|_| "invalid prefill token count")?,
        generate.parse().map_err(|_| "invalid decode token count")?,
    ))
}
impl BenchArgs {
    fn cases(&self) -> Result<Vec<crate::bench::Case>> {
        if let Some(suite) = &self.suite {
            return crate::bench::suite_cases(suite);
        }
        let mut cases = Vec::new();
        for &depth in &self.n_depth {
            for &prompt in &self.n_prompt {
                if prompt > 0 {
                    cases.push(crate::bench::Case::new(prompt, 0, depth));
                }
            }
            for &generate in &self.n_gen {
                if generate > 0 {
                    cases.push(crate::bench::Case::new(0, generate, depth));
                }
            }
            for &PromptGen(prompt, generate) in &self.n_prompt_gen {
                if prompt > 0 || generate > 0 {
                    cases.push(crate::bench::Case::new(prompt, generate, depth));
                }
            }
        }
        anyhow::ensure!(
            !cases.is_empty(),
            "benchmark needs at least one pp, tg or pg test"
        );
        Ok(cases)
    }
}
impl Cli {
    pub fn parse_args() -> Self {
        Self::parse_from(llama_args(std::env::args_os()))
    }
}
fn llama_args(args: impl IntoIterator<Item = std::ffi::OsString>) -> Vec<std::ffi::OsString> {
    let mut positional = false;
    args.into_iter()
        .map(|arg| {
            if arg == "--" {
                positional = true;
            }
            if !positional && arg == "-pg" {
                "--n-prompt-gen".into()
            } else if !positional && arg == "-np" {
                "--parallel".into()
            } else if !positional && arg == "-ub" {
                "--ubatch-size".into()
            } else if !positional && arg == "-ctxcp" {
                "--ctx-checkpoints".into()
            } else if !positional && arg == "-cms" {
                "--checkpoint-min-step".into()
            } else if !positional && arg == "-cnv" {
                "--conversation".into()
            } else if !positional && arg == "-sys" {
                "--system-prompt".into()
            } else if !positional && arg == "-md" {
                "--spec-draft-model".into()
            } else {
                arg
            }
        })
        .collect()
}

#[derive(Args)]
pub struct CachePromptArgs {
    #[arg(
        long,
        overrides_with_all = ["cache_prompt", "no_cache_prompt"],
        help = "Enable prompt caching (default: enabled; env: LLAMA_ARG_CACHE_PROMPT)"
    )]
    cache_prompt: bool,
    #[arg(long, overrides_with_all = ["cache_prompt", "no_cache_prompt"], help = "Disable prompt caching")]
    no_cache_prompt: bool,
}
impl CachePromptArgs {
    fn enabled(&self) -> Result<bool> {
        self.resolve(
            std::env::var_os("LLAMA_ARG_CACHE_PROMPT").as_deref(),
            std::env::var_os("LLAMA_ARG_NO_CACHE_PROMPT").is_some(),
        )
    }

    fn resolve(&self, value: Option<&std::ffi::OsStr>, no_env: bool) -> Result<bool> {
        // common/arg.cpp applies the legacy negative env by presence, before
        // the positive env, then lets command-line flags override that default.
        let default = if no_env {
            false
        } else {
            match value.map(std::ffi::OsStr::to_str) {
                None => true,
                Some(Some("on" | "enabled" | "true" | "1")) => true,
                Some(Some("off" | "disabled" | "false" | "0")) => false,
                _ => bail!("invalid boolean value for LLAMA_ARG_CACHE_PROMPT"),
            }
        };
        Ok(if self.cache_prompt {
            true
        } else if self.no_cache_prompt {
            false
        } else {
            default
        })
    }
}
#[derive(Args, Clone)]
pub struct GenerationArgs {
    #[arg(
        short = 'n',
        long = "n-predict",
        visible_alias = "predict",
        default_value_t = DEFAULT_MAX_TOKENS
    )]
    pub max_tokens: usize,
    #[arg(long = "temp", visible_alias = "temperature", default_value_t = DEFAULT_TEMPERATURE)]
    pub temperature: f32,
    #[arg(long, default_value_t = 0.95)]
    pub top_p: f32,
    #[arg(long, default_value_t = 20)]
    pub top_k: usize,
    #[arg(long, default_value_t = 0.0)]
    pub min_p: f32,
    #[arg(short = 's', long)]
    pub seed: Option<u64>,
    #[arg(long, default_value_t = 1.0)]
    pub repeat_penalty: f32,
    #[arg(long, default_value_t = 0.0)]
    pub presence_penalty: f32,
    #[arg(long, default_value_t = 0.0)]
    pub frequency_penalty: f32,
    #[arg(long)]
    pub stop: Vec<String>,
}
impl GenerationArgs {
    pub fn sampling(&self) -> Result<SamplingParams> {
        if self.max_tokens == 0 {
            bail!("n-predict must be positive");
        }
        if self.stop.iter().any(String::is_empty) {
            bail!("stop strings must be nonempty");
        }
        let params = SamplingParams {
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            min_p: self.min_p,
            seed: self.seed,
            repeat_penalty: self.repeat_penalty,
            presence_penalty: self.presence_penalty,
            frequency_penalty: self.frequency_penalty,
        };
        params.validate()?;
        Ok(params)
    }
}
fn read_prompt(prompt: Option<String>, file: Option<PathBuf>) -> Result<String> {
    if let Some(prompt) = prompt {
        return Ok(prompt);
    }
    if let Some(path) = file {
        return std::fs::read_to_string(&path)
            .with_context(|| format!("reading {}", path.display()));
    }
    let mut text = String::new();
    io::stdin().read_to_string(&mut text)?;
    Ok(text)
}
fn prompt(text: String, chat: bool, thinking: bool) -> Prompt {
    if chat {
        Prompt::Chat {
            messages: vec![serde_json::json!({"role":"user","content":text})],
            tools: None,
            enable_thinking: thinking,
        }
    } else {
        Prompt::Text(text)
    }
}
pub async fn execute(cli: Cli) -> Result<()> {
    if matches!(cli.command, Command::Models) {
        println!(
            "{}",
            serde_json::to_string_pretty(&crate::model::build_info())?
        );
        return Ok(());
    }
    let cache_prompt = if let Command::Serve { cache, .. } = &cli.command {
        cache.enabled()?
    } else {
        true
    };
    let mut model_args = cli.model;
    model_args.validate_command(&cli.command)?;
    let bench_cases = if let Command::Bench(args) = &cli.command {
        let cases = args.cases()?;
        if model_args.context == 0 {
            model_args.context = cases.iter().try_fold(model_args.chunk, |capacity, case| {
                Ok::<_, anyhow::Error>(capacity.max(case.capacity()?))
            })?;
        }
        Some(cases)
    } else {
        None
    };
    let options = model_args.options()?;
    let batch = model_args.batch_config(&options)?;
    match cli.command {
        Command::Models => unreachable!("handled before model options"),
        Command::Inspect => {
            println!(
                "{}",
                serde_json::to_string_pretty(&crate::model::metadata::inspect(
                    &options.path,
                    options.context
                )?)?
            );
        }
        Command::Tokenize {
            input,
            prompt: text,
            chat_template,
            thinking,
            decode,
            tokens_file,
        } => {
            let codec = TextCodec::load(&options.path)?;
            if let Some(path) = tokens_file {
                let value: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
                let tokens: Vec<u32> =
                    serde_json::from_value(value.get("tokens").cloned().unwrap_or(value))?;
                println!("{}", codec.decode(&tokens, false)?);
            } else if !decode.is_empty() {
                println!("{}", codec.decode(&decode, false)?);
            } else {
                let tokens = codec.encode(&prompt(
                    read_prompt(text.or(input), None)?,
                    chat_template,
                    thinking,
                ))?;
                println!(
                    "{}",
                    serde_json::to_string(
                        &serde_json::json!({"count":tokens.len(),"tokens":tokens})
                    )?
                );
            }
        }
        Command::Run {
            input,
            prompt: text,
            prompt_file,
            images,
            chat_template,
            thinking,
            stats,
            generation,
        } => {
            let sampling = generation.sampling()?;
            let text = read_prompt(text.or(input), prompt_file)?;
            let prompt = if images.is_empty() {
                prompt(text, chat_template, thinking)
            } else {
                let mut content = Vec::new();
                for path in images {
                    content.push(serde_json::json!({"type":"image_url","image_url":{"url":crate::vision::data_url(&path)?}}));
                }
                content.push(serde_json::json!({"type":"text","text":text}));
                Prompt::Chat {
                    messages: vec![serde_json::json!({"role":"user","content":content})],
                    tools: None,
                    enable_thinking: thinking,
                }
            };
            let engine = Engine::start(options)?;
            let mut progress = engine.subscribe_progress();
            let mut display = crate::progress::TerminalProgress::new(true);
            let initial = progress.borrow_and_update().clone();
            display.update(&initial, true)?;
            let mut handle = engine.generate(GenerationRequest {
                prompt,
                cache_prompt: None,
                sampling,
                max_tokens: generation.max_tokens,
                stop: generation.stop,
            })?;
            let interrupted = tokio::signal::ctrl_c();
            tokio::pin!(interrupted);
            loop {
                tokio::select! {
                    _=&mut interrupted => {
                        handle.cancel.store(true,std::sync::atomic::Ordering::Relaxed);
                        let mut state = progress.borrow().clone();
                        state.phase = crate::progress::Phase::Cancelled;
                        display.finish(&state)?;
                        break;
                    }
                    changed=progress.changed() => {
                        if changed.is_ok() {
                            let state = progress.borrow_and_update().clone();
                            // Drain queued text before committing the final status rows.
                            if !matches!(state.phase, crate::progress::Phase::Finished | crate::progress::Phase::Cancelled | crate::progress::Phase::Error) {
                                display.update(&state, false)?;
                            }
                        }
                    }
                    event=handle.events.recv() => match event {
                        Some(GenerationEvent::Token(text)) => { display.token(&text)?; }
                        Some(GenerationEvent::Finished(result)) => { let state = progress.borrow().clone(); display.finish(&state)?; println!(); if stats { eprintln!("{}",serde_json::to_string_pretty(&serde_json::json!({"prompt_tokens":result.prompt_tokens,"completion_tokens":result.completion_tokens,"cached_tokens":result.cached_tokens,"finish_reason":result.finish_reason,"timings":result.timings,"stats":result.stats}))?); } break; }
                        Some(GenerationEvent::Error(message)) => { let state = progress.borrow().clone(); display.finish(&state)?; bail!("{message}"); }
                        None => bail!("generation ended without a result"),
                    }
                }
            }
        }
        Command::Chat {
            system,
            thinking,
            generation,
        } => {
            let sampling = generation.sampling()?;
            let engine = Engine::start(options)?;
            crate::tui::chat(
                engine,
                system,
                thinking,
                sampling,
                generation.max_tokens,
                generation.stop,
            )
            .await?;
        }
        Command::Serve {
            host,
            port,
            api_key,
            tool_call_parser,
            ..
        } => {
            let engine = if let Some(batch) = batch {
                Engine::start_batch_with_cache_prompt(options, batch, cache_prompt)?
            } else {
                Engine::start_with_cache_prompt(options, cache_prompt)?
            };
            let mut progress = engine.subscribe_progress();
            let display = tokio::spawn(async move {
                let mut display = crate::progress::TerminalProgress::new(false);
                let initial = progress.borrow_and_update().clone();
                display.update(&initial, true)?;
                while progress.changed().await.is_ok() {
                    let state = progress.borrow_and_update().clone();
                    display.update(&state, false)?;
                }
                Ok::<_, io::Error>(())
            });
            let result =
                crate::api::serve_with_parser(engine, &host, port, api_key, tool_call_parser).await;
            display.abort();
            let _ = display.await;
            result?;
        }
        Command::Bench(args) => crate::bench::run(
            options,
            &bench_cases.expect("bench cases were validated before model options"),
            args.repetitions,
            args.report,
        )?,
        Command::Tune {
            vision,
            images,
            batches,
            report,
        } => {
            tune::run(options, vision, images, batches, report, batch)?;
        }
        Command::Eval {
            tokens_file,
            continuation_file,
            dump_logits,
            report,
        } => crate::validation::run(options, tokens_file, continuation_file, dump_logits, report)?,
        Command::Ppl {
            tokens_file,
            score_start,
            report,
        } => crate::ppl::run(options, tokens_file, score_start, report)?,
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn serve_tool_parser_is_explicit() {
        for (args, expected) in [
            (
                vec!["test", "serve"],
                crate::api::ToolCallParser::ToolCallJson,
            ),
            (
                vec!["test", "serve", "--tool-call-parser", "minicpm5"],
                crate::api::ToolCallParser::Minicpm5,
            ),
        ] {
            let cli = <super::Cli as clap::Parser>::try_parse_from(args).unwrap();
            let super::Command::Serve {
                tool_call_parser, ..
            } = cli.command
            else {
                panic!("expected serve")
            };
            assert_eq!(tool_call_parser, expected);
        }
        assert!(
            <super::Cli as clap::Parser>::try_parse_from([
                "test",
                "serve",
                "--tool-call-parser",
                "auto"
            ])
            .is_err()
        );
    }

    use super::*;

    fn parse(args: &[&str]) -> Cli {
        Cli::try_parse_from(llama_args(args.iter().map(std::ffi::OsString::from))).unwrap()
    }

    #[test]
    fn prompt_cache_flags_and_environment_follow_llama_cpp_precedence() {
        for (flags, forced) in [
            (vec![], None),
            (vec!["--cache-prompt"], Some(true)),
            (vec!["--no-cache-prompt"], Some(false)),
            (vec!["--cache-prompt", "--no-cache-prompt"], Some(false)),
            (vec!["--no-cache-prompt", "--cache-prompt"], Some(true)),
            (vec!["--cache-prompt", "--cache-prompt"], Some(true)),
            (vec!["--no-cache-prompt", "--no-cache-prompt"], Some(false)),
        ] {
            let mut args = vec!["infer", "serve"];
            args.extend(flags);
            let Command::Serve { cache, .. } = parse(&args).command else {
                unreachable!()
            };
            assert_eq!(cache.resolve(None, false).unwrap(), forced.unwrap_or(true));
            for (value, default) in [
                ("on", true),
                ("enabled", true),
                ("true", true),
                ("1", true),
                ("off", false),
                ("disabled", false),
                ("false", false),
                ("0", false),
            ] {
                let value = Some(std::ffi::OsStr::new(value));
                assert_eq!(
                    cache.resolve(value, false).unwrap(),
                    forced.unwrap_or(default)
                );
                // Legacy LLAMA_ARG_NO_CACHE_PROMPT disables by presence,
                // regardless of its value or the positive env's contents.
                assert_eq!(cache.resolve(value, true).unwrap(), forced.unwrap_or(false));
            }
            for invalid in ["", "yes", "TRUE", "garbage"] {
                let value = Some(std::ffi::OsStr::new(invalid));
                assert!(cache.resolve(value, false).is_err());
                assert_eq!(cache.resolve(value, true).unwrap(), forced.unwrap_or(false));
            }
        }
        assert!(Cli::try_parse_from(["infer", "chat", "--no-cache-prompt"]).is_err());
    }

    #[test]
    fn checkpoint_flags_accept_upstream_aliases_and_disable_values() {
        for name in ["--ctx-checkpoints", "--swa-checkpoints", "-ctxcp"] {
            for (value, capacity) in [("4", 4), ("0", 0), ("-1", 0)] {
                for parallel in ["1", "2"] {
                    let cli = parse(&[
                        "infer", "-m", "dummy", name, value, "serve", "-np", parallel, "-cms", "0",
                    ]);
                    assert_eq!(cli.model.options().unwrap().checkpoints.capacity, capacity);
                    assert_eq!(cli.model.checkpoint_min_step, 0);
                }
            }
        }
        let cli = parse(&[
            "infer",
            "serve",
            "--ctx-checkpoints",
            "2",
            "-ctxcp",
            "4",
            "--checkpoint-min-step",
            "128",
            "-cms",
            "256",
        ]);
        assert_eq!(cli.model.ctx_checkpoints, Some(4));
        assert_eq!(cli.model.checkpoint_min_step, 256);
        assert!(
            Cli::try_parse_from(llama_args(["infer", "serve", "-cms", "-1"].map(Into::into)))
                .is_err()
        );
        let cli = parse(&["infer", "tokenize", "--", "-ctxcp"]);
        let Command::Tokenize { input, .. } = cli.command else {
            unreachable!()
        };
        assert_eq!(input.as_deref(), Some("-ctxcp"));
    }

    #[test]
    fn generation_defaults_and_overrides_are_shared_by_run_and_chat() {
        for command in ["run", "chat"] {
            for (flags, temperature, limit) in [
                (vec![], 1., 2048),
                (vec!["--temp", "0", "-n", "17"], 0., 17),
            ] {
                let mut args = vec!["infer", "-m", "model", command];
                args.extend(flags);
                let generation = match parse(&args).command {
                    Command::Run { generation, .. } | Command::Chat { generation, .. } => {
                        generation
                    }
                    _ => unreachable!(),
                };
                assert_eq!(generation.sampling().unwrap().temperature, temperature);
                assert_eq!(generation.max_tokens, limit);
            }
        }
    }

    #[test]
    fn dspark_and_expert_paging_options_reach_the_model() {
        let cli = parse(&[
            "infer",
            "-m",
            "target",
            "run",
            "--spec-type",
            "draft-dspark",
            "-md",
            "draft",
            "--spec-draft-n-max",
            "15",
            "--expert-storage",
            "stream",
            "--expert-store",
            "records",
            "--expert-cache-percent",
            "25",
            "--expert-min-weight",
            "0.05",
        ]);
        let options = cli.model.options().unwrap();
        assert_eq!(options.speculation.kind, SpeculativeType::DraftDspark);
        assert_eq!(options.speculation.window(), 15);
        assert_eq!(
            options.experts.storage,
            crate::model::experts::Storage::Stream
        );
        assert_eq!(options.experts.cache_percent, 25.);
        assert_eq!(options.experts.min_weight, 0.05);
        assert_eq!(options.experts.slots(256, 8).unwrap(), 64);
        assert!(options.experts.prefetch && options.experts.direct);
        assert_eq!(options.experts.cache, Some(PathBuf::from("records")));
    }

    #[test]
    fn streaming_requires_an_expert_store_directory() {
        for args in [
            ["infer", "-m", "target", "--expert-storage", "stream", "run"],
            ["infer", "-m", "target", "run", "--expert-storage", "stream"],
        ] {
            assert!(Cli::try_parse_from(args).is_err());
        }
    }

    #[test]
    fn dflash_model_aliases_and_block_lengths_use_the_shared_speculative_options() {
        for flag in ["--spec-draft-model", "--model-draft", "-md"] {
            for maximum in ["3", "7"] {
                let cli = parse(&[
                    "infer",
                    "-m",
                    "target",
                    "run",
                    "--spec-type",
                    "draft-dflash",
                    flag,
                    "draft",
                    "--spec-draft-n-max",
                    maximum,
                ]);
                let options = cli.model.options().unwrap();
                assert_eq!(options.speculation.kind, SpeculativeType::DraftDflash);
                assert_eq!(options.speculation.model, Some(PathBuf::from("draft")));
                assert_eq!(
                    options.speculation.window(),
                    maximum.parse::<usize>().unwrap()
                );
                cli.model.validate_command(&cli.command).unwrap();
            }
        }
        let missing = parse(&[
            "infer",
            "-m",
            "target",
            "run",
            "--spec-type",
            "draft-dflash",
        ]);
        assert!(missing.model.options().is_err());
        let disabled = parse(&[
            "infer",
            "-m",
            "target",
            "run",
            "--spec-type",
            "draft-dflash",
            "--spec-draft-n-max",
            "0",
        ]);
        assert_eq!(disabled.model.options().unwrap().speculation.window(), 0);
        let wrong = parse(&[
            "infer",
            "-m",
            "target",
            "run",
            "--spec-type",
            "draft-mtp",
            "-md",
            "draft",
        ]);
        assert!(wrong.model.options().is_err());
        let tune = parse(&[
            "infer",
            "-m",
            "target",
            "tune",
            "--spec-type",
            "draft-dflash",
            "-md",
            "draft",
        ]);
        tune.model.options().unwrap();
        tune.model.validate_command(&tune.command).unwrap();
    }

    #[test]
    fn mtp_options_validate_before_loading_a_checkpoint() {
        let cli = parse(&["infer", "-m", "model", "run"]);
        assert_eq!(cli.model.spec_type, SpeculativeType::None);
        assert_eq!(cli.model.spec_draft_n_max, 3);
        assert_eq!(cli.model.spec_draft_sampling, DraftSampling::Greedy);
        let options = cli.model.options().unwrap();
        assert_eq!(options.speculation.window(), 0);
        assert_eq!(options.speculation.p_min, 0.);
        assert!(options.speculation.adaptive);
        assert!(options.experts.adaptive_prefetch);
        let no_adapt = parse(&[
            "infer",
            "-m",
            "model",
            "--no-spec-adaptive",
            "--no-expert-adaptive-prefetch",
            "run",
        ]);
        let no_adapt_opts = no_adapt.model.options().unwrap();
        assert!(!no_adapt_opts.speculation.adaptive);
        assert!(!no_adapt_opts.experts.adaptive_prefetch);
        let disabled = parse(&[
            "infer",
            "-m",
            "model",
            "run",
            "--spec-type",
            "draft-mtp",
            "--spec-draft-n-max",
            "0",
        ]);
        assert_eq!(disabled.model.options().unwrap().speculation.window(), 0);
        let alias = parse(&[
            "infer",
            "-m",
            "model",
            "run",
            "--spec-type",
            "draft-mtp",
            "--draft-p-min",
            "0.5",
            "--spec-draft-sampling",
            "probabilistic",
        ]);
        assert_eq!(alias.model.options().unwrap().speculation.p_min, 0.5);
        assert_eq!(
            alias.model.options().unwrap().speculation.sampling,
            DraftSampling::Probabilistic
        );
        for command in ["run", "chat", "serve"] {
            let cli = parse(&[
                "infer",
                "-m",
                "model",
                command,
                "--spec-type",
                "draft-mtp",
                "--spec-draft-n-max",
                "3",
                "--spec-draft-p-min",
                "0.75",
            ]);
            cli.model.validate_command(&cli.command).unwrap();
            let options = cli.model.options().unwrap();
            assert_eq!(options.speculation.window(), 3);
            assert_eq!(options.speculation.p_min, 0.75);
        }
        for flags in [
            vec!["--spec-type", "draft-mtp", "--spec-draft-n-max", "8"],
            vec!["--spec-draft-p-min", "0.5"],
            vec![
                "--spec-type",
                "draft-mtp",
                "--spec-draft-n-max",
                "3",
                "--spec-draft-p-min",
                "NaN",
            ],
            vec![
                "--spec-type",
                "draft-mtp",
                "--spec-draft-n-max",
                "3",
                "--spec-draft-p-min",
                "1.1",
            ],
            vec![
                "--spec-type",
                "draft-mtp",
                "--spec-draft-n-max",
                "3",
                "--spec-draft-p-min=-0.1",
            ],
            vec![
                "--spec-type",
                "draft-mtp",
                "--spec-draft-n-max",
                "3",
                "--ubatch-size",
                "3",
            ],
        ] {
            let mut args = vec!["infer", "-m", "model", "run"];
            args.extend(flags);
            assert!(parse(&args).model.options().is_err(), "{args:?}");
        }
        let cli = parse(&[
            "infer",
            "-m",
            "model",
            "-c",
            "0",
            "run",
            "--spec-type",
            "draft-mtp",
            "--spec-draft-n-max",
            "8",
        ]);
        assert!(
            cli.model
                .options()
                .unwrap_err()
                .to_string()
                .contains("0..7")
        );
        for command in [
            vec!["bench"],
            vec!["tune"],
            vec!["ppl", "--tokens-file", "ids.json", "--report", "ppl.json"],
            vec![
                "eval",
                "--tokens-file",
                "ids.json",
                "--dump-logits",
                "logits.f32",
            ],
        ] {
            let mut args = vec![
                "infer",
                "-m",
                "model",
                "--spec-type",
                "draft-mtp",
                "--spec-draft-n-max",
                "3",
            ];
            args.extend(command);
            let cli = parse(&args);
            assert!(cli.model.validate_command(&cli.command).is_err());
        }
        let cli = parse(&[
            "infer",
            "-m",
            "model",
            "run",
            "--spec-type",
            "draft-mtp",
            "--spec-draft-n-max",
            "3",
        ]);
        let mut options = cli.model.options().unwrap();
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), r#"{"model_type":"qwen3"}"#).unwrap();
        options.path = dir.path().to_owned();
        let error = crate::model::load(options).err().unwrap();
        let expected = if cfg!(feature = "model-qwen3") {
            "draft-mtp is unsupported for model architecture \"qwen3\""
        } else {
            "not enabled in this build"
        };
        assert!(error.to_string().contains(expected), "{error:#}");
    }

    #[test]
    fn vision_dtype_defaults_to_fp16_and_supports_fp32() {
        let cli = parse(&["infer", "-m", "model", "run", "hello"]);
        assert_eq!(cli.model.options().unwrap().vision_dtype, VisionDtype::Fp16);
        for command in ["run", "chat", "serve"] {
            let cli = parse(&["infer", "-m", "model", command, "--vision-dtype", "fp32"]);
            assert_eq!(cli.model.options().unwrap().vision_dtype, VisionDtype::Fp32);
        }
        assert!(Cli::try_parse_from(["infer", "run", "--vision-dtype", "bf16"]).is_err());
    }

    #[test]
    fn paired_prefill_is_explicit_and_has_bounded_lane_count() {
        assert_eq!(
            parse(&["infer", "-m", "model", "run", "hello"])
                .model
                .options()
                .unwrap()
                .prefill_ubatches,
            1
        );
        let cli = parse(&["infer", "-m", "model", "run", "--prefill-ubatches", "2"]);
        let options = cli.model.options().unwrap();
        assert_eq!(options.prefill_ubatches, 2);
        for value in ["0", "3"] {
            assert!(
                Cli::try_parse_from(["infer", "-m", "model", "run", "--prefill-ubatches", value])
                    .is_err()
            );
        }
    }

    #[test]
    fn parallel_service_and_text_tuning_check_incompatible_options() {
        for (subcommand, parallel) in [("serve", "-np"), ("tune", "--parallel")] {
            let cli = parse(&["infer", subcommand, parallel, "4", "--ubatch-size", "32"]);
            assert_eq!(cli.model.parallel, 4);
            assert_eq!(cli.model.chunk, 32);
            assert!(cli.model.validate_command(&cli.command).is_ok());
        }
        for args in [
            vec!["infer", "serve", "--parallel", "0"],
            vec!["infer", "serve", "-np", "4", "-ub", "2"],
            vec!["infer", "tune", "-np", "4", "-ub", "257"],
            vec![
                "infer",
                "serve",
                "--parallel",
                "2",
                "--prefill-ubatches",
                "2",
            ],
            vec![
                "infer",
                "serve",
                "--parallel",
                "2",
                "--spec-type",
                "draft-mtp",
                "--spec-draft-n-max",
                "0",
            ],
            vec!["infer", "run", "--parallel", "2"],
            vec!["infer", "tune", "--vision", "--parallel", "2"],
        ] {
            let cli = parse(&args);
            assert!(
                cli.model.validate_command(&cli.command).is_err(),
                "{args:?}"
            );
        }
    }

    #[test]
    fn checkpoint_environment_and_mode_defaults() -> Result<()> {
        // Clap reads the process environment when building its command. Isolate
        // the cases so other parallel CLI tests keep their own defaults.
        const CASE: &str = "RKNPU_TEST_CHECKPOINT_ENV";
        const ENV: &str = "LLAMA_ARG_CTX_CHECKPOINTS";
        if let Some(case) = std::env::var_os(CASE) {
            let expected = case.to_str().unwrap().parse::<usize>().ok();
            for (parallel, default) in [("1", 32), ("2", 8)] {
                let cli = parse(&["infer", "-m", "dummy", "serve", "-np", parallel]);
                assert_eq!(
                    cli.model.options()?.checkpoints.capacity,
                    expected.unwrap_or(default)
                );
                let cli = parse(&[
                    "infer", "-m", "dummy", "serve", "-np", parallel, "-ctxcp", "2",
                ]);
                assert_eq!(cli.model.options()?.checkpoints.capacity, 2);
            }
            return Ok(());
        }
        for (value, expected) in [
            (None, "default"),
            (Some("5"), "5"),
            (Some("0"), "0"),
            (Some("-1"), "0"),
        ] {
            let mut cmd = std::process::Command::new(std::env::current_exe()?);
            cmd.args([
                "--exact",
                "cli::tests::checkpoint_environment_and_mode_defaults",
            ])
            .env_remove(ENV)
            .env(CASE, expected);
            if let Some(value) = value {
                cmd.env(ENV, value);
            }
            assert!(cmd.status()?.success());
        }
        assert!(
            Cli::try_parse_from([
                "infer",
                "serve",
                "--parallel",
                "2",
                "--prefix-cache-mib",
                "1"
            ])
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn paged_batch_options_share_serve_and_tune_defaults() -> Result<()> {
        for command in ["serve", "tune"] {
            let cli = parse(&["infer", "-m", "test", command, "-np", "3", "-c", "513"]);
            cli.model.validate_command(&cli.command)?;
            let options = cli.model.options()?;
            let config = cli.model.batch_config(&options)?.unwrap();
            assert_eq!(options.attention_tile, 128);
            assert_eq!(config.kv_pool_tokens, 1664);
            assert_eq!(config.ssm_checkpoints, 8);
            let cli = parse(&[
                "infer",
                "-m",
                "test",
                command,
                "-np",
                "2",
                "--kv-pool-tokens",
                "256",
                "--attention-tile",
                "256",
                "--ctx-checkpoints",
                "0",
            ]);
            let cfg = cli.model.batch_config(&cli.model.options()?)?.unwrap();
            assert_eq!((cfg.kv_pool_tokens, cfg.ssm_checkpoints), (256, 0));
        }
        for extra in [
            vec!["--kv-pool-tokens", "0"],
            vec!["--attention-tile", "128"],
            vec!["-np", "2", "-c", "0"],
            vec!["-np", "2", "--kv-pool-tokens", "0"],
            vec!["-np", "2", "--kv-pool-tokens", "129"],
            vec!["-np", "2", "--kv-pool-tokens", "2147483648"],
            vec!["-np", "2", "--attention-tile", "1024"],
        ] {
            let mut args = vec!["infer", "-m", "test", "serve"];
            args.extend(extra);
            let cli = parse(&args);
            let result = cli
                .model
                .validate_command(&cli.command)
                .and_then(|_| cli.model.batch_config(&cli.model.options()?));
            assert!(result.is_err(), "{args:?}");
        }
        Ok(())
    }

    #[test]
    fn vision_tuning_accepts_images_and_keeps_text_batches_separate() {
        let cli = parse(&[
            "infer", "-m", "model", "tune", "--vision", "--image", "a.jpg", "--image", "b.png",
        ]);
        match cli.command {
            Command::Tune {
                vision,
                images,
                batches,
                ..
            } => {
                assert!(vision);
                assert_eq!(images, vec![PathBuf::from("a.jpg"), PathBuf::from("b.png")]);
                assert!(batches.is_empty());
            }
            _ => panic!("expected tune command"),
        }
        assert!(Cli::try_parse_from(["infer", "tune", "--image", "a.jpg"]).is_err());
        assert!(Cli::try_parse_from(["infer", "tune", "--vision", "--batches", "128"]).is_err());
    }

    #[test]
    fn llama_resource_options_work_for_every_command() {
        for command in [
            vec!["inspect"],
            vec!["bench"],
            vec![
                "run",
                "-p",
                "hello",
                "--n-predict",
                "32",
                "--temp",
                "0",
                "-cnv",
            ],
            vec!["run", "-f", "prompt.txt"],
            vec!["chat", "-n", "32", "-sys", "Be concise.", "-s", "42"],
            vec!["serve"],
            vec![
                "eval",
                "--tokens-file",
                "ids.json",
                "--dump-logits",
                "logits.f32",
            ],
            vec!["ppl", "--tokens-file", "ids.json", "--report", "ppl.json"],
            vec!["tokenize", "-p", "hello"],
        ] {
            let mut args = vec![
                "infer", "-m", "model", "-c", "1024", "-ub", "32", "-t", "2", "-C", "0x30",
            ];
            args.extend(command);
            let cli = parse(&args);
            assert_eq!(
                (
                    cli.model.context,
                    cli.model.chunk,
                    cli.model.threads,
                    cli.model.cpu_mask
                ),
                (1024, 32, 2, 0x30)
            );
        }
    }

    #[test]
    fn llama_bench_cases_distinguish_pp_tg_and_pg() {
        let cli = parse(&[
            "infer", "bench", "-p", "512,1024", "-n", "128", "-d", "0,512",
        ]);
        let Command::Bench(args) = cli.command else {
            panic!("expected bench")
        };
        assert_eq!(
            args.cases().unwrap(),
            vec![
                crate::bench::Case::new(512, 0, 0),
                crate::bench::Case::new(1024, 0, 0),
                crate::bench::Case::new(0, 128, 0),
                crate::bench::Case::new(512, 0, 512),
                crate::bench::Case::new(1024, 0, 512),
                crate::bench::Case::new(0, 128, 512),
            ]
        );
        let cli = parse(&[
            "infer", "bench", "-c", "0", "-p", "0", "-n", "0", "-pg", "512,128", "-pg", "1024,32",
        ]);
        let Command::Bench(args) = cli.command else {
            panic!("expected bench")
        };
        let cases = args.cases().unwrap();
        assert_eq!(
            cases,
            vec![
                crate::bench::Case::new(512, 128, 0),
                crate::bench::Case::new(1024, 32, 0)
            ]
        );
        assert_eq!(cases[0].capacity().unwrap(), 640);
        assert_eq!(cases[1].capacity().unwrap(), 1056);
        let cli = parse(&["infer", "bench", "--suite", "contexts"]);
        let Command::Bench(args) = cli.command else {
            panic!("expected bench")
        };
        assert_eq!(args.cases().unwrap().len(), 6);
        assert!(
            Cli::try_parse_from(llama_args(["infer", "bench", "-pg", "512"].map(Into::into)))
                .is_err()
        );
        let cli = parse(&["infer", "tokenize", "--", "-pg"]);
        let Command::Tokenize { input, .. } = cli.command else {
            panic!("expected tokenize")
        };
        assert_eq!(input.as_deref(), Some("-pg"));
    }
}
