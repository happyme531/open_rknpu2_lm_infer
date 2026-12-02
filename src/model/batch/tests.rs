use super::*;
use crate::{cli::Cli, validation::BoardLock};
use clap::Parser;

fn input(tokens: &[u32], enabled: bool) -> AdmissionInput {
    AdmissionInput::new(&PreparedInput::text(tokens.to_vec()), 128, enabled)
}

#[test]
fn admission_hashes_only_complete_pages_and_skips_disabled_inputs() {
    let calls = std::cell::Cell::new(0);
    let row = |i| {
        calls.set(calls.get() + 1);
        RowIdentity {
            token: 7,
            position: [i; 3],
            image: None,
        }
    };
    let cold = AdmissionInput::from_rows(257, 128, false, row);
    assert_eq!(cold.token_count(), 257);
    assert_eq!(calls.get(), 0);
    let enabled = AdmissionInput::from_rows(257, 128, true, row);
    assert_eq!(enabled.hashes.unwrap().len(), 2);
    assert_eq!(calls.get(), 256);
}

fn ready(model: &mut dyn BatchModel) -> SeqId {
    model.admit(&input(&[1], false)).unwrap().unwrap().seq
}

fn positions(start: usize, len: usize) -> Vec<[usize; 3]> {
    (start..start + len).map(|pos| [pos; 3]).collect()
}

fn step(
    model: &mut dyn BatchModel,
    spans: &[(SeqId, usize, &[u32], bool)],
) -> Result<Vec<(SeqId, Vec<f32>)>> {
    let rope: Vec<_> = spans
        .iter()
        .map(|(_, start, tokens, _)| positions(*start, tokens.len()))
        .collect();
    let spans: Vec<_> = spans
        .iter()
        .zip(&rope)
        .map(|(&(seq, start, tokens, logits), positions)| Span {
            seq,
            start,
            tokens,
            positions,
            logits,
            embeddings: &[],
        })
        .collect();
    let out = model
        .execute_step(&spans)
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    Ok(out
        .logits_rows()
        .map(|(seq, values)| (seq, values.to_vec()))
        .collect())
}

fn exact(a: &[f32], b: &[f32], label: &str) -> Result<()> {
    ensure!(a.len() == b.len(), "{label}: different logits shapes");
    if let Some((i, (a, b))) = a
        .iter()
        .zip(b)
        .enumerate()
        .find(|(_, (a, b))| a.to_bits() != b.to_bits())
    {
        anyhow::bail!("{label}: logit {i}: {a} != {b}");
    }
    Ok(())
}

fn compare(reference: &[f32], actual: &[f32]) -> (f32, f64, bool) {
    let max_index = |values: &[f32]| {
        values
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0
    };
    let reference_top = max_index(reference);
    let actual_top = max_index(actual);
    let log_z = |values: &[f32], peak: usize| {
        let max = f64::from(values[peak]);
        max + values
            .iter()
            .map(|&v| (f64::from(v) - max).exp())
            .sum::<f64>()
            .ln()
    };
    let (a, b) = (log_z(reference, reference_top), log_z(actual, actual_top));
    let mut kl = 0.;
    let mut max_abs: f32 = 0.;
    for (&x, &y) in reference.iter().zip(actual) {
        max_abs = max_abs.max((x - y).abs());
        let log_p = f64::from(x) - a;
        kl += log_p.exp() * (log_p - (f64::from(y) - b));
    }
    (max_abs, kl.max(0.), reference_top == actual_top)
}

#[test]
#[ignore = "requires RK3588 and RKNPU_BATCH_MODEL"]
fn pooled_prefix_logits_match_identical_cold_steps() -> Result<()> {
    let _lock = BoardLock::acquire()?;
    let model_dir = std::env::var("RKNPU_BATCH_MODEL")?;
    let options = Cli::try_parse_from([
        "infer",
        "-m",
        &model_dir,
        "--ctx-size",
        "512",
        "--parallel",
        "2",
        "--ubatch-size",
        "128",
        "--attention-tile",
        "128",
        "--no-tune",
        "serve",
    ])?
    .model
    .options()?;
    let config = BatchConfig {
        slots: 2,
        max_rows: 128,
        kv_pool_tokens: 1024,
        ssm_checkpoints: 8,
    };
    let cpu = std::env::var("RKNPU_BATCH_CPU_GDN").as_deref() == Ok("1");
    let mut model: Box<dyn BatchModel> = if cpu {
        #[cfg(feature = "model-qwen35")]
        {
            let mut options = options;
            npu::configure_cpu(&mut options)?;
            let root = super::super::read_config(&options.path)?;
            let mut model = crate::model::qwen35::Qwen35::load_batch(options, config, root)?;
            model.use_cpu_gdn_for_test();
            Box::new(model)
        }
        #[cfg(not(feature = "model-qwen35"))]
        anyhow::bail!("CPU GDN comparison requires model-qwen35");
    } else {
        super::load(options, config)?
    };
    // Capture two full pages. The final prompt row still produces logits.
    let prefix: Vec<u32> = (1000..1256).collect();
    let source = model.admit(&input(&prefix, true))?.unwrap();
    assert_eq!(source.cached_tokens, 0);
    for (i, page) in prefix.chunks(128).enumerate() {
        step(model.as_mut(), &[(source.seq, i * 128, page, i == 1)])?;
    }
    model.release(source.seq)?;
    let repeated = model.preview_admit(&input(&prefix, true));
    assert!(repeated.hit_pages <= 1);
    let suffixes = [[720, 721, 722], [101, 102, 103]];
    let mut cold = vec![];
    for suffix in &suffixes {
        let full = [prefix.as_slice(), suffix].concat();
        let seq = model.admit(&input(&full, false))?.unwrap().seq;
        for (i, page) in prefix.chunks(128).enumerate() {
            step(model.as_mut(), &[(seq, i * 128, page, false)])?;
        }
        cold.push(
            step(model.as_mut(), &[(seq, prefix.len(), suffix, true)])?
                .pop()
                .unwrap()
                .1,
        );
        model.release(seq)?;
    }
    let mut hot_ids = vec![];
    for suffix in &suffixes {
        let full = [prefix.as_slice(), suffix].concat();
        let admitted = model.admit(&input(&full, true))?.unwrap();
        assert_eq!(admitted.cached_tokens, prefix.len());
        hot_ids.push(admitted.seq);
    }
    for ((seq, suffix), reference) in hot_ids.into_iter().zip(&suffixes).zip(&cold) {
        let hot = step(model.as_mut(), &[(seq, prefix.len(), suffix, true)])?
            .pop()
            .unwrap()
            .1;
        exact(reference, &hot, "full-vocabulary restored suffix")?;
        model.release(seq)?;
    }
    if model.stats().get("gdn_workspace").is_some() {
        // A computes a long prefix with TF32-size chunks; B discovers a
        // branch one page earlier and computes that same page in CPU chunks.
        let common: Vec<u32> = (2000..2128).collect();
        let a = [common.as_slice(), &[71; 128]].concat();
        let source = model.admit(&input(&a, true))?.unwrap();
        for (i, chunk) in a.chunks(128).enumerate() {
            step(model.as_mut(), &[(source.seq, i * 128, chunk, false)])?;
        }
        model.release(source.seq)?;
        let suffix = [63, 61, 57];
        let branch = [common.as_slice(), &suffix].concat();
        let b = model.admit(&input(&branch, true))?.unwrap();
        assert_eq!(b.cached_tokens, 0);
        for (i, chunk) in common.chunks(4).enumerate() {
            step(model.as_mut(), &[(b.seq, i * 4, chunk, false)])?;
        }
        let live = step(model.as_mut(), &[(b.seq, 128, &suffix, true)])?;
        model.release(b.seq)?;
        let restored = model.admit(&input(&branch, true))?.unwrap();
        assert_eq!(restored.cached_tokens, 128);
        let hot = step(model.as_mut(), &[(restored.seq, 128, &suffix, true)])?;
        exact(
            &live[0].1,
            &hot[0].1,
            "duplicate page with different GDN execution trajectory",
        )?;
        model.release(restored.seq)?;
    }
    let stats = model.stats();
    assert_eq!(stats["batch_prefix"]["active_blocks"], 0);
    if let Some(gdn) = stats.get("gdn_workspace") {
        let npu_calls = gdn["gdn_npu_calls"].as_u64().unwrap_or(0);
        if cpu {
            assert_eq!(npu_calls, 0);
            assert!(gdn["gdn_cpu_calls"].as_u64().unwrap_or(0) > 0);
        } else {
            assert_eq!(gdn["gdn_npu_precision"], "tf32");
            assert!(npu_calls > 0);
        }
        println!(
            "GDN backend {}: NPU calls {npu_calls}, CPU calls {}",
            gdn["gdn_backend"], gdn["gdn_cpu_calls"]
        );
    }
    println!(
        "{}: both restored branches match all {} logits, prefix stats {}",
        model.info().architecture,
        cold[0].len(),
        stats["batch_prefix"]
    );
    Ok(())
}

#[test]
#[ignore = "requires RK3588 and RKNPU_BATCH_MODEL"]
fn slot_batch_logits_against_independent_sequences() -> Result<()> {
    let _lock = BoardLock::acquire()?;
    let model_dir = std::env::var("RKNPU_BATCH_MODEL")?;
    let cli = Cli::try_parse_from([
        "infer",
        "-m",
        &model_dir,
        "--ctx-size",
        "512",
        "--ubatch-size",
        "128",
        "--no-tune",
        "run",
    ])?;
    let options = cli.model.options()?;
    let history = [31, 63, 95, 127];
    let prompts: Vec<Vec<u32>> = history
        .iter()
        .enumerate()
        .map(|(slot, &len)| (1000 + slot as u32 * 521..).take(len).collect())
        .collect();
    let teacher: Vec<[u32; 3]> = (0..4)
        .map(|slot| [32 + slot, 70 + slot, 117 + slot])
        .collect();
    let mixed_tail: Vec<u32> = (3100..3123).collect();
    let short_prompt = [4099, 4100, 4101];
    let mut expected_decode = Vec::new();
    let mut expected_mixed = Vec::new();
    let mut expected_reuse = Vec::new();
    let expected_short = {
        let mut serial_options = options.clone();
        if std::env::var("RKNPU_BATCH_SERIAL_UBATCHES").as_deref() == Ok("2") {
            // The fixture fits in one ubatch. Two-lane loading uses smaller IOVA domains.
            serial_options.prefill_ubatches = 2;
        }
        let mut serial = crate::model::load(serial_options)?;
        for (prompt, decode) in prompts.iter().zip(&teacher) {
            serial.reset()?;
            serial.reserve(512)?;
            serial.prepare(prompt.len())?;
            serial.prefill(prompt)?;
            let mut logits = Vec::new();
            for token in &decode[..2] {
                logits.push(serial.forward(&[*token])?.to_vec());
            }
            expected_decode.push(logits);
            expected_mixed.push(serial.forward(&decode[2..])?.to_vec());
            expected_reuse.push(serial.forward(&mixed_tail)?.to_vec());
        }
        serial.reset()?;
        serial.reserve(512)?;
        serial.prepare(short_prompt.len())?;
        serial.forward(&short_prompt)?.to_vec()
    };
    for width in [2, 4] {
        let mut model = super::load(
            options.clone(),
            BatchConfig {
                slots: width,
                max_rows: 128,
                kv_pool_tokens: 512 * width,
                ssm_checkpoints: 0,
            },
        )?;
        let initialized = model.stats();
        let workspaces = &initialized["workspace_payload_bytes"];
        let ids: Vec<_> = (0..width).map(|_| ready(model.as_mut())).collect();
        for (&seq, prompt) in ids.iter().zip(&prompts) {
            assert!(step(model.as_mut(), &[(seq, 0, prompt, false)])?.is_empty());
        }
        for tick in 0..2 {
            let inputs: Vec<_> = (0..width)
                .rev()
                .map(|slot| {
                    (
                        ids[slot],
                        history[slot] + tick,
                        &teacher[slot][tick..tick + 1],
                        true,
                    )
                })
                .collect();
            let logits = step(model.as_mut(), &inputs)?;
            assert_eq!(logits.len(), width);
            for (id, values) in &logits {
                let slot = usize::from(id.slot);
                exact(
                    &expected_decode[slot][tick],
                    values,
                    &format!("B={width} slot={slot} tick={tick}"),
                )?;
            }
        }
        eprintln!("B={width}: both decode steps bit-exact across all logit rows");
        let last = width - 1;
        let mut expected_prefill = None;
        for cycle in 0..3 {
            let dead = if cycle == 0 {
                ids[last]
            } else {
                expected_prefill.unwrap()
            };
            model.release(dead)?;
            let new = ready(model.as_mut());
            assert_eq!(new.slot, dead.slot);
            assert_ne!(new.generation, dead.generation);
            assert!(step(model.as_mut(), &[(new, 0, &prompts[last], false)])?.is_empty());
            for tick in 0..3 {
                let values = step(
                    model.as_mut(),
                    &[(
                        new,
                        history[last] + tick,
                        &teacher[last][tick..tick + 1],
                        true,
                    )],
                )?;
                let expected = if tick < 2 {
                    &expected_decode[last][tick]
                } else {
                    &expected_mixed[last]
                };
                exact(expected, &values[0].1, "slot reused after reset")?;
            }
            expected_prefill = Some(new);
        }
        let last_seq = expected_prefill.unwrap();
        let mut inputs: Vec<_> = (0..last)
            .map(|slot| (ids[slot], history[slot] + 2, &teacher[slot][2..], true))
            .collect();
        inputs.push((last_seq, history[last] + 3, mixed_tail.as_slice(), true));
        let actual = step(model.as_mut(), &inputs)?;
        assert_eq!(actual.len(), width);
        let mut max_abs: f32 = 0.;
        let mut max_kl: f64 = 0.;
        let mut top1 = 0;
        for (id, values) in &actual {
            let slot = usize::from(id.slot);
            let expected = if *id == last_seq {
                &expected_reuse[slot]
            } else {
                &expected_mixed[slot]
            };
            let (abs, kl, same) = compare(expected, values);
            max_abs = max_abs.max(abs);
            max_kl = max_kl.max(kl);
            top1 += usize::from(same);
        }
        eprintln!(
            "B={width}: mixed M={} max_abs={max_abs:.8} KL_max={max_kl:.8} top1={top1}/{width}",
            last + mixed_tail.len()
        );
        ensure!(
            max_abs == 0. && max_kl == 0. && top1 == width,
            "mixed logits differ from independent sequences (max_abs={max_abs}, KL={max_kl}, top1={top1}/{width})"
        );
        model.release(last_seq)?;
        let reused = ready(model.as_mut());
        assert_eq!(last_seq.slot, reused.slot);
        assert_ne!(last_seq.generation, reused.generation);
        let short = step(model.as_mut(), &[(reused, 0, &short_prompt, true)])?;
        assert_eq!(short.len(), 1);
        exact(
            &expected_short,
            &short[0].1,
            "short prompt in recycled slot",
        )?;
        model.release(reused)?;
        for &seq in &ids[..last] {
            model.release(seq)?;
        }
        let final_stats = model.stats();
        assert_eq!(final_stats["batch_prefix"]["active_blocks"], 0);
        assert_eq!(&final_stats["workspace_payload_bytes"], workspaces);
    }
    Ok(())
}
