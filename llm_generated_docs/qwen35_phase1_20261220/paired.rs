use anyhow::Result;
use open_rknpu2_lm_infer::{
    engine::Prompt,
    model::{self, ModelOptions},
    text::TextCodec,
    validation::BoardLock,
};
use serde_json::json;
use std::{io::Write, path::PathBuf, time::Instant};
fn main() -> Result<()> {
    let _lock = BoardLock::acquire()?;
    let a: Vec<_> = std::env::args().collect();
    let path = PathBuf::from(&a[1]);
    let label = &a[2];
    let prefill_ubatches = a[3].parse()?;
    let pp: usize = a[4].parse()?;
    let tg: usize = a[5].parse()?;
    let reps: usize = a[6].parse()?;
    let text = std::fs::read_to_string("wiki")?;
    let tokens = TextCodec::load(&path)?.encode(&Prompt::Text(text))?;
    let t = &tokens[..pp + tg];
    let options = ModelOptions {
        path,
        context: 1024,
        chunk: 128,
        prefill_ubatches,
        threads: 4,
        npu_mask: 7,
        cpu_mask: 0xf0,
        tune: false,
        tune_search: false,
        compress_w8a8: false,
        tune_cache: PathBuf::new(),
        attention_tile: 512,
        vision_dtype: Default::default(),
        checkpoints: Default::default(),
        speculation: Default::default(),
        experts: Default::default(),
    };
    let mut model = model::load(options)?;
    model.reserve(t.len())?;
    let mut report = json!({"model":a[1],"ubatches":prefill_ubatches,"prompt":pp,"generate":tg,"tokens":t,"samples":[]});
    for rep in 0..=reps {
        model.reset()?;
        model.prepare(pp)?;
        let start = Instant::now();
        model.prefill(&t[..pp])?;
        let p = start.elapsed().as_secs_f64();
        let pre = model.stats();
        let mut decode = 0.;
        let mut outputs = Vec::new();
        for &id in &t[pp..] {
            let start = Instant::now();
            let logits = model.forward(&[id])?;
            decode += start.elapsed().as_secs_f64();
            if rep == 0 {
                outputs.extend_from_slice(logits);
            }
        }
        if rep == 0 {
            anyhow::ensure!(outputs.iter().all(|x| x.is_finite()));
            let mut file = std::io::BufWriter::new(std::fs::File::create(format!("{label}.f32"))?);
            for x in outputs {
                file.write_all(&x.to_le_bytes())?;
            }
            file.flush()?;
        }
        eprintln!(
            "rep {rep} pp {:.3} tg {:.3}",
            pp as f64 / p,
            tg as f64 / decode
        );
        report["samples"].as_array_mut().unwrap().push(json!({"rep":rep,"pp":pp as f64/p,"tg":tg as f64/decode,"prefill":pre,"decode":model.stats()}));
        std::fs::write(format!("{label}.json"), serde_json::to_vec(&report)?)?;
    }
    Ok(())
}
