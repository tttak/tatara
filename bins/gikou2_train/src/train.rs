use super::{Result, source};
use crate::features::{self, MAX_TERMS, PP, TEMPO, WORDS, extract};
use crate::model::{self, Model, evaluate};
use cuda_native_runtime::{Context, DeviceBuffer, GIKOU2_FATBIN};
use rayon::prelude::*;
use shogi_format::{Color, PackedSfenValue};
use std::{
    collections::HashSet,
    ffi::c_void,
    io::{Read, Seek, SeekFrom},
    path::PathBuf,
    time::Instant,
};
type Row = [f32; 4]; // base cp (STM), fixed phase, STM sign, target probability
#[derive(clap::Args)]
pub(super) struct Train {
    /// CPU feature extraction workers (1 to 6).
    #[arg(long, default_value_t = 1)]
    workers: usize,
    /// Skip base score evaluation when the template has zero scoring weights.
    #[arg(long)]
    phase_only: bool,
    #[arg(long)]
    input: PathBuf,
    #[arg(long, required_unless_present = "resume", conflicts_with = "resume")]
    init: Option<PathBuf>,
    #[arg(long)]
    resume: Option<PathBuf>,
    #[arg(long, requires = "init")]
    zero_values: bool,
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    save_checkpoint: Option<PathBuf>,
    #[arg(long)]
    positions: Option<u64>,
    #[arg(long, default_value_t = 0)]
    start_record: u64,
    #[arg(long, requires = "positions")]
    cycle: bool,
    #[arg(long, requires = "positions")]
    exclude_psv: Option<PathBuf>,
    #[arg(long, default_value_t = 512)]
    batch_size: usize,
    #[arg(long, default_value_t = 0.001)]
    lr: f32,
    #[arg(long, default_value_t = 0)]
    device: i32,
}

fn gpu_arg<T>(v: &mut T) -> *mut c_void {
    std::ptr::from_mut(v).cast()
}

pub(super) fn train(args: Train) -> Result<()> {
    if !(1..=6).contains(&args.workers) {
        return Err("workers must be between 1 and 6".into());
    }
    let bs = args.batch_size;
    if !(1..=65536).contains(&bs) || !args.lr.is_finite() || args.lr <= 0. {
        return Err("invalid batch size or learning rate".into());
    }
    if args.output.exists()
        || args
            .save_checkpoint
            .as_ref()
            .is_some_and(|p| p.exists() || *p == args.output)
    {
        return Err("model and checkpoint need separate new paths".into());
    }
    let (mut reader, n) = source(&args.input)?;
    if args.start_record > n || (args.start_record == n && !args.cycle) {
        return Err("start-record outside PSV".into());
    }
    let target = args.positions.unwrap_or(n - args.start_record);
    if target == 0 || (!args.cycle && target > n - args.start_record) {
        return Err("invalid requested training range".into());
    }
    let mut cursor = args.start_record;
    reader.seek(SeekFrom::Start(cursor * 40))?;
    let mut excluded = HashSet::<[u8; 32]>::new();
    if let Some(path) = &args.exclude_psv {
        let (mut input, n) = source(path)?;
        let mut bytes = [0; 40];
        for _ in 0..n {
            input.read_exact(&mut bytes)?;
            excluded.insert(bytes[..32].try_into()?);
        }
    }
    let mut model = Model::load(
        args.resume.as_ref().or(args.init.as_ref()).unwrap(),
        args.resume.is_some(),
        args.zero_values,
    )?;
    model.delta.resize(WORDS, 0.);
    let ctx = Context::new(args.device)?;
    let stream = ctx.create_stream()?;
    let module = ctx.load_module(GIKOU2_FATBIN)?;
    let fw = module.function(c"gikou_forward")?;
    let update = module.function(c"gikou_update")?;
    let w = DeviceBuffer::from_slice(&ctx, &model.delta)?;
    let ids = DeviceBuffer::<i32>::zeroed(&ctx, bs * MAX_TERMS)?;
    let offsets = DeviceBuffer::<i32>::zeroed(&ctx, bs + 1)?;
    let meta = DeviceBuffer::<f32>::zeroed(&ctx, bs * 4)?;
    let grad = DeviceBuffer::<f32>::zeroed(&ctx, bs)?;
    let loss = DeviceBuffer::<f32>::zeroed(&ctx, bs)?;
    let mut host_ids = vec![0; bs * MAX_TERMS];
    let mut host_offsets = vec![0; bs + 1];
    let mut rows = vec![[0.; 4]; bs];
    let mut losses = vec![0.; bs];
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(args.workers)
        .build()?;
    let mut records = vec![PackedSfenValue::default(); bs];
    let mut row_terms: Vec<Vec<i32>> = (0..bs).map(|_| Vec::with_capacity(MAX_TERMS)).collect();
    let mut phases = Vec::new();
    if args.phase_only {
        for (row, values) in model.base.chunks_exact(4).enumerate().skip(features::KP) {
            if row < PP {
                if values[..3] != [0, 0, 0] {
                    return Err("nonzero KP baseline".into());
                }
            } else if values != [0, 0, 0, 0] {
                return Err("nonzero baseline".into());
            }
        }
        phases.extend(model.base.chunks_exact(4).take(PP).map(|r| r[3]));
    }
    let mut read_s = 0.0;
    let mut prep_s = 0.0;
    let mut gpu_s = 0.0;
    let (mut seen, mut skipped, mut loss_sum) = (0u64, 0u64, 0f64);
    let clock = Instant::now();
    let mut last = clock;

    eprintln!("GPU {} / {} presentations", ctx.device_name()?, target);
    while seen < target {
        let count = (target - seen).min(bs as u64) as usize;
        let timing = Instant::now();
        let mut used = 0;
        for record in &mut records[..count] {
            let mut tries = 0;
            loop {
                if cursor == n {
                    if !args.cycle {
                        return Err("PSV exhausted after exclusions".into());
                    }
                    reader.rewind()?;
                    cursor = 0;
                }
                let bytes = record.as_bytes_mut();
                reader.read_exact(bytes)?;
                cursor += 1;
                if excluded.is_empty() || !excluded.contains(<&[u8; 32]>::try_from(&bytes[..32])?) {
                    break;
                }
                tries += 1;
                skipped += 1;
                if tries >= n {
                    return Err("all records excluded".into());
                }
            }
        }
        read_s += timing.elapsed().as_secs_f64();
        let timing = Instant::now();
        let prepare = |((record, terms), row): ((&PackedSfenValue, &mut Vec<i32>), &mut Row)| -> std::result::Result<(), String> {
            let pos = record.decode();
            extract(&pos,terms)?;
            let stm = if pos.side_to_move == Color::Black { 1 } else { -1 };
            let (cp, phase) = if phases.is_empty() {
                evaluate(&model.base, terms, stm)
            } else {
                let mut sum = 0i32;
                for &t in terms.iter() {
                    let id = t.unsigned_abs() as usize - 1;
                    if id < PP { sum = sum.wrapping_add(phases[id]); }
                }
                (0, model::phase_fixed(sum) as f32 / 65536.)
            };
            *row=[cp as f32,phase,stm as f32,1./(1.+(-f32::from(pos.score)/600.).exp())];
            Ok(())
        };
        if args.workers == 1 {
            records[..count]
                .iter()
                .zip(&mut row_terms[..count])
                .zip(&mut rows[..count])
                .try_for_each(prepare)?;
        } else {
            pool.install(|| {
                records[..count]
                    .par_iter()
                    .zip(&mut row_terms[..count])
                    .zip(&mut rows[..count])
                    .with_min_len(16)
                    .try_for_each(prepare)
            })?;
        }
        for (i, terms) in row_terms[..count].iter().enumerate() {
            host_ids[used..used + terms.len()].copy_from_slice(terms);
            used += terms.len();
            host_offsets[i + 1] = used as i32;
        }
        prep_s += timing.elapsed().as_secs_f64();
        let timing = Instant::now();
        ids.copy_from(&host_ids)?;
        offsets.copy_from(&host_offsets)?;
        meta.copy_from(rows.as_flattened())?;
        let (mut a, mut b, mut m, mut weights, mut g, mut l) = (
            ids.device_ptr(),
            offsets.device_ptr(),
            meta.device_ptr(),
            w.device_ptr(),
            grad.device_ptr(),
            loss.device_ptr(),
        );
        let (mut pp, mut tempo, mut lr) = (PP as i32, TEMPO as i32, args.lr);
        // SAFETY: one block per valid row, 64 threads. Offsets delimit initialized
        // terms; allocated buffers outlive both ordered kernels on this stream.
        unsafe {
            fw.launch(
                &stream,
                (count as u32, 1, 1),
                (64, 1, 1),
                0,
                &mut [
                    gpu_arg(&mut a),
                    gpu_arg(&mut b),
                    gpu_arg(&mut m),
                    gpu_arg(&mut weights),
                    gpu_arg(&mut g),
                    gpu_arg(&mut l),
                    gpu_arg(&mut pp),
                    gpu_arg(&mut tempo),
                ],
            )?;
            update.launch(
                &stream,
                (count as u32, 1, 1),
                (64, 1, 1),
                0,
                &mut [
                    gpu_arg(&mut a),
                    gpu_arg(&mut b),
                    gpu_arg(&mut m),
                    gpu_arg(&mut weights),
                    gpu_arg(&mut g),
                    gpu_arg(&mut lr),
                    gpu_arg(&mut pp),
                    gpu_arg(&mut tempo),
                ],
            )?;
        }
        stream.synchronize()?;
        loss.copy_to(&mut losses)?;
        loss_sum += losses[..count].iter().map(|&x| f64::from(x)).sum::<f64>();
        gpu_s += timing.elapsed().as_secs_f64();
        seen += count as u64;
        if last.elapsed().as_secs() >= 30 || seen == target {
            eprintln!(
                "seen={seen} skipped={skipped} next_record={cursor} elapsed_s={:.2} mean_training_mse={:.9}",
                clock.elapsed().as_secs_f64(),
                loss_sum / seen as f64
            );
            last = Instant::now();
        }
    }
    eprintln!("timing read={read_s:.5} prepare={prep_s:.5} gpu_and_transfer={gpu_s:.5}");
    w.copy_to(&mut model.delta)?;
    if model.delta.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite trained weight".into());
    }
    if let Some(path) = args.save_checkpoint {
        model.save(&path, true)?;
    }
    model.save(&args.output, false)
}
