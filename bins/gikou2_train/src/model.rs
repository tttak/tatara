use crate::Result;
use crate::features::{KP, PP, PSQ, TEMPO, WORDS};
use std::{
    fs::File,
    io::{BufReader, BufWriter, Read, Write},
    path::Path,
};

const PHASE: i64 = 65536;
const FV: i64 = 65536;
const STATE: &[u8; 8] = b"TGK2SG01";
pub const LOGIT_SCALE: f64 = (FV * 600) as f64;

fn words<R: Read, T>(r: &mut R, parse: impl Fn([u8; 4]) -> T) -> Result<Vec<T>> {
    let mut result = Vec::with_capacity(WORDS);
    let mut buf = vec![0u8; 65536];
    while result.len() < WORDS {
        let bytes = ((WORDS - result.len()) * 4).min(buf.len());
        r.read_exact(&mut buf[..bytes])?;
        result.extend(
            buf[..bytes]
                .chunks_exact(4)
                .map(|s| parse(s.try_into().unwrap())),
        );
    }
    Ok(result)
}

pub struct Model {
    pub base: Vec<i32>,
    pub delta: Vec<f32>,
}
impl Model {
    pub fn load(path: &Path, checkpoint: bool, zero: bool) -> Result<Self> {
        let file = File::open(path)?;
        let bytes = if checkpoint { 8 + WORDS * 8 } else { WORDS * 4 };
        if file.metadata()?.len() != bytes as u64 {
            return Err("incorrect Gikou v2.0.2 file size".into());
        }
        let mut r = BufReader::new(file);
        if checkpoint {
            let mut magic = [0; 8];
            r.read_exact(&mut magic)?;
            if &magic != STATE {
                return Err("incorrect checkpoint header".into());
            }
        }
        let mut base = words(&mut r, i32::from_le_bytes)?;
        for hi in 0..PSQ {
            for lo in 0..hi {
                let a = 4 * (PP + hi * PSQ + lo);
                let b = 4 * (PP + lo * PSQ + hi);
                if base[a..a + 4] != base[b..b + 4] {
                    return Err(
                        "asymmetric PP is incompatible with incremental Gikou evaluation".into(),
                    );
                }
            }
        }
        if zero {
            for (i, v) in base.iter_mut().enumerate().skip(KP * 4) {
                if i >= PP * 4 || i % 4 != 3 {
                    *v = 0;
                }
            }
        }
        let delta = if checkpoint {
            words(&mut r, f32::from_le_bytes)?
        } else {
            Vec::new()
        };
        if delta.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite checkpoint".into());
        }
        Ok(Self { base, delta })
    }
    pub fn save(&self, path: &Path, checkpoint: bool) -> Result<()> {
        if checkpoint && self.delta.len() != WORDS {
            return Err("missing training state".into());
        }
        let file = File::create_new(path)?;
        let write = || -> Result<()> {
            let mut w = BufWriter::with_capacity(1 << 20, file);
            if checkpoint {
                w.write_all(STATE)?;
                for x in &self.base {
                    w.write_all(&x.to_le_bytes())?;
                }
                for x in &self.delta {
                    w.write_all(&x.to_le_bytes())?;
                }
            } else {
                for (i, &base) in self.base.iter().enumerate() {
                    let row = i / 4;
                    let idx = if (PP..PP + PSQ * PSQ).contains(&row) {
                        let a = (row - PP) / PSQ;
                        let b = (row - PP) % PSQ;
                        (PP + a.max(b) * PSQ + a.min(b)) * 4 + i % 4
                    } else {
                        i
                    };
                    let delta = self.delta.get(idx).copied().unwrap_or(0.0);
                    let val = base as f64 + (f64::from(delta) * LOGIT_SCALE).round();
                    if !(i32::MIN as f64..=i32::MAX as f64).contains(&val) {
                        return Err("packed parameter overflow".into());
                    }
                    w.write_all(&(val as i32).to_le_bytes())?;
                }
            }
            w.flush()?;
            Ok(())
        };
        let result = write();
        if result.is_err() {
            std::fs::remove_file(path)?;
        }
        result
    }
}

/// Reproduce the signed integer lane sums, fixed phase, and truncation points.
pub fn evaluate(base: &[i32], terms: &[i32], stm: i32) -> (i32, f32) {
    let mut kp = [0i32; 4];
    let mut other = [0i32; 4];
    for &term in terms {
        let id = term.unsigned_abs() as usize - 1;
        if id == TEMPO {
            continue;
        }
        let is_kp = id < PP;
        let accum = if is_kp { &mut kp } else { &mut other };
        for lane in 0..4 {
            let flip = term < 0 && (if is_kp { lane < 3 } else { lane % 2 == 0 });
            let v = base[4 * id + lane];
            accum[lane] = if flip {
                accum[lane].wrapping_sub(v)
            } else {
                accum[lane].wrapping_add(v)
            };
        }
    }
    let phase = phase_fixed(kp[3]);
    let (i, t) = if phase < PHASE / 2 {
        (0, 2 * phase)
    } else {
        (1, 2 * phase - PHASE)
    };
    let interp = |a: i32, b: i32| (PHASE - t) * i64::from(a) + t * i64::from(b);
    let mut sum = interp(kp[i], kp[i + 1]);
    let tempo = &base[TEMPO * 4..];
    sum += i64::from(stm) * (interp(tempo[i], tempo[i + 1]) / 2);
    sum += (PHASE - phase) * i64::from(other[0].wrapping_add(stm * (other[1] / 10)));
    sum += phase * i64::from(other[2].wrapping_add(stm * (other[3] / 10)));
    (
        (sum / (FV * PHASE)) as i32 * stm,
        phase as f32 / PHASE as f32,
    )
}

pub fn phase_fixed(weight: i32) -> i64 {
    (PHASE as f64 / (1.0 + (-f64::from(weight) / PHASE as f64).exp())) as i64
}
