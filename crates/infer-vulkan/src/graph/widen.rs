//! Weights in formats without kernels. They lie on the card in a larger format that has them and holds the same numbers,
//! save for a rounded scale in some.

use half::f16;
use infer_core::graph::Weight;
use infer_core::quant::{dequantize_row, GgmlType};
use std::fs::File;

/// Every format repeats after this many weights.
const UNIT: usize = 256;

/// The format in which weights of type `ty` lie on the card.
pub fn stored(ty: GgmlType) -> GgmlType {
    use GgmlType::*;
    match ty {
        F16 | Q4_1 | Q5_1 => F32,
        // A whole number from -128 to 127 times a scale that 32 weights share.
        Q4_0 | Q5_0 | Iq4Nl | Tq1_0 | Tq2_0 | Q3K | Iq4Xs | Iq3Xxs | Iq3S => Q8_0,
        _ => ty,
    }
}

/// Bytes of a weight on the card.
pub fn stored_bytes(w: &Weight) -> usize {
    w.rows * stored(w.ty).row_bytes(w.cols)
}

/// Fills `out` with the weight's bytes on the card from `at` on.
pub fn read(w: &Weight, own: Option<&File>, at: usize, out: &mut [u8]) -> std::io::Result<()> {
    if stored(w.ty) == w.ty {
        return w.read(own, at, out);
    }
    part(w.ty, w.data.len(), at, out, |at, from| w.read(own, at, from))
}

/// `read` for a weight of `len` bytes that `read` gets from the file.
fn part(
    ty: GgmlType,
    len: usize,
    at: usize,
    out: &mut [u8],
    read: impl FnOnce(usize, &mut [u8]) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let (small, large) = (ty.row_bytes(UNIT), stored(ty).row_bytes(UNIT));
    let first = at / large;
    // Formats with small blocks need not fill the last unit.
    let end = ((at + out.len()).div_ceil(large) * small).min(len);
    let mut from = vec![0; end - first * small];
    read(first * small, &mut from)?;
    let mut wide = vec![0; from.len().div_ceil(small) * large];
    widen(ty, &from, &mut wide);
    let skip = at - first * large;
    out.copy_from_slice(&wide[skip..skip + out.len()]);
    Ok(())
}

fn widen(ty: GgmlType, from: &[u8], out: &mut [u8]) {
    let (small, large) = (ty.row_bytes(UNIT), stored(ty).row_bytes(UNIT));
    for (from, out) in from.chunks(small).zip(out.chunks_exact_mut(large)) {
        let mut v = [0.0; UNIT];
        let v = &mut v[..from.len() / ty.type_size() * ty.block_size()];
        dequantize_row(ty, from, v);
        if stored(ty) == GgmlType::F32 {
            for (o, v) in out.chunks_exact_mut(4).zip(v) {
                o.copy_from_slice(&v.to_le_bytes());
            }
            continue;
        }
        for (i, (o, v)) in out.chunks_exact_mut(34).zip(v.chunks_exact(32)).enumerate() {
            let scale = scale(ty, from, i);
            o[..2].copy_from_slice(&f16::from_f32(scale).to_le_bytes());
            for (o, v) in o[2..].iter_mut().zip(v) {
                *o = (v / scale).round() as i8 as u8;
            }
        }
    }
}

/// What the numbers of the `i`-th 32 weights in a unit are multiples of.
fn scale(ty: GgmlType, unit: &[u8], i: usize) -> f32 {
    let half = |at: usize| f16::from_le_bytes([unit[at], unit[at + 1]]).to_f32();
    match ty {
        // The multiples go from -124 to 128, one too far unless the scale is negative.
        GgmlType::Q3K => -half(108),
        GgmlType::Tq1_0 => half(52),
        GgmlType::Tq2_0 => half(64),
        // From here on a 16-bit float may have to round the product, by a 2048th at most.
        GgmlType::Iq4Xs => {
            let l = unit[4 + i / 2] >> (i % 2 * 4) & 15 | (unit[2 + i / 4] >> (i % 4 * 2) & 3) << 4;
            half(0) * (l as i32 - 32) as f32
        }
        GgmlType::Iq3Xxs => half(0) * (0.5 + (unit[69 + i * 4] >> 4) as f32) * 0.5,
        GgmlType::Iq3S => half(0) * (1 + 2 * (unit[106 + i / 2] >> (i % 2 * 4) & 15)) as f32,
        _ => half(i * ty.type_size()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use GgmlType::*;

    const ALL: [GgmlType; 12] = [F16, Q4_0, Q4_1, Q5_0, Q5_1, Iq4Nl, Tq1_0, Tq2_0, Q3K, Iq4Xs, Iq3Xxs, Iq3S];

    /// Bytes that look random, with finite scales.
    fn units(ty: GgmlType, n: usize) -> Vec<u8> {
        let mut x = 1u32;
        let mut all: Vec<u8> = (0..n * ty.row_bytes(UNIT))
            .map(|_| {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                (x >> 24) as u8
            })
            .collect();
        let at = match ty {
            Q3K => 109,
            Tq1_0 => 53,
            Tq2_0 => 65,
            _ => 1,
        };
        for b in all.chunks_exact_mut(ty.type_size()) {
            b[at] = b[at] & 0x83 | 0x10;
            if matches!(ty, Q4_1 | Q5_1) {
                b[3] = b[3] & 0x83 | 0x10;
            }
        }
        all
    }

    #[test]
    fn stored_weights_are_the_same_numbers() {
        for ty in ALL {
            let from = units(ty, 200);
            let mut wide = vec![0; 200 * stored(ty).row_bytes(UNIT)];
            widen(ty, &from, &mut wide);
            let (mut want, mut got) = (vec![0.0; 200 * UNIT], vec![0.0; 200 * UNIT]);
            dequantize_row(ty, &from, &mut want);
            dequantize_row(stored(ty), &wide, &mut got);
            let slack = if matches!(ty, Iq4Xs | Iq3Xxs | Iq3S) { 1.0 / 2048.0 } else { 0.0 };
            for (i, (w, g)) in want.iter().zip(&got).enumerate() {
                assert!((w - g).abs() <= w.abs() * slack, "{ty:?} weight {i}: {g} for {w}");
            }
        }
    }

    #[test]
    fn a_weight_read_in_pieces_is_whole() {
        for ty in ALL {
            // Less than a unit at the end where the format allows it.
            let from = &units(ty, 3)[..(3 * UNIT - 224).next_multiple_of(ty.block_size()) / ty.block_size() * ty.type_size()];
            let mut whole = vec![0; 3 * stored(ty).row_bytes(UNIT)];
            widen(ty, from, &mut whole);
            whole.truncate(stored(ty).row_bytes(from.len() / ty.type_size() * ty.block_size()));
            for size in [1, 100, 500, 5000] {
                let mut pieces = vec![0; whole.len()];
                for (i, out) in pieces.chunks_mut(size).enumerate() {
                    let read = |at: usize, to: &mut [u8]| {
                        to.copy_from_slice(&from[at..at + to.len()]);
                        Ok(())
                    };
                    part(ty, from.len(), i * size, out, read).unwrap();
                }
                assert!(pieces == whole, "{ty:?} in pieces of {size}");
            }
        }
    }
}
