//! Reading and changing compiled kernels.

/// SPV_NV_cooperative_matrix_decode_vector: its capability, and the bit of a tensor load that passes its function.
const DECODE_VECTOR: u32 = 5447;
const DECODE_VECTOR_FUNCTION: u32 = 4;

/// What a kernel can ask of its 16-bit floats. Vulkan otherwise leaves both to the driver.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HalfModes {
    /// Results and conversions round to the nearest value, and to the even one of two that are equally near.
    pub round_even: bool,
    /// Values below 2^-14 do not become 0.
    pub keep_small: bool,
}

/// The capabilities `RoundingModeRTE` and `DenormPreserve`, and the execution modes of the same names.
pub const ROUND_EVEN: u32 = 4467;
pub const KEEP_SMALL: u32 = 4464;
const ROUND_EVEN_MODE: u32 = 4462;
const KEEP_SMALL_MODE: u32 = 4459;

#[derive(Clone, Debug)]
pub struct Inst {
    pub op: u16,
    /// The words after the first.
    pub w: Vec<u32>,
}

pub fn inst(op: u16, w: &[u32]) -> Inst {
    Inst { op, w: w.to_vec() }
}

/// The words of a compiled kernel.
pub fn words(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// The instructions after the header of five words.
pub fn parse(words: &[u32]) -> Vec<Inst> {
    let mut out = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let n = (words[at] >> 16) as usize;
        out.push(inst(words[at] as u16, &words[at + 1..at + n]));
        at += n;
    }
    out
}

/// A kernel with the header of `words`, ids below `bound` and other instructions.
pub fn write(words: &[u32], bound: u32, code: impl IntoIterator<Item = Inst>) -> Vec<u32> {
    let mut out = words[..5].to_vec();
    out[3] = bound;
    for i in code {
        out.push((i.w.len() as u32 + 1) << 16 | i.op as u32);
        out.extend(i.w);
    }
    out
}

/// What the kernel's OpCapability instructions name.
pub fn capabilities(words: &[u32]) -> impl Iterator<Item = u32> {
    parse(words).into_iter().filter(|i| i.op == 17).map(|i| i.w[0])
}

/// Whether an OpExtension has this name.
pub fn is_extension(i: &Inst, name: &str) -> bool {
    let bytes: Vec<u8> = i.w.iter().flat_map(|w| w.to_le_bytes()).take_while(|b| *b != 0).collect();
    i.op == 10 && bytes == name.as_bytes()
}

/// The kernel without the functions that decode four weights at a time, for drivers that cannot call them. Those
/// that decode one weight are always there. llama.cpp's ggml_vk_strip_decode_vector does the same.
pub fn without_decode_vector(words: &[u32]) -> Vec<u32> {
    let mut code = parse(words);
    code.retain(|i| !(i.op == 17 && i.w == [DECODE_VECTOR] || is_extension(i, "SPV_NV_cooperative_matrix_decode_vector")));
    // OpCooperativeMatrixLoadTensorNV: type, result, pointer, object, layout, no memory operands, bits, then an id for
    // each bit, of which this is the last.
    for i in code.iter_mut().filter(|i| i.op == 5367 && i.w[6] & DECODE_VECTOR_FUNCTION != 0) {
        assert_eq!(i.w[5], 0, "the kernels pass no memory operands here");
        i.w[6] &= !DECODE_VECTOR_FUNCTION;
        i.w.pop();
    }
    write(words, words[3], code)
}

/// The kernel with these modes for its 16-bit floats, set in the same way as in ggml-vulkan.cpp. Without any mode it stays
/// as it is.
pub fn with_half_modes(words: &[u32], modes: HalfModes) -> Vec<u32> {
    let both = [(modes.keep_small, KEEP_SMALL, KEEP_SMALL_MODE), (modes.round_even, ROUND_EVEN, ROUND_EVEN_MODE)];
    let wanted: Vec<_> = both.into_iter().filter(|m| m.0).collect();
    if wanted.is_empty() {
        return words.to_vec();
    }
    let mut code = parse(words);
    let entry = code.iter().find(|i| i.op == 15).expect("every kernel has an entry point").w[1];
    // SPIR-V fixes the order: OpCapability, OpExtension, other instructions, OpEntryPoint, then OpExecutionMode or
    // OpExecutionModeId. The last place comes first, so that the others stay where they are.
    let after = |code: &[Inst], ops: &[u16]| code.iter().rposition(|i| ops.contains(&i.op)).map_or(0, |at| at + 1);
    let at = after(&code, &[15, 16, 331]);
    code.splice(at..at, wanted.iter().map(|m| inst(16, &[entry, m.2, 16])));
    let at = after(&code, &[17, 10]);
    code.insert(at, inst(10, &self::words(b"SPV_KHR_float_controls\0\0")));
    let at = after(&code, &[17]);
    code.splice(at..at, wanted.iter().map(|m| inst(17, &[m.1])));
    write(words, words[3], code)
}

/// The same kernel with one more constant that nothing uses.
pub fn marked(words: &[u32], mark: u32) -> Vec<u32> {
    let mut code = parse(words);
    // OpTypeInt: result, bits, sign.
    let at = code.iter().position(|i| i.op == 21 && i.w[1..] == [32, 0]).expect("every kernel has 32-bit integers");
    // OpConstant: type, result, value.
    let constant = inst(43, &[code[at].w[0], words[3], mark]);
    code.insert(at + 1, constant);
    write(words, words[3] + 1, code)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Where SPIR-V has an instruction: capabilities, extensions, imports, the memory model, entry points, their modes,
    /// then all others.
    fn section(i: &Inst) -> usize {
        [17, 10, 11, 14, 15].iter().position(|op| *op == i.op).unwrap_or(if matches!(i.op, 16 | 331) { 5 } else { 6 })
    }

    #[test]
    fn every_kernel_gets_the_modes_the_driver_has_and_nothing_else() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders/spv");
        let files = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path());
        let kernels: Vec<_> = files.filter(|p| p.extension().is_some_and(|e| e == "spv")).collect();
        assert!(kernels.len() > 90);
        for p in kernels {
            let plain = words(&std::fs::read(&p).unwrap());
            // With 64-bit floats, some drivers would need the same modes for those.
            assert!(!capabilities(&plain).any(|c| c == 10), "{p:?}");
            assert_eq!(with_half_modes(&plain, HalfModes::default()), plain, "{p:?}");
            for (round_even, keep_small) in [(true, true), (true, false), (false, true)] {
                let changed = with_half_modes(&plain, HalfModes { round_even, keep_small });
                assert_eq!(changed[..5], plain[..5], "{p:?}");
                let (mut left, mut added) = (Vec::new(), Vec::new());
                let code = parse(&changed);
                assert!(code.is_sorted_by_key(section), "{p:?}");
                let entry = code.iter().find(|i| i.op == 15).unwrap().w[1];
                for i in code {
                    let new = match i.op {
                        17 => matches!(i.w[0], ROUND_EVEN | KEEP_SMALL),
                        10 => is_extension(&i, "SPV_KHR_float_controls"),
                        16 => matches!(i.w[1], ROUND_EVEN_MODE | KEEP_SMALL_MODE),
                        _ => false,
                    };
                    if new { &mut added } else { &mut left }.push(i);
                }
                assert_eq!(write(&plain, plain[3], left), plain, "{p:?}");
                let mut want = Vec::new();
                want.extend(keep_small.then(|| inst(17, &[4464])));
                want.extend(round_even.then(|| inst(17, &[4467])));
                want.push(inst(10, &words(b"SPV_KHR_float_controls\0\0")));
                want.extend(keep_small.then(|| inst(16, &[entry, 4459, 16])));
                want.extend(round_even.then(|| inst(16, &[entry, 4462, 16])));
                assert_eq!(write(&plain, 0, added), write(&plain, 0, want), "{p:?}");
            }
        }
    }
}
