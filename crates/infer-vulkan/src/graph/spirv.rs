//! Reading and changing compiled kernels.

/// SPV_NV_cooperative_matrix_decode_vector: its capability, and the bit of a tensor load that passes its function.
const DECODE_VECTOR: u32 = 5447;
const DECODE_VECTOR_FUNCTION: u32 = 4;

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
