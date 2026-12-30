//! Rewrites a kernel that uses VK_NV_cooperative_matrix2 so that it runs on any card, slowly. Tests use this to run
//! the kernels for NVIDIA cards, as they were compiled, on other cards.
//!
//! Each matrix becomes a range of a scratch buffer, and each matrix instruction a call to a function in which the
//! invocations of a workgroup share the elements. What the instructions do follows the pseudocode of
//! GLSL_NV_cooperative_matrix2. Elements that a load without a clamp mode takes from outside its tensor are undefined
//! there and NaN here.

use super::spirv::{inst, parse, write, Inst};
use std::collections::HashMap;

/// Specialization constants of the kernels: invocations, rows, tokens and depth of a tile.
const SPEC: [u32; 4] = [0, 1, 2, 3];

/// SPIR-V opcodes, as in the unified1 grammar.
mod op {
    pub const EXTENSION: u16 = 10;
    pub const MEMORY_MODEL: u16 = 14;
    pub const ENTRY_POINT: u16 = 15;
    pub const CAPABILITY: u16 = 17;
    pub const TYPE_VOID: u16 = 19;
    pub const TYPE_BOOL: u16 = 20;
    pub const TYPE_INT: u16 = 21;
    pub const TYPE_FLOAT: u16 = 22;
    pub const TYPE_ARRAY: u16 = 28;
    pub const TYPE_RUNTIME_ARRAY: u16 = 29;
    pub const TYPE_STRUCT: u16 = 30;
    pub const TYPE_POINTER: u16 = 32;
    pub const TYPE_FUNCTION: u16 = 33;
    pub const TYPE_FORWARD_POINTER: u16 = 39;
    pub const CONSTANT: u16 = 43;
    pub const CONSTANT_COMPOSITE: u16 = 44;
    pub const SPEC_CONSTANT_OP: u16 = 52;
    pub const FUNCTION: u16 = 54;
    pub const FUNCTION_PARAMETER: u16 = 55;
    pub const FUNCTION_END: u16 = 56;
    pub const FUNCTION_CALL: u16 = 57;
    pub const VARIABLE: u16 = 59;
    pub const LOAD: u16 = 61;
    pub const STORE: u16 = 62;
    pub const ACCESS_CHAIN: u16 = 65;
    pub const DECORATE: u16 = 71;
    pub const MEMBER_DECORATE: u16 = 72;
    pub const VECTOR_EXTRACT_DYNAMIC: u16 = 77;
    pub const COMPOSITE_CONSTRUCT: u16 = 80;
    pub const COMPOSITE_EXTRACT: u16 = 81;
    pub const COPY_OBJECT: u16 = 83;
    pub const F_CONVERT: u16 = 115;
    pub const BITCAST: u16 = 124;
    pub const I_ADD: u16 = 128;
    pub const F_ADD: u16 = 129;
    pub const I_SUB: u16 = 130;
    pub const I_MUL: u16 = 132;
    pub const F_MUL: u16 = 133;
    pub const U_DIV: u16 = 134;
    pub const U_MOD: u16 = 137;
    pub const LOGICAL_OR: u16 = 166;
    pub const U_GREATER_THAN_EQUAL: u16 = 174;
    pub const U_LESS_THAN: u16 = 176;
    pub const CONTROL_BARRIER: u16 = 224;
    pub const PHI: u16 = 245;
    pub const LOOP_MERGE: u16 = 246;
    pub const SELECTION_MERGE: u16 = 247;
    pub const LABEL: u16 = 248;
    pub const BRANCH: u16 = 249;
    pub const BRANCH_CONDITIONAL: u16 = 250;
    pub const RETURN: u16 = 253;
    pub const TYPE_MATRIX: u16 = 4456;
    pub const MATRIX_MUL_ADD: u16 = 4459;
    pub const MATRIX_LENGTH: u16 = 4460;
    pub const MATRIX_LOAD_TENSOR: u16 = 5367;
    pub const MATRIX_STORE_TENSOR: u16 = 5368;
    pub const MATRIX_PER_ELEMENT: u16 = 5369;
    pub const TYPE_TENSOR_LAYOUT: u16 = 5370;
    pub const TYPE_TENSOR_VIEW: u16 = 5371;
    pub const CREATE_LAYOUT: u16 = 5372;
    pub const LAYOUT_DIMENSION: u16 = 5373;
    pub const LAYOUT_STRIDE: u16 = 5374;
    pub const LAYOUT_SLICE: u16 = 5375;
    pub const CREATE_VIEW: u16 = 5377;
    pub const LAYOUT_BLOCK_SIZE: u16 = 5384;
}

const STORAGE_BUFFER: u32 = 12;
const PHYSICAL_STORAGE_BUFFER: u32 = 5349;
const INPUT: u32 = 1;
/// Memory operands that make a scratch element visible to, and available from, the other invocations.
const VISIBLE: u32 = 0x10 | 0x20;
const AVAILABLE: u32 = 0x8 | 0x20;
/// Acquire and release of storage buffers, made available and visible.
const SEMANTICS: u32 = 0x8 | 0x40 | 0x2000 | 0x4000;

type Id = u32;

/// The ranges of a workgroup's scratch memory. A kernel has one matrix of each at a time.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Part {
    A,
    B,
    Sum,
    Result,
}

#[derive(Clone, Copy)]
struct MatrixType {
    half: bool,
    cols: Id,
    /// Matrix use: 0 is A, 1 is B and 2 an accumulator.
    role: u32,
    /// Constant with the number of elements.
    len: Id,
}

/// Fields of a tensor layout, each with two dimensions.
#[derive(Clone, Copy)]
enum Field {
    Dimension = 0,
    Stride = 2,
    Block = 4,
    Offset = 6,
    Span = 8,
}

struct Rewriter {
    next: Id,
    /// Decorations, constants, types and variables to add before the first function.
    decorations: Vec<Inst>,
    globals: Vec<Inst>,
    functions: Vec<Inst>,
    interface: Vec<Id>,
    constants: HashMap<u32, Id>,
    function_types: HashMap<Vec<u32>, Id>,
    /// Block that instructions of a new function go to.
    body: Vec<Inst>,
    void: Id,
    boolean: Id,
    uint: Id,
    float: Id,
    half: Id,
    pair: Id,
    scratch: Id,
    scratch_float: Id,
    /// Function that returns where the scratch memory of this workgroup starts.
    base: Id,
    local_index: Id,
    group_size: Id,
    parts: [Id; 4],
}

/// Elements of scratch memory one workgroup needs.
pub fn scratch_len(rows: usize, tokens: usize, depth: usize) -> usize {
    rows * depth + depth * tokens + 2 * rows * tokens
}

impl Rewriter {
    fn id(&mut self) -> Id {
        self.next += 1;
        self.next - 1
    }

    fn constant(&mut self, v: u32) -> Id {
        if let Some(c) = self.constants.get(&v) {
            return *c;
        }
        let (id, uint) = (self.id(), self.uint);
        self.globals.push(inst(op::CONSTANT, &[uint, id, v]));
        self.constants.insert(v, id);
        id
    }

    fn global(&mut self, o: u16, w: &[u32]) -> Id {
        let id = self.id();
        self.globals.push(Inst { op: o, w: [&[id], w].concat() });
        id
    }

    fn spec_op(&mut self, o: u16, a: Id, b: Id) -> Id {
        let (id, uint) = (self.id(), self.uint);
        self.globals.push(inst(op::SPEC_CONSTANT_OP, &[uint, id, o as u32, a, b]));
        id
    }

    fn function_type(&mut self, sig: &[u32]) -> Id {
        if let Some(t) = self.function_types.get(sig) {
            return *t;
        }
        let id = self.global(op::TYPE_FUNCTION, sig);
        self.function_types.insert(sig.to_vec(), id);
        id
    }

    /// A storage buffer with a runtime array of `ty`.
    fn buffer(&mut self, ty: Id, stride: u32, binding: u32) -> Id {
        let array = self.global(op::TYPE_RUNTIME_ARRAY, &[ty]);
        let block = self.global(op::TYPE_STRUCT, &[array]);
        let pointer = self.global(op::TYPE_POINTER, &[STORAGE_BUFFER, block]);
        let id = self.id();
        self.globals.push(inst(op::VARIABLE, &[pointer, id, STORAGE_BUFFER]));
        self.interface.push(id);
        self.decorations.extend([
            inst(op::DECORATE, &[array, 6, stride]),
            inst(op::DECORATE, &[block, 2]),
            inst(op::MEMBER_DECORATE, &[block, 0, 35, 0]),
            inst(op::DECORATE, &[id, 34, 0]),
            inst(op::DECORATE, &[id, 33, binding]),
        ]);
        id
    }

    fn put(&mut self, o: u16, ty: Id, w: &[u32]) -> Id {
        let id = self.id();
        self.body.push(Inst { op: o, w: [&[ty, id], w].concat() });
        id
    }

    fn math(&mut self, o: u16, a: Id, b: Id) -> Id {
        self.put(o, self.uint, &[a, b])
    }

    fn label(&mut self, id: Id) {
        self.body.push(inst(op::LABEL, &[id]));
    }

    fn barrier(&mut self) {
        let (group, semantics) = (self.constant(2), self.constant(SEMANTICS));
        self.body.push(inst(op::CONTROL_BARRIER, &[group, group, semantics]));
    }

    /// Index of element `i` of a matrix in the scratch buffer.
    fn scratch_at(&mut self, base: Id, part: Part, i: Id) -> Id {
        let start = self.math(op::I_ADD, base, self.parts[part as usize]);
        self.math(op::I_ADD, start, i)
    }

    fn scratch_pointer(&mut self, base: Id, part: Part, i: Id) -> Id {
        let at = self.scratch_at(base, part, i);
        let zero = self.constant(0);
        self.put(op::ACCESS_CHAIN, self.scratch_float, &[self.scratch, zero, at])
    }

    fn read(&mut self, base: Id, part: Part, i: Id) -> Id {
        let p = self.scratch_pointer(base, part, i);
        let group = self.constant(2);
        self.put(op::LOAD, self.float, &[p, VISIBLE, group])
    }

    fn write(&mut self, base: Id, part: Part, i: Id, v: Id) {
        let p = self.scratch_pointer(base, part, i);
        let group = self.constant(2);
        self.body.push(inst(op::STORE, &[p, v, AVAILABLE, group]));
    }

    /// Rounds a float to 16 bits when the matrix holds those.
    fn rounded(&mut self, half: bool, v: Id) -> Id {
        if !half {
            return v;
        }
        let h = self.put(op::F_CONVERT, self.half, &[v]);
        self.put(op::F_CONVERT, self.float, &[h])
    }

    /// Runs `body` for `i` from `first` below `end` in steps of `step`. `body` gets `i` and may add blocks.
    fn each(&mut self, before: Id, first: Id, end: Id, step: Id, body: impl FnOnce(&mut Self, Id)) {
        let [head, test, inner, next, done] = std::array::from_fn(|_| self.id());
        let more = self.id();
        self.body.push(inst(op::BRANCH, &[head]));
        self.label(head);
        let i = self.put(op::PHI, self.uint, &[first, before, more, next]);
        self.body.push(inst(op::LOOP_MERGE, &[done, next, 0]));
        self.body.push(inst(op::BRANCH, &[test]));
        self.label(test);
        let go = self.put(op::U_LESS_THAN, self.boolean, &[i, end]);
        self.body.push(inst(op::BRANCH_CONDITIONAL, &[go, inner, done]));
        self.label(inner);
        body(self, i);
        self.body.push(inst(op::BRANCH, &[next]));
        self.label(next);
        let uint = self.uint;
        self.body.push(inst(op::I_ADD, &[uint, more, i, step]));
        self.body.push(inst(op::BRANCH, &[head]));
        self.label(done);
    }

    /// Adds a function in which the invocations share `len` elements, and returns its id. `body` gets the start of
    /// the scratch memory, an element and the parameters.
    fn shared(&mut self, params: &[Id], len: Id, body: impl FnOnce(&mut Self, Id, Id, &[Id])) -> Id {
        let ty = self.function_type(&[&[self.void], params].concat());
        let (f, entry, void) = (self.id(), self.id(), self.void);
        self.body.push(inst(op::FUNCTION, &[void, f, 0, ty]));
        let args: Vec<Id> = params.iter().map(|p| self.put(op::FUNCTION_PARAMETER, *p, &[])).collect();
        self.label(entry);
        self.barrier();
        let base = self.put(op::FUNCTION_CALL, self.uint, &[self.base]);
        let first = self.put(op::LOAD, self.uint, &[self.local_index]);
        self.each(entry, first, len, self.group_size, |s, i| body(s, base, i, &args));
        self.barrier();
        self.body.extend([inst(op::RETURN, &[]), inst(op::FUNCTION_END, &[])]);
        let body = std::mem::take(&mut self.body);
        self.functions.extend(body);
        f
    }

    fn field(&mut self, layout: Id, f: Field, dim: u32) -> Id {
        self.put(op::COMPOSITE_EXTRACT, self.uint, &[layout, f as u32 + dim])
    }

    /// Where element `i` of a matrix is in a tensor: whether it is outside, its block and place in it as two pairs,
    /// and the block's index in the buffer. `turned` swaps the dimensions, like the view the kernels use.
    fn locate(&mut self, layout: Id, i: Id, turned: bool) -> ([Id; 2], [Id; 2], Id, Id) {
        let span = [self.field(layout, Field::Span, 0), self.field(layout, Field::Span, 1)];
        let (inner, outer) = if turned { (0, 1) } else { (1, 0) };
        let mut at = [0; 2];
        at[inner] = self.math(op::U_MOD, i, span[inner]);
        let rest = self.math(op::U_DIV, i, span[inner]);
        at[outer] = self.math(op::U_MOD, rest, span[outer]);
        let (mut blocks, mut within, mut out, mut steps) = ([0; 2], [0; 2], [0; 2], [0; 2]);
        for d in 0..2 {
            let offset = self.field(layout, Field::Offset, d as u32);
            let c = self.math(op::I_ADD, at[d], offset);
            let dim = self.field(layout, Field::Dimension, d as u32);
            out[d] = self.put(op::U_GREATER_THAN_EQUAL, self.boolean, &[c, dim]);
            let size = self.field(layout, Field::Block, d as u32);
            within[d] = self.math(op::U_MOD, c, size);
            blocks[d] = self.math(op::U_DIV, c, size);
            let stride = self.field(layout, Field::Stride, d as u32);
            steps[d] = self.math(op::I_MUL, blocks[d], stride);
        }
        let outside = self.put(op::LOGICAL_OR, self.boolean, &out);
        let index = self.math(op::I_ADD, steps[0], steps[1]);
        (blocks, within, index, outside)
    }

    /// Runs `body` unless `outside` holds and returns its value, or else `other`.
    fn inside(&mut self, outside: Id, other: Option<Id>, body: impl FnOnce(&mut Self) -> Id) -> Id {
        let [before, inner, done] = std::array::from_fn(|_| self.id());
        self.body.push(inst(op::BRANCH, &[before]));
        self.label(before);
        self.body.push(inst(op::SELECTION_MERGE, &[done, 0]));
        self.body.push(inst(op::BRANCH_CONDITIONAL, &[outside, done, inner]));
        self.label(inner);
        let v = body(self);
        self.body.push(inst(op::BRANCH, &[done]));
        self.label(done);
        match other {
            Some(o) => self.put(op::PHI, self.float, &[o, before, v, inner]),
            None => v,
        }
    }

    /// Replaces a layout instruction by one that builds the new layout as a struct.
    fn new_layout(&mut self, ty: Id, id: Id, fields: [Id; 10]) {
        self.body.push(Inst { op: op::COMPOSITE_CONSTRUCT, w: [&[ty, id], fields.as_slice()].concat() });
    }

    fn fields(&mut self, layout: Id) -> [Id; 10] {
        std::array::from_fn(|f| self.put(op::COMPOSITE_EXTRACT, self.uint, &[layout, f as u32]))
    }
}

/// The kernel in `words` with its matrices in a scratch buffer of 32-bit floats at `binding`. A workgroup uses
/// `scratch_len` of them. With `wrong` it mixes up rows and columns of the activations.
pub fn emulate(words: &[u32], binding: u32, wrong: bool) -> Vec<u32> {
    let code = parse(words);
    let find = |o: u16, f: &dyn Fn(&[u32]) -> bool| code.iter().find(|i| i.op == o && f(&i.w)).map(|i| i.w.clone());
    let type_id = |o: u16, rest: &[u32]| find(o, &|w| &w[1..] == rest).expect("the kernels use this type")[0];
    let builtin = |b: u32| find(op::DECORATE, &|w| w[1..] == [11, b]).map(|w| w[0]);
    let spec = |n: u32| find(op::DECORATE, &|w| w[1..] == [1, n]).expect("a tile constant")[0];
    // What each id is: its type, and the instruction that made it.
    let mut types: HashMap<Id, Id> = HashMap::new();
    let mut made: HashMap<Id, &Inst> = HashMap::new();
    for i in &code {
        let typed = [
            op::VARIABLE,
            op::LOAD,
            op::FUNCTION_PARAMETER,
            op::ACCESS_CHAIN,
            op::BITCAST,
            op::CONSTANT_COMPOSITE,
            op::F_CONVERT,
            op::COPY_OBJECT,
            op::MATRIX_LOAD_TENSOR,
            op::MATRIX_MUL_ADD,
            op::MATRIX_PER_ELEMENT,
            op::LAYOUT_SLICE,
        ];
        let named = [op::TYPE_MATRIX, op::TYPE_TENSOR_LAYOUT];
        if typed.contains(&i.op) {
            types.insert(i.w[1], i.w[0]);
            made.insert(i.w[1], i);
        } else if (op::TYPE_VOID..=op::TYPE_FUNCTION).contains(&i.op) || named.contains(&i.op) {
            made.insert(i.w[0], i);
        }
    }

    let uint = type_id(op::TYPE_INT, &[32, 0]);
    let mut r = Rewriter {
        next: words[3],
        decorations: Vec::new(),
        globals: Vec::new(),
        functions: Vec::new(),
        interface: Vec::new(),
        constants: HashMap::new(),
        function_types: HashMap::new(),
        body: Vec::new(),
        void: type_id(op::TYPE_VOID, &[]),
        boolean: type_id(op::TYPE_BOOL, &[]),
        uint,
        float: type_id(op::TYPE_FLOAT, &[32]),
        half: type_id(op::TYPE_FLOAT, &[16]),
        pair: 0,
        scratch: 0,
        scratch_float: 0,
        base: 0,
        local_index: builtin(29).expect("the kernels number their invocations"),
        group_size: spec(SPEC[0]),
        parts: [0; 4],
    };
    let (zero, one, two) = (r.constant(0), r.constant(1), r.constant(2));

    // Pointers into physical memory become indices of blocks in the weight buffer.
    let is_block = |t: Id| find(op::DECORATE, &|w| *w == [t, 2]).is_some();
    let physical = |t: Id| made.get(&t).filter(|i| i.op == op::TYPE_POINTER && i.w[1] == PHYSICAL_STORAGE_BUFFER);
    let is_index = |t: Id| physical(t).is_some_and(|i| is_block(i.w[2]));
    let mapped = |t: Id| if is_index(t) { uint } else { t };

    for i in code.iter().filter(|i| i.op == op::TYPE_FUNCTION) {
        r.function_types.insert(i.w[1..].iter().map(|t| mapped(*t)).collect(), i.w[0]);
    }

    // Scratch memory: A, B, the sums and the results, of the largest tile the kernel uses.
    let [rows, tokens, depth] = [spec(SPEC[1]), spec(SPEC[2]), spec(SPEC[3])];
    let a = r.spec_op(op::I_MUL, rows, depth);
    let b = r.spec_op(op::I_MUL, depth, tokens);
    let sum = r.spec_op(op::I_MUL, rows, tokens);
    let start_sum = r.spec_op(op::I_ADD, a, b);
    let start_result = r.spec_op(op::I_ADD, start_sum, sum);
    let total = r.spec_op(op::I_ADD, start_result, sum);
    r.parts = [zero, a, start_sum, start_result];
    r.scratch = r.buffer(r.float, 4, binding);
    r.scratch_float = r.global(op::TYPE_POINTER, &[STORAGE_BUFFER, r.float]);
    let mut matrices: HashMap<Id, MatrixType> = HashMap::new();
    for i in code.iter().filter(|i| i.op == op::TYPE_MATRIX) {
        let [id, component, _, rows, cols, role] = i.w[..] else { unreachable!("a matrix type has six operands") };
        let role = find(op::CONSTANT, &|w| w[1] == role).expect("a matrix use")[2];
        let len = r.spec_op(op::I_MUL, rows, cols);
        matrices.insert(id, MatrixType { half: component == r.half, cols, role, len });
    }
    // The pair type of the kernel's own decode functions. Those for F16 have none.
    let is_two = |id: Id| find(op::CONSTANT, &|c| c[1] == id && c[2] == 2).is_some();
    r.pair = find(op::TYPE_ARRAY, &|w| w[1] == uint && is_two(w[2])).map_or(0, |w| w[0]);
    let clamped = |layout: Id| {
        let mode = made[&layout].w[2];
        find(op::CONSTANT, &|w| w[1] == mode).expect("a clamp mode")[2] != 0
    };

    // uint base() { return (group.x + group.y * groups.x) * total; }
    let triple = type_id_of_vector(&code, uint, 3);
    let input = r.global(op::TYPE_POINTER, &[INPUT, triple]);
    let groups = builtin(24).unwrap_or_else(|| {
        let id = r.id();
        r.globals.push(inst(op::VARIABLE, &[input, id, INPUT]));
        r.decorations.push(inst(op::DECORATE, &[id, 11, 24]));
        r.interface.push(id);
        id
    });
    let ty = r.function_type(&[uint]);
    let (f, entry) = (r.id(), r.id());
    r.body.push(inst(op::FUNCTION, &[uint, f, 0, ty]));
    r.label(entry);
    let group = r.put(op::LOAD, triple, &[builtin(26).expect("the kernels know their workgroup")]);
    let count = r.put(op::LOAD, triple, &[groups]);
    let [x, y] = [0, 1].map(|d| r.put(op::COMPOSITE_EXTRACT, uint, &[group, d]));
    let width = r.put(op::COMPOSITE_EXTRACT, uint, &[count, 0]);
    let above = r.math(op::I_MUL, y, width);
    let n = r.math(op::I_ADD, x, above);
    let start = r.math(op::I_MUL, n, total);
    r.body.extend([inst(254, &[start]), inst(op::FUNCTION_END, &[])]);
    r.functions = std::mem::take(&mut r.body);
    r.base = f;

    // A variable holds the sums when a product is stored to it.
    let product = |id: &Id| made.get(id).is_some_and(|i| i.op == op::MATRIX_MUL_ADD);
    let sums: Vec<Id> = code.iter().filter(|i| i.op == op::STORE && product(&i.w[1])).map(|i| i.w[0]).collect();
    let part_of = |var: Id, m: &MatrixType| match m.role {
        0 => Part::A,
        1 => Part::B,
        _ if sums.contains(&var) => Part::Sum,
        _ => Part::Result,
    };
    // The matrix type behind a pointer to a variable.
    let matrix_of = |p: Id| {
        let t = made.get(types.get(&p)?)?;
        (t.op == op::TYPE_POINTER).then(|| matrices.get(&t.w[2]))?
    };
    let mut blocks: HashMap<Id, Id> = HashMap::new();
    let block_bytes = {
        // Stride of the array of weights at binding 0.
        let at_zero = |id: Id| find(op::DECORATE, &|w| *w == [id, 33, 0]).is_some();
        let var = code.iter().find(|i| i.op == op::VARIABLE && i.w[2] == STORAGE_BUFFER && at_zero(i.w[1])).expect("weights");
        let array = made[&made[&made[&var.w[0]].w[2]].w[1]].w[0];
        find(op::DECORATE, &|w| w[..2] == [array, 6]).expect("a stride")[2]
    };

    let mut part: HashMap<Id, Part> = HashMap::new();
    let mut fills: HashMap<Id, Id> = HashMap::new();
    let mut elements: HashMap<Id, bool> = HashMap::new();
    let mut top = Vec::new();
    let mut main = Vec::new();
    let mut in_functions = false;
    for i in &code {
        let w = &i.w;
        in_functions |= i.op == op::FUNCTION;
        let call = |r: &mut Rewriter, f: Id, args: &[Id]| {
            let void = r.void;
            let id = r.id();
            r.body.push(Inst { op: op::FUNCTION_CALL, w: [&[void, id, f], args].concat() });
        };
        // New functions are built in `r.body`, so the calls to them are added after.
        match i.op {
            op::CAPABILITY if w[0] == 5347 || (5430..=5447).contains(&w[0]) || w[0] == 6022 => {}
            op::EXTENSION if is_matrix_extension(w) => {}
            op::MEMORY_MODEL => r.body.push(inst(op::MEMORY_MODEL, &[0, w[1]])),
            op::TYPE_FORWARD_POINTER => {}
            // Aliased, RestrictPointer and AliasedPointer describe pointers that are gone.
            op::DECORATE if [20, 5355, 5356].contains(&w[1]) => {}
            op::TYPE_MATRIX | op::TYPE_TENSOR_VIEW => r.body.push(inst(op::TYPE_STRUCT, &[w[0], uint])),
            op::TYPE_TENSOR_LAYOUT => r.body.push(Inst { op: op::TYPE_STRUCT, w: [vec![w[0]], vec![uint; 10]].concat() }),
            op::TYPE_POINTER if is_index(w[0]) => {}
            op::TYPE_POINTER if w[1] == PHYSICAL_STORAGE_BUFFER => r.body.push(inst(i.op, &[w[0], STORAGE_BUFFER, w[2]])),
            op::TYPE_POINTER => r.body.push(inst(i.op, &[w[0], w[1], mapped(w[2])])),
            op::TYPE_FUNCTION => r.body.push(Inst { op: i.op, w: w.iter().map(|t| mapped(*t)).collect() }),
            op::FUNCTION_PARAMETER => r.body.push(inst(i.op, &[mapped(w[0]), w[1]])),
            op::BITCAST if is_index(w[0]) => r.body.push(inst(op::COPY_OBJECT, &[uint, w[1], w[2]])),
            op::CONSTANT_COMPOSITE if matrices.contains_key(&w[0]) => {
                fills.insert(w[1], w[2]);
            }
            op::SPEC_CONSTANT_OP if w[2] == op::MATRIX_LENGTH as u32 => {
                // Elements of one invocation. The product is added here, before the constants of the rewriter.
                let t = &made[&w[3]].w;
                let len = r.id();
                r.body.push(inst(i.op, &[uint, len, op::I_MUL as u32, t[3], t[4]]));
                r.body.push(inst(i.op, &[w[0], w[1], op::U_DIV as u32, len, r.group_size]));
            }
            op::MATRIX_LENGTH => {
                let len = matrices[&w[2]].len;
                r.body.push(inst(op::U_DIV, &[w[0], w[1], len, r.group_size]));
            }

            op::CREATE_VIEW => r.body.push(inst(op::COMPOSITE_CONSTRUCT, &[w[0], w[1], zero])),
            op::CREATE_LAYOUT => r.new_layout(w[0], w[1], [zero, zero, zero, zero, one, one, zero, zero, zero, zero]),
            op::LAYOUT_BLOCK_SIZE => {
                let mut f = r.fields(w[2]);
                f[4..6].copy_from_slice(&w[3..5]);
                r.new_layout(w[0], w[1], f);
            }
            op::LAYOUT_STRIDE => {
                let mut f = r.fields(w[2]);
                f[2..4].copy_from_slice(&w[3..5]);
                r.new_layout(w[0], w[1], f);
            }
            op::LAYOUT_DIMENSION => {
                let mut f = r.fields(w[2]);
                let up = r.math(op::I_ADD, w[4], f[5]);
                let up = r.math(op::I_SUB, up, one);
                f[2] = r.math(op::U_DIV, up, f[5]);
                f[3] = one;
                f[..2].copy_from_slice(&w[3..5]);
                f[6..8].copy_from_slice(&[zero; 2]);
                f[8..].copy_from_slice(&w[3..5]);
                r.new_layout(w[0], w[1], f);
            }
            op::LAYOUT_SLICE => {
                let mut f = r.fields(w[2]);
                for d in 0..2 {
                    f[6 + d] = r.math(op::I_ADD, f[6 + d], w[3 + 2 * d]);
                    f[8 + d] = w[4 + 2 * d];
                }
                r.new_layout(w[0], w[1], f);
            }

            op::LOAD if matrices.contains_key(&w[0]) => {
                part.insert(w[1], part_of(w[2], &matrices[&w[0]]));
            }
            op::LOAD if elements.contains_key(&w[2]) => {
                let v = r.id();
                let float = r.float;
                r.body.push(inst(op::LOAD, &[float, v, w[2], VISIBLE, two]));
                let o = if elements[&w[2]] { op::F_CONVERT } else { op::COPY_OBJECT };
                r.body.push(inst(o, &[w[0], w[1], v]));
            }
            op::LOAD => r.body.push(Inst { op: i.op, w: [&[mapped(w[0])], &w[1..]].concat() }),
            op::STORE if elements.contains_key(&w[0]) => {
                let v = if elements[&w[0]] { r.put(op::F_CONVERT, r.float, &[w[1]]) } else { w[1] };
                r.body.push(inst(op::STORE, &[w[0], v, AVAILABLE, two]));
            }
            op::STORE if matrix_of(w[0]).is_some() => {
                let m = *matrix_of(w[0]).expect("checked above");
                let to = part_of(w[0], &m);
                let from = part.get(&w[1]).copied();
                if from != Some(to) {
                    let held = std::mem::take(&mut r.body);
                    let f = r.shared(&[], m.len, |s, base, i, _| {
                        let v = match from {
                            Some(p) => s.read(base, p, i),
                            None if m.half => s.put(op::F_CONVERT, s.float, &[fills[&w[1]]]),
                            None => fills[&w[1]],
                        };
                        s.write(base, to, i, v);
                    });
                    r.body = held;
                    call(&mut r, f, &[]);
                }
            }
            op::ACCESS_CHAIN if matrix_of(w[2]).is_some() => {
                // Invocation n holds elements n, n + size, n + 2 size and so on.
                let m = matrix_of(w[2]).expect("checked above");
                let base = r.put(op::FUNCTION_CALL, uint, &[r.base]);
                let own = r.put(op::LOAD, uint, &[r.local_index]);
                let index = r.put(op::BITCAST, uint, &[w[3]]);
                let row = r.math(op::I_MUL, index, r.group_size);
                let e = r.math(op::I_ADD, row, own);
                let at = r.scratch_at(base, part_of(w[2], m), e);
                r.body.push(inst(i.op, &[r.scratch_float, w[1], r.scratch, zero, at]));
                elements.insert(w[1], m.half);
            }
            op::ACCESS_CHAIN if types.get(&w[2]).is_some_and(|t| is_index(*t)) => {
                let block = made[&physical(types[&w[2]]).expect("checked above").w[2]].w[1];
                let held = std::mem::take(&mut r.body);
                let var = *blocks.entry(block).or_insert_with(|| r.buffer(block, block_bytes, 0));
                r.body = held;
                // The first index picks the only member of the struct around the block.
                r.body.push(Inst { op: i.op, w: [&[w[0], w[1], var, zero, w[2]], &w[4..]].concat() });
            }
            op::F_CONVERT | op::COPY_OBJECT if matrices.contains_key(&w[0]) => {
                let m = matrices[&w[0]];
                let from = part[&w[2]];
                assert!(m.role == 2 && !m.half && from == Part::Sum, "the kernels only widen their sums");
                let held = std::mem::take(&mut r.body);
                let f = r.shared(&[], m.len, |s, base, i, _| {
                    let v = s.read(base, from, i);
                    s.write(base, Part::Result, i, v);
                });
                r.body = held;
                call(&mut r, f, &[]);
                part.insert(w[1], Part::Result);
            }

            op::MATRIX_MUL_ADD => {
                let m = matrices[&w[0]];
                assert!([w[2], w[3], w[4]].map(|v| part[&v]) == [Part::A, Part::B, Part::Sum], "a product of another form");
                let depth = matrices[&types[&w[2]]].cols;
                let held = std::mem::take(&mut r.body);
                let f = r.shared(&[], m.len, |s, base, i, _| {
                    let row = s.math(op::U_DIV, i, m.cols);
                    let col = s.math(op::U_MOD, i, m.cols);
                    let first = s.math(op::I_MUL, row, depth);
                    let old = s.read(base, Part::Sum, i);
                    let [head, test, inner, next, done] = std::array::from_fn(|_| s.id());
                    let (before, k2, sum2) = (s.id(), s.id(), s.id());
                    s.body.push(inst(op::BRANCH, &[before]));
                    s.label(before);
                    s.body.push(inst(op::BRANCH, &[head]));
                    s.label(head);
                    let k = s.put(op::PHI, s.uint, &[zero, before, k2, next]);
                    let sum = s.put(op::PHI, s.float, &[old, before, sum2, next]);
                    s.body.push(inst(op::LOOP_MERGE, &[done, next, 0]));
                    s.body.push(inst(op::BRANCH, &[test]));
                    s.label(test);
                    let go = s.put(op::U_LESS_THAN, s.boolean, &[k, depth]);
                    s.body.push(inst(op::BRANCH_CONDITIONAL, &[go, inner, done]));
                    s.label(inner);
                    let at = s.math(op::I_ADD, first, k);
                    let a = s.read(base, Part::A, at);
                    let line = s.math(op::I_MUL, k, m.cols);
                    let at = s.math(op::I_ADD, line, col);
                    let b = s.read(base, Part::B, at);
                    let ab = s.put(op::F_MUL, s.float, &[a, b]);
                    let float = s.float;
                    s.body.push(inst(op::F_ADD, &[float, sum2, sum, ab]));
                    s.body.push(inst(op::BRANCH, &[next]));
                    s.label(next);
                    let uint = s.uint;
                    s.body.push(inst(op::I_ADD, &[uint, k2, k, one]));
                    s.body.push(inst(op::BRANCH, &[head]));
                    s.label(done);
                    let v = s.rounded(m.half, sum);
                    s.write(base, Part::Sum, i, v);
                });
                r.body = held;
                call(&mut r, f, &[]);
                part.insert(w[1], Part::Sum);
            }
            op::MATRIX_PER_ELEMENT => {
                let m = matrices[&w[0]];
                let to = part[&w[2]];
                let held = std::mem::take(&mut r.body);
                let extra = vec![uint; w.len() - 4];
                let f = r.shared(&extra, m.len, |s, base, i, args| {
                    let row = s.math(op::U_DIV, i, m.cols);
                    let col = s.math(op::U_MOD, i, m.cols);
                    let old = s.read(base, to, i);
                    let new = s.put(op::FUNCTION_CALL, s.float, &[&[w[3], row, col, old], args].concat());
                    s.write(base, to, i, new);
                });
                r.body = held;
                call(&mut r, f, &w[4..]);
                part.insert(w[1], to);
            }
            op::MATRIX_LOAD_TENSOR => {
                let m = matrices[&w[0]];
                let to = [Part::A, Part::B][m.role as usize];
                let source = &made[&w[2]].w;
                let t = TensorOperands::read(&w[5..]);
                let clamp = clamped(types[&w[4]]);
                let other = if clamp { 0f32 } else { f32::NAN };
                let four = r.constant(4);
                let held = std::mem::take(&mut r.body);
                let float = r.float;
                let other = {
                    let id = r.id();
                    r.globals.push(inst(op::CONSTANT, &[float, id, other.to_bits()]));
                    id
                };
                let vector = t.decode_vector.map(|_| type_id_of_vector(&code, r.half, 4));
                let f = r.shared(&[types[&w[4]], uint], m.len, |s, base, i, args| {
                    let (block, within, index, outside) = s.locate(args[0], i, t.view && !wrong);
                    let v = s.inside(outside, Some(other), |s| {
                        let at = s.math(op::I_ADD, args[1], index);
                        let half = match (t.decode_vector, t.decode) {
                            (Some(f), _) => {
                                let lane = s.math(op::U_MOD, within[1], four);
                                let first = s.math(op::I_SUB, within[1], lane);
                                let block = s.put(op::COMPOSITE_CONSTRUCT, s.pair, &block);
                                let within = s.put(op::COMPOSITE_CONSTRUCT, s.pair, &[within[0], first]);
                                let v = s.put(op::FUNCTION_CALL, vector.expect("made above"), &[f, at, block, within]);
                                s.put(op::VECTOR_EXTRACT_DYNAMIC, s.half, &[v, lane])
                            }
                            (None, Some(f)) => {
                                let block = s.put(op::COMPOSITE_CONSTRUCT, s.pair, &block);
                                let within = s.put(op::COMPOSITE_CONSTRUCT, s.pair, &within);
                                s.put(op::FUNCTION_CALL, s.half, &[f, at, block, within])
                            }
                            (None, None) => {
                                let p = s.put(op::ACCESS_CHAIN, source[0], &[source[2], zero, at]);
                                s.put(op::LOAD, s.half, &[p])
                            }
                        };
                        s.put(op::F_CONVERT, s.float, &[half])
                    });
                    s.write(base, to, i, v);
                });
                r.body = held;
                call(&mut r, f, &[w[4], source[4]]);
                part.insert(w[1], to);
            }
            op::MATRIX_STORE_TENSOR => {
                let m = matrices[&types[&w[1]]];
                let from = part[&w[1]];
                let target = &made[&w[0]].w;
                let t = TensorOperands::read(&w[3..]);
                assert!(clamped(types[&w[2]]), "the kernels clamp what they store");
                let held = std::mem::take(&mut r.body);
                let f = r.shared(&[types[&w[2]], uint], m.len, |s, base, i, args| {
                    let (_, _, index, outside) = s.locate(args[0], i, t.view);
                    s.inside(outside, None, |s| {
                        let v = s.read(base, from, i);
                        let at = s.math(op::I_ADD, args[1], index);
                        let p = s.put(op::ACCESS_CHAIN, target[0], &[target[2], zero, at]);
                        s.body.push(inst(op::STORE, &[p, v]));
                        v
                    });
                });
                r.body = held;
                call(&mut r, f, &[w[2], target[4]]);
            }
            _ => r.body.push(i.clone()),
        }
        let out = std::mem::take(&mut r.body);
        if in_functions { &mut main } else { &mut top }.extend(out);
    }

    // Decorations go after those of the kernel, which end where its types begin.
    let first_type = top.iter().position(|i| i.op >= op::TYPE_VOID && i.op <= op::TYPE_FUNCTION).expect("types");
    let types = top.split_off(first_type);
    for i in &mut top {
        if i.op == op::ENTRY_POINT {
            i.w.extend(&r.interface);
        }
    }
    // The new constants use only the types `uint` and `float`, but the tile sizes come late, so all go at the end.
    write(words, r.next, [top, r.decorations, types, r.globals, r.functions, main].concat())
}

fn type_id_of_vector(code: &[Inst], of: Id, n: u32) -> Id {
    code.iter().find(|i| i.op == 23 && i.w[1..] == [of, n]).expect("the kernels use this vector").w[0]
}

fn is_matrix_extension(w: &[u32]) -> bool {
    let name: Vec<u8> = w.iter().flat_map(|w| w.to_le_bytes()).take_while(|b| *b != 0).collect();
    name.starts_with(b"SPV_NV_")
        || [b"SPV_KHR_cooperative_matrix".as_slice(), b"SPV_KHR_physical_storage_buffer"].contains(&name.as_slice())
}

/// What follows the layout in a tensor load or store.
struct TensorOperands {
    view: bool,
    decode: Option<Id>,
    decode_vector: Option<Id>,
}

impl TensorOperands {
    fn read(w: &[u32]) -> TensorOperands {
        assert!(w[0] == 0, "the kernels pass no memory operands here");
        let mut ids = w[2..].iter().copied();
        let mut next = |bit: u32| if w[1] & bit != 0 { ids.next() } else { None };
        TensorOperands { view: next(1).is_some(), decode: next(2), decode_vector: next(4) }
    }
}

#[cfg(test)]
mod tests {
    use super::super::spirv::{is_extension, without_decode_vector, words};
    use super::*;

    /// The kernels as a driver without the newer extension gets them, and as other cards do, use none of what these
    /// lack.
    #[test]
    fn rewritten_kernels_need_no_nvidia_extension() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders/spv");
        let files = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path());
        let kernels: Vec<_> = files.filter(|p| p.file_stem().unwrap().to_str().unwrap().starts_with("mat_nv")).collect();
        assert_eq!(kernels.len(), 30);
        for p in kernels {
            let whole = words(&std::fs::read(&p).unwrap());
            let plain = without_decode_vector(&whole);
            let vectors = |code: &[Inst]| code.iter().any(|i| is_extension(i, "SPV_NV_cooperative_matrix_decode_vector"));
            // Those for Q5_K and Q8_0 decode one weight at a time on every card, and those for F16 read them as they are.
            let name = p.file_stem().unwrap().to_str().unwrap();
            let decodes_vectors = name.starts_with("mat_nv_q4_k") || name.starts_with("mat_nv_q6_k");
            assert_eq!(vectors(&parse(&whole)), decodes_vectors, "{p:?}");
            assert!(!vectors(&parse(&plain)), "{p:?}");
            let removed = if decodes_vectors { 2 + 11 + loads(&whole) } else { 0 };
            assert_eq!(whole.len() - plain.len(), removed, "{p:?}");
            for code in [&whole, &plain] {
                let left = parse(&emulate(code, 4, false));
                assert!(!left.iter().any(|i| i.op > 4000 || i.op == op::EXTENSION && is_matrix_extension(&i.w)), "{p:?}");
            }
        }
    }

    /// Loads that decode weights.
    fn loads(kernel: &[u32]) -> usize {
        parse(kernel).iter().filter(|i| i.op == op::MATRIX_LOAD_TENSOR && i.w[6] & 2 != 0).count()
    }
}
