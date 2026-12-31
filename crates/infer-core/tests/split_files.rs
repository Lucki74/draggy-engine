//! Models that are split into several GGUF files, as llama-gguf-split writes them.

mod common;

use common::*;
use infer_core::gguf::{split_files, Gguf as Reader};
use infer_core::model::{Model, Session};
use infer_core::{Code, Error};
use std::path::{Path, PathBuf};
use std::sync::Arc;

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Folder {
        let dir = std::env::temp_dir().join(format!("draggy-split-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Folder(dir)
    }

    /// Writes the files of a model and returns the path of the first.
    fn write(&self, parts: &[Gguf]) -> PathBuf {
        let files = split_files(&self.0.join(format!("m-00001-of-{:05}.gguf", parts.len()))).unwrap();
        for (g, file) in parts.iter().zip(&files) {
            std::fs::write(file, g.bytes()).unwrap();
        }
        files[0].clone()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        // Windows can't remove a file that is mapped, so there it stays until the system cleans up.
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The model in `sizes.len()` files with that many tensors each. The last one gets the rest as well.
fn parts(whole: &Gguf, sizes: &[usize]) -> Vec<Gguf> {
    let mut rest = whole.tensors.clone();
    let numbered = |no: usize, tensors: Vec<Tensor>| {
        let mut g = Gguf { meta: if no == 0 { whole.meta.clone() } else { Vec::new() }, tensors, ..*whole };
        g.set("split.no", Meta::U16(no as u16));
        g.set("split.count", Meta::U16(sizes.len() as u16));
        g.set("split.tensors.count", Meta::U32(whole.tensors.len() as u32));
        g
    };
    let last = sizes.len() - 1;
    sizes.iter().enumerate().map(|(no, n)| numbered(no, rest.drain(..if no == last { rest.len() } else { *n }).collect())).collect()
}

fn scores(path: &Path) -> Vec<f32> {
    Session::new(Arc::new(Model::load(path).unwrap()), 64).forward(&(5..40).collect::<Vec<_>>(), true).unwrap()
}

#[test]
fn reading_ahead_for_the_cpu_changes_no_answer() {
    let dir = Folder::new("ahead");
    // No experts, so the weights of every file are read ahead.
    let first = dir.write(&parts(&model(&split()), &[10, 10, 0]));
    let ahead = Arc::new(Model::load_for_cpu(&first).unwrap());
    assert_eq!(Session::new(ahead, 64).forward(&(5..40).collect::<Vec<_>>(), true).unwrap(), scores(&first));
}

#[test]
fn the_answers_are_those_of_one_file() {
    let dir = Folder::new("same");
    let whole = model(&joined_experts());
    let one = dir.0.join("whole.gguf");
    std::fs::write(&one, whole.bytes()).unwrap();
    let want = scores(&one);
    // A file may hold only metadata, or a single tensor.
    for sizes in [&[10, 0][..], &[0, 0], &[3, 1, 20, 0]] {
        let first = dir.write(&parts(&whole, sizes));
        assert_eq!(scores(&first), want, "{sizes:?}");
        let g = Reader::open(&first).unwrap();
        assert_eq!(g.size(), split_files(&first).unwrap().iter().map(|f| std::fs::metadata(f).unwrap().len()).sum::<u64>());
    }
}

fn refusal(path: &Path) -> Error {
    Reader::open(path).err().expect("no refusal")
}

#[test]
fn files_that_dont_belong_together_are_refused() {
    let dir = Folder::new("wrong");
    let whole = model(&split());
    let good = parts(&whole, &[10, 10, 0]);
    type Change = fn(&mut [Gguf]);
    let changes: [(&str, Change); 8] = [
        ("the second file twice", |p| p[2] = p[1].clone()),
        ("a file from a model in more files", |p| p[1].set("split.count", Meta::U16(4))),
        ("a file that is no part", |p| p[1].remove("split.no")),
        ("a first file without a number", |p| p[0].remove("split.no")),
        ("a name for fewer files than there are", |p| p[0].set("split.count", Meta::U16(5))),
        ("a tensor in two files", |p| {
            let t = p[0].tensors[3].clone();
            p[1].tensors.push(t);
        }),
        ("a tensor too few", |p| drop(p[2].tensors.pop())),
        ("a file of another model", |p| p[1].tensors.truncate(4)),
    ];
    for (what, change) in changes {
        let mut p = good.clone();
        change(&mut p);
        assert_eq!(refusal(&dir.write(&p)).code, Code::GgufCorrupt, "{what}");
    }
    let first = dir.write(&good);
    let files = split_files(&first).unwrap();
    let e = refusal(&files[1]);
    assert_eq!(e.code, Code::Invalid);
    assert!(e.to_string().contains("file 2 of 3"), "{e}");
    // Nobody can tell the names of the others from this one.
    let renamed = dir.0.join("model.gguf");
    std::fs::copy(&first, &renamed).unwrap();
    assert_eq!(refusal(&renamed).code, Code::GgufCorrupt);
    std::fs::write(&files[1], b"GGUF, but not for long").unwrap();
    let e = refusal(&first);
    assert_eq!(e.code, Code::GgufCorrupt);
    assert!(e.to_string().contains("m-00002-of-00003.gguf"), "{e}");
    std::fs::remove_file(&files[1]).unwrap();
    let e = refusal(&first);
    assert_eq!(e.code, Code::NotFound);
    assert!(e.to_string().contains("shard 2 of 3 of the model (m-00002-of-00003.gguf): file not found"), "{e}");
}

#[test]
fn only_names_of_first_files_have_others() {
    let names = |n: &str| split_files(Path::new(n)).map(|f| f.len());
    assert_eq!(names("a/m-00001-of-00012.gguf"), Some(12));
    for n in
        ["m.gguf", "m-00002-of-00012.gguf", "m-00001-of-00000.gguf", "m-00001-of-12.gguf", "m-00001-of-+0012.gguf", "m-00001-of-00012", ""]
    {
        assert_eq!(names(n), None, "{n}");
    }
}
