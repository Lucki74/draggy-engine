//! Model manager: local library, Hugging Face search, resumable downloads with
//! SHA-256 verification. Network access happens only when the user asks for it.

use infer_core::gguf::{split_files, Gguf};
use infer_core::{Code, Error, Result};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fs::{File, OpenOptions, TryLockError};
use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

pub const HF_BASE: &str = "https://huggingface.co";

#[derive(Debug, Clone)]
pub struct LocalModel {
    pub path: PathBuf,
    pub size: u64,
    /// Dominant tensor type for GGUF files, "safetensors" otherwise.
    pub quant: String,
    pub arch: String,
    /// Whether the file has a chat template.
    pub chat: bool,
}

/// Lists models directly inside `dir` and one level below. One that is split into several files counts once.
pub fn library(dir: &Path) -> Vec<LocalModel> {
    let mut out = Vec::new();
    let mut stack = vec![(dir.to_path_buf(), 0)];
    while let Some((d, depth)) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            let Ok(md) = e.metadata() else { continue };
            if md.is_dir() && depth < 2 {
                stack.push((p, depth + 1));
                continue;
            }
            let ext = p.extension().and_then(|x| x.to_str()).unwrap_or("").to_ascii_lowercase();
            match ext.as_str() {
                "gguf" => {
                    let (quant, arch, size, chat) = match Gguf::open(&p) {
                        // Only a vocabulary, which can't run.
                        Ok(g) if g.tensors.is_empty() => continue,
                        Ok(g) => {
                            let mut counts = std::collections::HashMap::new();
                            for t in &g.tensors {
                                *counts.entry(t.ty.name()).or_insert(0usize) += t.n_elements() as usize;
                            }
                            let q = counts.into_iter().max_by_key(|(_, n)| *n).map(|(k, _)| k.to_string()).unwrap_or_default();
                            let arch = g.get_str("general.architecture").unwrap_or("").to_string();
                            (q, arch, g.size(), g.get_str("tokenizer.chat_template").is_some())
                        }
                        Err(_) => ("unreadable".into(), String::new(), md.len(), false),
                    };
                    out.push(LocalModel { path: p, size, quant, arch, chat });
                }
                "safetensors" => {
                    out.push(LocalModel { path: p, size: md.len(), quant: "safetensors".into(), arch: String::new(), chat: false })
                }
                _ => {}
            }
        }
    }
    let rest: Vec<PathBuf> = out.iter().filter_map(|m| split_files(&m.path)).flat_map(|f| f.into_iter().skip(1)).collect();
    out.retain(|m| !rest.contains(&m.path));
    out.sort_by(|a, b| a.path.cmp(&b.path));
    out
}

/// Deletes one model, with all of its files if `file` is the first of several. Refuses paths outside `models_dir`.
pub fn remove(models_dir: &Path, file: &Path) -> Result<Vec<PathBuf>> {
    let root = std::fs::canonicalize(models_dir)?;
    let target = std::fs::canonicalize(file)?;
    if !target.starts_with(&root) || target == root {
        return Err(Error::new(Code::Invalid, "that file is not inside the models folder"));
    }
    let files = split_files(&target).unwrap_or_else(|| vec![target]);
    let there: Vec<PathBuf> = files.into_iter().filter(|f| f.is_file()).collect();
    if there.is_empty() {
        return Err(Error::new(Code::NotFound, "that is a folder, not a model file"));
    }
    there.iter().try_for_each(std::fs::remove_file)?;
    Ok(there)
}

fn net_err(e: impl std::fmt::Display) -> Error {
    Error::new(Code::Download, "network request failed, check your connection").with_detail(e.to_string())
}

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(15))
        .timeout_read(Duration::from_secs(60))
        .user_agent("draggy-engine")
        .build()
}

#[derive(Debug, Clone)]
pub struct HubModel {
    pub id: String,
    pub downloads: u64,
    pub likes: u64,
}

pub fn search(base: &str, query: &str, limit: usize) -> Result<Vec<HubModel>> {
    let url = format!("{base}/api/models");
    let v: Value = agent()
        .get(&url)
        .query("search", query)
        .query("filter", "gguf")
        .query("sort", "downloads")
        .query("direction", "-1")
        .query("limit", &limit.to_string())
        .call()
        .map_err(net_err)?
        .into_json()
        .map_err(net_err)?;
    Ok(v.as_array()
        .map(|a| {
            a.iter()
                .filter_map(|m| {
                    Some(HubModel {
                        id: m["id"].as_str()?.to_string(),
                        downloads: m["downloads"].as_u64().unwrap_or(0),
                        likes: m["likes"].as_u64().unwrap_or(0),
                    })
                })
                .collect()
        })
        .unwrap_or_default())
}

#[derive(Debug, Clone)]
pub struct RepoFile {
    pub path: String,
    pub size: u64,
    pub sha256: Option<String>,
}

/// Model files of a repository with sizes and the SHA-256 Hugging Face stores for large files.
pub fn repo_files(base: &str, repo: &str) -> Result<Vec<RepoFile>> {
    let url = format!("{base}/api/models/{}/tree/main?recursive=1", escaped(repo));
    let v: Value = agent().get(&url).call().map_err(net_err)?.into_json().map_err(net_err)?;
    let mut out = Vec::new();
    for f in v.as_array().ok_or_else(|| Error::new(Code::Download, "unexpected reply from the model hub"))? {
        if f["type"] != "file" {
            continue;
        }
        let Some(path) = f["path"].as_str() else { continue };
        if !(path.ends_with(".gguf") || path.ends_with(".safetensors") || path.ends_with(".json")) {
            continue;
        }
        let sha = f["lfs"]["oid"].as_str().map(String::from);
        out.push(RepoFile { path: path.to_string(), size: f["lfs"]["size"].as_u64().or(f["size"].as_u64()).unwrap_or(0), sha256: sha });
    }
    Ok(out)
}

/// A path for an address. A `#` or `?` in a name would end the path there, and a `%` would change the name.
fn escaped(path: &str) -> String {
    let plain = |b: u8| b.is_ascii_alphanumeric() || b"/-._~".contains(&b);
    path.bytes().map(|b| if plain(b) { char::from(b).to_string() } else { format!("%{b:02X}") }).collect()
}

/// Strips anything that could write outside the destination folder.
fn safe_name(p: &str) -> Result<PathBuf> {
    let mut out = PathBuf::new();
    for part in p.split('/') {
        if part.is_empty() || part == "." || part == ".." || part.contains('\\') || part.contains(':') {
            return Err(Error::new(Code::Invalid, "refusing an unsafe file name from the hub").with_detail(p.to_string()));
        }
        out.push(part);
    }
    Ok(out)
}

fn sha256_file(f: &mut File) -> Result<String> {
    f.seek(SeekFrom::Start(0))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

fn busy() -> Error {
    Error::new(Code::Busy, "this file is already being downloaded")
}

/// Keeps other downloads away from a partial file for as long as it is open.
fn lock(file: File) -> Result<File> {
    match file.try_lock() {
        Err(TryLockError::WouldBlock) => Err(busy()),
        // Some file systems have no locks.
        Ok(()) | Err(TryLockError::Error(_)) => Ok(file),
    }
}

/// Downloads `url` to `dest` with resume support, then checks `size` and `sha256` when known.
/// Data goes to `dest.part` and is renamed only after verification. Only a hash can show that the start of a file and its
/// rest belong together, so without one the download starts over. `progress(done, total)` is called as bytes arrive.
pub fn download(url: &str, dest: &Path, size: u64, sha256: Option<&str>, mut progress: impl FnMut(u64, u64)) -> Result<()> {
    if let Some(dir) = dest.parent() {
        std::fs::create_dir_all(dir)?;
    }
    // Nothing to fetch when the file is there and its hash shows that it is this version.
    if let Some(want) = sha256.filter(|_| size > 0 && std::fs::metadata(dest).is_ok_and(|m| m.len() == size)) {
        if sha256_file(&mut File::open(dest)?)?.eq_ignore_ascii_case(want) {
            progress(size, size);
            return Ok(());
        }
    }
    let part = PathBuf::from(format!("{}.part", dest.display()));
    let begun = match OpenOptions::new().read(true).write(true).open(&part) {
        Err(e) if e.kind() == ErrorKind::NotFound => None,
        file => Some(lock(file?)?),
    };
    // Asked by name, as another download may just have given the file its final one.
    let have = if begun.is_some() { std::fs::metadata(&part)?.len() } else { 0 };
    // More than the whole file has can only be left of another version.
    let have = if sha256.is_none() || size > 0 && have > size { 0 } else { have };
    if size > 0 {
        let need = size.saturating_sub(have);
        if let Some(free) = infer_core::hardware::free_disk(dest.parent().unwrap_or(Path::new("."))) {
            if free < need + (64 << 20) {
                return Err(Error::new(
                    Code::DiskFull,
                    format!("not enough free disk space: need {} MiB, have {} MiB", need >> 20, free >> 20),
                ));
            }
        }
    }
    let mut req = agent().get(url);
    if have > 0 {
        req = req.set("Range", &format!("bytes={have}-"));
    }
    let (resp, mut file) = match (req.call(), begun) {
        (Ok(r), Some(file)) => (r, file),
        // Only now, so that a download that never began leaves no file.
        (Ok(r), None) => match OpenOptions::new().read(true).write(true).create_new(true).open(&part) {
            Err(e) if e.kind() == ErrorKind::AlreadyExists => return Err(busy()),
            file => (r, lock(file?)?),
        },
        // the partial file is already complete, so the server refuses a range past the end
        (Err(ureq::Error::Status(416, _)), Some(file)) if have > 0 => {
            return finish(file, &part, dest, size, sha256, have, &mut progress);
        }
        (Err(e), _) => return Err(net_err(e)),
    };
    // Any other status means that the server ignored the range, so start over.
    let start = if resp.status() == 206 { have } else { 0 };
    file.set_len(start)?;
    file.seek(SeekFrom::Start(start))?;
    let total = if size > 0 { size } else { start + resp.header("Content-Length").and_then(|v| v.parse::<u64>().ok()).unwrap_or(0) };
    // One byte more than expected is enough to see that it is the wrong file.
    let most = if size > 0 { (size - start.min(size)).saturating_add(1) } else { u64::MAX };
    let mut r = resp.into_reader().take(most);
    let mut buf = vec![0u8; 256 * 1024];
    let mut done = start;
    loop {
        let n = r.read(&mut buf).map_err(net_err)?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        done += n as u64;
        progress(done, total);
    }
    file.sync_all()?;
    finish(file, &part, dest, size, sha256, done, &mut progress)
}

fn finish(
    mut file: File,
    part: &Path,
    dest: &Path,
    size: u64,
    sha256: Option<&str>,
    done: u64,
    progress: &mut impl FnMut(u64, u64),
) -> Result<()> {
    let len = file.metadata()?.len();
    if size > 0 && len > size {
        std::fs::remove_file(part)?;
        return Err(Error::new(Code::Download, "the server sent more than the file should have, so it was deleted")
            .with_detail(format!("expected {size} bytes")));
    }
    if size > 0 && len != size {
        return Err(
            Error::new(Code::Download, "download ended early, run the same command again").with_detail(format!("{len} of {size} bytes"))
        );
    }
    if let Some(want) = sha256 {
        let got = sha256_file(&mut file)?;
        if !got.eq_ignore_ascii_case(want) {
            let _ = std::fs::remove_file(part);
            return Err(Error::new(Code::Checksum, "downloaded file failed its checksum and was deleted")
                .with_detail(format!("expected {want}, got {got}")));
        }
    }
    std::fs::rename(part, dest)?;
    progress(done.max(len), len);
    Ok(())
}

/// Downloads `name` from a Hugging Face repository into `models_dir/<repo>/`. `files` is what the repository holds. For the
/// first file of a split model the others come along, and `progress` counts them all together.
pub fn pull(
    base: &str,
    repo: &str,
    files: &[RepoFile],
    name: &str,
    models_dir: &Path,
    mut progress: impl FnMut(u64, u64),
) -> Result<PathBuf> {
    let (folder, last) = name.split_at(name.rfind('/').map_or(0, |i| i + 1));
    let names = match split_files(Path::new(last)) {
        Some(parts) => parts.iter().map(|p| format!("{folder}{}", p.display())).collect(),
        None => vec![name.to_string()],
    };
    // Every file has to be there before the first one is fetched.
    let wanted = names
        .iter()
        .map(|n| {
            let missing = || Error::new(Code::NotFound, "that file is not in the repository").with_detail(n.clone());
            files.iter().find(|f| f.path == *n).ok_or_else(missing)
        })
        .collect::<Result<Vec<_>>>()?;
    let total: u64 = wanted.iter().map(|f| f.size).sum();
    let folder = models_dir.join(repo.replace('/', "__"));
    let (mut before, mut first) = (0, None);
    for file in wanted {
        let dest = folder.join(safe_name(&file.path)?);
        let url = format!("{base}/{}/resolve/main/{}", escaped(repo), escaped(&file.path));
        download(&url, &dest, file.size, file.sha256.as_deref(), |done, of| progress(before + done, total.max(of)))?;
        before += file.size;
        first.get_or_insert(dest);
    }
    first.ok_or_else(|| Error::new(Code::NotFound, "that file is not in the repository"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;

    /// Serves `data` once per connection, honouring `Range: bytes=N-`; `cut` drops the connection early.
    /// The thread returns the first line of the request.
    fn serve(data: Vec<u8>, honour_range: bool, cut: Option<usize>) -> (String, std::thread::JoinHandle<String>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/f", l.local_addr().unwrap());
        let h = std::thread::spawn(move || {
            // skip connections that close before sending a request
            let (mut s, mut rd, start, first) = loop {
                let (s, _) = l.accept().unwrap();
                let mut rd = BufReader::new(s.try_clone().unwrap());
                let mut start = 0usize;
                let mut line = String::new();
                let mut first = None;
                while rd.read_line(&mut line).unwrap_or(0) > 2 {
                    first.get_or_insert_with(|| line.trim().to_string());
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("range: bytes=") {
                        start = v.trim().trim_end_matches('-').parse().unwrap();
                    }
                    line.clear();
                }
                if let Some(first) = first {
                    break (s, rd, start, first);
                }
            };
            // Small pieces: on Windows one large write over loopback sometimes never arrives and the connection resets.
            let mut out = Vec::new();
            if start >= data.len() && honour_range {
                out.extend_from_slice(b"HTTP/1.1 416 Range Not Satisfiable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
            } else if start > 0 && honour_range {
                let body = &data[start..];
                out.extend_from_slice(
                    format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {}-{}/{}\r\nConnection: close\r\n\r\n",
                        body.len(),
                        start,
                        data.len() - 1,
                        data.len()
                    )
                    .as_bytes(),
                );
                out.extend_from_slice(body);
            } else {
                out.extend_from_slice(format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", data.len()).as_bytes());
                out.extend_from_slice(&data[..cut.unwrap_or(data.len())]);
            }
            for c in out.chunks(1024) {
                let _ = s.write_all(c);
            }
            // hang up, then wait until the client has read everything and does the same
            let _ = s.shutdown(std::net::Shutdown::Write);
            // set on the handle that reads: Windows doesn't share it between clones
            let _ = rd.get_ref().set_read_timeout(Some(std::time::Duration::from_secs(5)));
            let _ = rd.read(&mut [0u8; 1]);
            first
        });
        (url, h)
    }

    fn tmp(name: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("draggy-dl-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    fn sha(d: &[u8]) -> String {
        Sha256::digest(d).iter().map(|b| format!("{b:02x}")).collect()
    }

    fn payload() -> Vec<u8> {
        (0..40_000u32).map(|i| (i * 31 % 251) as u8).collect()
    }

    #[test]
    fn pulls_every_file_of_a_split_model() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", l.local_addr().unwrap());
        // Answers each request with the path it asked for.
        let h = std::thread::spawn(move || {
            let mut asked = Vec::new();
            while asked.len() < 2 {
                let mut s = l.accept().unwrap().0;
                let mut lines = BufReader::new(s.try_clone().unwrap()).lines().map_while(|l| l.ok());
                let Some(first) = lines.next() else { continue };
                lines.find(|l| l.is_empty());
                let path = first.split(' ').nth(1).unwrap().to_string();
                write!(s, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{path}", path.len()).unwrap();
                asked.push(path);
            }
            asked
        });
        let names = ["q/m-00001-of-00002.gguf", "q/m-00002-of-00002.gguf"];
        let paths = names.map(|n| format!("/o/r/resolve/main/{n}"));
        let files: Vec<RepoFile> =
            names.iter().zip(&paths).map(|(n, p)| RepoFile { path: n.to_string(), size: p.len() as u64, sha256: None }).collect();
        let dir = tmp("pull-split");
        // Nothing is fetched when a part is missing.
        assert_eq!(pull(&base, "o/r", &files[..1], names[0], &dir, |_, _| {}).unwrap_err().code, Code::NotFound);
        let mut last = (0, 0);
        let dest = pull(&base, "o/r", &files, names[0], &dir, |done, total| last = (done, total)).unwrap();
        assert_eq!(h.join().unwrap(), paths);
        assert_eq!(dest, dir.join("o__r").join("q").join("m-00001-of-00002.gguf"));
        assert_eq!(std::fs::read_to_string(dir.join("o__r/q/m-00002-of-00002.gguf")).unwrap(), paths[1]);
        let all = files.iter().map(|f| f.size).sum();
        assert_eq!(last, (all, all));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn downloads_and_verifies() {
        let d = payload();
        let dir = tmp("ok");
        let (url, h) = serve(d.clone(), true, None);
        let mut last = 0;
        download(&url, &dir.join("m.gguf"), d.len() as u64, Some(&sha(&d)), |done, _| last = done).unwrap();
        h.join().unwrap();
        assert_eq!(std::fs::read(dir.join("m.gguf")).unwrap(), d);
        assert_eq!(last, d.len() as u64);
        assert!(!dir.join("m.gguf.part").exists());
    }

    #[test]
    fn resumes_after_interruption() {
        let d = payload();
        let dir = tmp("resume");
        let (url, h) = serve(d.clone(), true, Some(15_000));
        // the server hangs up after 15,000 bytes
        let first = download(&url, &dir.join("m.gguf"), d.len() as u64, Some(&sha(&d)), |_, _| {});
        h.join().unwrap();
        let e = first.unwrap_err();
        assert!(e.detail.contains("closed before all bytes were read"), "the hangup went unnoticed: {}", e.detail);
        let have = std::fs::metadata(dir.join("m.gguf.part")).unwrap().len();
        assert!(have > 0 && have < d.len() as u64);
        let (url, h) = serve(d.clone(), true, None);
        download(&url, &dir.join("m.gguf"), d.len() as u64, Some(&sha(&d)), |_, _| {}).unwrap();
        h.join().unwrap();
        assert_eq!(std::fs::read(dir.join("m.gguf")).unwrap(), d);
    }

    #[test]
    fn restarts_when_server_ignores_range() {
        let d = payload();
        let dir = tmp("norange");
        std::fs::write(dir.join("m.gguf.part"), &d[..1000]).unwrap();
        let (url, h) = serve(d.clone(), false, None);
        download(&url, &dir.join("m.gguf"), d.len() as u64, Some(&sha(&d)), |_, _| {}).unwrap();
        h.join().unwrap();
        assert_eq!(std::fs::read(dir.join("m.gguf")).unwrap(), d);
    }

    #[test]
    fn never_joins_two_versions_of_a_file() {
        let d = payload();
        let dir = tmp("versions");
        // The start of an older version without a hash that would show it, then an older version that was longer.
        for (old, hash) in [(1000, None), (d.len() + 10, Some(sha(&d)))] {
            let _ = std::fs::remove_file(dir.join("m.gguf"));
            std::fs::write(dir.join("m.gguf.part"), vec![7; old]).unwrap();
            let (url, h) = serve(d.clone(), true, None);
            download(&url, &dir.join("m.gguf"), d.len() as u64, hash.as_deref(), |_, _| {}).unwrap();
            h.join().unwrap();
            assert!(std::fs::read(dir.join("m.gguf")).unwrap() == d, "{old} old bytes");
        }
    }

    #[test]
    fn a_complete_partial_file_is_only_checked() {
        let d = payload();
        let dir = tmp("complete");
        std::fs::write(dir.join("m.gguf.part"), &d).unwrap();
        let (url, h) = serve(d.clone(), true, None);
        download(&url, &dir.join("m.gguf"), d.len() as u64, Some(&sha(&d)), |_, _| {}).unwrap();
        h.join().unwrap();
        assert!(std::fs::read(dir.join("m.gguf")).unwrap() == d);
    }

    #[test]
    fn two_downloads_of_a_file_do_not_mix() {
        let d = payload();
        let dir = tmp("two");
        let get =
            |url: &str, progress: &mut dyn FnMut(u64, u64)| download(url, &dir.join("m.gguf"), d.len() as u64, Some(&sha(&d)), progress);
        let (url, h) = serve(d.clone(), true, None);
        let mut other = None;
        // The second one starts while the first one runs.
        let first = get(&url, &mut |_, _| {
            other.get_or_insert_with(|| {
                let (url, _) = serve(d.clone(), true, None);
                get(&url, &mut |_, _| {})
            });
        });
        h.join().unwrap();
        let e = other.unwrap().expect_err("both ran");
        assert!(e.code == Code::Busy, "{e}");
        first.unwrap();
        assert!(std::fs::read(dir.join("m.gguf")).unwrap() == d);
    }

    #[test]
    fn asks_for_a_file_by_its_whole_name() {
        let d = payload();
        let dir = tmp("name");
        let names = [
            ("sub dir/m-1.2_Q4.gguf", "sub%20dir/m-1.2_Q4.gguf"),
            ("a#1.gguf", "a%231.gguf"),
            ("50%25.gguf", "50%2525.gguf"),
            ("é+&.gguf", "%C3%A9%2B%26.gguf"),
            // Windows has no such names.
            #[cfg(not(windows))]
            ("what?.gguf", "what%3F.gguf"),
        ];
        for (name, asked) in names {
            let (url, h) = serve(d.clone(), true, None);
            let file = RepoFile { path: name.into(), size: d.len() as u64, sha256: Some(sha(&d)) };
            let dest = pull(url.trim_end_matches("/f"), "some/repo", &[file], name, &dir, |_, _| {}).unwrap();
            assert_eq!(h.join().unwrap(), format!("GET /some/repo/resolve/main/{asked} HTTP/1.1"));
            assert!(dest == dir.join("some__repo").join(name) && std::fs::read(&dest).unwrap() == d, "{name}");
        }
    }

    #[test]
    fn a_download_that_never_began_leaves_nothing() {
        let dir = tmp("nothing");
        for (size, code) in [(5, Code::Download), (u64::MAX / 2, Code::DiskFull)] {
            let e = download("http://127.0.0.1:1/f", &dir.join("m.gguf"), size, None, |_, _| {}).unwrap_err();
            assert_eq!(e.code, code);
            assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0, "{e}");
        }
    }

    #[test]
    fn a_download_that_began_first_goes_on() {
        let dir = tmp("first");
        let part = dir.join("m.gguf.part");
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/f", l.local_addr().unwrap());
        std::thread::scope(|s| {
            s.spawn(|| {
                let (mut s, _) = l.accept().unwrap();
                let mut head = BufReader::new(s.try_clone().unwrap()).lines();
                while head.next().is_some_and(|l| !l.unwrap().is_empty()) {}
                // Another download starts while this one waits for its answer.
                std::fs::write(&part, b"theirs").unwrap();
                let _ = s.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: close\r\n\r\nours");
            });
            let e = download(&url, &dir.join("m.gguf"), 4, None, |_, _| {}).unwrap_err();
            assert!(e.code == Code::Busy, "{e}");
        });
        assert_eq!(std::fs::read(&part).unwrap(), b"theirs");
    }

    #[test]
    fn a_file_that_is_there_is_not_fetched_again() {
        let d = payload();
        let dir = tmp("there");
        std::fs::write(dir.join("m.gguf"), &d).unwrap();
        let mut last = 0;
        // Nothing listens at this address.
        download("http://127.0.0.1:1/f", &dir.join("m.gguf"), d.len() as u64, Some(&sha(&d)), |done, _| last = done).unwrap();
        assert_eq!(last, d.len() as u64);
        // Another version of the same size is fetched.
        std::fs::write(dir.join("m.gguf"), vec![7; d.len()]).unwrap();
        let (url, h) = serve(d.clone(), true, None);
        download(&url, &dir.join("m.gguf"), d.len() as u64, Some(&sha(&d)), |_, _| {}).unwrap();
        h.join().unwrap();
        assert!(std::fs::read(dir.join("m.gguf")).unwrap() == d);
    }

    #[test]
    fn bad_checksum_deletes_file() {
        let d = payload();
        let dir = tmp("bad");
        let (url, h) = serve(d.clone(), true, None);
        let e = download(&url, &dir.join("m.gguf"), d.len() as u64, Some(&"0".repeat(64)), |_, _| {}).unwrap_err();
        h.join().unwrap();
        assert_eq!(e.code, Code::Checksum);
        assert!(!dir.join("m.gguf").exists() && !dir.join("m.gguf.part").exists());
    }

    #[test]
    fn stops_when_the_server_sends_too_much() {
        let d = payload();
        let dir = tmp("more");
        let mut most = 0;
        // The second time the server goes on from a partial file.
        for have in [0, 1000] {
            if have > 0 {
                std::fs::write(dir.join("m.gguf.part"), &d[..have]).unwrap();
            }
            let (url, h) = serve(d.clone(), true, None);
            let e = download(&url, &dir.join("m.gguf"), 5000, None, |done, _| most = most.max(done)).unwrap_err();
            h.join().unwrap();
            assert!(e.code == Code::Download && e.message.contains("more than"), "{e}");
            assert_eq!(most, 5001);
            assert!(!dir.join("m.gguf").exists() && !dir.join("m.gguf.part").exists());
        }
    }

    #[test]
    fn refuses_when_disk_too_small() {
        let dir = tmp("full");
        let e = download("http://127.0.0.1:1/f", &dir.join("m.gguf"), u64::MAX / 2, None, |_, _| {}).unwrap_err();
        assert_eq!(e.code, Code::DiskFull);
    }

    #[test]
    fn rejects_path_traversal() {
        assert!(safe_name("../x.gguf").is_err());
        assert!(safe_name("a/../../x").is_err());
        assert!(safe_name("C:/x").is_err());
        assert_eq!(safe_name("sub/x.gguf").unwrap(), PathBuf::from("sub").join("x.gguf"));
    }

    #[test]
    fn library_lists_and_remove_is_confined() {
        let dir = tmp("lib");
        std::fs::write(dir.join("a.safetensors"), b"x").unwrap();
        std::fs::write(dir.join("notes.txt"), b"x").unwrap();
        // Version 3 with neither tensors nor settings.
        std::fs::write(dir.join("vocabulary.gguf"), [&b"GGUF\x03\0\0\0"[..], &[0; 16]].concat()).unwrap();
        let l = library(&dir);
        assert_eq!(l.len(), 1);
        let outside = tmp("outside").join("o.gguf");
        std::fs::write(&outside, b"x").unwrap();
        assert!(remove(&dir, &outside).is_err());
        assert!(outside.exists());
        std::fs::create_dir(dir.join("repo")).unwrap();
        assert!(remove(&dir, &dir.join("repo")).is_err(), "nothing would be deleted");
        remove(&dir, &dir.join("a.safetensors")).unwrap();
        assert!(library(&dir).is_empty());
    }

    #[test]
    fn library_says_which_models_can_chat() {
        let dir = tmp("chat");
        let text = |s: &str| [&(s.len() as u64).to_le_bytes()[..], s.as_bytes()].concat();
        let write = |name: &str, key: &str| {
            let mut b = b"GGUF\x03\0\0\0".to_vec();
            b.extend([1u64, 1].map(u64::to_le_bytes).concat());
            // One string setting, then one F32 tensor of one element.
            b.extend(text(key));
            b.extend(8u32.to_le_bytes());
            b.extend(text("x"));
            b.extend(text("t"));
            b.extend(1u32.to_le_bytes());
            b.extend(1u64.to_le_bytes());
            b.extend([0; 4 + 8]);
            b.resize(b.len().next_multiple_of(32) + 4, 0);
            std::fs::write(dir.join(name), b).unwrap();
        };
        write("a.gguf", "general.name");
        write("b.gguf", "tokenizer.chat_template");
        assert_eq!(library(&dir).iter().map(|m| m.chat).collect::<Vec<_>>(), [false, true]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_model_in_several_files_counts_once() {
        let dir = tmp("split");
        let name = |i: usize| dir.join(format!("m-0000{i}-of-00003.gguf"));
        for i in 1..=3 {
            std::fs::write(name(i), b"x").unwrap();
        }
        // The rest of a model without its first file is still shown, so that it can be deleted.
        std::fs::write(dir.join("n-00002-of-00002.gguf"), b"x").unwrap();
        let listed = || library(&dir).into_iter().map(|m| m.path).collect::<Vec<_>>();
        assert_eq!(listed(), [name(1), dir.join("n-00002-of-00002.gguf")]);
        assert_eq!(remove(&dir, &name(1)).unwrap().len(), 3);
        assert_eq!(listed(), [dir.join("n-00002-of-00002.gguf")]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn library_reads_gguf_quant() {
        let Some(m) = std::env::var_os("DRAGGY_TEST_MODEL") else { return };
        let dir = tmp("gg");
        std::fs::copy(&m, dir.join("m.gguf")).unwrap();
        let l = library(&dir);
        assert_eq!(l.len(), 1);
        assert!(!l[0].quant.is_empty() && !l[0].arch.is_empty());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
