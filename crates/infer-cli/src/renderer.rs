//! Renders chat templates in a program of its own. A template comes with a model file, and nobody can say from outside
//! how long one step of it takes or how much memory it fills. A program of its own can be ended at any time.

use infer_core::template::ChatTemplate;
use infer_core::{hardware, Code, Error, Result};
use minijinja::value::Value as Var;
use serde::de::DeserializeOwned;
use serde_json::{json, Value};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// The hidden command that runs [`serve`]. After it come the seconds one request may take.
pub const COMMAND: &str = "render-templates";
/// A little more than a template gives itself, because it can say better why it ends.
const MAX_SECONDS: u64 = 25;
/// The largest request fills about a tenth of it.
const MAX_MEMORY: u64 = 2 << 30;
/// With more than this left over from a request, the next one gets a new program.
const KEEP_MEMORY: u64 = 256 << 20;
const LOOK: Duration = Duration::from_millis(5);
const TOO_SLOW: i32 = 3;
const TOO_LARGE: i32 = 4;
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// The program that runs now. An update can replace its file while the server runs, and the new one may speak another
/// protocol. Linux keeps a way to the old one.
fn this_program() -> io::Result<PathBuf> {
    if cfg!(target_os = "linux") {
        return Ok("/proc/self/exe".into());
    }
    std::env::current_exe()
}

struct Program {
    child: Child,
    to: BufWriter<ChildStdin>,
    from: BufReader<ChildStdout>,
}

impl Program {
    fn start(template: &ChatTemplate) -> io::Result<Program> {
        let mut command = Command::new(this_program()?);
        // It never writes to the log, because its messages could quote a conversation.
        command.args([COMMAND, &MAX_SECONDS.to_string()]).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
        #[cfg(windows)]
        std::os::windows::process::CommandExt::creation_flags(&mut command, CREATE_NO_WINDOW);
        let mut child = command.spawn()?;
        let (to, from) = (child.stdin.take().expect("it is piped"), child.stdout.take().expect("it is piped"));
        let mut program = Program { child, to: BufWriter::new(to), from: BufReader::new(from) };
        send(&mut program.to, &json!([template.source(), template.bos_token, template.eos_token]).to_string())?;
        Ok(program)
    }

    fn ask(&mut self, vars: &str) -> io::Result<Value> {
        send(&mut self.to, vars)?;
        receive(&mut self.from)
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub struct Renderer {
    template: ChatTemplate,
    /// Waits for the next request.
    program: Mutex<Option<Program>>,
}

impl Renderer {
    pub fn new(template: ChatTemplate) -> Renderer {
        Renderer { template, program: Mutex::default() }
    }

    pub fn template(&self) -> &ChatTemplate {
        &self.template
    }

    /// Renders with the variables of `vars`, which hold at least `messages`.
    pub fn render(&self, vars: Value) -> Result<String> {
        let json = vars.to_string();
        drop(vars);
        let mut place = self.program.lock().unwrap_or_else(|e| e.into_inner());
        let mut waited = place.take();
        loop {
            let old = waited.is_some();
            let fail = |e: io::Error| Error::new(Code::Template, "the chat template can't run").with_detail(e.to_string());
            let mut program = waited.take().map_or_else(|| Program::start(&self.template), Ok).map_err(fail)?;
            let reply = match program.ask(&json) {
                Ok(reply) => reply,
                Err(e) => match program.child.wait().ok().and_then(|s| s.code()) {
                    Some(TOO_SLOW) => return Err(Error::new(Code::Template, "the chat template takes too long")),
                    Some(TOO_LARGE) => return Err(Error::new(Code::Template, "the chat template takes too much memory")),
                    // It ended while it waited, so the request is not to blame.
                    _ if old => continue,
                    _ => return Err(fail(e)),
                },
            };
            *place = Some(program);
            let text = |v: &Value| v.as_str().unwrap_or_default().to_string();
            return match &reply {
                Value::String(_) => Ok(text(&reply)),
                _ => Err(Error::new(Code::Template, text(&reply[0])).with_detail(text(&reply[1]))),
            };
        }
    }
}

fn send(to: &mut impl Write, json: &str) -> io::Result<()> {
    to.write_all(&(json.len() as u64).to_le_bytes())?;
    to.write_all(json.as_bytes())?;
    to.flush()
}

fn receive<T: DeserializeOwned>(from: &mut impl Read) -> io::Result<T> {
    let mut size = [0; 8];
    from.read_exact(&mut size)?;
    let mut json = Vec::new();
    from.take(u64::from_le_bytes(size)).read_to_end(&mut json)?;
    // It comes from this program, which has already checked how deep the request is.
    let mut reader = serde_json::Deserializer::from_slice(&json);
    reader.disable_recursion_limit();
    Ok(T::deserialize(&mut reader)?)
}

/// Runs in the program of its own: reads a template, then variables for it until there are no more.
pub fn serve(seconds: Option<u64>) -> io::Result<()> {
    let most = Duration::from_secs(seconds.unwrap_or(MAX_SECONDS));
    let (mut from, mut to) = (BufReader::new(io::stdin().lock()), BufWriter::new(io::stdout().lock()));
    let first: Value = receive(&mut from)?;
    let part = |i: usize| first[i].as_str().unwrap_or_default();
    let template = ChatTemplate::new(part(0), part(1), part(2)).map_err(io::Error::other)?;
    while let Ok(vars) = receive::<Var>(&mut from) {
        let (done, wait) = channel::<()>();
        let watch = std::thread::spawn(move || {
            let start = Instant::now();
            while wait.recv_timeout(LOOK) == Err(RecvTimeoutError::Timeout) {
                if start.elapsed() > most {
                    std::process::exit(TOO_SLOW);
                }
                if hardware::own_memory() > MAX_MEMORY {
                    std::process::exit(TOO_LARGE);
                }
            }
        });
        let reply = match template.render_with(vars) {
            Ok(text) => Value::String(text),
            Err(e) => json!([e.message, e.detail]),
        };
        send(&mut to, &reply.to_string())?;
        drop(done);
        let _ = watch.join();
        if hardware::own_memory() > KEEP_MEMORY {
            break;
        }
    }
    Ok(())
}
