//! Subprocess execution manager with unbuffered log teeing, live telemetry, and graceful cancellation.

use std::collections::{BTreeMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crossbeam_channel::Sender;
use tracing::{info, warn};

use crate::error::SolverError;
use crate::telemetry::{LogStream, TelemetryEvent, TelemetryWriter, now_unix_ms};

/// Number of trailing stderr lines retained for diagnostic error reporting.
const STDERR_TAIL_CAPACITY: usize = 64;

/// Grace period after SIGTERM before force-killing a cancelled subprocess.
const CANCEL_GRACE_PERIOD: Duration = Duration::from_millis(500);

/// Self-contained specification of a prepared external solver invocation on disk.
#[derive(Debug, Clone)]
pub struct PreparedJob {
    pub solver_name: String,
    pub solver_version: String,
    pub binary: PathBuf,
    pub args: Vec<String>,
    pub working_dir: PathBuf,
    pub env: BTreeMap<String, String>,
    pub mpi_ranks: Option<u32>,
    pub mpirun_binary: Option<PathBuf>,
    pub manifest_path: PathBuf,
    pub reproduce_script_path: PathBuf,
    pub stdout_log_path: PathBuf,
    pub stderr_log_path: PathBuf,
    pub telemetry_path: PathBuf,
}

/// Summary returned after an external solver subprocess completes.
#[derive(Debug, Clone, PartialEq)]
pub struct ExecutionSummary {
    pub exit_code: i32,
    pub elapsed_secs: f64,
    pub cancelled: bool,
    pub stdout_lines: usize,
    pub stderr_lines: usize,
    pub final_residuals: BTreeMap<String, f64>,
}

/// Optional parser invoked for every stdout/stderr line to emit domain-specific telemetry events.
pub type LineParser = dyn Fn(&str, LogStream) -> Vec<TelemetryEvent> + Send + Sync;

/// Spawn and supervise a [`PreparedJob`] with strict subprocess isolation (`std::process::Command`).
pub fn execute_job(
    job: &PreparedJob,
    telemetry_tx: &Sender<TelemetryEvent>,
    cancel_flag: Arc<AtomicBool>,
    line_parser: Option<Arc<LineParser>>,
) -> Result<ExecutionSummary, SolverError> {
    let start = Instant::now();

    let (program, full_args): (PathBuf, Vec<String>) = match job.mpi_ranks.filter(|&r| r > 1) {
        Some(ranks) => {
            let mpi = job
                .mpirun_binary
                .clone()
                .unwrap_or_else(|| PathBuf::from("mpirun"));
            let mut a = vec!["-np".to_string(), ranks.to_string(), job.binary.display().to_string()];
            a.extend(job.args.iter().cloned());
            (mpi, a)
        }
        None => (job.binary.clone(), job.args.clone()),
    };

    let stdout_file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&job.stdout_log_path)
        .map_err(|e| SolverError::io(job.stdout_log_path.display().to_string(), e))?;
    let stderr_file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&job.stderr_log_path)
        .map_err(|e| SolverError::io(job.stderr_log_path.display().to_string(), e))?;

    let telemetry_writer = Arc::new(Mutex::new(TelemetryWriter::create(&job.telemetry_path)?));

    let started = TelemetryEvent::Started {
        solver: job.solver_name.clone(),
        case_dir: job.working_dir.display().to_string(),
        timestamp_unix_ms: now_unix_ms(),
    };
    emit_event(telemetry_tx, &telemetry_writer, started);

    let mut cmd = Command::new(&program);
    cmd.args(&full_args)
        .current_dir(&job.working_dir)
        .env("PWD", &job.working_dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in &job.env {
        cmd.env(k, v);
    }

    info!(
        solver = %job.solver_name,
        program = %program.display(),
        working_dir = %job.working_dir.display(),
        "spawning external solver subprocess"
    );

    let mut child = cmd
        .spawn()
        .map_err(|e| SolverError::io(program.display().to_string(), e))?;

    let child_stdout = child.stdout.take();
    let child_stderr = child.stderr.take();

    let stdout_lines = Arc::new(AtomicUsize::new(0));
    let stderr_lines = Arc::new(AtomicUsize::new(0));
    let stderr_tail: Arc<Mutex<VecDeque<String>>> = Arc::new(Mutex::new(VecDeque::with_capacity(STDERR_TAIL_CAPACITY)));
    let final_residuals: Arc<Mutex<BTreeMap<String, f64>>> = Arc::new(Mutex::new(BTreeMap::new()));

    let stdout_handle = child_stdout.map(|pipe| {
        spawn_stream_reader(
            pipe,
            stdout_file,
            LogStream::Stdout,
            telemetry_tx.clone(),
            Arc::clone(&telemetry_writer),
            Arc::clone(&stdout_lines),
            None,
            Arc::clone(&final_residuals),
            line_parser.clone(),
        )
    });

    let stderr_handle = child_stderr.map(|pipe| {
        spawn_stream_reader(
            pipe,
            stderr_file,
            LogStream::Stderr,
            telemetry_tx.clone(),
            Arc::clone(&telemetry_writer),
            Arc::clone(&stderr_lines),
            Some(Arc::clone(&stderr_tail)),
            Arc::clone(&final_residuals),
            line_parser,
        )
    });

    let mut cancelled = false;
    let exit_code = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status.code().unwrap_or(-1),
            Ok(None) => {
                if cancel_flag.load(Ordering::Relaxed) {
                    cancelled = true;
                    warn!(solver = %job.solver_name, pid = child.id(), "cancelling external solver subprocess");
                    graceful_terminate(&mut child);
                    let status = child
                        .wait()
                        .map_err(|e| SolverError::io(program.display().to_string(), e))?;
                    break status.code().unwrap_or(-1);
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(e) => return Err(SolverError::io(program.display().to_string(), e)),
        }
    };

    if let Some(h) = stdout_handle {
        let _ = h.join();
    }
    if let Some(h) = stderr_handle {
        let _ = h.join();
    }

    let elapsed_secs = start.elapsed().as_secs_f64();
    let completed = TelemetryEvent::Completed {
        exit_code,
        elapsed_secs,
        cancelled,
        timestamp_unix_ms: now_unix_ms(),
    };
    emit_event(telemetry_tx, &telemetry_writer, completed);

    let residuals = final_residuals
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();

    let summary = ExecutionSummary {
        exit_code,
        elapsed_secs,
        cancelled,
        stdout_lines: stdout_lines.load(Ordering::Relaxed),
        stderr_lines: stderr_lines.load(Ordering::Relaxed),
        final_residuals: residuals,
    };

    if cancelled {
        return Ok(summary);
    }

    if exit_code != 0 {
        let mut tail = stderr_tail
            .lock()
            .map(|q| q.iter().cloned().collect::<Vec<_>>().join("\n"))
            .unwrap_or_default();
        if tail.trim().is_empty()
            && let Ok(stdout_txt) = std::fs::read_to_string(&job.stdout_log_path)
        {
            let lines: Vec<&str> = stdout_txt.lines().collect();
            let start_idx = lines.len().saturating_sub(STDERR_TAIL_CAPACITY);
            tail = lines[start_idx..].join("\n");
        }
        return Err(SolverError::ExecutionFailed {
            code: exit_code,
            stderr_tail: tail,
        });
    }

    Ok(summary)
}

fn emit_event(
    tx: &Sender<TelemetryEvent>,
    writer: &Arc<Mutex<TelemetryWriter>>,
    event: TelemetryEvent,
) {
    if let Ok(mut guard) = writer.lock() {
        let _ = guard.write_event(&event);
    }
    let _ = tx.try_send(event);
}

#[allow(clippy::too_many_arguments)]
fn spawn_stream_reader<R: std::io::Read + Send + 'static>(
    pipe: R,
    mut log_file: File,
    stream: LogStream,
    tx: Sender<TelemetryEvent>,
    telemetry_writer: Arc<Mutex<TelemetryWriter>>,
    line_counter: Arc<AtomicUsize>,
    stderr_tail: Option<Arc<Mutex<VecDeque<String>>>>,
    final_residuals: Arc<Mutex<BTreeMap<String, f64>>>,
    line_parser: Option<Arc<LineParser>>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let mut reader = BufReader::new(pipe);
        let mut line = String::new();
        loop {
            line.clear();
            match reader.read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => {
                    let _ = log_file.write_all(line.as_bytes());
                    let _ = log_file.flush();
                    let trimmed = line.trim_end_matches(['\r', '\n']).to_string();
                    line_counter.fetch_add(1, Ordering::Relaxed);

                    if let Some(tail) = &stderr_tail
                        && let Ok(mut q) = tail.lock()
                    {
                        if q.len() >= STDERR_TAIL_CAPACITY {
                            let _ = q.pop_front();
                        }
                        q.push_back(trimmed.clone());
                    }

                    if let Some(parser) = &line_parser {
                        for ev in parser(&trimmed, stream) {
                            if let TelemetryEvent::Residual {
                                ref field,
                                final_residual,
                                ..
                            } = ev
                                && let Ok(mut map) = final_residuals.lock()
                            {
                                map.insert(field.clone(), final_residual);
                            }
                            emit_event(&tx, &telemetry_writer, ev);
                        }
                    }

                    let log_ev = TelemetryEvent::LogLine {
                        stream,
                        line: trimmed,
                        timestamp_unix_ms: now_unix_ms(),
                    };
                    emit_event(&tx, &telemetry_writer, log_ev);
                }
                Err(_) => break,
            }
        }
    })
}

/// Collect direct and indirect child PIDs of `root_pid` using `pgrep -P` (before terminating the parent,
/// so descendants cannot be reparented to PID 1 before we learn their PIDs).
#[cfg(unix)]
fn collect_descendants(root_pid: u32) -> Vec<String> {
    let mut all = Vec::new();
    let mut frontier = vec![root_pid.to_string()];
    // Bound BFS depth/count so cyclic or hostile process tables cannot loop forever.
    for _ in 0..16 {
        if frontier.is_empty() || all.len() >= 1024 {
            break;
        }
        let mut next = Vec::new();
        for ppid in frontier {
            if let Ok(out) = Command::new("pgrep").args(["-P", &ppid]).output()
                && out.status.success()
            {
                for tok in String::from_utf8_lossy(&out.stdout).split_whitespace() {
                    if tok.bytes().all(|b| b.is_ascii_digit()) {
                        let s = tok.to_string();
                        if !all.contains(&s) {
                            all.push(s.clone());
                            next.push(s);
                        }
                    }
                }
            }
        }
        frontier = next;
    }
    all
}

/// Request graceful termination (SIGTERM on Unix to the child and all recorded descendants),
/// escalating to SIGKILL if the process does not exit within [`CANCEL_GRACE_PERIOD`].
fn graceful_terminate(child: &mut std::process::Child) {
    #[cfg(unix)]
    {
        let root = child.id();
        let mut pids = vec![root.to_string()];
        pids.extend(collect_descendants(root));
        let mut term = Command::new("kill");
        term.arg("-TERM").args(&pids).stdout(Stdio::null()).stderr(Stdio::null());
        let _ = term.status();

        let deadline = Instant::now() + CANCEL_GRACE_PERIOD;
        while Instant::now() < deadline {
            if let Ok(Some(_)) = child.try_wait() {
                if pids.len() > 1 {
                    let mut cleanup = Command::new("kill");
                    cleanup.arg("-KILL").args(&pids[1..]).stdout(Stdio::null()).stderr(Stdio::null());
                    let _ = cleanup.status();
                }
                return;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let mut kill_cmd = Command::new("kill");
        kill_cmd.arg("-KILL").args(&pids).stdout(Stdio::null()).stderr(Stdio::null());
        let _ = kill_cmd.status();
    }
    let _ = child.kill();
}
