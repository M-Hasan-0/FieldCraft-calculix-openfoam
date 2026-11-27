//! Lock-free residual and probe telemetry channels for live UI convergence charts and JSONL logs.

use crossbeam_channel::{Receiver, Sender, bounded, unbounded};
use serde::{Deserialize, Serialize};

#[cfg(not(target_arch = "wasm32"))]
use std::fs::{File, OpenOptions};
#[cfg(not(target_arch = "wasm32"))]
use std::io::{BufWriter, Write};
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

#[cfg(not(target_arch = "wasm32"))]
use crate::error::SolverError;

/// Which standard stream a raw log line came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LogStream {
    Stdout,
    Stderr,
}

/// Structured timestamped telemetry packet streamed during solver execution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum TelemetryEvent {
    Started {
        solver: String,
        case_dir: String,
        timestamp_unix_ms: u64,
    },
    Residual {
        iteration: u64,
        time: f64,
        field: String,
        initial: f64,
        final_residual: f64,
        timestamp_unix_ms: u64,
    },
    Probe {
        iteration: u64,
        time: f64,
        name: String,
        values: Vec<f64>,
        timestamp_unix_ms: u64,
    },
    Progress {
        fraction: f64,
        message: String,
        timestamp_unix_ms: u64,
    },
    LogLine {
        stream: LogStream,
        line: String,
        timestamp_unix_ms: u64,
    },
    Completed {
        exit_code: i32,
        elapsed_secs: f64,
        cancelled: bool,
        timestamp_unix_ms: u64,
    },
}

/// Lock-free channel pair connecting a background solver runner to UI charts and telemetry sinks.
pub struct TelemetryChannel {
    pub tx: Sender<TelemetryEvent>,
    pub rx: Receiver<TelemetryEvent>,
}

impl TelemetryChannel {
    /// Create a bounded lock-free telemetry channel.
    pub fn bounded(capacity: usize) -> Self {
        let (tx, rx) = bounded(capacity.max(1));
        Self { tx, rx }
    }

    /// Create an unbounded lock-free telemetry channel.
    pub fn unbounded() -> Self {
        let (tx, rx) = unbounded();
        Self { tx, rx }
    }

    /// Split into sender and receiver handles.
    pub fn split(self) -> (Sender<TelemetryEvent>, Receiver<TelemetryEvent>) {
        (self.tx, self.rx)
    }
}

/// Current wall-clock timestamp in Unix milliseconds (returns 0 on wasm32 targets).
pub fn now_unix_ms() -> u64 {
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .ok()
            .and_then(|d| u64::try_from(d.as_millis()).ok())
            .unwrap_or(0)
    }
    #[cfg(target_arch = "wasm32")]
    {
        0
    }
}

/// Append-only writer for `telemetry.jsonl` inside a case directory.
#[cfg(not(target_arch = "wasm32"))]
pub struct TelemetryWriter {
    path: String,
    writer: BufWriter<File>,
}

#[cfg(not(target_arch = "wasm32"))]
impl TelemetryWriter {
    /// Create or truncate `telemetry.jsonl` at `path`.
    pub fn create(path: &Path) -> Result<Self, SolverError> {
        let path_str = path.display().to_string();
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)
            .map_err(|e| SolverError::io(&path_str, e))?;
        Ok(Self {
            path: path_str,
            writer: BufWriter::new(file),
        })
    }

    /// Serialize and flush a single `TelemetryEvent` as one JSONL line.
    pub fn write_event(&mut self, event: &TelemetryEvent) -> Result<(), SolverError> {
        let line = serde_json::to_string(event)
            .map_err(|e| SolverError::io(&self.path, std::io::Error::other(e)))?;
        writeln!(self.writer, "{line}").map_err(|e| SolverError::io(&self.path, e))?;
        self.writer.flush().map_err(|e| SolverError::io(&self.path, e))?;
        Ok(())
    }
}
