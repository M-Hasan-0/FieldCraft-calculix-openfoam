//! Unified typed errors and preflight validation diagnostics for external solvers.

use serde::Serialize;
use thiserror::Error;

/// Severity level for a preflight validation diagnostic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Error,
    Warning,
}

/// Structured, actionable validation diagnostic pointing to the exact B-rep entity or field.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ValidationDiagnostic {
    pub severity: Severity,
    pub code: &'static str,
    pub target_entity: Option<String>,
    pub message: String,
    pub remediation: String,
}

impl ValidationDiagnostic {
    /// Construct an error-level diagnostic.
    pub fn error(
        code: &'static str,
        target_entity: Option<String>,
        message: impl Into<String>,
        remediation: impl Into<String>,
    ) -> Self {
        Self {
            severity: Severity::Error,
            code,
            target_entity,
            message: message.into(),
            remediation: remediation.into(),
        }
    }

    /// Construct a warning-level diagnostic.
    pub fn warning(
        code: &'static str,
        target_entity: Option<String>,
        message: impl Into<String>,
        remediation: impl Into<String>,
    ) -> Self {
        Self {
            severity: Severity::Warning,
            code,
            target_entity,
            message: message.into(),
            remediation: remediation.into(),
        }
    }
}

/// Unified error type across all external solver bridges.
#[derive(Debug, Error)]
pub enum SolverError {
    #[error("Toolchain binary '{binary}' not found. Checked paths: {searched:?}")]
    ToolchainNotFound {
        binary: String,
        searched: Vec<String>,
    },

    #[error("Case validation failed with {0} error(s)")]
    ValidationFailed(usize, Vec<ValidationDiagnostic>),

    #[error("Mesh conversion error on entity '{entity}': {details}")]
    MeshConversion { entity: String, details: String },

    #[error("I/O error writing case file '{path}': {source}")]
    CaseIo {
        path: String,
        #[source]
        source: std::io::Error,
    },

    #[error("Solver exited with non-zero status {code}. Tail of stderr:\n{stderr_tail}")]
    ExecutionFailed { code: i32, stderr_tail: String },

    #[error("Result parse error in '{file}' at line {line}: {message}")]
    ResultParse {
        file: String,
        line: usize,
        message: String,
    },

    #[error("Solver execution was cancelled by user")]
    Cancelled,
}

impl SolverError {
    /// Helper for attaching file-path context to an I/O error.
    pub fn io(path: impl Into<String>, source: std::io::Error) -> Self {
        Self::CaseIo {
            path: path.into(),
            source,
        }
    }

    /// Convert a slice of diagnostics into `Err(SolverError::ValidationFailed)` if any are errors.
    pub fn check_diagnostics(diagnostics: Vec<ValidationDiagnostic>) -> Result<Vec<ValidationDiagnostic>, Self> {
        let error_count = diagnostics.iter().filter(|d| d.severity == Severity::Error).count();
        if error_count > 0 {
            Err(Self::ValidationFailed(error_count, diagnostics))
        } else {
            Ok(diagnostics)
        }
    }
}
