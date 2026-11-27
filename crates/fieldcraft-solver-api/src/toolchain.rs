//! Deterministic toolchain auto-discovery and login-shell environment capture for CalculiX & OpenFOAM.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::error::SolverError;

/// Discovered external solver installation metadata and captured environment variables.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolchainInfo {
    pub name: String,
    pub binary: PathBuf,
    pub version: String,
    pub install_root: Option<PathBuf>,
    /// Deterministic sorted map of captured environment variables.
    pub env: BTreeMap<String, String>,
}

impl ToolchainInfo {
    /// Return the captured environment as a standard `HashMap<String, String>`.
    pub fn env_hashmap(&self) -> HashMap<String, String> {
        self.env.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
    }

    /// Resolve an auxiliary OpenFOAM binary (e.g. `checkMesh`, `simpleFoam`, `chtMultiRegionFoam`)
    /// from `FOAM_APPBIN` or `PATH`.
    pub fn resolve_foam_tool(&self, tool: &str) -> Result<PathBuf, SolverError> {
        let mut searched = Vec::new();
        if let Some(appbin) = self.env.get("FOAM_APPBIN") {
            let candidate = PathBuf::from(appbin).join(tool);
            searched.push(candidate.display().to_string());
            if is_executable(&candidate) {
                return Ok(candidate);
            }
        }
        if let Some(path_var) = self.env.get("PATH") {
            for dir in std::env::split_paths(path_var) {
                let candidate = dir.join(tool);
                searched.push(candidate.display().to_string());
                if is_executable(&candidate) {
                    return Ok(candidate);
                }
            }
        }
        Err(SolverError::ToolchainNotFound {
            binary: tool.to_string(),
            searched,
        })
    }
}

/// Check whether `path` exists as a regular file and is executable.
fn is_executable(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Parse CalculiX version string from `ccx -v` output (e.g., `"This is Version 2.21"` -> `"2.21"`).
pub fn parse_calculix_version(output: &str) -> String {
    for line in output.lines() {
        let trimmed = line.trim();
        if let Some(idx) = trimmed.to_ascii_lowercase().find("version") {
            let after = trimmed[idx + "version".len()..].trim();
            if let Some(tok) = after.split_whitespace().next() {
                let clean = tok.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '.');
                if !clean.is_empty() {
                    return clean.to_string();
                }
            }
        }
    }
    output
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("unknown")
        .to_string()
}

/// Probe explicit settings, `PATH`, standard Unix paths, and Conda/Homebrew prefixes for `ccx`.
pub fn discover_calculix(explicit_binary: Option<&Path>) -> Result<ToolchainInfo, SolverError> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(p) = explicit_binary {
        candidates.push(p.to_path_buf());
    }
    if let Ok(env_ccx) = std::env::var("FIELDCRAFT_CCX")
        && !env_ccx.trim().is_empty()
    {
        candidates.push(PathBuf::from(env_ccx));
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            candidates.push(dir.join("ccx"));
        }
    }
    candidates.push(PathBuf::from("/usr/bin/ccx"));
    candidates.push(PathBuf::from("/usr/local/bin/ccx"));
    if let Ok(conda) = std::env::var("CONDA_PREFIX") {
        candidates.push(PathBuf::from(conda).join("bin").join("ccx"));
    }
    candidates.push(PathBuf::from("/opt/homebrew/bin/ccx"));
    candidates.push(PathBuf::from("/usr/local/opt/calculix-ccx/bin/ccx"));

    let mut searched = Vec::new();
    for candidate in candidates {
        let display = candidate.display().to_string();
        if searched.contains(&display) {
            continue;
        }
        searched.push(display);
        if is_executable(&candidate) {
            let version = query_calculix_version(&candidate)?;
            let mut env = BTreeMap::new();
            if let Ok(omp) = std::env::var("OMP_NUM_THREADS") {
                env.insert("OMP_NUM_THREADS".to_string(), omp);
            }
            return Ok(ToolchainInfo {
                name: format!("CalculiX {version} (ccx)"),
                binary: candidate,
                version,
                install_root: None,
                env,
            });
        }
    }

    Err(SolverError::ToolchainNotFound {
        binary: "ccx".to_string(),
        searched,
    })
}

fn query_calculix_version(binary: &Path) -> Result<String, SolverError> {
    let output = Command::new(binary)
        .arg("-v")
        .output()
        .map_err(|e| SolverError::io(binary.display().to_string(), e))?;
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(parse_calculix_version(&combined))
}

/// Scan standard OpenFOAM installation directories and capture environment via a login shell.
pub fn discover_openfoam(explicit_root: Option<&Path>) -> Result<ToolchainInfo, SolverError> {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(p) = explicit_root {
        roots.push(p.to_path_buf());
    }
    if let Ok(env_dir) = std::env::var("FIELDCRAFT_OPENFOAM_DIR")
        && !env_dir.trim().is_empty()
    {
        roots.push(PathBuf::from(env_dir));
    }
    if let Ok(wm_dir) = std::env::var("WM_PROJECT_DIR")
        && !wm_dir.trim().is_empty()
    {
        roots.push(PathBuf::from(wm_dir));
    }

    // Standard OpenFOAM scan roots: /opt/openfoam*, /usr/lib/openfoam/openfoam*, $HOME/OpenFOAM/*
    let scan_parents: Vec<(PathBuf, Option<&str>)> = {
        let mut v = vec![
            (PathBuf::from("/opt"), Some("openfoam")),
            (PathBuf::from("/usr/lib/openfoam"), Some("openfoam")),
        ];
        if let Ok(home) = std::env::var("HOME") {
            v.push((PathBuf::from(home).join("OpenFOAM"), None));
        }
        v
    };

    for (parent, prefix) in scan_parents {
        if let Ok(entries) = std::fs::read_dir(&parent) {
            let mut found: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.is_dir()
                        && match prefix {
                            Some(pre) => p
                                .file_name()
                                .and_then(|n| n.to_str())
                                .is_some_and(|n| n.to_ascii_lowercase().starts_with(pre)),
                            None => true,
                        }
                })
                .collect();
            // Sort descending so newest version (e.g. openfoam2412 > openfoam2312) is chosen first.
            found.sort();
            found.reverse();
            roots.extend(found);
        }
    }

    let mut searched = Vec::new();
    for root in roots {
        let bashrc = root.join("etc").join("bashrc");
        let display = bashrc.display().to_string();
        if searched.contains(&display) {
            continue;
        }
        searched.push(display);
        if !bashrc.is_file() {
            continue;
        }
        let env = capture_openfoam_env(&bashrc)?;
        let version = env
            .get("WM_PROJECT_VERSION")
            .cloned()
            .or_else(|| root.file_name().and_then(|n| n.to_str()).map(str::to_string))
            .unwrap_or_else(|| "unknown".to_string());
        let appbin = env.get("FOAM_APPBIN").map(PathBuf::from);
        let simple_foam = appbin
            .as_ref()
            .map(|b| b.join("simpleFoam"))
            .filter(|p| is_executable(p));
        let check_mesh = appbin
            .as_ref()
            .map(|b| b.join("checkMesh"))
            .filter(|p| is_executable(p));
        if let Some(bin) = simple_foam.or(check_mesh) {
            return Ok(ToolchainInfo {
                name: format!("OpenFOAM {version}"),
                binary: bin,
                version,
                install_root: Some(root),
                env,
            });
        }
    }

    Err(SolverError::ToolchainNotFound {
        binary: "openfoam (etc/bashrc)".to_string(),
        searched,
    })
}

/// Spawn a single shell sourcing `<dir>/etc/bashrc` and extract the NUL-delimited environment.
pub fn capture_openfoam_env(bashrc: &Path) -> Result<BTreeMap<String, String>, SolverError> {
    let bashrc_str = bashrc.display().to_string();
    let escaped = bashrc_str.replace('\'', "'\"'\"'");
    let script = format!("source '{escaped}' >/dev/null 2>&1 || true; env -0");
    let output = Command::new("bash")
        .args(["-c", &script])
        .output()
        .map_err(|e| SolverError::io(&bashrc_str, e))?;

    if !output.status.success() {
        return Err(SolverError::ExecutionFailed {
            code: output.status.code().unwrap_or(-1),
            stderr_tail: String::from_utf8_lossy(&output.stderr).into_owned(),
        });
    }

    let captured = parse_env_nul(&output.stdout);
    // Keep essential OpenFOAM, MPI, and runtime loader variables deterministically.
    let mut filtered = BTreeMap::new();
    for (k, v) in captured {
        if k.starts_with("WM_")
            || k.starts_with("FOAM_")
            || k.starts_with("MPI_")
            || k.starts_with("OPENMPI_")
            || k.starts_with("OMPI_")
            || matches!(
                k.as_str(),
                "PATH" | "LD_LIBRARY_PATH" | "DYLD_LIBRARY_PATH" | "HOME" | "USER" | "LANG" | "LC_ALL"
            )
        {
            filtered.insert(k, v);
        }
    }
    Ok(filtered)
}

/// Parse NUL-delimited `env -0` output into a deterministic sorted map.
pub fn parse_env_nul(bytes: &[u8]) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for entry in bytes.split(|&b| b == 0) {
        if entry.is_empty() {
            continue;
        }
        if let Some(eq) = entry.iter().position(|&b| b == b'=') {
            let key = String::from_utf8_lossy(&entry[..eq]).into_owned();
            let val = String::from_utf8_lossy(&entry[eq + 1..]).into_owned();
            if !key.is_empty() {
                map.insert(key, val);
            }
        }
    }
    map
}

/// Discover `mpirun` for parallel multi-rank OpenFOAM execution.
pub fn discover_mpirun(
    explicit: Option<&Path>,
    foam_env: &BTreeMap<String, String>,
) -> Result<PathBuf, SolverError> {
    let mut candidates = Vec::new();
    if let Some(p) = explicit {
        candidates.push(p.to_path_buf());
    }
    if let Some(mpi_arch) = foam_env.get("MPI_ARCH_PATH") {
        candidates.push(PathBuf::from(mpi_arch).join("bin").join("mpirun"));
    }
    if let Some(path_var) = foam_env.get("PATH") {
        for dir in std::env::split_paths(path_var) {
            candidates.push(dir.join("mpirun"));
        }
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            candidates.push(dir.join("mpirun"));
        }
    }
    candidates.push(PathBuf::from("/usr/bin/mpirun"));
    candidates.push(PathBuf::from("/usr/local/bin/mpirun"));

    let mut searched = Vec::new();
    for c in candidates {
        let s = c.display().to_string();
        if searched.contains(&s) {
            continue;
        }
        searched.push(s);
        if is_executable(&c) {
            return Ok(c);
        }
    }
    Err(SolverError::ToolchainNotFound {
        binary: "mpirun".to_string(),
        searched,
    })
}
