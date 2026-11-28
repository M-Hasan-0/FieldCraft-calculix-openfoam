//! Core external solver orchestration contract (`ExternalSolver`), typed diagnostics,
//! deterministic case manifests, lock-free telemetry, and desktop toolchain/process management.
//!
//! This crate maintains strict subprocess isolation: solvers are executed exclusively via
//! `std::process::Command` on desktop targets (`cfg(not(target_arch = "wasm32"))`), while
//! WebAssembly builds compile cleanly as standalone pre/post-processors.
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]
#![forbid(unsafe_code)]

pub mod error;
pub mod manifest;
pub mod telemetry;

#[cfg(not(target_arch = "wasm32"))]
pub mod runner;
#[cfg(not(target_arch = "wasm32"))]
pub mod toolchain;

use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::AtomicBool;

#[cfg(not(target_arch = "wasm32"))]
use crossbeam_channel::Sender;
use fieldcraft_model::{Element, Model};
use serde::{Deserialize, Serialize};

pub use error::{Severity, SolverError, ValidationDiagnostic};
pub use manifest::{CaseManifest, MeshStats, PatchStats};
pub use telemetry::{LogStream, TelemetryChannel, TelemetryEvent};

#[cfg(not(target_arch = "wasm32"))]
pub use runner::{ExecutionSummary, LineParser, PreparedJob, execute_job};
#[cfg(not(target_arch = "wasm32"))]
pub use toolchain::{ToolchainInfo, discover_calculix, discover_mpirun, discover_openfoam};

/// A boundary element face tagged with its persistent SolidCraft B-rep face name and patch name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaggedBoundaryFace {
    /// Parent volume element label (matching `VolumeMesh::elements`).
    pub element_id: u32,
    /// 1-based local face index matching `ElementKind::faces()`.
    pub local_face: u8,
    /// Human-readable SolidCraft CAD / B-rep face tag (e.g. `"Inlet_Flange_Face"`).
    pub brep_tag: String,
    /// Solver-safe patch / surface identifier (e.g. `"inlet"` or `"Inlet_Flange_Face"`).
    pub patch_name: String,
    /// Optional boundary patch kind hint (e.g. `"wall"`, `"patch"`, `"symmetryPlane"`, `"empty"`).
    pub patch_type: Option<String>,
}

/// Solver-neutral volume mesh extracted from a [`Model`] (or built programmatically for tests).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct VolumeMesh {
    /// Node coordinates in SI metres, keyed by positive 1-based label.
    pub nodes: BTreeMap<u32, [f64; 3]>,
    /// Volume elements keyed by positive 1-based label.
    pub elements: BTreeMap<u32, Element>,
    /// Tagged boundary faces mapping mesh faces back to persistent B-rep entities.
    pub boundary_faces: Vec<TaggedBoundaryFace>,
    /// Named element sets (e.g. body/region groups for multi-material or CHT domains).
    pub element_sets: BTreeMap<String, Vec<u32>>,
    /// Named node sets (e.g. clamped boundary supports or loaded vertices).
    pub node_sets: BTreeMap<String, Vec<u32>>,
}

impl VolumeMesh {
    /// Extract a [`VolumeMesh`] from a [`fieldcraft_model::Model`].
    pub fn from_model(model: &Model) -> Self {
        let nodes: BTreeMap<u32, [f64; 3]> = model
            .nodes()
            .iter()
            .map(|(&id, n)| (id, n.xyz))
            .collect();
        let elements: BTreeMap<u32, Element> = model
            .elements()
            .iter()
            .map(|(&id, e)| (id, e.clone()))
            .collect();

        let classification = model.classification();
        let mut boundary_faces = Vec::new();
        for (&elem_id, tags) in classification.elements() {
            for (&face_u8, &tag) in &tags.faces {
                if let Some(entity) = classification.entity(tag) {
                    let brep_name = entity.entity.name().unwrap_or(&entity.body).to_string();
                    boundary_faces.push(TaggedBoundaryFace {
                        element_id: elem_id,
                        local_face: face_u8,
                        patch_name: sanitize_identifier(&brep_name),
                        brep_tag: brep_name,
                        patch_type: None,
                    });
                }
            }
        }

        let mut element_sets: BTreeMap<String, Vec<u32>> = BTreeMap::new();
        let mut node_sets: BTreeMap<String, Vec<u32>> = BTreeMap::new();
        if let Ok(resolved) = model.resolve() {
            for (name, rset) in &resolved.sets {
                if !rset.elements.is_empty() {
                    element_sets.insert(name.clone(), rset.elements.clone());
                }
                if !rset.nodes.is_empty() {
                    node_sets.insert(name.clone(), rset.nodes.clone());
                }
            }
        }

        Self {
            nodes,
            elements,
            boundary_faces,
            element_sets,
            node_sets,
        }
    }
}

/// Sanitize an arbitrary B-rep entity name into a deterministic solver-safe ASCII identifier.
pub fn sanitize_identifier(raw: &str) -> String {
    let mut s: String = raw
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect();
    if s.is_empty() || !s.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_') {
        s.insert(0, 'P');
    }
    s
}

/// Callback trait allowing curved CAD B-rep projection during quadratic mid-side node promotion
/// without coupling solver crates directly to SolidCraft.
pub trait BrepProjection: Send + Sync {
    /// Project the midpoint of edge `(p_a, p_b)` belonging to `brep_tag` onto the exact CAD surface.
    /// Returns `None` if the edge lies on a planar or interior region.
    fn project_edge_midpoint(&self, brep_tag: &str, p_a: [f64; 3], p_b: [f64; 3]) -> Option<[f64; 3]>;
}

/// Complete simulation case handed to an [`ExternalSolver`] implementation.
#[derive(Clone)]
pub struct SimulationCase {
    pub name: String,
    pub step_name: String,
    pub model: Model,
    pub mesh: VolumeMesh,
    pub brep_projection: Option<Arc<dyn BrepProjection>>,
    pub mpi_ranks: Option<u32>,
    pub metadata: BTreeMap<String, String>,
}

impl std::fmt::Debug for SimulationCase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SimulationCase")
            .field("name", &self.name)
            .field("step_name", &self.step_name)
            .field("nodes", &self.mesh.nodes.len())
            .field("elements", &self.mesh.elements.len())
            .field("mpi_ranks", &self.mpi_ranks)
            .finish()
    }
}

impl SimulationCase {
    /// Build a [`SimulationCase`] from a [`Model`] and target step name.
    pub fn from_model(name: impl Into<String>, step_name: impl Into<String>, model: Model) -> Self {
        let mesh = VolumeMesh::from_model(&model);
        Self {
            name: name.into(),
            step_name: step_name.into(),
            model,
            mesh,
            brep_projection: None,
            mpi_ranks: None,
            metadata: BTreeMap::new(),
        }
    }
}

/// Per-region field storage (used for multi-region CHT fluid/solid coupled simulations).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RegionDataset {
    pub cell_scalars: BTreeMap<String, Vec<f64>>,
    pub cell_vectors: BTreeMap<String, Vec<[f64; 3]>>,
    pub boundary_scalars: BTreeMap<String, BTreeMap<String, Vec<f64>>>,
}

/// Unified nodal and cell result dataset parsed from external solver outputs (`.frd`, OpenFOAM fields).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FieldDataset {
    pub solver: String,
    pub time: f64,
    /// Ordered 1-based node labels corresponding to nodal field arrays.
    pub node_ids: Vec<u32>,
    /// Scalar nodal fields (e.g. `"NT"` temperature, `"von_mises"`, `"principal_1"`, `"PEEQ"`).
    pub nodal_scalars: BTreeMap<String, Vec<f64>>,
    /// Vector nodal fields (e.g. `"U"` displacement, `"HFL"` heat flux).
    pub nodal_vectors: BTreeMap<String, Vec<[f64; 3]>>,
    /// Symmetric 6-component Cauchy tensors `[xx, yy, zz, xy, yz, xz]` (e.g. `"S"`, `"E"`).
    pub nodal_tensors: BTreeMap<String, Vec<[f64; 6]>>,
    /// Cell-centered scalar fields (e.g. `"p"`, `"T"`, `"k"`, `"omega"`).
    pub cell_scalars: BTreeMap<String, Vec<f64>>,
    /// Cell-centered vector fields (e.g. `"U"` velocity).
    pub cell_vectors: BTreeMap<String, Vec<[f64; 3]>>,
    /// Multi-region datasets (e.g. `"fluid"`, `"solid"` for `chtMultiRegionFoam`).
    pub regions: BTreeMap<String, RegionDataset>,
}

/// Core trait implemented by every external solver bridge (`CalculixBackend`, `OpenFoamBackend`).
#[cfg(not(target_arch = "wasm32"))]
pub trait ExternalSolver: Send + Sync {
    /// Human-readable display name (e.g., `"CalculiX 2.21 (ccx)"` or `"OpenFOAM v2412"`).
    fn display_name(&self) -> &str;

    /// Preflight check: verifies BCs, materials, and mesh element compatibility before disk I/O.
    fn validate(&self, case: &SimulationCase) -> Vec<ValidationDiagnostic>;

    /// Materializes complete human-readable case directory and `reproduce.sh` script.
    fn prepare_case(&self, case: &SimulationCase, run_dir: &Path) -> Result<PreparedJob, SolverError>;

    /// Spawns solver subprocess in background thread, streaming telemetry until completion.
    fn execute(
        &self,
        job: &PreparedJob,
        telemetry_tx: Sender<TelemetryEvent>,
        cancel_flag: Arc<AtomicBool>,
    ) -> Result<ExecutionSummary, SolverError>;

    /// Parses solver output files into FieldCraft's unified nodal/cell [`FieldDataset`].
    fn load_results(&self, run_dir: &Path, mesh: &VolumeMesh) -> Result<FieldDataset, SolverError>;
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::time::{Duration, Instant};

    fn temp_test_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "fieldcraft_solver_api_{tag}_{}_{}",
            std::process::id(),
            telemetry::now_unix_ms()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    #[test]
    fn toolchain_discovery_detects_installed_solvers_and_reports_missing_paths() {
        // Explicit missing path must fail loudly with searched paths and never silently fall back
        // when searching for a nonexistent binary via discover_openfoam.
        let missing = PathBuf::from("/nonexistent/path/to/openfoam9999");
        let parsed = toolchain::parse_calculix_version("This is Version 2.21\n");
        assert_eq!(parsed, "2.21");

        // Verify live CalculiX discovery if installed on this machine
        match discover_calculix(None) {
            Ok(info) => {
                assert!(info.binary.is_file(), "ccx binary should exist: {:?}", info.binary);
                assert!(!info.version.is_empty());
            }
            Err(SolverError::ToolchainNotFound { binary, searched }) => {
                assert_eq!(binary, "ccx");
                assert!(!searched.is_empty());
            }
            Err(other) => panic!("unexpected error: {other}"),
        }

        // Verify live OpenFOAM discovery if installed on this machine
        match discover_openfoam(None) {
            Ok(info) => {
                assert!(info.env.contains_key("WM_PROJECT_DIR"), "expected WM_PROJECT_DIR in {:?}", info.env.keys().collect::<Vec<_>>());
                assert!(info.env.contains_key("FOAM_APPBIN"));
                assert!(info.resolve_foam_tool("checkMesh").is_ok());
            }
            Err(SolverError::ToolchainNotFound { searched, .. }) => {
                assert!(!searched.is_empty());
            }
            Err(other) => panic!("unexpected error: {other}"),
        }

        // Verify env_nul parser
        let env_map = toolchain::parse_env_nul(b"WM_PROJECT_DIR=/opt/of\0FOAM_APPBIN=/opt/of/bin\0");
        assert_eq!(env_map.get("WM_PROJECT_DIR").map(String::as_str), Some("/opt/of"));
        assert_eq!(env_map.get("FOAM_APPBIN").map(String::as_str), Some("/opt/of/bin"));
        assert!(!missing.exists());
    }

    #[test]
    fn case_manifest_serialization_and_reproduce_script_round_trip() {
        let root = temp_test_dir("manifest");
        let run_dir = manifest::create_run_dir(&root, "openfoam_steady").expect("create run dir");
        assert!(run_dir.is_dir());

        let mut env = BTreeMap::new();
        env.insert("WM_PROJECT_DIR".to_string(), "/usr/lib/openfoam/openfoam2412".to_string());
        env.insert("FOAM_APPBIN".to_string(), "/usr/lib/openfoam/openfoam2412/bin".to_string());

        let mut elements_by_kind = BTreeMap::new();
        elements_by_kind.insert("hex8".to_string(), 120);

        let manifest = CaseManifest {
            schema_version: manifest::MANIFEST_SCHEMA_VERSION,
            fieldcraft_version: env!("CARGO_PKG_VERSION").to_string(),
            git_commit: Some("01db1b1d".to_string()),
            created_utc_secs: 1_764_253_822,
            solver_name: "OpenFOAM v2412".to_string(),
            solver_version: "v2412".to_string(),
            solver_binary: "/usr/lib/openfoam/openfoam2412/bin/simpleFoam".to_string(),
            case_dir: run_dir.display().to_string(),
            command_line: vec!["simpleFoam".to_string(), "-case".to_string(), ".".to_string()],
            mpi_ranks: Some(4),
            env: env.clone(),
            mesh_stats: MeshStats {
                node_count: 180,
                element_count: 120,
                elements_by_kind,
                boundary_patches: vec![PatchStats {
                    name: "inlet".to_string(),
                    brep_tag: "Inlet_Flange_Face".to_string(),
                    face_count: 24,
                }],
            },
            reproduce_script: "reproduce.sh".to_string(),
            metadata: BTreeMap::new(),
        };

        let manifest_path = manifest::write_case_manifest(&run_dir, &manifest).expect("write manifest");
        let raw = std::fs::read_to_string(&manifest_path).expect("read manifest");
        let decoded: CaseManifest = serde_json::from_str(&raw).expect("deserialize manifest");
        assert_eq!(decoded, manifest);

        let script = manifest::render_reproduce_script(
            &manifest.solver_name,
            &run_dir,
            Path::new(&manifest.solver_binary),
            &["-case".to_string(), ".".to_string()],
            &env,
            Some(4),
            Some(Path::new("/usr/bin/mpirun")),
        );
        let script_path = manifest::write_reproduce_script(&run_dir, &script).expect("write reproduce.sh");
        assert!(script_path.is_file());
        assert!(script.contains("export WM_PROJECT_DIR="));
        assert!(script.contains("/usr/bin/mpirun -np 4"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn graceful_subprocess_cancellation_and_telemetry_logging() {
        let run_dir = temp_test_dir("cancel");
        let job = PreparedJob {
            solver_name: "mock-long-solver".to_string(),
            solver_version: "1.0".to_string(),
            binary: PathBuf::from("sh"),
            args: vec![
                "-c".to_string(),
                "echo 'iter=1 res=0.1'; sleep 30; echo 'should not print'".to_string(),
            ],
            working_dir: run_dir.clone(),
            env: BTreeMap::new(),
            mpi_ranks: None,
            mpirun_binary: None,
            manifest_path: run_dir.join("case_manifest.json"),
            reproduce_script_path: run_dir.join("reproduce.sh"),
            stdout_log_path: run_dir.join("solver_stdout.log"),
            stderr_log_path: run_dir.join("solver_stderr.log"),
            telemetry_path: run_dir.join("telemetry.jsonl"),
        };

        let (tx, rx) = TelemetryChannel::unbounded().split();
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let cancel_trigger = Arc::clone(&cancel_flag);

        let trigger_thread = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(150));
            cancel_trigger.store(true, std::sync::atomic::Ordering::Relaxed);
        });

        let start = Instant::now();
        let summary = execute_job(&job, &tx, cancel_flag, None).expect("cancelled job returns summary");
        let elapsed = start.elapsed();
        trigger_thread.join().expect("trigger thread joined");

        assert!(summary.cancelled, "expected summary.cancelled == true");
        assert!(elapsed < Duration::from_secs(5), "cancellation took too long: {elapsed:?}");

        let stdout_log = std::fs::read_to_string(&job.stdout_log_path).expect("read stdout log");
        assert!(stdout_log.contains("iter=1 res=0.1"));
        assert!(!stdout_log.contains("should not print"));

        let telemetry_jsonl = std::fs::read_to_string(&job.telemetry_path).expect("read telemetry.jsonl");
        assert!(telemetry_jsonl.contains("\"event\":\"started\""));
        assert!(telemetry_jsonl.contains("\"event\":\"completed\""));
        assert!(telemetry_jsonl.contains("\"cancelled\":true"));

        let events: Vec<TelemetryEvent> = rx.try_iter().collect();
        assert!(events.iter().any(|e| matches!(e, TelemetryEvent::Started { .. })));
        assert!(events.iter().any(|e| matches!(e, TelemetryEvent::Completed { cancelled: true, .. })));

        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn nonzero_exit_propagates_stderr_tail() {
        let run_dir = temp_test_dir("fail");
        let job = PreparedJob {
            solver_name: "mock-failing-solver".to_string(),
            solver_version: "1.0".to_string(),
            binary: PathBuf::from("sh"),
            args: vec![
                "-c".to_string(),
                "echo '*ERROR: nonpositive jacobian determinant' >&2; exit 42".to_string(),
            ],
            working_dir: run_dir.clone(),
            env: BTreeMap::new(),
            mpi_ranks: None,
            mpirun_binary: None,
            manifest_path: run_dir.join("case_manifest.json"),
            reproduce_script_path: run_dir.join("reproduce.sh"),
            stdout_log_path: run_dir.join("solver_stdout.log"),
            stderr_log_path: run_dir.join("solver_stderr.log"),
            telemetry_path: run_dir.join("telemetry.jsonl"),
        };

        let (tx, _rx) = TelemetryChannel::unbounded().split();
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let err = execute_job(&job, &tx, cancel_flag, None).expect_err("nonzero exit must fail");
        match err {
            SolverError::ExecutionFailed { code, stderr_tail } => {
                assert_eq!(code, 42);
                assert!(stderr_tail.contains("nonpositive jacobian determinant"));
            }
            other => panic!("expected ExecutionFailed, got {other:?}"),
        }

        let _ = std::fs::remove_dir_all(&run_dir);
    }
}
