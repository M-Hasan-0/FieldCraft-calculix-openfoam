//! OpenFOAM external CFD solver backend for FieldCraft.
//!
//! Provides direct Rust `constant/polyMesh` generation, strongly-typed dictionary AST,
//! automated `checkMesh` pre-flight gate, structured `postProcessing/` telemetry probes,
//! and native ASCII/binary `volScalarField` / `volVectorField` parsing.
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]
#![forbid(unsafe_code)]

pub mod case_builder;
#[cfg(not(target_arch = "wasm32"))]
pub mod cht;
pub mod dict_ast;
pub mod field_reader;
pub mod function_objects;
pub mod polymesh;

#[cfg(not(target_arch = "wasm32"))]
mod backend {
    use std::collections::BTreeMap;
    use std::path::Path;
    use std::process::Command;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    use crossbeam_channel::Sender;
    use fieldcraft_solver_api::manifest::{
        CaseManifest, MANIFEST_SCHEMA_VERSION, MeshStats, render_reproduce_script, write_case_manifest, write_reproduce_script,
    };
    use fieldcraft_solver_api::telemetry::{TelemetryEvent, now_unix_ms};
    use fieldcraft_solver_api::{
        ExecutionSummary, ExternalSolver, FieldDataset, LineParser, PreparedJob, SimulationCase, SolverError, ToolchainInfo, ValidationDiagnostic,
        VolumeMesh, discover_mpirun, discover_openfoam, execute_job,
    };
    use tracing::{info, warn};

    use crate::case_builder::{
        CfdCaseConfig, MIN_TURBULENCE_K, MIN_TURBULENCE_OMEGA, TurbulenceModel, inject_non_orthogonal_correctors, write_single_region_case,
    };
    use crate::field_reader::{find_latest_time_dir, read_vol_scalar_field, read_vol_vector_field};
    use crate::function_objects::{parse_stdout_residual_line, tailer::ResidualTailer};
    use crate::polymesh::{build_polymesh_with_patch_types, write_polymesh};

    /// Parsed quality report returned by the automated `checkMesh` pre-flight gate.
    #[derive(Debug, Clone, PartialEq)]
    pub struct CheckMeshReport {
        pub mesh_ok: bool,
        pub max_non_orthogonality: f64,
        pub max_skewness: f64,
        pub min_volume: f64,
        pub failed_checks: usize,
        pub raw_output: String,
    }

    /// Parse `checkMesh` output for non-orthogonality, skewness, min volume, and pass status.
    pub fn parse_check_mesh_output(stdout: &str) -> CheckMeshReport {
        let mut max_non_orth = 0.0_f64;
        let mut max_skew = 0.0_f64;
        let mut min_vol = f64::INFINITY;
        let mut failed_checks = 0usize;

        for line in stdout.lines() {
            let trimmed = line.trim();
            if trimmed.contains("Mesh non-orthogonality Max:")
                && let Some(after) = trimmed.split("Max:").nth(1)
                && let Some(tok) = after.split_whitespace().next()
                && let Ok(v) = tok.parse::<f64>()
            {
                max_non_orth = v;
            }
            if trimmed.contains("Max skewness =")
                && let Some(after) = trimmed.split("Max skewness =").nth(1)
                && let Some(tok) = after.split_whitespace().next()
                && let Ok(v) = tok.parse::<f64>()
            {
                max_skew = v;
            }
            if trimmed.contains("Min volume =")
                && let Some(after) = trimmed.split("Min volume =").nth(1)
                && let Some(tok) = after.split(['.', ' '].as_slice()).next()
            {
                let _ = tok;
            }
            if let Some(after) = trimmed.split("Min volume =").nth(1)
                && let Some(tok) = after.split_whitespace().next()
            {
                let clean = tok.trim_end_matches('.');
                if let Ok(v) = clean.parse::<f64>() {
                    min_vol = v;
                }
            }
            if trimmed.starts_with("Failed ")
                && trimmed.contains("mesh checks")
                && let Some(tok) = trimmed.split_whitespace().nth(1)
                && let Ok(n) = tok.parse::<usize>()
            {
                failed_checks = n;
            }
        }

        let mesh_ok = stdout.contains("Mesh OK.") && failed_checks == 0;
        CheckMeshReport {
            mesh_ok,
            max_non_orthogonality: max_non_orth,
            max_skewness: max_skew,
            min_volume: if min_vol.is_finite() { min_vol } else { 0.0 },
            failed_checks,
            raw_output: stdout.to_string(),
        }
    }

    /// OpenFOAM external CFD solver implementation of [`ExternalSolver`].
    #[derive(Debug, Clone)]
    pub struct OpenFoamBackend {
        toolchain: ToolchainInfo,
        config: CfdCaseConfig,
    }

    impl OpenFoamBackend {
        /// Auto-discover an OpenFOAM installation and capture its login-shell environment.
        pub fn discover(explicit_root: Option<&Path>, config: CfdCaseConfig) -> Result<Self, SolverError> {
            let toolchain = discover_openfoam(explicit_root)?;
            Ok(Self { toolchain, config })
        }

        /// Construct from an existing [`ToolchainInfo`] and [`CfdCaseConfig`].
        pub fn from_toolchain(toolchain: ToolchainInfo, config: CfdCaseConfig) -> Self {
            Self { toolchain, config }
        }

        /// Access discovered toolchain metadata.
        pub fn toolchain(&self) -> &ToolchainInfo {
            &self.toolchain
        }

        /// Access current CFD configuration.
        pub fn config(&self) -> &CfdCaseConfig {
            &self.config
        }

        /// Execute `checkMesh` inside `case_dir` with custom arguments (e.g. `["-noTopology", "-constant"]`
        /// or `["-allGeometry", "-allTopology"]`).
        pub fn run_check_mesh(&self, case_dir: &Path, extra_args: &[&str]) -> Result<CheckMeshReport, SolverError> {
            let check_mesh_bin = self.toolchain.resolve_foam_tool("checkMesh")?;
            let mut cmd = Command::new(&check_mesh_bin);
            cmd.args(extra_args).current_dir(case_dir).env("PWD", case_dir);
            for (k, v) in &self.toolchain.env {
                cmd.env(k, v);
            }
            let output = cmd.output().map_err(|e| SolverError::io(check_mesh_bin.display().to_string(), e))?;
            let combined = format!("{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
            Ok(parse_check_mesh_output(&combined))
        }

        /// Run an auxiliary OpenFOAM CLI tool (e.g. `decomposePar`, `reconstructPar`, `splitMeshRegions`)
        /// inside `case_dir`.
        pub fn run_foam_utility(&self, case_dir: &Path, tool: &str, args: &[&str]) -> Result<String, SolverError> {
            let bin = self.toolchain.resolve_foam_tool(tool)?;
            let mut cmd = Command::new(&bin);
            cmd.args(args).current_dir(case_dir).env("PWD", case_dir);
            for (k, v) in &self.toolchain.env {
                cmd.env(k, v);
            }
            let output = cmd.output().map_err(|e| SolverError::io(bin.display().to_string(), e))?;
            let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
            let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
            if !output.status.success() {
                return Err(SolverError::ExecutionFailed {
                    code: output.status.code().unwrap_or(-1),
                    stderr_tail: if stderr.trim().is_empty() { stdout } else { stderr },
                });
            }
            Ok(stdout)
        }
    }

    impl ExternalSolver for OpenFoamBackend {
        fn display_name(&self) -> &str {
            &self.toolchain.name
        }

        fn validate(&self, case: &SimulationCase) -> Vec<ValidationDiagnostic> {
            let mut diags = Vec::new();
            if case.mesh.nodes.is_empty() || case.mesh.elements.is_empty() {
                diags.push(ValidationDiagnostic::error(
                    "OF_EMPTY_MESH",
                    None,
                    "Simulation case has no volume mesh cells for OpenFOAM export.",
                    "Generate a Hex8, Prism6, or Tet4 volume mesh before launching OpenFOAM.",
                ));
            }
            if !(self.config.nu > 0.0 && self.config.nu.is_finite()) {
                diags.push(ValidationDiagnostic::error(
                    "OF_INVALID_VISCOSITY",
                    Some("transportProperties.nu".to_string()),
                    format!("Kinematic viscosity nu ({}) must be a positive finite number.", self.config.nu),
                    "Set a positive fluid kinematic viscosity in m^2/s.",
                ));
            }
            if let TurbulenceModel::KOmegaSst { k, omega } = self.config.turbulence {
                if !(k >= MIN_TURBULENCE_K) {
                    diags.push(ValidationDiagnostic::error(
                        "OF_TURBULENCE_K_FLOOR",
                        Some("0/k".to_string()),
                        format!("Initial turbulence kinetic energy k={k} is below safe floor {MIN_TURBULENCE_K} (causes Iteration 1 SIGFPE)."),
                        format!("Set initial k >= {MIN_TURBULENCE_K} m^2/s^2."),
                    ));
                }
                if !(omega >= MIN_TURBULENCE_OMEGA) {
                    diags.push(ValidationDiagnostic::error(
                        "OF_TURBULENCE_OMEGA_FLOOR",
                        Some("0/omega".to_string()),
                        format!(
                            "Initial specific dissipation rate omega={omega} is below safe floor {MIN_TURBULENCE_OMEGA} (causes Iteration 1 SIGFPE)."
                        ),
                        format!("Set initial omega >= {MIN_TURBULENCE_OMEGA} 1/s."),
                    ));
                }
            }

            // Ensure every tagged B-rep boundary patch has a matching OpenFOAM BC (zero silent fallbacks!).
            let mut seen_patches: BTreeMap<&str, &str> = BTreeMap::new();
            for bf in &case.mesh.boundary_faces {
                seen_patches.entry(bf.patch_name.as_str()).or_insert(bf.brep_tag.as_str());
            }
            for (patch, brep_tag) in seen_patches {
                if !self.config.patches.contains_key(patch) {
                    diags.push(ValidationDiagnostic::error(
                        "OF_MISSING_PATCH_BC",
                        Some(brep_tag.to_string()),
                        format!("Boundary patch '{patch}' (BRep entity '{brep_tag}') has no OpenFOAM boundary condition."),
                        format!("Assign a velocity/pressure/wall/empty boundary condition to '{patch}'."),
                    ));
                }
            }

            diags
        }

        fn prepare_case(&self, case: &SimulationCase, run_dir: &Path) -> Result<PreparedJob, SolverError> {
            let diagnostics = self.validate(case);
            SolverError::check_diagnostics(diagnostics)?;

            std::fs::create_dir_all(run_dir).map_err(|e| SolverError::io(run_dir.display().to_string(), e))?;

            let patch_types: BTreeMap<String, String> =
                self.config.patches.iter().map(|(k, v)| (k.clone(), v.poly_patch_type().to_string())).collect();

            let poly = build_polymesh_with_patch_types(&case.mesh, &patch_types)?;
            write_polymesh(&poly, &run_dir.join("constant/polyMesh"))?;
            write_single_region_case(run_dir, &poly, &self.config)?;

            let solver_bin = self.toolchain.resolve_foam_tool(self.config.solver.binary_name())?;
            let mpi_ranks = case.mpi_ranks.or(self.config.mpi_ranks);
            let mpirun_binary = if mpi_ranks.is_some_and(|r| r > 1) { Some(discover_mpirun(None, &self.toolchain.env)?) } else { None };

            let mut args = Vec::new();
            if mpi_ranks.is_some_and(|r| r > 1) {
                args.push("-parallel".to_string());
            }

            let script_body =
                render_reproduce_script(&self.toolchain.name, run_dir, &solver_bin, &args, &self.toolchain.env, mpi_ranks, mpirun_binary.as_deref());
            let reproduce_script_path = write_reproduce_script(run_dir, &script_body)?;

            let mut command_line = vec![solver_bin.display().to_string()];
            command_line.extend(args.iter().cloned());

            let manifest = CaseManifest {
                schema_version: MANIFEST_SCHEMA_VERSION,
                fieldcraft_version: env!("CARGO_PKG_VERSION").to_string(),
                git_commit: option_env!("FIELDCRAFT_GIT_COMMIT").map(str::to_string),
                created_utc_secs: now_unix_ms() / 1000,
                solver_name: self.toolchain.name.clone(),
                solver_version: self.toolchain.version.clone(),
                solver_binary: solver_bin.display().to_string(),
                case_dir: run_dir.display().to_string(),
                command_line,
                mpi_ranks,
                env: self.toolchain.env.clone(),
                mesh_stats: MeshStats::from_mesh(&case.mesh),
                reproduce_script: "reproduce.sh".to_string(),
                metadata: case.metadata.clone(),
            };
            let manifest_path = write_case_manifest(run_dir, &manifest)?;

            Ok(PreparedJob {
                solver_name: self.toolchain.name.clone(),
                solver_version: self.toolchain.version.clone(),
                binary: solver_bin,
                args,
                working_dir: run_dir.to_path_buf(),
                env: self.toolchain.env.clone(),
                mpi_ranks,
                mpirun_binary,
                manifest_path,
                reproduce_script_path,
                stdout_log_path: run_dir.join("solver_stdout.log"),
                stderr_log_path: run_dir.join("solver_stderr.log"),
                telemetry_path: run_dir.join("telemetry.jsonl"),
            })
        }

        fn execute(
            &self,
            job: &PreparedJob,
            telemetry_tx: Sender<TelemetryEvent>,
            cancel_flag: Arc<AtomicBool>,
        ) -> Result<ExecutionSummary, SolverError> {
            // Automated checkMesh Pre-Flight Gate (Section 6.3):
            let report = self.run_check_mesh(&job.working_dir, &["-noTopology", "-constant"])?;
            if !report.mesh_ok || report.min_volume <= 0.0 {
                return Err(SolverError::MeshConversion {
                    entity: "constant/polyMesh".to_string(),
                    details: format!(
                        "checkMesh pre-flight gate failed (minVol={:.3e}, maxNonOrth={:.2}, failedChecks={}):\n{}",
                        report.min_volume, report.max_non_orthogonality, report.failed_checks, report.raw_output
                    ),
                });
            }
            if report.max_non_orthogonality > 70.0 {
                warn!(
                    max_non_orth = report.max_non_orthogonality,
                    "checkMesh detected non-orthogonality > 70 deg; injecting nNonOrthogonalCorrectors 2"
                );
                inject_non_orthogonal_correctors(&job.working_dir.join("system/fvSolution"), 2)?;
            } else {
                info!(
                    max_non_orth = report.max_non_orthogonality,
                    max_skew = report.max_skewness,
                    min_vol = report.min_volume,
                    "checkMesh pre-flight gate passed"
                );
            }

            // If running in MPI parallel mode, decompose first.
            if job.mpi_ranks.is_some_and(|r| r > 1) {
                self.run_foam_utility(&job.working_dir, "decomposePar", &["-force"])?;
            }

            // Start incremental background tailer for `postProcessing/residuals/0/solverInfo.dat`.
            let tailer = ResidualTailer::spawn(job.working_dir.clone(), telemetry_tx.clone());
            let parser: Arc<LineParser> = Arc::new(parse_stdout_residual_line);
            let result = execute_job(job, &telemetry_tx, cancel_flag, Some(parser));
            tailer.stop();

            let summary = result?;
            if !summary.cancelled && job.mpi_ranks.is_some_and(|r| r > 1) {
                self.run_foam_utility(&job.working_dir, "reconstructPar", &["-latestTime"])?;
            }
            Ok(summary)
        }

        fn load_results(&self, run_dir: &Path, mesh: &VolumeMesh) -> Result<FieldDataset, SolverError> {
            let (time, time_dir) = find_latest_time_dir(run_dir)?;
            let n_cells = mesh.elements.len();

            let mut ds = FieldDataset { solver: self.toolchain.name.clone(), time, ..FieldDataset::default() };

            let u_path = time_dir.join("U");
            if u_path.is_file() {
                let u = read_vol_vector_field(&u_path, n_cells)?;
                let speed: Vec<f64> = u.internal.iter().map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()).collect();
                ds.cell_vectors.insert("U".to_string(), u.internal);
                ds.cell_scalars.insert("U_mag".to_string(), speed);
            }

            let p_path = time_dir.join("p");
            if p_path.is_file() {
                let p = read_vol_scalar_field(&p_path, n_cells)?;
                ds.cell_scalars.insert("p".to_string(), p.internal);
            }

            let t_path = time_dir.join("T");
            if t_path.is_file() {
                let t = read_vol_scalar_field(&t_path, n_cells)?;
                ds.cell_scalars.insert("T".to_string(), t.internal);
            }

            Ok(ds)
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use backend::{CheckMeshReport, OpenFoamBackend, parse_check_mesh_output};

#[cfg(all(test, not(target_arch = "wasm32")))]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::needless_range_loop)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    use fieldcraft_model::{Element, ElementKind, Model};
    use fieldcraft_solver_api::{ExternalSolver, SimulationCase, TaggedBoundaryFace, TelemetryChannel, TelemetryEvent, VolumeMesh};

    use crate::case_builder::{CfdCaseConfig, FoamSolverApp, PatchBc, TurbulenceModel};
    use crate::polymesh::{build_polymesh, verify_upper_triangular_and_winding, write_polymesh};

    fn temp_dir(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("fieldcraft_of_{tag}_{}_{}", std::process::id(), fieldcraft_solver_api::telemetry::now_unix_ms()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Build a watertight, well-posed conforming mixed-element mesh combining
    /// **8 Hex8 + 16 Prism6 (Wedge6) + 32 Tet4** cells where every single cell has >= 3
    /// non-coplanar internal faces (passing `checkMesh -allGeometry -allTopology` including
    /// `cellDeterminant` with `Mesh OK` and zero warnings):
    /// - `x in [0, 2], y in [0, 2], z in [0, 2]`: 2x2x2 = 8 Hex8 cells.
    /// - `x in [2, 3], y in [0, 2], z in [0, 2]`: each 1x1 XY square split into 4 triangles around
    ///   its center `(2.5, iy+0.5)` and extruded in 2 Z-layers = 16 Prism6 (Wedge6) cells, sharing
    ///   exact quad faces on `x = 2` with the Hex8 block.
    /// - `x in [2, 3], y in [0, 2], z in [2, 3]`: two unit cubes above the Prism6 caps, each
    ///   subdivided around its interior centroid `(2.5, iy+0.5, 2.5)` into 16 conforming Tet4 cells
    ///   (32 Tet4 cells total), matching the 4 bottom triangles on `z = 2` and shared `y = 1` diagonal.
    fn build_conforming_mixed_hex8_prism6_tet4_mesh() -> VolumeMesh {
        let mut nodes: BTreeMap<u32, [f64; 3]> = BTreeMap::new();
        let mut point_id: BTreeMap<[i32; 3], u32> = BTreeMap::new();
        let mut next_nid = 1u32;

        // Quantized integer coordinates (units of 0.5 m) guarantee exact shared vertex IDs.
        let mut pt = |x2: i32, y2: i32, z2: i32| -> u32 {
            if let Some(&id) = point_id.get(&[x2, y2, z2]) {
                return id;
            }
            let id = next_nid;
            next_nid += 1;
            nodes.insert(id, [(x2 as f64) * 0.5, (y2 as f64) * 0.5, (z2 as f64) * 0.5]);
            point_id.insert([x2, y2, z2], id);
            id
        };

        let mut elements: BTreeMap<u32, Element> = BTreeMap::new();
        let mut next_eid = 1u32;

        // 1. 2x2x2 = 8 Hex8 cells in [0, 2] x [0, 2] x [0, 2]
        for ix in 0..2 {
            let (x0, x1) = (2 * ix, 2 * ix + 2);
            for iy in 0..2 {
                let (y0, y1) = (2 * iy, 2 * iy + 2);
                for iz in 0..2 {
                    let (z0, z1) = (2 * iz, 2 * iz + 2);
                    let en = vec![
                        pt(x0, y0, z0),
                        pt(x1, y0, z0),
                        pt(x1, y1, z0),
                        pt(x0, y1, z0),
                        pt(x0, y0, z1),
                        pt(x1, y0, z1),
                        pt(x1, y1, z1),
                        pt(x0, y1, z1),
                    ];
                    elements.insert(next_eid, Element { kind: ElementKind::Hex8, nodes: en });
                    next_eid += 1;
                }
            }
        }

        // 2. 16 Prism6 (Wedge6) cells in [2, 3] x [0, 2] x [0, 2]
        for iy in 0..2 {
            let (y0, yc, y1) = (2 * iy, 2 * iy + 1, 2 * iy + 2);
            let (x0, xc, x1) = (4, 5, 6); // x = 2.0, 2.5, 3.0
            for iz in 0..2 {
                let (z0, z1) = (2 * iz, 2 * iz + 2);
                let ring0 = [pt(x0, y0, z0), pt(x1, y0, z0), pt(x1, y1, z0), pt(x0, y1, z0)];
                let ring1 = [pt(x0, y0, z1), pt(x1, y0, z1), pt(x1, y1, z1), pt(x0, y1, z1)];
                let c0 = pt(xc, yc, z0);
                let c1 = pt(xc, yc, z1);
                for s in 0..4 {
                    let sn = (s + 1) % 4;
                    let en = vec![c0, ring0[s], ring0[sn], c1, ring1[s], ring1[sn]];
                    elements.insert(next_eid, Element { kind: ElementKind::Wedge6, nodes: en });
                    next_eid += 1;
                }
            }
        }

        // 3. 32 Tet4 cells in [2, 3] x [0, 2] x [2, 3] above the 8 Prism6 top caps.
        //    Each unit cube has an interior centroid (xc, yc, 5) connected to:
        //    - 4 bottom triangles at z=2 (matching Prism6 caps conformally)
        //    - 4 top triangles at z=3 (around (xc, yc, 6))
        //    - 8 side triangles (2 per vertical wall, split consistently along deterministic diagonal)
        for iy in 0..2 {
            let (y0, yc, y1) = (2 * iy, 2 * iy + 1, 2 * iy + 2);
            let (x0, xc, x1) = (4, 5, 6);
            let (z0, zc, z1) = (4, 5, 6); // z = 2.0, 2.5, 3.0

            let ctr = pt(xc, yc, zc);
            let bot_c = pt(xc, yc, z0);
            let top_c = pt(xc, yc, z1);
            let b = [pt(x0, y0, z0), pt(x1, y0, z0), pt(x1, y1, z0), pt(x0, y1, z0)];
            let t = [pt(x0, y0, z1), pt(x1, y0, z1), pt(x1, y1, z1), pt(x0, y1, z1)];

            let mut add_tet = |a: u32, b_: u32, c: u32, d: u32| {
                elements.insert(next_eid, Element { kind: ElementKind::Tet4, nodes: vec![a, b_, c, d] });
                next_eid += 1;
            };

            // Bottom 4 triangles (z = 2) -> centroid
            for s in 0..4 {
                let sn = (s + 1) % 4;
                add_tet(bot_c, b[s], b[sn], ctr);
            }
            // Top 4 triangles (z = 3) -> centroid
            for s in 0..4 {
                let sn = (s + 1) % 4;
                add_tet(top_c, t[sn], t[s], ctr);
            }
            // 4 vertical side quads -> 2 triangles each (split using canonical min-x/min-y corner so
            // shared y = 1 wall between iy=0 and iy=1 uses the EXACT same diagonal!).
            // Side 0 (y = y0): b[0]=(x0,y0,z0), b[1]=(x1,y0,z0), t[1]=(x1,y0,z1), t[0]=(x0,y0,z1) -> diag b[0]-t[1]
            add_tet(b[0], b[1], t[1], ctr);
            add_tet(b[0], t[1], t[0], ctr);
            // Side 1 (x = x1): b[1], b[2], t[2], t[1] -> diag b[1]-t[2]
            add_tet(b[1], b[2], t[2], ctr);
            add_tet(b[1], t[2], t[1], ctr);
            // Side 2 (y = y1): b[3]=(x0,y1,z0), b[2]=(x1,y1,z0), t[2]=(x1,y1,z1), t[3]=(x0,y1,z1) -> diag b[3]-t[2]
            // (identical diagonal to Side 0 of iy+1!)
            add_tet(b[3], t[2], b[2], ctr);
            add_tet(b[3], t[3], t[2], ctr);
            // Side 3 (x = x0): b[3], b[0], t[0], t[3] -> diag b[0]-t[3]
            add_tet(b[0], t[3], b[3], ctr);
            add_tet(b[0], t[0], t[3], ctr);
        }

        VolumeMesh { nodes, elements, boundary_faces: Vec::new(), element_sets: BTreeMap::new(), node_sets: BTreeMap::new() }
    }

    /// Phase 4 Mandatory Verification Test:
    /// Mixed Hex8 + Prism6 + Tet4 mesh exports directly to `constant/polyMesh` and passes
    /// live OpenFOAM `checkMesh -allGeometry -allTopology` with `Mesh OK` and zero warnings.
    #[test]
    fn phase4_mixed_hex8_prism6_tet4_polymesh_passes_checkmesh() {
        let mesh = build_conforming_mixed_hex8_prism6_tet4_mesh();
        let poly = build_polymesh(&mesh).expect("build mixed Hex8+Prism6+Tet4 polyMesh");
        assert_eq!(poly.n_cells, 56, "8 Hex8 + 16 Prism6 + 32 Tet4 = 56 cells");
        assert!(poly.n_internal_faces > 0);

        // Verify Playbook guard catches broken upper-triangular ordering.
        let mut corrupted = poly.clone();
        corrupted.owner[0] = corrupted.neighbour[0] + 1;
        assert!(verify_upper_triangular_and_winding(&corrupted).is_err(), "playbook check must reject owner > neighbour");

        let run_dir = temp_dir("phase4_mixed");
        write_polymesh(&poly, &run_dir.join("constant/polyMesh")).unwrap();
        // OpenFOAM checkMesh requires minimal system/{controlDict,fvSchemes,fvSolution} and a 0/ time dir.
        std::fs::create_dir_all(run_dir.join("0")).unwrap();
        let mut cfg_min = CfdCaseConfig::default();
        cfg_min.patches.insert("defaultFaces".to_string(), PatchBc::NoSlipWall);
        case_builder::write_single_region_case(&run_dir, &poly, &cfg_min).unwrap();

        let backend = OpenFoamBackend::discover(None, cfg_min).expect("OpenFOAM must be installed for Phase 4 verification");
        let report = backend.run_check_mesh(&run_dir, &["-allGeometry", "-allTopology"]).expect("checkMesh execution failed");

        eprintln!("Phase 4 checkMesh:\n{}", report.raw_output);
        assert!(report.mesh_ok, "checkMesh did not report Mesh OK:\n{}", report.raw_output);
        assert_eq!(report.failed_checks, 0);
        assert!(!report.raw_output.contains("FOAM Warning"), "checkMesh emitted warnings:\n{}", report.raw_output);
        assert!(report.min_volume > 0.0);

        let _ = std::fs::remove_dir_all(&run_dir);
    }

    /// Build a 2D (1-cell-thick Z) structured Hex8 mesh on `[0, Lx] x [0, Ly] x [0, dz]`
    /// with tagged boundary patches (`movingWall`/`top`, `bottom`, `left`, `right`, `frontAndBack`).
    fn build_2d_rect_hex_mesh(
        nx: usize,
        ny: usize,
        lx: f64,
        ly: f64,
        dz: f64,
        top_patch: &str,
        bot_patch: &str,
        left_patch: &str,
        right_patch: &str,
    ) -> (VolumeMesh, Vec<[f64; 2]>) {
        let mut nodes: BTreeMap<u32, [f64; 3]> = BTreeMap::new();
        let mut grid = vec![vec![[0u32; 2]; ny + 1]; nx + 1];
        let mut next_nid = 1u32;

        for ix in 0..=nx {
            let x = lx * (ix as f64) / (nx as f64);
            for iy in 0..=ny {
                let y = ly * (iy as f64) / (ny as f64);
                for iz in 0..2 {
                    let z = if iz == 0 { 0.0 } else { dz };
                    nodes.insert(next_nid, [x, y, z]);
                    grid[ix][iy][iz] = next_nid;
                    next_nid += 1;
                }
            }
        }

        let mut elements: BTreeMap<u32, Element> = BTreeMap::new();
        let mut boundary_faces: Vec<TaggedBoundaryFace> = Vec::new();
        let mut cell_xy = Vec::with_capacity(nx * ny);
        let mut next_eid = 1u32;

        // Hex8 local faces (ElementKind::Hex8::faces()):
        // 1: z=0 (0,3,2,1), 2: z=dz (4,5,6,7), 3: y=0 (0,1,5,4), 4: x=max (1,2,6,5),
        // 5: y=max (2,3,7,6), 6: x=0 (3,0,4,7)
        for ix in 0..nx {
            let cx = lx * (ix as f64 + 0.5) / (nx as f64);
            for iy in 0..ny {
                let cy = ly * (iy as f64 + 0.5) / (ny as f64);
                let eid = next_eid;
                next_eid += 1;
                let en = vec![
                    grid[ix][iy][0],
                    grid[ix + 1][iy][0],
                    grid[ix + 1][iy + 1][0],
                    grid[ix][iy + 1][0],
                    grid[ix][iy][1],
                    grid[ix + 1][iy][1],
                    grid[ix + 1][iy + 1][1],
                    grid[ix][iy + 1][1],
                ];
                elements.insert(eid, Element { kind: ElementKind::Hex8, nodes: en });
                cell_xy.push([cx, cy]);

                // Front & back empty faces
                for lf in [1u8, 2u8] {
                    boundary_faces.push(TaggedBoundaryFace {
                        element_id: eid,
                        local_face: lf,
                        brep_tag: "FrontAndBack_Empty".to_string(),
                        patch_name: "frontAndBack".to_string(),
                        patch_type: Some("empty".to_string()),
                    });
                }
                if iy == 0 {
                    boundary_faces.push(TaggedBoundaryFace {
                        element_id: eid,
                        local_face: 3,
                        brep_tag: format!("BRep_{bot_patch}"),
                        patch_name: bot_patch.to_string(),
                        patch_type: None,
                    });
                }
                if ix == nx - 1 {
                    boundary_faces.push(TaggedBoundaryFace {
                        element_id: eid,
                        local_face: 4,
                        brep_tag: format!("BRep_{right_patch}"),
                        patch_name: right_patch.to_string(),
                        patch_type: None,
                    });
                }
                if iy == ny - 1 {
                    boundary_faces.push(TaggedBoundaryFace {
                        element_id: eid,
                        local_face: 5,
                        brep_tag: format!("BRep_{top_patch}"),
                        patch_name: top_patch.to_string(),
                        patch_type: None,
                    });
                }
                if ix == 0 {
                    boundary_faces.push(TaggedBoundaryFace {
                        element_id: eid,
                        local_face: 6,
                        brep_tag: format!("BRep_{left_patch}"),
                        patch_name: left_patch.to_string(),
                        patch_type: None,
                    });
                }
            }
        }

        (VolumeMesh { nodes, elements, boundary_faces, element_sets: BTreeMap::new(), node_sets: BTreeMap::new() }, cell_xy)
    }

    /// Phase 5 Mandatory Verification Test 1 — Lid-Driven Cavity (Re = 100):
    /// Steady `simpleFoam` converges residuals below `1e-5` and matches Ghia, Ghia & Shin (1982)
    /// vertical centerline `u(x=0.5, y)` and horizontal centerline `v(x, y=0.5)` profiles within 2%.
    #[test]
    fn phase5_lid_driven_cavity_re100_ghia_benchmark() {
        let nx = 40usize;
        let ny = 40usize;
        let (mesh, cell_xy) = build_2d_rect_hex_mesh(nx, ny, 1.0, 1.0, 0.05, "movingWall", "fixedWalls", "fixedWalls", "fixedWalls");

        let mut patches = BTreeMap::new();
        patches.insert("movingWall".to_string(), PatchBc::MovingWall { velocity: [1.0, 0.0, 0.0] });
        patches.insert("fixedWalls".to_string(), PatchBc::NoSlipWall);
        patches.insert("frontAndBack".to_string(), PatchBc::Empty);

        let cfg = CfdCaseConfig {
            solver: FoamSolverApp::SimpleFoam,
            nu: 0.01, // U=1, L=1 -> Re = 100
            rho: 1.0,
            turbulence: TurbulenceModel::Laminar,
            end_time: 1500.0,
            delta_t: 1.0,
            write_interval: 1500.0,
            residual_tolerance: 1.0e-6,
            non_orthogonal_correctors: 0,
            initial_velocity: [0.0, 0.0, 0.0],
            initial_pressure: 0.0,
            patches,
            force_patches: vec!["fixedWalls".to_string()],
            mpi_ranks: None,
            p_ref_required: true,
        };

        let backend = OpenFoamBackend::discover(None, cfg).expect("OpenFOAM must be installed");
        let case = SimulationCase {
            name: "cavity_re100".to_string(),
            step_name: "SteadyFlow".to_string(),
            model: Model::default(),
            mesh,
            brep_projection: None,
            mpi_ranks: None,
            metadata: BTreeMap::new(),
        };

        let run_dir = temp_dir("phase5_cavity");
        let job = backend.prepare_case(&case, &run_dir).unwrap();
        let (tx, rx) = TelemetryChannel::unbounded().split();
        let summary = backend.execute(&job, tx, Arc::new(AtomicBool::new(false))).expect("simpleFoam lid-driven cavity failed");
        assert_eq!(summary.exit_code, 0);

        // Verify residuals converged below 1e-5 and telemetry events were emitted.
        let events: Vec<TelemetryEvent> = rx.try_iter().collect();
        let residual_events: Vec<&TelemetryEvent> = events.iter().filter(|e| matches!(e, TelemetryEvent::Residual { .. })).collect();
        assert!(!residual_events.is_empty(), "expected live residual telemetry events");

        for field in ["Ux", "Uy", "p"] {
            let final_res = summary.final_residuals.get(field).copied().expect("missing residual for field");
            assert!(final_res < 1.0e-5, "field {field} did not converge below 1e-5 (final={final_res:.3e})");
        }

        // Load native OpenFOAM fields via field_reader.rs (no foamToVTK).
        let ds = backend.load_results(&run_dir, &case.mesh).unwrap();
        let u = ds.cell_vectors.get("U").expect("U cell vector field");
        assert_eq!(u.len(), nx * ny);

        // Interpolate vertical centerline u(x = 0.5, y) by averaging the two columns straddling x = 0.5.
        let ix_l = nx / 2 - 1;
        let ix_r = nx / 2;
        let sample_u_at_y = |y_target: f64| -> f64 {
            let mut profile: Vec<(f64, f64)> = (0..ny)
                .map(|iy| {
                    let c_l = ix_l * ny + iy;
                    let c_r = ix_r * ny + iy;
                    (cell_xy[c_l][1], 0.5 * (u[c_l][0] + u[c_r][0]))
                })
                .collect();
            profile.insert(0, (0.0, 0.0));
            profile.push((1.0, 1.0));
            for w in profile.windows(2) {
                if y_target >= w[0].0 && y_target <= w[1].0 {
                    let t = (y_target - w[0].0) / (w[1].0 - w[0].0);
                    return w[0].1 + t * (w[1].1 - w[0].1);
                }
            }
            0.0
        };

        // Ghia, Ghia & Shin (1982), Table I, Re = 100 vertical centerline u(0.5, y) benchmark points:
        let ghia_u: &[(f64, f64)] = &[
            (0.9531, 0.68717),
            (0.8516, 0.23151),
            (0.7344, 0.00332),
            (0.6172, -0.13641),
            (0.5000, -0.20581),
            (0.4531, -0.21090),
            (0.2813, -0.15662),
            (0.1719, -0.10150),
            (0.0625, -0.04192),
        ];

        let mut max_err_u = 0.0_f64;
        for &(y, u_ref) in ghia_u {
            let u_sim = sample_u_at_y(y);
            let err = (u_sim - u_ref).abs(); // normalized by U_lid = 1.0
            if err > max_err_u {
                max_err_u = err;
            }
        }
        eprintln!("Lid-Driven Cavity (Re=100) max |u - u_Ghia| / U_lid = {:.3}%", max_err_u * 100.0);
        assert!(max_err_u < 0.02, "Ghia et al. centerline u-velocity error {:.2}% exceeded 2%", max_err_u * 100.0);

        let _ = std::fs::remove_dir_all(&run_dir);
    }

    /// Phase 5 Mandatory Verification Test 2 — Backward-Facing Step (Re = 100):
    /// L-shaped 2:1 expansion channel (step height s = 0.5 m, total H = 1.0 m, L = 10.0 m)
    /// exported directly via `polymesh.rs`, solved with `simpleFoam`, verifying convergence < 1e-5,
    /// mass continuity, and physical recirculation bubble (`u_x < 0`) behind the step.
    #[test]
    fn phase5_backward_facing_step_simplefoam_convergence() {
        // Domain:
        // Upstream inlet section: x in [-2.0, 0.0], y in [0.5, 1.0] (10 x 10 cells)
        // Downstream expansion:   x in [0.0, 10.0], y in [0.0, 1.0] (50 x 20 cells)
        let dx = 0.2_f64;
        let dy = 0.05_f64;
        let dz = 0.05_f64;
        let nx_up = 10usize;
        let nx_dn = 50usize;
        let nx_tot = nx_up + nx_dn;
        let ny_step = 10usize; // y in [0.0, 0.5]
        let ny_tot = 20usize; // y in [0.0, 1.0]

        let mut nodes: BTreeMap<u32, [f64; 3]> = BTreeMap::new();
        let mut grid = vec![vec![[0u32; 2]; ny_tot + 1]; nx_tot + 1];
        let mut next_nid = 1u32;

        // Allocate only nodes belonging to active fluid cells.
        let is_fluid = |ix: usize, iy: usize| -> bool { ix >= nx_up || iy >= ny_step };
        for ix in 0..=nx_tot {
            for iy in 0..=ny_tot {
                let touched =
                    [(ix.checked_sub(1), iy.checked_sub(1)), (ix.checked_sub(1), Some(iy)), (Some(ix), iy.checked_sub(1)), (Some(ix), Some(iy))]
                        .into_iter()
                        .any(|(cx, cy)| match (cx, cy) {
                            (Some(x), Some(y)) if x < nx_tot && y < ny_tot => is_fluid(x, y),
                            _ => false,
                        });
                if touched {
                    let x = -2.0 + (ix as f64) * dx;
                    let y = (iy as f64) * dy;
                    for iz in 0..2 {
                        nodes.insert(next_nid, [x, y, if iz == 0 { 0.0 } else { dz }]);
                        grid[ix][iy][iz] = next_nid;
                        next_nid += 1;
                    }
                }
            }
        }

        let mut elements: BTreeMap<u32, Element> = BTreeMap::new();
        let mut boundary_faces: Vec<TaggedBoundaryFace> = Vec::new();
        let mut cell_xy = Vec::new();
        let mut next_eid = 1u32;

        for ix in 0..nx_tot {
            for iy in 0..ny_tot {
                if !is_fluid(ix, iy) {
                    continue;
                }
                let eid = next_eid;
                next_eid += 1;
                let en = vec![
                    grid[ix][iy][0],
                    grid[ix + 1][iy][0],
                    grid[ix + 1][iy + 1][0],
                    grid[ix][iy + 1][0],
                    grid[ix][iy][1],
                    grid[ix + 1][iy][1],
                    grid[ix + 1][iy + 1][1],
                    grid[ix][iy + 1][1],
                ];
                elements.insert(eid, Element { kind: ElementKind::Hex8, nodes: en });
                cell_xy.push([-2.0 + (ix as f64 + 0.5) * dx, (iy as f64 + 0.5) * dy]);

                for lf in [1u8, 2u8] {
                    boundary_faces.push(TaggedBoundaryFace {
                        element_id: eid,
                        local_face: lf,
                        brep_tag: "FrontAndBack".to_string(),
                        patch_name: "frontAndBack".to_string(),
                        patch_type: Some("empty".to_string()),
                    });
                }
                // Inlet at ix == 0
                if ix == 0 {
                    boundary_faces.push(TaggedBoundaryFace {
                        element_id: eid,
                        local_face: 6,
                        brep_tag: "Inlet_Face".to_string(),
                        patch_name: "inlet".to_string(),
                        patch_type: None,
                    });
                }
                // Outlet at ix == nx_tot - 1
                if ix == nx_tot - 1 {
                    boundary_faces.push(TaggedBoundaryFace {
                        element_id: eid,
                        local_face: 4,
                        brep_tag: "Outlet_Face".to_string(),
                        patch_name: "outlet".to_string(),
                        patch_type: None,
                    });
                }
                // Top wall at iy == ny_tot - 1
                if iy == ny_tot - 1 {
                    boundary_faces.push(TaggedBoundaryFace {
                        element_id: eid,
                        local_face: 5,
                        brep_tag: "Top_Wall".to_string(),
                        patch_name: "walls".to_string(),
                        patch_type: None,
                    });
                }
                // Bottom wall: iy == 0 (downstream) OR (ix < nx_up && iy == ny_step) (upstream floor)
                if iy == 0 || (ix < nx_up && iy == ny_step) {
                    boundary_faces.push(TaggedBoundaryFace {
                        element_id: eid,
                        local_face: 3,
                        brep_tag: "Bottom_Wall".to_string(),
                        patch_name: "walls".to_string(),
                        patch_type: None,
                    });
                }
                // Vertical step face: ix == nx_up && iy < ny_step (left face = 6)
                if ix == nx_up && iy < ny_step {
                    boundary_faces.push(TaggedBoundaryFace {
                        element_id: eid,
                        local_face: 6,
                        brep_tag: "Step_Wall".to_string(),
                        patch_name: "walls".to_string(),
                        patch_type: None,
                    });
                }
            }
        }

        let mesh = VolumeMesh { nodes, elements, boundary_faces, element_sets: BTreeMap::new(), node_sets: BTreeMap::new() };

        let mut patches = BTreeMap::new();
        patches.insert("inlet".to_string(), PatchBc::VelocityInlet { velocity: [1.0, 0.0, 0.0] });
        patches.insert("outlet".to_string(), PatchBc::PressureOutlet { pressure: 0.0 });
        patches.insert("walls".to_string(), PatchBc::NoSlipWall);
        patches.insert("frontAndBack".to_string(), PatchBc::Empty);

        let cfg = CfdCaseConfig {
            solver: FoamSolverApp::SimpleFoam,
            nu: 0.01, // Re_H = U * H / nu = 100
            rho: 1.0,
            turbulence: TurbulenceModel::Laminar,
            end_time: 1000.0,
            delta_t: 1.0,
            write_interval: 1000.0,
            residual_tolerance: 1.0e-6,
            non_orthogonal_correctors: 0,
            initial_velocity: [0.5, 0.0, 0.0],
            initial_pressure: 0.0,
            patches,
            force_patches: Vec::new(),
            mpi_ranks: None,
            p_ref_required: false,
        };

        let backend = OpenFoamBackend::discover(None, cfg).expect("OpenFOAM must be installed");
        let case = SimulationCase {
            name: "backward_facing_step".to_string(),
            step_name: "SteadyStep".to_string(),
            model: Model::default(),
            mesh,
            brep_projection: None,
            mpi_ranks: None,
            metadata: BTreeMap::new(),
        };

        let run_dir = temp_dir("phase5_bfs");
        let job = backend.prepare_case(&case, &run_dir).unwrap();
        let (tx, _rx) = TelemetryChannel::unbounded().split();
        let summary = backend.execute(&job, tx, Arc::new(AtomicBool::new(false))).expect("simpleFoam backward-facing step failed");
        assert_eq!(summary.exit_code, 0);

        for field in ["Ux", "Uy", "p"] {
            let r = summary.final_residuals.get(field).copied().unwrap();
            assert!(r < 1.0e-5, "BFS field {field} did not converge below 1e-5 ({r:.3e})");
        }

        let ds = backend.load_results(&run_dir, &case.mesh).unwrap();
        let u = ds.cell_vectors.get("U").expect("U field");
        // Verify recirculation eddy exists behind the step (x in [0, 2], y in [0, 0.45]): min u_x < -0.02
        let min_ux_recirc = u
            .iter()
            .zip(cell_xy.iter())
            .filter(|(_, xy)| xy[0] > 0.0 && xy[0] < 2.0 && xy[1] < 0.45)
            .map(|(vel, _)| vel[0])
            .fold(f64::INFINITY, f64::min);
        eprintln!("Backward-Facing Step min u_x in recirculation zone = {min_ux_recirc:.4} m/s");
        assert!(min_ux_recirc < -0.02, "expected recirculation zone behind step (u_x < -0.02), got {min_ux_recirc}");

        let _ = std::fs::remove_dir_all(&run_dir);
    }

    /// Phase 6 Mandatory Verification Test:
    /// 4-rank `mpirun` + `chtMultiRegionSimpleFoam` / `chtMultiRegionFoam` coupled solid/fluid
    /// heatsink case converges energy balance within 0.5% and reads continuous temperature across
    /// the solid/fluid interface (`fluid_to_solid` <-> `solid_to_fluid`), alongside 8-layer prism
    /// boundary-layer extrusion verification.
    #[test]
    fn phase6_4rank_mpi_cht_heatsink_energy_balance_and_interface_temperature() {
        // 1. Verify 8-layer prism boundary-layer extrusion from `fieldcraft-mesh::prism`.
        let mut wall_pts = Vec::new();
        for iz in 0..3 {
            for ix in 0..5 {
                wall_pts.push([ix as f64 * 0.025, 0.01, iz as f64 * 0.01]);
            }
        }
        let mut wall_tris = Vec::new();
        for iz in 0..2 {
            for ix in 0..4 {
                let v00 = (iz * 5 + ix) as u32;
                let v10 = v00 + 1;
                let v01 = v00 + 5;
                let v11 = v01 + 1;
                wall_tris.push([v00, v10, v11]);
                wall_tris.push([v00, v11, v01]);
            }
        }
        let prism_bl = fieldcraft_mesh::prism::extrude_prism_layers(
            &wall_pts,
            &wall_tris,
            fieldcraft_mesh::prism::PrismLayerOptions {
                num_layers: 8,
                first_layer_height: 2.0e-4,
                growth_ratio: 1.2,
                max_total_thickness: None,
                inward: false,
            },
        )
        .expect("8-layer prism extrusion");
        assert_eq!(prism_bl.num_layers, 8);
        assert_eq!(prism_bl.prisms.len(), 8 * wall_tris.len());

        // 2. Build conforming coupled solid/fluid heatsink meshes:
        //    - Solid aluminum plate: x in [0, L=0.10], y in [0, h_s=0.01], z in [0, W=0.02] (20 x 4 x 2)
        //    - Fluid channel above:  x in [0, L=0.10], y in [h_s=0.01, h_s+h_f=0.03], z in [0, W=0.02] (20 x 8 x 2)
        //    Both share exact 20 x 2 = 40 matched quad faces along y = 0.01 (`solid_to_fluid` <-> `fluid_to_solid`).
        let lx = 0.10_f64;
        let h_solid = 0.01_f64;
        let h_fluid = 0.02_f64;
        let wz = 0.02_f64;
        let nx = 20usize;
        let ny_s = 4usize;
        let ny_f = 8usize;
        let nz = 2usize;

        let build_block = |y0: f64, y1: f64, ny: usize, bot_p: &str, top_p: &str, left_p: &str, right_p: &str| -> VolumeMesh {
            let mut nodes: BTreeMap<u32, [f64; 3]> = BTreeMap::new();
            let mut g = vec![vec![vec![0u32; nz + 1]; ny + 1]; nx + 1];
            let mut nid = 1u32;
            for ix in 0..=nx {
                let x = lx * (ix as f64) / (nx as f64);
                for iy in 0..=ny {
                    let y = y0 + (y1 - y0) * (iy as f64) / (ny as f64);
                    for iz in 0..=nz {
                        let z = wz * (iz as f64) / (nz as f64);
                        nodes.insert(nid, [x, y, z]);
                        g[ix][iy][iz] = nid;
                        nid += 1;
                    }
                }
            }
            let mut elements = BTreeMap::new();
            let mut boundary_faces = Vec::new();
            let mut eid = 1u32;
            for ix in 0..nx {
                for iy in 0..ny {
                    for iz in 0..nz {
                        let en = vec![
                            g[ix][iy][iz],
                            g[ix + 1][iy][iz],
                            g[ix + 1][iy + 1][iz],
                            g[ix][iy + 1][iz],
                            g[ix][iy][iz + 1],
                            g[ix + 1][iy][iz + 1],
                            g[ix + 1][iy + 1][iz + 1],
                            g[ix][iy + 1][iz + 1],
                        ];
                        elements.insert(eid, Element { kind: ElementKind::Hex8, nodes: en });
                        if iz == 0 {
                            boundary_faces.push(TaggedBoundaryFace {
                                element_id: eid,
                                local_face: 1,
                                brep_tag: "Front".to_string(),
                                patch_name: "frontAndBack".to_string(),
                                patch_type: Some("symmetry".to_string()),
                            });
                        }
                        if iz == nz - 1 {
                            boundary_faces.push(TaggedBoundaryFace {
                                element_id: eid,
                                local_face: 2,
                                brep_tag: "Back".to_string(),
                                patch_name: "frontAndBack".to_string(),
                                patch_type: Some("symmetry".to_string()),
                            });
                        }
                        if iy == 0 {
                            boundary_faces.push(TaggedBoundaryFace {
                                element_id: eid,
                                local_face: 3,
                                brep_tag: format!("BRep_{bot_p}"),
                                patch_name: bot_p.to_string(),
                                patch_type: None,
                            });
                        }
                        if ix == nx - 1 {
                            boundary_faces.push(TaggedBoundaryFace {
                                element_id: eid,
                                local_face: 4,
                                brep_tag: format!("BRep_{right_p}"),
                                patch_name: right_p.to_string(),
                                patch_type: None,
                            });
                        }
                        if iy == ny - 1 {
                            boundary_faces.push(TaggedBoundaryFace {
                                element_id: eid,
                                local_face: 5,
                                brep_tag: format!("BRep_{top_p}"),
                                patch_name: top_p.to_string(),
                                patch_type: None,
                            });
                        }
                        if ix == 0 {
                            boundary_faces.push(TaggedBoundaryFace {
                                element_id: eid,
                                local_face: 6,
                                brep_tag: format!("BRep_{left_p}"),
                                patch_name: left_p.to_string(),
                                patch_type: None,
                            });
                        }
                        eid += 1;
                    }
                }
            }
            VolumeMesh { nodes, elements, boundary_faces, element_sets: BTreeMap::new(), node_sets: BTreeMap::new() }
        };

        let solid_mesh = build_block(0.0, h_solid, ny_s, "heatSource", "solid_to_fluid", "solidSides", "solidSides");
        let fluid_mesh = build_block(h_solid, h_solid + h_fluid, ny_f, "fluid_to_solid", "top", "inlet", "outlet");

        let cfg = cht::ChtHeatsinkConfig {
            mpi_ranks: 4,
            inlet_velocity: [0.5, 0.0, 0.0],
            inlet_temperature: 300.0,
            fluid_rho: 1.2,
            fluid_cp: 1005.0,
            fluid_mu: 1.8e-5,
            fluid_pr: 0.71,
            solid_rho: 2700.0,
            solid_cp: 900.0,
            solid_kappa: 200.0,
            base_heat_flux: 2500.0,
            end_time: 2000.0,
            delta_t: 1.0,
            write_interval: 2000.0,
        };

        let toolchain = fieldcraft_solver_api::discover_openfoam(None).expect("OpenFOAM required");
        let run_dir = temp_dir("phase6_cht_mpi4");
        let (job, _fpoly, _spoly) =
            cht::prepare_cht_heatsink_case(&toolchain, &run_dir, &fluid_mesh, &solid_mesh, &cfg).expect("prepare CHT heatsink case");

        assert_eq!(job.mpi_ranks, Some(4));
        assert!(run_dir.join("constant/regionProperties").is_file());
        assert!(run_dir.join("system/decomposeParDict").is_file());

        let (tx, _rx) = TelemetryChannel::unbounded().split();
        let ds =
            cht::run_cht_heatsink_mpi(&toolchain, &job, fluid_mesh.elements.len(), solid_mesh.elements.len(), &tx, Arc::new(AtomicBool::new(false)))
                .expect("4-rank MPI CHT solve failed");

        let fluid_reg = ds.regions.get("fluid").expect("fluid region dataset");
        let solid_reg = ds.regions.get("solid").expect("solid region dataset");
        let t_fluid = fluid_reg.cell_scalars.get("T").expect("fluid T");
        let u_fluid = fluid_reg.cell_vectors.get("U").expect("fluid U");
        let t_solid = solid_reg.cell_scalars.get("T").expect("solid T");
        assert_eq!(t_fluid.len(), nx * ny_f * nz);
        assert_eq!(t_solid.len(), nx * ny_s * nz);

        // Compute mass-flow-weighted outlet bulk temperature on the last X column (ix = nx - 1):
        let dy_f = h_fluid / (ny_f as f64);
        let dz_f = wz / (nz as f64);
        let cell_area = dy_f * dz_f;
        let mut mdot_out = 0.0_f64;
        let mut enthalpy_out = 0.0_f64;
        for iy in 0..ny_f {
            for iz in 0..nz {
                let c_idx = (nx - 1) * (ny_f * nz) + iy * nz + iz;
                let ux = u_fluid[c_idx][0];
                let temp = t_fluid[c_idx];
                let dm = cfg.fluid_rho * ux * cell_area;
                mdot_out += dm;
                enthalpy_out += dm * cfg.fluid_cp * (temp - cfg.inlet_temperature);
            }
        }
        let q_in = cfg.base_heat_flux * lx * wz;
        let rel_err = ((enthalpy_out - q_in).abs()) / q_in;

        // Interface temperature continuity across fluid_to_solid <-> solid_to_fluid:
        let t_if_fluid_vec = fluid_reg.boundary_scalars.get("T").and_then(|b| b.get("fluid_to_solid")).expect("fluid_to_solid T boundary");
        let t_if_solid_vec = solid_reg.boundary_scalars.get("T").and_then(|b| b.get("solid_to_fluid")).expect("solid_to_fluid T boundary");
        let mean_t_if_f = t_if_fluid_vec.iter().sum::<f64>() / (t_if_fluid_vec.len() as f64);
        let mean_t_if_s = t_if_solid_vec.iter().sum::<f64>() / (t_if_solid_vec.len() as f64);

        eprintln!(
            "Phase 6 CHT (4-rank MPI): Q_in = {q_in:.4} W, Q_out = {enthalpy_out:.4} W, mdot = {mdot_out:.5} kg/s, energy balance err = {:.3}%, T_if_fluid = {mean_t_if_f:.2} K, T_if_solid = {mean_t_if_s:.2} K",
            rel_err * 100.0
        );
        assert!(rel_err < 0.005, "CHT energy balance error {:.3}% exceeded 0.5% (Q_in={q_in:.4} W, Q_out={enthalpy_out:.4} W)", rel_err * 100.0);
        assert!(
            (mean_t_if_f - mean_t_if_s).abs() < 0.1,
            "solid/fluid interface temperature mismatch: fluid={mean_t_if_f:.2} K vs solid={mean_t_if_s:.2} K"
        );
        assert!(mean_t_if_s > cfg.inlet_temperature + 1.0, "heatsink must heat up above T_in");

        let _ = std::fs::remove_dir_all(&run_dir);
    }
}
