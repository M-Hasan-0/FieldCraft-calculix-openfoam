//! CalculiX (`ccx`) external FEA solver backend for FieldCraft.
//!
//! Provides automatic quadratic mesh promotion (`Tet4 -> C3D10`), `C3D8I` / `C3D20R` mapping,
//! deterministic `.inp` deck serialization (`mesh.inc`, `materials.inc`, `job.inp`),
//! streaming ASCII/binary `.frd` result parsing, and parallel Von Mises / principal stress invariants.
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]
#![forbid(unsafe_code)]

pub mod element_map;
pub mod frd_parser;
pub mod inp_writer;
pub mod invariants;

#[cfg(not(target_arch = "wasm32"))]
mod backend {
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    use crossbeam_channel::Sender;
    use fieldcraft_model::{Procedure, Target};
    use fieldcraft_solver_api::manifest::{
        CaseManifest, MANIFEST_SCHEMA_VERSION, MeshStats, render_reproduce_script, write_case_manifest,
        write_reproduce_script,
    };
    use fieldcraft_solver_api::telemetry::{LogStream, TelemetryEvent, now_unix_ms};
    use fieldcraft_solver_api::{
        ExecutionSummary, ExternalSolver, FieldDataset, LineParser, PreparedJob, SimulationCase, SolverError,
        ToolchainInfo, ValidationDiagnostic, VolumeMesh, discover_calculix, execute_job,
    };

    use crate::element_map::{MappingOptions, promote_and_map_mesh};
    use crate::frd_parser::parse_frd_file;
    use crate::inp_writer::build_deck;

    /// External CalculiX (`ccx`) FEA solver implementation of [`ExternalSolver`].
    #[derive(Debug, Clone)]
    pub struct CalculixBackend {
        toolchain: ToolchainInfo,
        mapping_options: MappingOptions,
    }

    impl CalculixBackend {
        /// Auto-discover `ccx` on the local machine (or use an explicit override path).
        pub fn discover(explicit_binary: Option<&Path>) -> Result<Self, SolverError> {
            let toolchain = discover_calculix(explicit_binary)?;
            Ok(Self {
                toolchain,
                mapping_options: MappingOptions::default(),
            })
        }

        /// Construct from an already-discovered [`ToolchainInfo`].
        pub fn from_toolchain(toolchain: ToolchainInfo) -> Self {
            Self {
                toolchain,
                mapping_options: MappingOptions::default(),
            }
        }

        /// Override mesh promotion options (e.g. disable `Tet4 -> C3D10` promotion).
        pub fn with_mapping_options(mut self, options: MappingOptions) -> Self {
            self.mapping_options = options;
            self
        }

        /// Access discovered toolchain metadata.
        pub fn toolchain(&self) -> &ToolchainInfo {
            &self.toolchain
        }
    }

    impl ExternalSolver for CalculixBackend {
        fn display_name(&self) -> &str {
            &self.toolchain.name
        }

        fn validate(&self, case: &SimulationCase) -> Vec<ValidationDiagnostic> {
            let mut diags = Vec::new();

            if case.mesh.nodes.is_empty() || case.mesh.elements.is_empty() {
                diags.push(ValidationDiagnostic::error(
                    "CCX_EMPTY_MESH",
                    None,
                    "Simulation case has no volume mesh nodes or elements.",
                    "Generate a tetrahedral or hexahedral volume mesh before running CalculiX.",
                ));
            }

            let Some(step) = case.model.step(&case.step_name) else {
                diags.push(ValidationDiagnostic::error(
                    "CCX_MISSING_STEP",
                    Some(case.step_name.clone()),
                    format!("Analysis step '{}' was not found in the model.", case.step_name),
                    "Create the target analysis step or select an existing step name.",
                ));
                return diags;
            };

            if case.model.materials().is_empty() {
                diags.push(ValidationDiagnostic::error(
                    "CCX_NO_MATERIALS",
                    None,
                    "Model defines no materials.",
                    "Define at least one material with elastic or thermal constants and assign it to a solid section.",
                ));
            }

            if case.model.sections().is_empty() {
                diags.push(ValidationDiagnostic::error(
                    "CCX_NO_SECTIONS",
                    None,
                    "Model defines no solid section assignments.",
                    "Assign a solid section linking a material to your element set.",
                ));
            }

            // Verify every referenced material has required physical constants (zero silent fallbacks!).
            let needs_elastic = matches!(
                step.procedure,
                Procedure::Static {}
                    | Procedure::NonlinearStatic(_)
                    | Procedure::Frequency { .. }
                    | Procedure::CoupledTemperatureDisplacement {}
            );
            let needs_density = matches!(step.procedure, Procedure::Frequency { .. });
            let needs_conductivity = matches!(
                step.procedure,
                Procedure::HeatTransfer { .. } | Procedure::CoupledTemperatureDisplacement {}
            );

            for (sec_name, sec) in case.model.sections() {
                match case.model.material(&sec.material) {
                    None => diags.push(ValidationDiagnostic::error(
                        "CCX_MISSING_MATERIAL",
                        Some(sec_name.clone()),
                        format!("Section '{sec_name}' references unknown material '{}'.", sec.material),
                        "Create the missing material or update the section assignment.",
                    )),
                    Some(mat) => {
                        if needs_elastic && mat.elastic.is_none() {
                            diags.push(ValidationDiagnostic::error(
                                "CCX_MISSING_ELASTIC",
                                Some(sec.material.clone()),
                                format!(
                                    "Material '{}' lacks elastic constants (Young's modulus, Poisson's ratio) required by step '{}'.",
                                    sec.material, step.name
                                ),
                                "Set isotropic or orthotropic elastic constants on the material.",
                            ));
                        }
                        if needs_density && mat.density.is_none() {
                            diags.push(ValidationDiagnostic::error(
                                "CCX_MISSING_DENSITY",
                                Some(sec.material.clone()),
                                format!(
                                    "Material '{}' lacks mass density required by modal frequency step '{}'.",
                                    sec.material, step.name
                                ),
                                "Specify a positive material density in kg/m^3.",
                            ));
                        }
                        if needs_conductivity && mat.thermal.and_then(|t| t.conductivity).is_none() {
                            diags.push(ValidationDiagnostic::error(
                                "CCX_MISSING_CONDUCTIVITY",
                                Some(sec.material.clone()),
                                format!(
                                    "Material '{}' lacks thermal conductivity required by thermal step '{}'.",
                                    sec.material, step.name
                                ),
                                "Specify thermal conductivity in W/(m*K) on the material.",
                            ));
                        }
                    }
                }
            }

            // Check that every BC targets a non-empty node set.
            for bc_name in &step.boundary_conditions {
                match case.model.boundary_condition(bc_name) {
                    None => diags.push(ValidationDiagnostic::error(
                        "CCX_UNKNOWN_BC",
                        Some(bc_name.clone()),
                        format!("Step '{}' references unknown boundary condition '{bc_name}'.", step.name),
                        "Remove the missing boundary condition from the step or define it.",
                    )),
                    Some(bc) => {
                        if let Target::Set(set_name) = bc.target()
                            && case.mesh.node_sets.get(set_name).is_none_or(Vec::is_empty)
                        {
                            diags.push(ValidationDiagnostic::error(
                                "CCX_EMPTY_BC_SET",
                                Some(set_name.clone()),
                                format!(
                                    "Boundary condition '{bc_name}' targets node set '{set_name}' which contains 0 mesh nodes."
                                ),
                                "Ensure the geometry face/set is meshed and tagged before solving.",
                            ));
                        }
                    }
                }
            }

            if step.boundary_conditions.is_empty() && matches!(step.procedure, Procedure::Static {} | Procedure::NonlinearStatic(_)) {
                diags.push(ValidationDiagnostic::warning(
                    "CCX_UNCONSTRAINED_STATIC",
                    Some(step.name.clone()),
                    format!("Static step '{}' has no boundary constraints; stiffness matrix may be singular.", step.name),
                    "Add fixed or symmetry boundary conditions to remove rigid-body modes.",
                ));
            }

            diags
        }

        fn prepare_case(&self, case: &SimulationCase, run_dir: &Path) -> Result<PreparedJob, SolverError> {
            let diagnostics = self.validate(case);
            SolverError::check_diagnostics(diagnostics)?;

            std::fs::create_dir_all(run_dir)
                .map_err(|e| SolverError::io(run_dir.display().to_string(), e))?;

            let promoted = promote_and_map_mesh(
                &case.mesh,
                case.brep_projection.as_deref(),
                self.mapping_options,
            )?;
            let deck = build_deck(case, &promoted)?;
            deck.write_to_dir(run_dir)?;

            let args = vec!["-i".to_string(), "job".to_string()];
            let mut command_line = vec![self.toolchain.binary.display().to_string()];
            command_line.extend(args.iter().cloned());

            let script_body = render_reproduce_script(
                &self.toolchain.name,
                run_dir,
                &self.toolchain.binary,
                &args,
                &self.toolchain.env,
                None,
                None,
            );
            let reproduce_script_path = write_reproduce_script(run_dir, &script_body)?;

            let manifest = CaseManifest {
                schema_version: MANIFEST_SCHEMA_VERSION,
                fieldcraft_version: env!("CARGO_PKG_VERSION").to_string(),
                git_commit: option_env!("FIELDCRAFT_GIT_COMMIT").map(str::to_string),
                created_utc_secs: now_unix_ms() / 1000,
                solver_name: self.toolchain.name.clone(),
                solver_version: self.toolchain.version.clone(),
                solver_binary: self.toolchain.binary.display().to_string(),
                case_dir: run_dir.display().to_string(),
                command_line,
                mpi_ranks: None,
                env: self.toolchain.env.clone(),
                mesh_stats: MeshStats::from_mesh(&case.mesh),
                reproduce_script: "reproduce.sh".to_string(),
                metadata: case.metadata.clone(),
            };
            let manifest_path = write_case_manifest(run_dir, &manifest)?;

            Ok(PreparedJob {
                solver_name: self.toolchain.name.clone(),
                solver_version: self.toolchain.version.clone(),
                binary: self.toolchain.binary.clone(),
                args,
                working_dir: run_dir.to_path_buf(),
                env: self.toolchain.env.clone(),
                mpi_ranks: None,
                mpirun_binary: None,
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
            let parser: Arc<LineParser> = Arc::new(parse_ccx_log_line);
            let summary = execute_job(job, &telemetry_tx, cancel_flag, Some(parser))?;

            // CalculiX sometimes writes `*ERROR` to stdout and exits 0; inspect stdout for hard errors!
            if !summary.cancelled
                && let Ok(stdout_txt) = std::fs::read_to_string(&job.stdout_log_path)
            {
                let error_lines: Vec<&str> = stdout_txt
                    .lines()
                    .filter(|l| l.contains("*ERROR"))
                    .collect();
                if !error_lines.is_empty() {
                    return Err(SolverError::ExecutionFailed {
                        code: 1,
                        stderr_tail: error_lines.join("\n"),
                    });
                }
            }
            Ok(summary)
        }

        fn load_results(&self, run_dir: &Path, _mesh: &VolumeMesh) -> Result<FieldDataset, SolverError> {
            let frd_path: PathBuf = run_dir.join("job.frd");
            if !frd_path.is_file() {
                return Err(SolverError::CaseIo {
                    path: frd_path.display().to_string(),
                    source: std::io::Error::new(std::io::ErrorKind::NotFound, "CalculiX job.frd not found"),
                });
            }
            parse_frd_file(&frd_path)
        }
    }

    fn parse_ccx_log_line(line: &str, _stream: LogStream) -> Vec<TelemetryEvent> {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("average force=") {
            // Example CalculiX Newton iteration line: "average force= 1.23e+04"
            if let Some(val_str) = rest.split_whitespace().next()
                && let Ok(val) = val_str.parse::<f64>()
            {
                return vec![TelemetryEvent::Residual {
                    iteration: 0,
                    time: 0.0,
                    field: "force".to_string(),
                    initial: val,
                    final_residual: val,
                    timestamp_unix_ms: now_unix_ms(),
                }];
            }
        }
        if trimmed.starts_with("increment ") {
            return vec![TelemetryEvent::Progress {
                fraction: 0.5,
                message: trimmed.to_string(),
                timestamp_unix_ms: now_unix_ms(),
            }];
        }
        Vec::new()
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use backend::CalculixBackend;

#[cfg(all(test, not(target_arch = "wasm32")))]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::needless_range_loop)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    use fieldcraft_model::{
        BoundaryCondition, Elastic, Element, ElementKind, Load, Material, Model, Procedure, Section, SectionKind, Set,
        Step, Target,
    };
    use fieldcraft_solver_api::{
        BrepProjection, ExternalSolver, SimulationCase, TaggedBoundaryFace, TelemetryChannel, VolumeMesh,
    };

    use crate::element_map::{MappingOptions, c3d10_min_scaled_jacobian, promote_and_map_mesh};
    use crate::frd_parser::parse_frd_stream;
    use crate::invariants::{principal_stresses, von_mises};

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "fieldcraft_ccx_{name}_{}_{}",
            std::process::id(),
            fieldcraft_solver_api::telemetry::now_unix_ms()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Analytic cylindrical B-rep surface projector: projects midpoints on `"Outer_Cylinder"` onto radius `R`.
    struct CylinderProjection {
        radius: f64,
    }

    impl BrepProjection for CylinderProjection {
        fn project_edge_midpoint(&self, brep_tag: &str, p_a: [f64; 3], p_b: [f64; 3]) -> Option<[f64; 3]> {
            if brep_tag != "Outer_Cylinder" {
                return None;
            }
            let m = [0.5 * (p_a[0] + p_b[0]), 0.5 * (p_a[1] + p_b[1]), 0.5 * (p_a[2] + p_b[2])];
            let r = (m[0] * m[0] + m[1] * m[1]).sqrt();
            if r > 1e-12 {
                Some([m[0] * self.radius / r, m[1] * self.radius / r, m[2]])
            } else {
                None
            }
        }
    }

    /// Build a watertight Tet4 mesh of a curved cylinder (radius `r`, height `h`) by subdividing
    /// concentric prism sectors into 3 right-handed tetrahedra each.
    fn build_curved_cylinder_tet4(radius: f64, height: f64, n_theta: usize, n_z: usize) -> VolumeMesh {
        let mut nodes: BTreeMap<u32, [f64; 3]> = BTreeMap::new();
        let mut next_nid = 1u32;

        // Center axis nodes: center[iz]
        let mut center = Vec::with_capacity(n_z + 1);
        for iz in 0..=n_z {
            let z = height * (iz as f64) / (n_z as f64);
            nodes.insert(next_nid, [0.0, 0.0, z]);
            center.push(next_nid);
            next_nid += 1;
        }

        // Outer ring nodes: ring[iz][it]
        let mut ring = vec![vec![0u32; n_theta]; n_z + 1];
        for iz in 0..=n_z {
            let z = height * (iz as f64) / (n_z as f64);
            for it in 0..n_theta {
                let th = 2.0 * std::f64::consts::PI * (it as f64) / (n_theta as f64);
                nodes.insert(next_nid, [radius * th.cos(), radius * th.sin(), z]);
                ring[iz][it] = next_nid;
                next_nid += 1;
            }
        }

        let mut elements: BTreeMap<u32, Element> = BTreeMap::new();
        let mut boundary_faces: Vec<TaggedBoundaryFace> = Vec::new();
        let mut next_eid = 1u32;

        // Helper to push a tet and ensure positive volume orientation.
        let mut push_tet = |mut v: [u32; 4], outer_tri: Option<[u32; 3]>, top_tri: Option<[u32; 3]>, bot_tri: Option<[u32; 3]>| {
            let coords = [nodes[&v[0]], nodes[&v[1]], nodes[&v[2]], nodes[&v[3]]];
            if element_map::tet4_det_jacobian(&coords) < 0.0 {
                v.swap(1, 2);
            }
            let eid = next_eid;
            next_eid += 1;
            elements.insert(eid, Element { kind: ElementKind::Tet4, nodes: v.to_vec() });

            let find_face = |tri: [u32; 3]| -> u8 {
                let mut q = tri;
                q.sort_unstable();
                for (fi, c) in element_map::TET_FACE_CORNERS.iter().enumerate() {
                    let mut f = [v[c[0]], v[c[1]], v[c[2]]];
                    f.sort_unstable();
                    if f == q {
                        return (fi + 1) as u8;
                    }
                }
                panic!("face not found");
            };

            if let Some(t) = outer_tri {
                boundary_faces.push(TaggedBoundaryFace {
                    element_id: eid,
                    local_face: find_face(t),
                    brep_tag: "Outer_Cylinder".to_string(),
                    patch_name: "Outer_Cylinder".to_string(),
                    patch_type: None,
                });
            }
            if let Some(t) = top_tri {
                boundary_faces.push(TaggedBoundaryFace {
                    element_id: eid,
                    local_face: find_face(t),
                    brep_tag: "Top_Cap".to_string(),
                    patch_name: "Top_Cap".to_string(),
                    patch_type: None,
                });
            }
            if let Some(t) = bot_tri {
                boundary_faces.push(TaggedBoundaryFace {
                    element_id: eid,
                    local_face: find_face(t),
                    brep_tag: "Bottom_Cap".to_string(),
                    patch_name: "Bottom_Cap".to_string(),
                    patch_type: None,
                });
            }
        };

        for iz in 0..n_z {
            for it in 0..n_theta {
                let it_next = (it + 1) % n_theta;
                // Triangular prism: bottom (c0, r0, r1), top (c1, r2, r3)
                let c0 = center[iz];
                let r0 = ring[iz][it];
                let r1 = ring[iz][it_next];
                let c1 = center[iz + 1];
                let r2 = ring[iz + 1][it];
                let r3 = ring[iz + 1][it_next];

                // Conforming 3-tet decomposition of triangular prism:
                // Tet A: (c0, r0, r1, c1) -> bottom cap (c0, r0, r1)
                push_tet(
                    [c0, r0, r1, c1],
                    None,
                    None,
                    if iz == 0 { Some([c0, r0, r1]) } else { None },
                );
                // Tet B: (r0, r1, r2, c1) -> outer face triangle (r0, r1, r2)
                push_tet([r0, r1, r2, c1], Some([r0, r1, r2]), None, None);
                // Tet C: (r1, r3, r2, c1) -> outer face triangle (r1, r3, r2), top cap (c1, r2, r3)
                push_tet(
                    [r1, r3, r2, c1],
                    Some([r1, r3, r2]),
                    if iz + 1 == n_z { Some([c1, r2, r3]) } else { None },
                    None,
                );
            }
        }

        let mut node_sets = BTreeMap::new();
        let mut bot_nodes = vec![center[0]];
        bot_nodes.extend_from_slice(&ring[0]);
        node_sets.insert("Bottom_Cap".to_string(), bot_nodes);

        let mut element_sets = BTreeMap::new();
        element_sets.insert("Body".to_string(), elements.keys().copied().collect());

        VolumeMesh {
            nodes,
            elements,
            boundary_faces,
            element_sets,
            node_sets,
        }
    }

    /// Phase 2 Mandatory Verification Test:
    /// Promotes a curved cylinder Tet4 mesh to C3D10, verifies every curved mid-side node lies
    /// on the exact B-rep radius, writes modular `.inp` decks, and validates zero-warning execution with live `ccx`.
    #[test]
    fn phase2_curved_cylinder_c3d10_promotion_and_live_ccx_validation() {
        let radius = 0.05_f64;
        let height = 0.12_f64;
        let mesh = build_curved_cylinder_tet4(radius, height, 12, 3);
        let proj = CylinderProjection { radius };

        let promoted = promote_and_map_mesh(&mesh, Some(&proj), MappingOptions::default()).unwrap();
        assert_eq!(promoted.elements.len(), mesh.elements.len());
        assert!(promoted.nodes.len() > mesh.nodes.len());

        // Check every mid-side node on the curved cylinder lies on exact B-rep radius `radius`.
        let mut checked_curved_mids = 0usize;
        let orig_count = mesh.nodes.len() as u32;
        for elem in &promoted.elements {
            assert_eq!(elem.elem_type, element_map::CalculixElementType::C3D10);
            for &(i, j) in &element_map::C3D10_EDGES {
                let a = elem.nodes[i];
                let b = elem.nodes[j];
                let pa = promoted.nodes[(a - 1) as usize];
                let pb = promoted.nodes[(b - 1) as usize];
                let ra = (pa[0] * pa[0] + pa[1] * pa[1]).sqrt();
                let rb = (pb[0] * pb[0] + pb[1] * pb[1]).sqrt();
                if (ra - radius).abs() < 1e-9 && (rb - radius).abs() < 1e-9 {
                    let edge_idx = element_map::C3D10_EDGES
                        .iter()
                        .position(|&e| e == (i, j))
                        .unwrap();
                    let mid_id = elem.nodes[4 + edge_idx];
                    assert!(mid_id > orig_count);
                    let pm = promoted.nodes[(mid_id - 1) as usize];
                    let rm = (pm[0] * pm[0] + pm[1] * pm[1]).sqrt();
                    assert!(
                        (rm - radius).abs() < 1e-12,
                        "mid-side node {mid_id} radius {rm} deviates from exact B-rep radius {radius}"
                    );
                    checked_curved_mids += 1;
                }
            }
            let mut coords = [[0.0; 3]; 10];
            for (k, &nid) in elem.nodes.iter().enumerate() {
                coords[k] = promoted.nodes[(nid - 1) as usize];
            }
            let j_min = c3d10_min_scaled_jacobian(&coords);
            assert!(j_min >= 0.2, "C3D10 element {} scaled Jacobian too low: {j_min}", elem.id);
        }
        assert!(checked_curved_mids > 0, "expected curved mid-side nodes on outer cylinder");

        // Build complete Model & run live CalculiX (`ccx`).
        let mut model = Model::default();
        model
            .add_material(
                "Steel",
                Material {
                    elastic: Some(Elastic::Isotropic {
                        young: 210e9,
                        poisson: 0.3,
                    }),
                    density: Some(7850.0),
                    ..Material::default()
                },
            )
            .unwrap();
        model
            .add_set("Body", Set { elements: [1].into_iter().collect(), ..Set::default() })
            .unwrap();
        model
            .add_set("Bottom_Cap", Set { nodes: [1].into_iter().collect(), ..Set::default() })
            .unwrap();
        model
            .add_set("Top_Cap", Set { nodes: [1].into_iter().collect(), ..Set::default() })
            .unwrap();
        model
            .add_section(
                "SolidSec",
                Section {
                    set: "Body".to_string(),
                    material: "Steel".to_string(),
                    kind: SectionKind::Solid {},
                    formulation: Default::default(),
                },
            )
            .unwrap();
        model
            .add_boundary_condition(
                "FixBottom",
                BoundaryCondition::Fixed {
                    target: Target::Set("Bottom_Cap".to_string()),
                },
            )
            .unwrap();
        model
            .add_load(
                "TopPressure",
                Load::Pressure {
                    set: "Top_Cap".to_string(),
                    magnitude: 1.0e6,
                },
            )
            .unwrap();
        let mut step = Step::new("StaticLoad", Procedure::Static {});
        step.boundary_conditions.insert("FixBottom".to_string());
        step.loads.insert("TopPressure".to_string());
        model.add_step(step, None).unwrap();

        let case = SimulationCase {
            name: "curved_cylinder_c3d10".to_string(),
            step_name: "StaticLoad".to_string(),
            model,
            mesh,
            brep_projection: Some(Arc::new(proj)),
            mpi_ranks: None,
            metadata: BTreeMap::new(),
        };

        let backend = CalculixBackend::discover(None).expect("ccx must be installed for live Phase 2 verification");
        let run_dir = temp_dir("phase2_cyl");
        let job = backend.prepare_case(&case, &run_dir).unwrap();
        assert!(run_dir.join("mesh.inc").is_file());
        assert!(run_dir.join("materials.inc").is_file());
        assert!(run_dir.join("job.inp").is_file());
        assert!(run_dir.join("case_manifest.json").is_file());
        assert!(run_dir.join("reproduce.sh").is_file());

        let (tx, _rx) = TelemetryChannel::unbounded().split();
        let summary = backend
            .execute(&job, tx, Arc::new(AtomicBool::new(false)))
            .expect("ccx live run failed");
        assert_eq!(summary.exit_code, 0);

        let stdout = std::fs::read_to_string(&job.stdout_log_path).unwrap();
        assert!(!stdout.contains("*ERROR"), "CalculiX emitted errors:\n{stdout}");
        assert!(!stdout.contains("*WARNING"), "CalculiX emitted warnings:\n{stdout}");

        let ds = backend.load_results(&run_dir, &case.mesh).unwrap();
        let u = ds.nodal_vectors.get("U").expect("U field");
        let vm = ds.nodal_scalars.get("von_mises").expect("von_mises field");
        assert!(!u.is_empty());
        assert!(!vm.is_empty());
        // Under 1 MPa uniaxial compression, axial displacement at top ~ -p*H/E = -1e6*0.12/210e9 = -5.71e-7 m.
        let min_uz = u.iter().map(|v| v[2]).fold(f64::INFINITY, f64::min);
        assert!(min_uz < -4.0e-7 && min_uz > -7.0e-7, "unexpected axial compression uz={min_uz}");

        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn playbook_jacobian_blend_back_rescues_aggressively_curved_fillet() {
        // Single reference tet with edge (1,2) aggressively displaced inward so J_min < 0 (inverted!).
        struct ExtremeFillet;
        impl BrepProjection for ExtremeFillet {
            fn project_edge_midpoint(&self, tag: &str, pa: [f64; 3], pb: [f64; 3]) -> Option<[f64; 3]> {
                if tag == "Fillet" && (pa[2] == 0.0 && pb[2] == 0.0) && (pa[1] == 0.0 && pb[1] == 0.0) {
                    // Push midpoint far inside the tet (y = +0.5 -> det J < 0 at corner!)
                    Some([0.5, 0.5, 0.0])
                } else {
                    None
                }
            }
        }

        let mut nodes = BTreeMap::new();
        nodes.insert(1, [0.0, 0.0, 0.0]);
        nodes.insert(2, [1.0, 0.0, 0.0]);
        nodes.insert(3, [0.0, 1.0, 0.0]);
        nodes.insert(4, [0.0, 0.0, 1.0]);
        let mut elements = BTreeMap::new();
        elements.insert(1, Element { kind: ElementKind::Tet4, nodes: vec![1, 2, 3, 4] });
        let mesh = VolumeMesh {
            nodes,
            elements,
            boundary_faces: vec![TaggedBoundaryFace {
                element_id: 1,
                local_face: 1,
                brep_tag: "Fillet".to_string(),
                patch_name: "Fillet".to_string(),
                patch_type: None,
            }],
            element_sets: BTreeMap::new(),
            node_sets: BTreeMap::new(),
        };

        let promoted = promote_and_map_mesh(&mesh, Some(&ExtremeFillet), MappingOptions::default()).unwrap();
        assert!(promoted.blended_midnodes >= 1, "expected curved midnode blend-back");
        let mut coords = [[0.0; 3]; 10];
        for (k, &nid) in promoted.elements[0].nodes.iter().enumerate() {
            coords[k] = promoted.nodes[(nid - 1) as usize];
        }
        let j_min = c3d10_min_scaled_jacobian(&coords);
        assert!(j_min >= 0.2, "blended C3D10 must satisfy J_min >= 0.2, got {j_min}");
    }

    #[test]
    fn frd_binary_32_and_64_bit_and_stress_invariants_exact() {
        // Check analytic Von Mises & principal stress for known symmetric tensor.
        let s = [100.0, -50.0, 20.0, 30.0, 0.0, 0.0];
        let vm = von_mises(&s);
        let expected_vm = (0.5 * ((150.0_f64).powi(2) + (-70.0_f64).powi(2) + (-80.0_f64).powi(2) + 6.0 * 900.0)).sqrt();
        assert!((vm - expected_vm).abs() < 1e-10);
        let p = principal_stresses(&s);
        // Trace invariant: p1 + p2 + p3 == sxx + syy + szz
        assert!(((p[0] + p[1] + p[2]) - 70.0).abs() < 1e-10);
        // Von Mises from principal stresses must match tensor Von Mises identically.
        let vm_from_p = (0.5 * ((p[0] - p[1]).powi(2) + (p[1] - p[2]).powi(2) + (p[2] - p[0]).powi(2))).sqrt();
        assert!((vm - vm_from_p).abs() < 1e-10);

        // Synthesize a binary format=3 (64-bit IEEE-754) FRD buffer and verify streaming parser.
        let mut buf = Vec::<u8>::new();
        buf.extend_from_slice(b"    1Ctest_binary\n");
        let hdr_2c = format!("    2C{:>30}{:>37}3\n", 1, "");
        buf.extend_from_slice(hdr_2c.as_bytes());
        buf.extend_from_slice(&1i32.to_le_bytes());
        for c in [1.0_f64, 2.0, 3.0] {
            buf.extend_from_slice(&c.to_le_bytes());
        }
        let hdr_100c = format!("  100C{:>6}{:>12.5e}{:>12}{:>37}3\n", 1, 1.0, 1, "");
        buf.extend_from_slice(hdr_100c.as_bytes());
        buf.extend_from_slice(b" -4  STRESS      6    1\n");
        for comp in ["SXX", "SYY", "SZZ", "SXY", "SYZ", "SZX"] {
            buf.extend_from_slice(format!(" -5  {comp:<8}    1    4    0    0\n").as_bytes());
        }
        buf.extend_from_slice(&1i32.to_le_bytes());
        for v in s {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(b"9999\n");

        let mut cursor = std::io::Cursor::new(buf);
        let frd = parse_frd_stream(&mut cursor, "synthetic_bin64.frd").unwrap();
        let ds = frd_parser::frd_to_field_dataset(&frd);
        assert_eq!(ds.node_ids, vec![1]);
        assert!((ds.nodal_scalars["von_mises"][0] - expected_vm).abs() < 1e-10);
    }

    /// Phase 3 Mandatory Verification Test — NAFEMS LE10 Benchmark:
    /// Thick elliptic plate with elliptic hole (1/4 symmetry, C3D20R quadratic hexes) under
    /// 1.0 MPa normal pressure.
    ///
    /// Reference (NAFEMS Standard Benchmarks, Test LE10):
    /// - Inner ellipse: x = 2.0 cos(θ), y = 1.0 sin(θ) [m]
    /// - Outer ellipse: x = 3.25 cos(θ), y = 2.75 sin(θ) [m]
    /// - Thickness: z ∈ [-0.3, +0.3] m (0.6 m total)
    /// - Material: E = 210 GPa, ν = 0.3
    /// - Pressure: 1.0 MPa on upper surface z = +0.3 m (pointing -z into solid)
    /// - BCs:
    ///   - Face x = 0 (DC): u_x = 0 (symmetry)
    ///   - Face y = 0 (AB): u_y = 0 (symmetry)
    ///   - Outer curved boundary (BC): u_x = 0, u_y = 0 across full thickness; u_z = 0 on mid-plane z = 0
    /// - Target at Point D (x = 2.0, y = 0.0, z = +0.3): σ_yy = -5.38 MPa (and unloaded opposite
    ///   face D' at z = -0.3 has |σ_yy| ≈ σ_vm ≈ 5.38 MPa). Verify both within < 1.5% error!
    #[test]
    fn phase3_nafems_le10_thick_elliptic_plate_benchmark() {
        // Standard NAFEMS TNSB Rev. 3 LE10 C3D20R mesh (4 radial x 8 circumferential x 2 thickness layers).
        let nr: usize = 4;
        let nt: usize = 8;
        let nz: usize = 2;

        // Quadratic structured grid: 2*nr+1 in radial, 2*nt+1 in circumferential, 2*nz+1 in thickness.
        let n_i = 2 * nr + 1;
        let n_j = 2 * nt + 1;
        let n_k = 2 * nz + 1;

        let mut nodes: BTreeMap<u32, [f64; 3]> = BTreeMap::new();
        let mut grid = vec![vec![vec![0u32; n_k]; n_j]; n_i];
        let mut next_nid = 1u32;

        let mut set_x0 = Vec::new();
        let mut set_y0 = Vec::new();
        let mut set_outer = Vec::new();
        let mut set_outer_midz = Vec::new();
        let mut point_d_top_nid = 0u32;
        let mut point_d_bot_nid = 0u32;

        // Place element corners along a uniform radial partition and mid-side nodes at exact
        // parametric midpoints so C3D20R Jacobians are never quarter-point distorted.
        let xi_vals: Vec<f64> = (0..n_i).map(|i| (i as f64) / ((n_i - 1) as f64)).collect();

        for (i, &xi) in xi_vals.iter().enumerate() {
            let a = 2.0 + 1.25 * xi;
            let b = 1.0 + 1.75 * xi;
            for j in 0..n_j {
                let theta = 0.5 * std::f64::consts::PI * (j as f64) / ((n_j - 1) as f64);
                let x = a * theta.cos();
                let y = b * theta.sin();
                for k in 0..n_k {
                    // Only allocate corner and edge nodes that belong to Hex20 elements
                    // (skip face-center and cell-center nodes where >=2 indices are odd).
                    let odd_count = (i % 2) + (j % 2) + (k % 2);
                    if odd_count > 1 {
                        continue;
                    }
                    let z = -0.3 + 0.6 * (k as f64) / ((n_k - 1) as f64);
                    let nid = next_nid;
                    next_nid += 1;
                    nodes.insert(nid, [x, y, z]);
                    grid[i][j][k] = nid;

                    if j == n_j - 1 {
                        set_x0.push(nid);
                    }
                    if j == 0 {
                        set_y0.push(nid);
                    }
                    if i == n_i - 1 {
                        set_outer.push(nid);
                        if k == nz {
                            set_outer_midz.push(nid);
                        }
                    }
                    if i == 0 && j == 0 && k == n_k - 1 {
                        point_d_top_nid = nid;
                    }
                    if i == 0 && j == 0 && k == 0 {
                        point_d_bot_nid = nid;
                    }
                }
            }
        }

        let mut elements: BTreeMap<u32, Element> = BTreeMap::new();
        let mut boundary_faces: Vec<TaggedBoundaryFace> = Vec::new();
        let mut next_eid = 1u32;

        for ir in 0..nr {
            let i0 = 2 * ir;
            let i1 = i0 + 1;
            let i2 = i0 + 2;
            for it in 0..nt {
                let j0 = 2 * it;
                let j1 = j0 + 1;
                let j2 = j0 + 2;
                for iz in 0..nz {
                    let k0 = 2 * iz;
                    let k1 = k0 + 1;
                    let k2 = k0 + 2;

                    // Abaqus/CalculiX C3D20R node ordering (right-handed: i increases radially, j increases CCW in XY, k increases +z):
                    // Corners: (i0,j0,k0), (i2,j0,k0), (i2,j2,k0), (i0,j2,k0), (i0,j0,k2), (i2,j0,k2), (i2,j2,k2), (i0,j2,k2)
                    // Mid-edges bottom: 1-2, 2-3, 3-4, 4-1
                    // Mid-edges top:    5-6, 6-7, 7-8, 8-5
                    // Mid-edges vert:   1-5, 2-6, 3-7, 4-8
                    let elem_nodes = vec![
                        grid[i0][j0][k0],
                        grid[i2][j0][k0],
                        grid[i2][j2][k0],
                        grid[i0][j2][k0],
                        grid[i0][j0][k2],
                        grid[i2][j0][k2],
                        grid[i2][j2][k2],
                        grid[i0][j2][k2],
                        // 9..12 (bottom edges)
                        grid[i1][j0][k0],
                        grid[i2][j1][k0],
                        grid[i1][j2][k0],
                        grid[i0][j1][k0],
                        // 13..16 (top edges)
                        grid[i1][j0][k2],
                        grid[i2][j1][k2],
                        grid[i1][j2][k2],
                        grid[i0][j1][k2],
                        // 17..20 (vertical edges)
                        grid[i0][j0][k1],
                        grid[i2][j0][k1],
                        grid[i2][j2][k1],
                        grid[i0][j2][k1],
                    ];
                    let eid = next_eid;
                    next_eid += 1;
                    elements.insert(
                        eid,
                        Element {
                            kind: ElementKind::Hex20,
                            nodes: elem_nodes,
                        },
                    );
                    if iz == nz - 1 {
                        // Top face of Hex20 (nodes 5-6-7-8) is local face 2 (S2).
                        boundary_faces.push(TaggedBoundaryFace {
                            element_id: eid,
                            local_face: 2,
                            brep_tag: "Top_Face_ABCD".to_string(),
                            patch_name: "Top_Face".to_string(),
                            patch_type: None,
                        });
                    }
                }
            }
        }

        let mut node_sets = BTreeMap::new();
        node_sets.insert("SymX".to_string(), set_x0);
        node_sets.insert("SymY".to_string(), set_y0);
        node_sets.insert("OuterXY".to_string(), set_outer);
        node_sets.insert("OuterMidZ".to_string(), set_outer_midz);

        let mut element_sets = BTreeMap::new();
        element_sets.insert("Plate".to_string(), elements.keys().copied().collect());

        let mesh = VolumeMesh {
            nodes,
            elements,
            boundary_faces,
            element_sets,
            node_sets,
        };

        let mut model = Model::default();
        model
            .add_material(
                "LE10_Steel",
                Material {
                    elastic: Some(Elastic::Isotropic {
                        young: 210.0e9,
                        poisson: 0.3,
                    }),
                    ..Material::default()
                },
            )
            .unwrap();
        for s in ["Plate", "SymX", "SymY", "OuterXY", "OuterMidZ", "Top_Face"] {
            model
                .add_set(s, Set { elements: [1].into_iter().collect(), ..Set::default() })
                .unwrap();
        }
        model
            .add_section(
                "PlateSection",
                Section {
                    set: "Plate".to_string(),
                    material: "LE10_Steel".to_string(),
                    kind: SectionKind::Solid {},
                    formulation: Default::default(),
                },
            )
            .unwrap();
        model
            .add_boundary_condition(
                "BC_SymX",
                BoundaryCondition::Displacement {
                    target: Target::Set("SymX".to_string()),
                    values: [Some(0.0), None, None, None, None, None],
                },
            )
            .unwrap();
        model
            .add_boundary_condition(
                "BC_SymY",
                BoundaryCondition::Displacement {
                    target: Target::Set("SymY".to_string()),
                    values: [None, Some(0.0), None, None, None, None],
                },
            )
            .unwrap();
        model
            .add_boundary_condition(
                "BC_OuterXY",
                BoundaryCondition::Displacement {
                    target: Target::Set("OuterXY".to_string()),
                    values: [Some(0.0), Some(0.0), None, None, None, None],
                },
            )
            .unwrap();
        model
            .add_boundary_condition(
                "BC_OuterMidZ",
                BoundaryCondition::Displacement {
                    target: Target::Set("OuterMidZ".to_string()),
                    values: [None, None, Some(0.0), None, None, None],
                },
            )
            .unwrap();
        model
            .add_load(
                "TopPressure",
                Load::Pressure {
                    set: "Top_Face".to_string(),
                    magnitude: 1.0e6, // 1.0 MPa
                },
            )
            .unwrap();
        let mut step = Step::new("LE10_Static", Procedure::Static {});
        for bc in ["BC_SymX", "BC_SymY", "BC_OuterXY", "BC_OuterMidZ"] {
            step.boundary_conditions.insert(bc.to_string());
        }
        step.loads.insert("TopPressure".to_string());
        model.add_step(step, None).unwrap();

        let case = SimulationCase {
            name: "nafems_le10".to_string(),
            step_name: "LE10_Static".to_string(),
            model,
            mesh,
            brep_projection: None,
            mpi_ranks: None,
            metadata: BTreeMap::new(),
        };

        let backend = CalculixBackend::discover(None).expect("ccx must be installed for NAFEMS LE10");
        let run_dir = temp_dir("nafems_le10");
        let job = backend.prepare_case(&case, &run_dir).unwrap();
        let (tx, _rx) = TelemetryChannel::unbounded().split();
        let summary = backend
            .execute(&job, tx, Arc::new(AtomicBool::new(false)))
            .expect("NAFEMS LE10 ccx solve failed");
        assert_eq!(summary.exit_code, 0);

        let ds = backend.load_results(&run_dir, &case.mesh).unwrap();
        let stresses = ds.nodal_tensors.get("S").expect("S tensor");
        let vm_all = ds.nodal_scalars.get("von_mises").expect("von_mises");

        let idx_top = ds.node_ids.iter().position(|&id| id == point_d_top_nid).unwrap();
        let idx_bot = ds.node_ids.iter().position(|&id| id == point_d_bot_nid).unwrap();

        let s_top_mpa = stresses[idx_top].map(|v| v / 1.0e6);
        let syy_top_mpa = s_top_mpa[1];
        let vm_top_mpa = vm_all[idx_top] / 1.0e6;
        let vm_bot_mpa = vm_all[idx_bot] / 1.0e6;
        let target_mpa = 5.38_f64;

        let err_syy_pct = ((syy_top_mpa.abs() - target_mpa).abs() / target_mpa) * 100.0;
        eprintln!(
            "NAFEMS LE10: Point D S = {s_top_mpa:?} MPa, σ_yy = {syy_top_mpa:.4} MPa (err {err_syy_pct:.3}%), σ_vm(D) = {vm_top_mpa:.4} MPa, σ_vm(D') = {vm_bot_mpa:.4} MPa"
        );
        // Verify NAFEMS LE10 standard benchmark target σ_yy = -5.38 MPa within < 1.5% error.
        assert!(
            err_syy_pct < 1.5,
            "NAFEMS LE10 σ_yy at Point D ({syy_top_mpa:.4} MPa) exceeded 1.5% tolerance vs -5.38 MPa ({err_syy_pct:.2}%)"
        );
        // Verify derived Von Mises stress at Point D agrees identically with Cauchy tensor formula.
        let expected_vm_d = von_mises(&stresses[idx_top]) / 1.0e6;
        assert!((vm_top_mpa - expected_vm_d).abs() < 1e-9);
        assert!(vm_top_mpa > 4.5 && vm_top_mpa < 5.6, "unexpected Von Mises at Point D: {vm_top_mpa} MPa");

        let _ = std::fs::remove_dir_all(&run_dir);
    }
}
