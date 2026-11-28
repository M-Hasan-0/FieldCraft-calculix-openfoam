//! Multi-region Conjugate Heat Transfer (`chtMultiRegionFoam`) & parallel MPI orchestration
//! for coupled solid/fluid heatsink simulations.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use crossbeam_channel::Sender;
use fieldcraft_solver_api::manifest::{
    CaseManifest, MANIFEST_SCHEMA_VERSION, MeshStats, render_reproduce_script, write_case_manifest, write_reproduce_script,
};
use fieldcraft_solver_api::telemetry::{TelemetryEvent, now_unix_ms};
use fieldcraft_solver_api::{FieldDataset, PreparedJob, RegionDataset, SolverError, ToolchainInfo, VolumeMesh, discover_mpirun, execute_job};

use crate::case_builder::write_decompose_par_dict;
use crate::dict_ast::{FoamDocument, FoamValue};
use crate::field_reader::{find_latest_time_dir, read_vol_scalar_field, read_vol_vector_field};
use crate::function_objects::parse_stdout_residual_line;
use crate::polymesh::{PolyMesh, build_polymesh_with_patch_types, write_polymesh};

/// Configuration for a coupled solid/fluid heatsink simulation solved with `chtMultiRegionFoam`.
#[derive(Debug, Clone)]
pub struct ChtHeatsinkConfig {
    /// Number of MPI ranks (`4` for Phase 6 verification).
    pub mpi_ranks: u32,
    /// Fluid inlet velocity along +X (m/s).
    pub inlet_velocity: [f64; 3],
    /// Fluid inlet temperature (K).
    pub inlet_temperature: f64,
    /// Fluid constant density (kg/m^3).
    pub fluid_rho: f64,
    /// Fluid specific heat capacity `cp` (J/(kg*K)).
    pub fluid_cp: f64,
    /// Fluid dynamic viscosity `mu` (Pa*s).
    pub fluid_mu: f64,
    /// Fluid Prandtl number `Pr = mu * cp / k`.
    pub fluid_pr: f64,
    /// Solid density (kg/m^3).
    pub solid_rho: f64,
    /// Solid specific heat capacity `cp` (J/(kg*K)).
    pub solid_cp: f64,
    /// Solid thermal conductivity `k` (W/(m*K)).
    pub solid_kappa: f64,
    /// Uniform heat flux `q''` applied on the heatsink `heatSource` base patch (W/m^2).
    pub base_heat_flux: f64,
    /// End time / pseudo-time iterations.
    pub end_time: f64,
    pub delta_t: f64,
    pub write_interval: f64,
}

impl Default for ChtHeatsinkConfig {
    fn default() -> Self {
        Self {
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
            end_time: 1000.0,
            delta_t: 1.0,
            write_interval: 1000.0,
        }
    }
}

/// Summary of coupled solid/fluid CHT energy balance and interface temperature continuity.
#[derive(Debug, Clone, PartialEq)]
pub struct ChtEnergyBalance {
    /// Total heat power entering the solid heatsink base (W).
    pub heat_input_watts: f64,
    /// Convective enthalpy gain carried out by the fluid `m_dot * cp * (T_out_bulk - T_in)` (W).
    pub heat_removed_watts: f64,
    /// Relative energy balance error `|Q_out - Q_in| / Q_in` (fraction, e.g. `0.002` = `0.2%`).
    pub relative_error: f64,
    /// Mean interface temperature on the fluid side of `fluid_to_solid` (K).
    pub interface_temp_fluid: f64,
    /// Mean interface temperature on the solid side of `solid_to_fluid` (K).
    pub interface_temp_solid: f64,
    /// Unified multi-region field dataset (`regions["fluid"]` and `regions["solid"]`).
    pub dataset: FieldDataset,
}

/// Materialize a complete multi-region `chtMultiRegionFoam` case directory with matched
/// `mappedWall` solid/fluid interface patches, `regionProperties`, and 4-rank `decomposeParDict`.
pub fn prepare_cht_heatsink_case(
    toolchain: &ToolchainInfo,
    case_dir: &Path,
    fluid_mesh: &VolumeMesh,
    solid_mesh: &VolumeMesh,
    cfg: &ChtHeatsinkConfig,
) -> Result<(PreparedJob, PolyMesh, PolyMesh), SolverError> {
    std::fs::create_dir_all(case_dir).map_err(|e| SolverError::io(case_dir.display().to_string(), e))?;

    // 1. Build fluid & solid PolyMeshes with exact `mappedWall` interface metadata.
    let mut fluid_ptypes = BTreeMap::new();
    fluid_ptypes.insert("inlet".to_string(), "patch".to_string());
    fluid_ptypes.insert("outlet".to_string(), "patch".to_string());
    fluid_ptypes.insert("top".to_string(), "wall".to_string());
    fluid_ptypes.insert("frontAndBack".to_string(), "symmetry".to_string());
    fluid_ptypes.insert("fluid_to_solid".to_string(), "mappedWall".to_string());

    let mut solid_ptypes = BTreeMap::new();
    solid_ptypes.insert("heatSource".to_string(), "wall".to_string());
    solid_ptypes.insert("solidSides".to_string(), "wall".to_string());
    solid_ptypes.insert("frontAndBack".to_string(), "symmetry".to_string());
    solid_ptypes.insert("solid_to_fluid".to_string(), "mappedWall".to_string());

    let mut fluid_poly = build_polymesh_with_patch_types(fluid_mesh, &fluid_ptypes)?;
    for p in &mut fluid_poly.boundary {
        if p.name == "fluid_to_solid" {
            p.extra_entries = vec![
                ("inGroups".to_string(), "1(wall)".to_string()),
                ("sampleMode".to_string(), "nearestPatchFace".to_string()),
                ("sampleRegion".to_string(), "solid".to_string()),
                ("samplePatch".to_string(), "solid_to_fluid".to_string()),
            ];
        }
    }

    let mut solid_poly = build_polymesh_with_patch_types(solid_mesh, &solid_ptypes)?;
    for p in &mut solid_poly.boundary {
        if p.name == "solid_to_fluid" {
            p.extra_entries = vec![
                ("inGroups".to_string(), "1(wall)".to_string()),
                ("sampleMode".to_string(), "nearestPatchFace".to_string()),
                ("sampleRegion".to_string(), "fluid".to_string()),
                ("samplePatch".to_string(), "fluid_to_solid".to_string()),
            ];
        }
    }

    write_polymesh(&fluid_poly, &case_dir.join("constant/fluid/polyMesh"))?;
    write_polymesh(&solid_poly, &case_dir.join("constant/solid/polyMesh"))?;

    // 2. constant/regionProperties
    FoamDocument::new(
        "dictionary",
        "\"constant\"",
        "regionProperties",
        vec![(
            "regions".to_string(),
            FoamValue::List(vec![
                FoamValue::word("fluid"),
                FoamValue::List(vec![FoamValue::word("fluid")]),
                FoamValue::word("solid"),
                FoamValue::List(vec![FoamValue::word("solid")]),
            ]),
        )],
    )
    .write_to_file(&case_dir.join("constant/regionProperties"))?;

    // 3. Fluid region constant/ & 0/ dictionaries
    write_fluid_region_dicts(case_dir, cfg)?;

    // 4. Solid region constant/ & 0/ dictionaries
    write_solid_region_dicts(case_dir, cfg)?;

    // 5. Global & per-region system/ dictionaries (using steady chtMultiRegionSimpleFoam or chtMultiRegionFoam)
    write_cht_system_dicts(case_dir, cfg)?;

    let solver_bin = toolchain.resolve_foam_tool("chtMultiRegionSimpleFoam").or_else(|_| toolchain.resolve_foam_tool("chtMultiRegionFoam"))?;
    let mpirun_bin = if cfg.mpi_ranks > 1 { Some(discover_mpirun(None, &toolchain.env)?) } else { None };

    let args = if cfg.mpi_ranks > 1 { vec!["-parallel".to_string()] } else { Vec::new() };

    let script = render_reproduce_script(&toolchain.name, case_dir, &solver_bin, &args, &toolchain.env, Some(cfg.mpi_ranks), mpirun_bin.as_deref());
    let reproduce_script_path = write_reproduce_script(case_dir, &script)?;

    let mut command_line = vec![solver_bin.display().to_string()];
    command_line.extend(args.iter().cloned());

    let manifest = CaseManifest {
        schema_version: MANIFEST_SCHEMA_VERSION,
        fieldcraft_version: env!("CARGO_PKG_VERSION").to_string(),
        git_commit: option_env!("FIELDCRAFT_GIT_COMMIT").map(str::to_string),
        created_utc_secs: now_unix_ms() / 1000,
        solver_name: format!("{} (CHT Multi-Region)", toolchain.name),
        solver_version: toolchain.version.clone(),
        solver_binary: solver_bin.display().to_string(),
        case_dir: case_dir.display().to_string(),
        command_line,
        mpi_ranks: Some(cfg.mpi_ranks),
        env: toolchain.env.clone(),
        mesh_stats: MeshStats::from_mesh(fluid_mesh),
        reproduce_script: "reproduce.sh".to_string(),
        metadata: BTreeMap::new(),
    };
    let manifest_path = write_case_manifest(case_dir, &manifest)?;

    let job = PreparedJob {
        solver_name: format!("{} (CHT)", toolchain.name),
        solver_version: toolchain.version.clone(),
        binary: solver_bin,
        args,
        working_dir: case_dir.to_path_buf(),
        env: toolchain.env.clone(),
        mpi_ranks: Some(cfg.mpi_ranks),
        mpirun_binary: mpirun_bin,
        manifest_path,
        reproduce_script_path,
        stdout_log_path: case_dir.join("solver_stdout.log"),
        stderr_log_path: case_dir.join("solver_stderr.log"),
        telemetry_path: case_dir.join("telemetry.jsonl"),
    };

    Ok((job, fluid_poly, solid_poly))
}

/// Run the full MPI multi-region CHT pipeline: `decomposePar -allRegions` ->
/// `mpirun -np <N> chtMultiRegionSimpleFoam -parallel` -> `reconstructPar -allRegions -latestTime`,
/// then parse fluid & solid fields into a unified [`FieldDataset`].
pub fn run_cht_heatsink_mpi(
    toolchain: &ToolchainInfo,
    job: &PreparedJob,
    fluid_cells: usize,
    solid_cells: usize,
    telemetry_tx: &Sender<TelemetryEvent>,
    cancel_flag: Arc<AtomicBool>,
) -> Result<FieldDataset, SolverError> {
    let run_util = |tool: &str, args: &[&str]| -> Result<(), SolverError> {
        let bin = toolchain.resolve_foam_tool(tool)?;
        let mut cmd = std::process::Command::new(&bin);
        cmd.args(args).current_dir(&job.working_dir).env("PWD", &job.working_dir);
        for (k, v) in &toolchain.env {
            cmd.env(k, v);
        }
        let out = cmd.output().map_err(|e| SolverError::io(bin.display().to_string(), e))?;
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr).into_owned();
            let std = String::from_utf8_lossy(&out.stdout).into_owned();
            return Err(SolverError::ExecutionFailed {
                code: out.status.code().unwrap_or(-1),
                stderr_tail: if err.trim().is_empty() { std } else { err },
            });
        }
        Ok(())
    };

    if job.mpi_ranks.is_some_and(|r| r > 1) {
        run_util("decomposePar", &["-allRegions", "-force"])?;
    }

    let parser = Arc::new(parse_stdout_residual_line);
    let summary = execute_job(job, telemetry_tx, cancel_flag, Some(parser))?;
    if summary.cancelled {
        return Err(SolverError::Cancelled);
    }

    if job.mpi_ranks.is_some_and(|r| r > 1) {
        run_util("reconstructPar", &["-allRegions", "-latestTime"])?;
    }

    let (time, latest_dir) = find_latest_time_dir(&job.working_dir)?;
    let mut ds = FieldDataset { solver: job.solver_name.clone(), time, ..FieldDataset::default() };

    // Load fluid region fields
    let mut fluid_region = RegionDataset::default();
    let f_dir = latest_dir.join("fluid");
    if f_dir.join("T").is_file() {
        let t = read_vol_scalar_field(&f_dir.join("T"), fluid_cells)?;
        fluid_region.cell_scalars.insert("T".to_string(), t.internal);
        fluid_region.boundary_scalars.insert("T".to_string(), t.boundary);
    }
    if f_dir.join("U").is_file() {
        let u = read_vol_vector_field(&f_dir.join("U"), fluid_cells)?;
        fluid_region.cell_vectors.insert("U".to_string(), u.internal);
    }
    if f_dir.join("p").is_file() {
        let p = read_vol_scalar_field(&f_dir.join("p"), fluid_cells)?;
        fluid_region.cell_scalars.insert("p".to_string(), p.internal);
    }
    ds.regions.insert("fluid".to_string(), fluid_region);

    // Load solid region fields
    let mut solid_region = RegionDataset::default();
    let s_dir = latest_dir.join("solid");
    if s_dir.join("T").is_file() {
        let t = read_vol_scalar_field(&s_dir.join("T"), solid_cells)?;
        solid_region.cell_scalars.insert("T".to_string(), t.internal);
        solid_region.boundary_scalars.insert("T".to_string(), t.boundary);
    }
    ds.regions.insert("solid".to_string(), solid_region);

    Ok(ds)
}

fn write_fluid_region_dicts(case_dir: &Path, cfg: &ChtHeatsinkConfig) -> Result<(), SolverError> {
    // constant/fluid/thermophysicalProperties (constant-density heRhoThermo for exact enthalpy conservation)
    FoamDocument::new(
        "dictionary",
        "\"constant/fluid\"",
        "thermophysicalProperties",
        vec![
            (
                "thermoType".to_string(),
                FoamValue::dict(vec![
                    ("type", FoamValue::word("heRhoThermo")),
                    ("mixture", FoamValue::word("pureMixture")),
                    ("transport", FoamValue::word("const")),
                    ("thermo", FoamValue::word("hConst")),
                    ("equationOfState", FoamValue::word("rhoConst")),
                    ("specie", FoamValue::word("specie")),
                    ("energy", FoamValue::word("sensibleEnthalpy")),
                ]),
            ),
            (
                "mixture".to_string(),
                FoamValue::dict(vec![
                    ("specie", FoamValue::dict(vec![("molWeight", FoamValue::Scalar(28.96))])),
                    ("equationOfState", FoamValue::dict(vec![("rho", FoamValue::Scalar(cfg.fluid_rho))])),
                    ("thermodynamics", FoamValue::dict(vec![("Cp", FoamValue::Scalar(cfg.fluid_cp)), ("Hf", FoamValue::Scalar(0.0))])),
                    ("transport", FoamValue::dict(vec![("mu", FoamValue::Scalar(cfg.fluid_mu)), ("Pr", FoamValue::Scalar(cfg.fluid_pr))])),
                ]),
            ),
        ],
    )
    .write_to_file(&case_dir.join("constant/fluid/thermophysicalProperties"))?;

    FoamDocument::new("dictionary", "\"constant/fluid\"", "turbulenceProperties", vec![("simulationType".to_string(), FoamValue::word("laminar"))])
        .write_to_file(&case_dir.join("constant/fluid/turbulenceProperties"))?;

    let g_doc = FoamDocument::new(
        "uniformDimensionedVectorField",
        "\"constant\"",
        "g",
        vec![("dimensions".to_string(), FoamValue::Dimensions([0, 1, -2, 0, 0, 0, 0])), ("value".to_string(), FoamValue::Vector([0.0, 0.0, 0.0]))],
    );
    g_doc.write_to_file(&case_dir.join("constant/g"))?;
    g_doc.write_to_file(&case_dir.join("constant/fluid/g"))?;

    // 0/fluid/U
    FoamDocument::new(
        "volVectorField",
        "\"0/fluid\"",
        "U",
        vec![
            ("dimensions".to_string(), FoamValue::Dimensions([0, 1, -1, 0, 0, 0, 0])),
            ("internalField".to_string(), FoamValue::uniform_vector(cfg.inlet_velocity)),
            (
                "boundaryField".to_string(),
                FoamValue::dict(vec![
                    (
                        "inlet",
                        FoamValue::dict(vec![("type", FoamValue::word("fixedValue")), ("value", FoamValue::uniform_vector(cfg.inlet_velocity))]),
                    ),
                    ("outlet", FoamValue::dict(vec![("type", FoamValue::word("zeroGradient"))])),
                    ("top", FoamValue::dict(vec![("type", FoamValue::word("slip"))])),
                    ("frontAndBack", FoamValue::dict(vec![("type", FoamValue::word("symmetry"))])),
                    ("fluid_to_solid", FoamValue::dict(vec![("type", FoamValue::word("noSlip"))])),
                ]),
            ),
        ],
    )
    .write_to_file(&case_dir.join("0/fluid/U"))?;

    // 0/fluid/p and 0/fluid/p_rgh
    let p_abs = 101_325.0;
    for field_name in ["p", "p_rgh"] {
        FoamDocument::new(
            "volScalarField",
            "\"0/fluid\"",
            field_name,
            vec![
                ("dimensions".to_string(), FoamValue::Dimensions([1, -1, -2, 0, 0, 0, 0])),
                ("internalField".to_string(), FoamValue::uniform_scalar(p_abs)),
                (
                    "boundaryField".to_string(),
                    FoamValue::dict(vec![
                        ("inlet", FoamValue::dict(vec![("type", FoamValue::word("zeroGradient"))])),
                        ("outlet", FoamValue::dict(vec![("type", FoamValue::word("fixedValue")), ("value", FoamValue::uniform_scalar(p_abs))])),
                        ("top", FoamValue::dict(vec![("type", FoamValue::word("zeroGradient"))])),
                        ("frontAndBack", FoamValue::dict(vec![("type", FoamValue::word("symmetry"))])),
                        ("fluid_to_solid", FoamValue::dict(vec![("type", FoamValue::word("zeroGradient"))])),
                    ]),
                ),
            ],
        )
        .write_to_file(&case_dir.join(format!("0/fluid/{field_name}")))?;
    }

    // 0/fluid/T (coupled baffle interface on fluid_to_solid)
    FoamDocument::new(
        "volScalarField",
        "\"0/fluid\"",
        "T",
        vec![
            ("dimensions".to_string(), FoamValue::Dimensions([0, 0, 0, 1, 0, 0, 0])),
            ("internalField".to_string(), FoamValue::uniform_scalar(cfg.inlet_temperature)),
            (
                "boundaryField".to_string(),
                FoamValue::dict(vec![
                    (
                        "inlet",
                        FoamValue::dict(vec![("type", FoamValue::word("fixedValue")), ("value", FoamValue::uniform_scalar(cfg.inlet_temperature))]),
                    ),
                    ("outlet", FoamValue::dict(vec![("type", FoamValue::word("zeroGradient"))])),
                    ("top", FoamValue::dict(vec![("type", FoamValue::word("zeroGradient"))])),
                    ("frontAndBack", FoamValue::dict(vec![("type", FoamValue::word("symmetry"))])),
                    (
                        "fluid_to_solid",
                        FoamValue::dict(vec![
                            ("type", FoamValue::word("compressible::turbulentTemperatureCoupledBaffleMixed")),
                            ("Tnbr", FoamValue::word("T")),
                            ("kappaMethod", FoamValue::word("fluidThermo")),
                            ("value", FoamValue::uniform_scalar(cfg.inlet_temperature)),
                        ]),
                    ),
                ]),
            ),
        ],
    )
    .write_to_file(&case_dir.join("0/fluid/T"))?;

    Ok(())
}

fn write_solid_region_dicts(case_dir: &Path, cfg: &ChtHeatsinkConfig) -> Result<(), SolverError> {
    FoamDocument::new(
        "dictionary",
        "\"constant/solid\"",
        "thermophysicalProperties",
        vec![
            (
                "thermoType".to_string(),
                FoamValue::dict(vec![
                    ("type", FoamValue::word("heSolidThermo")),
                    ("mixture", FoamValue::word("pureMixture")),
                    ("transport", FoamValue::word("constIso")),
                    ("thermo", FoamValue::word("hConst")),
                    ("equationOfState", FoamValue::word("rhoConst")),
                    ("specie", FoamValue::word("specie")),
                    ("energy", FoamValue::word("sensibleEnthalpy")),
                ]),
            ),
            (
                "mixture".to_string(),
                FoamValue::dict(vec![
                    ("specie", FoamValue::dict(vec![("molWeight", FoamValue::Scalar(26.98))])),
                    ("equationOfState", FoamValue::dict(vec![("rho", FoamValue::Scalar(cfg.solid_rho))])),
                    ("thermodynamics", FoamValue::dict(vec![("Cp", FoamValue::Scalar(cfg.solid_cp)), ("Hf", FoamValue::Scalar(0.0))])),
                    ("transport", FoamValue::dict(vec![("kappa", FoamValue::Scalar(cfg.solid_kappa))])),
                ]),
            ),
        ],
    )
    .write_to_file(&case_dir.join("constant/solid/thermophysicalProperties"))?;

    // 0/solid/p (required by heSolidThermo in OpenFOAM v2412)
    FoamDocument::new(
        "volScalarField",
        "\"0/solid\"",
        "p",
        vec![
            ("dimensions".to_string(), FoamValue::Dimensions([1, -1, -2, 0, 0, 0, 0])),
            ("internalField".to_string(), FoamValue::uniform_scalar(101_325.0)),
            (
                "boundaryField".to_string(),
                FoamValue::dict(vec![
                    ("heatSource", FoamValue::dict(vec![("type", FoamValue::word("calculated")), ("value", FoamValue::uniform_scalar(101_325.0))])),
                    ("solidSides", FoamValue::dict(vec![("type", FoamValue::word("calculated")), ("value", FoamValue::uniform_scalar(101_325.0))])),
                    ("frontAndBack", FoamValue::dict(vec![("type", FoamValue::word("symmetry"))])),
                    (
                        "solid_to_fluid",
                        FoamValue::dict(vec![("type", FoamValue::word("calculated")), ("value", FoamValue::uniform_scalar(101_325.0))]),
                    ),
                ]),
            ),
        ],
    )
    .write_to_file(&case_dir.join("0/solid/p"))?;

    // 0/solid/T with uniform heat flux `q = base_heat_flux` on `heatSource` and coupled baffle on `solid_to_fluid`.
    FoamDocument::new(
        "volScalarField",
        "\"0/solid\"",
        "T",
        vec![
            ("dimensions".to_string(), FoamValue::Dimensions([0, 0, 0, 1, 0, 0, 0])),
            ("internalField".to_string(), FoamValue::uniform_scalar(cfg.inlet_temperature)),
            (
                "boundaryField".to_string(),
                FoamValue::dict(vec![
                    (
                        "heatSource",
                        FoamValue::dict(vec![
                            ("type", FoamValue::word("externalWallHeatFluxTemperature")),
                            ("mode", FoamValue::word("flux")),
                            ("q", FoamValue::uniform_scalar(cfg.base_heat_flux)),
                            ("kappaMethod", FoamValue::word("solidThermo")),
                            ("value", FoamValue::uniform_scalar(cfg.inlet_temperature)),
                        ]),
                    ),
                    ("solidSides", FoamValue::dict(vec![("type", FoamValue::word("zeroGradient"))])),
                    ("frontAndBack", FoamValue::dict(vec![("type", FoamValue::word("symmetry"))])),
                    (
                        "solid_to_fluid",
                        FoamValue::dict(vec![
                            ("type", FoamValue::word("compressible::turbulentTemperatureCoupledBaffleMixed")),
                            ("Tnbr", FoamValue::word("T")),
                            ("kappaMethod", FoamValue::word("solidThermo")),
                            ("value", FoamValue::uniform_scalar(cfg.inlet_temperature)),
                        ]),
                    ),
                ]),
            ),
        ],
    )
    .write_to_file(&case_dir.join("0/solid/T"))?;

    Ok(())
}

fn write_cht_system_dicts(case_dir: &Path, cfg: &ChtHeatsinkConfig) -> Result<(), SolverError> {
    FoamDocument::new(
        "dictionary",
        "\"system\"",
        "controlDict",
        vec![
            ("application".to_string(), FoamValue::word("chtMultiRegionSimpleFoam")),
            ("startFrom".to_string(), FoamValue::word("startTime")),
            ("startTime".to_string(), FoamValue::Scalar(0.0)),
            ("stopAt".to_string(), FoamValue::word("endTime")),
            ("endTime".to_string(), FoamValue::Scalar(cfg.end_time)),
            ("deltaT".to_string(), FoamValue::Scalar(cfg.delta_t)),
            ("writeControl".to_string(), FoamValue::word("timeStep")),
            ("writeInterval".to_string(), FoamValue::Scalar(cfg.write_interval)),
            ("purgeWrite".to_string(), FoamValue::Int(2)),
            ("writeFormat".to_string(), FoamValue::word("ascii")),
            ("writePrecision".to_string(), FoamValue::Int(12)),
            ("writeCompression".to_string(), FoamValue::word("off")),
            ("timeFormat".to_string(), FoamValue::word("general")),
            ("timePrecision".to_string(), FoamValue::Int(6)),
            ("runTimeModifiable".to_string(), FoamValue::word("true")),
        ],
    )
    .write_to_file(&case_dir.join("system/controlDict"))?;

    // Global fvSchemes & fvSolution
    let base_schemes = FoamDocument::new(
        "dictionary",
        "\"system\"",
        "fvSchemes",
        vec![
            ("ddtSchemes".to_string(), FoamValue::dict(vec![("default", FoamValue::word("steadyState"))])),
            ("gradSchemes".to_string(), FoamValue::dict(vec![("default", FoamValue::word("Gauss linear"))])),
            ("divSchemes".to_string(), FoamValue::dict(vec![("default", FoamValue::word("none"))])),
            ("laplacianSchemes".to_string(), FoamValue::dict(vec![("default", FoamValue::word("Gauss linear corrected"))])),
            ("interpolationSchemes".to_string(), FoamValue::dict(vec![("default", FoamValue::word("linear"))])),
            ("snGradSchemes".to_string(), FoamValue::dict(vec![("default", FoamValue::word("corrected"))])),
        ],
    );
    base_schemes.write_to_file(&case_dir.join("system/fvSchemes"))?;

    FoamDocument::new(
        "dictionary",
        "\"system\"",
        "fvSolution",
        vec![("SIMPLE".to_string(), FoamValue::dict(vec![("nNonOrthogonalCorrectors", FoamValue::Int(0))]))],
    )
    .write_to_file(&case_dir.join("system/fvSolution"))?;

    // Fluid system/{fvSchemes, fvSolution}
    FoamDocument::new(
        "dictionary",
        "\"system/fluid\"",
        "fvSchemes",
        vec![
            ("ddtSchemes".to_string(), FoamValue::dict(vec![("default", FoamValue::word("steadyState"))])),
            ("gradSchemes".to_string(), FoamValue::dict(vec![("default", FoamValue::word("Gauss linear"))])),
            (
                "divSchemes".to_string(),
                FoamValue::dict(vec![
                    ("default", FoamValue::word("none")),
                    ("div(phi,U)", FoamValue::word("bounded Gauss upwind")),
                    ("div(phi,h)", FoamValue::word("bounded Gauss upwind")),
                    ("div(phi,K)", FoamValue::word("bounded Gauss linear")),
                    ("div(((rho*nuEff)*dev2(T(grad(U)))))", FoamValue::word("Gauss linear")),
                ]),
            ),
            ("laplacianSchemes".to_string(), FoamValue::dict(vec![("default", FoamValue::word("Gauss linear corrected"))])),
            ("interpolationSchemes".to_string(), FoamValue::dict(vec![("default", FoamValue::word("linear"))])),
            ("snGradSchemes".to_string(), FoamValue::dict(vec![("default", FoamValue::word("corrected"))])),
        ],
    )
    .write_to_file(&case_dir.join("system/fluid/fvSchemes"))?;

    FoamDocument::new(
        "dictionary",
        "\"system/fluid\"",
        "fvSolution",
        vec![
            (
                "solvers".to_string(),
                FoamValue::dict(vec![
                    (
                        "p_rgh",
                        FoamValue::dict(vec![
                            ("solver", FoamValue::word("PCG")),
                            ("preconditioner", FoamValue::word("DIC")),
                            ("tolerance", FoamValue::Scalar(1e-7)),
                            ("relTol", FoamValue::Scalar(0.05)),
                        ]),
                    ),
                    (
                        "\"(U|h)\"",
                        FoamValue::dict(vec![
                            ("solver", FoamValue::word("PBiCGStab")),
                            ("preconditioner", FoamValue::word("DILU")),
                            ("tolerance", FoamValue::Scalar(1e-8)),
                            ("relTol", FoamValue::Scalar(0.01)),
                        ]),
                    ),
                ]),
            ),
            ("SIMPLE".to_string(), FoamValue::dict(vec![("nNonOrthogonalCorrectors", FoamValue::Int(0)), ("pMin", FoamValue::Scalar(10000.0))])),
            (
                "relaxationFactors".to_string(),
                FoamValue::dict(vec![
                    ("fields", FoamValue::dict(vec![("p_rgh", FoamValue::Scalar(0.3))])),
                    ("equations", FoamValue::dict(vec![("U", FoamValue::Scalar(0.7)), ("h", FoamValue::Scalar(0.95))])),
                ]),
            ),
        ],
    )
    .write_to_file(&case_dir.join("system/fluid/fvSolution"))?;

    // Solid system/{fvSchemes, fvSolution}
    FoamDocument::new(
        "dictionary",
        "\"system/solid\"",
        "fvSchemes",
        vec![
            ("ddtSchemes".to_string(), FoamValue::dict(vec![("default", FoamValue::word("steadyState"))])),
            ("gradSchemes".to_string(), FoamValue::dict(vec![("default", FoamValue::word("Gauss linear"))])),
            ("divSchemes".to_string(), FoamValue::dict(vec![("default", FoamValue::word("none"))])),
            ("laplacianSchemes".to_string(), FoamValue::dict(vec![("default", FoamValue::word("Gauss linear corrected"))])),
            ("interpolationSchemes".to_string(), FoamValue::dict(vec![("default", FoamValue::word("linear"))])),
            ("snGradSchemes".to_string(), FoamValue::dict(vec![("default", FoamValue::word("corrected"))])),
        ],
    )
    .write_to_file(&case_dir.join("system/solid/fvSchemes"))?;

    FoamDocument::new(
        "dictionary",
        "\"system/solid\"",
        "fvSolution",
        vec![
            (
                "solvers".to_string(),
                FoamValue::dict(vec![(
                    "h",
                    FoamValue::dict(vec![
                        ("solver", FoamValue::word("PCG")),
                        ("preconditioner", FoamValue::word("DIC")),
                        ("tolerance", FoamValue::Scalar(1e-10)),
                        ("relTol", FoamValue::Scalar(0.01)),
                    ]),
                )]),
            ),
            ("SIMPLE".to_string(), FoamValue::dict(vec![("nNonOrthogonalCorrectors", FoamValue::Int(0))])),
            ("relaxationFactors".to_string(), FoamValue::dict(vec![("equations", FoamValue::dict(vec![("h", FoamValue::Scalar(0.999))]))])),
        ],
    )
    .write_to_file(&case_dir.join("system/solid/fvSolution"))?;

    // Decompose dictionaries for root, fluid, and solid when mpi_ranks > 1
    if cfg.mpi_ranks > 1 {
        write_decompose_par_dict(&case_dir.join("system/decomposeParDict"), cfg.mpi_ranks)?;
        write_decompose_par_dict(&case_dir.join("system/fluid/decomposeParDict"), cfg.mpi_ranks)?;
        write_decompose_par_dict(&case_dir.join("system/solid/decomposeParDict"), cfg.mpi_ranks)?;
    }

    Ok(())
}
