//! OpenFOAM case generator (`0/`, `constant/`, `system/`) for Laminar, RANS (`kOmegaSST`),
//! LES (`WALE`), and Multi-Region CHT (`chtMultiRegionFoam`) using [`crate::dict_ast`].
//!
//! Enforces Debugging Playbook safety floors (`k >= 1e-6`, `omega >= 1e-3`) to prevent
//! Iteration-1 `SIGFPE` crashes.

use std::collections::BTreeMap;
use std::path::Path;

use fieldcraft_solver_api::SolverError;

use crate::dict_ast::{FoamDocument, FoamValue};
use crate::function_objects::build_function_objects;
use crate::polymesh::PolyMesh;

/// Strictly positive turbulence kinetic energy floor (m^2/s^2) per Debugging Playbook.
pub const MIN_TURBULENCE_K: f64 = 1.0e-6;

/// Strictly positive specific dissipation rate floor (1/s) per Debugging Playbook.
pub const MIN_TURBULENCE_OMEGA: f64 = 1.0e-3;

/// Supported OpenFOAM solver applications.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FoamSolverApp {
    SimpleFoam,
    PimpleFoam,
    ChtMultiRegionFoam,
}

impl FoamSolverApp {
    pub fn binary_name(self) -> &'static str {
        match self {
            Self::SimpleFoam => "simpleFoam",
            Self::PimpleFoam => "pimpleFoam",
            Self::ChtMultiRegionFoam => "chtMultiRegionFoam",
        }
    }
}

/// Turbulence modeling strategy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TurbulenceModel {
    Laminar,
    /// Steady/unsteady RANS `kOmegaSST` with strictly positive initial floors.
    KOmegaSst { k: f64, omega: f64 },
    /// Large-Eddy Simulation (`WALE`).
    LesWale,
}

/// Boundary condition specification for a single named mesh patch.
#[derive(Debug, Clone, PartialEq)]
pub enum PatchBc {
    /// Stationary no-slip wall (`U = (0 0 0)`, `p = zeroGradient`).
    NoSlipWall,
    /// Moving wall with prescribed tangential velocity (`U = fixedValue`, `p = zeroGradient`).
    MovingWall { velocity: [f64; 3] },
    /// Fixed velocity inlet (`U = fixedValue`, `p = zeroGradient`).
    VelocityInlet { velocity: [f64; 3] },
    /// Fixed kinematic pressure outlet (`p = fixedValue`, `U = zeroGradient` / `inletOutlet`).
    PressureOutlet { pressure: f64 },
    /// Symmetry plane (`symmetryPlane`).
    SymmetryPlane,
    /// 2D front/back empty patch (`empty`).
    Empty,
}

impl PatchBc {
    /// OpenFOAM `constant/polyMesh/boundary` patch `type` keyword.
    pub fn poly_patch_type(&self) -> &'static str {
        match self {
            Self::NoSlipWall | Self::MovingWall { .. } => "wall",
            Self::VelocityInlet { .. } | Self::PressureOutlet { .. } => "patch",
            Self::SymmetryPlane => "symmetryPlane",
            Self::Empty => "empty",
        }
    }
}

/// Complete configuration for generating a single-region OpenFOAM CFD case.
#[derive(Debug, Clone)]
pub struct CfdCaseConfig {
    pub solver: FoamSolverApp,
    /// Kinematic viscosity `nu` in SI (`m^2/s`).
    pub nu: f64,
    /// Reference density `rho` in SI (`kg/m^3`, used for force probes).
    pub rho: f64,
    pub turbulence: TurbulenceModel,
    pub end_time: f64,
    pub delta_t: f64,
    pub write_interval: f64,
    pub residual_tolerance: f64,
    pub non_orthogonal_correctors: u32,
    pub initial_velocity: [f64; 3],
    pub initial_pressure: f64,
    /// Patch BCs keyed by patch name (matching `PolyMesh::boundary`).
    pub patches: BTreeMap<String, PatchBc>,
    /// Optional wall patches to monitor with the `forces` function object.
    pub force_patches: Vec<String>,
    /// Optional MPI decomposition rank count (`None` or `Some(1)` = serial).
    pub mpi_ranks: Option<u32>,
    /// Whether the domain has no pressure outlet and therefore requires `pRefCell` / `pRefValue`.
    pub p_ref_required: bool,
}

impl Default for CfdCaseConfig {
    fn default() -> Self {
        Self {
            solver: FoamSolverApp::SimpleFoam,
            nu: 1.0e-5,
            rho: 1.225,
            turbulence: TurbulenceModel::Laminar,
            end_time: 1000.0,
            delta_t: 1.0,
            write_interval: 500.0,
            residual_tolerance: 1.0e-6,
            non_orthogonal_correctors: 0,
            initial_velocity: [0.0, 0.0, 0.0],
            initial_pressure: 0.0,
            patches: BTreeMap::new(),
            force_patches: Vec::new(),
            mpi_ranks: None,
            p_ref_required: false,
        }
    }
}

/// Generate `0/`, `constant/`, and `system/` dictionaries for a single-region OpenFOAM case.
pub fn write_single_region_case(
    case_dir: &Path,
    mesh: &PolyMesh,
    cfg: &CfdCaseConfig,
) -> Result<(), SolverError> {
    if !(cfg.nu > 0.0 && cfg.nu.is_finite()) {
        return Err(SolverError::MeshConversion {
            entity: "transportProperties.nu".to_string(),
            details: format!("kinematic viscosity nu must be strictly positive, got {}", cfg.nu),
        });
    }

    // Verify every mesh boundary patch has an explicit BC (zero silent fallbacks!).
    for patch in &mesh.boundary {
        if !cfg.patches.contains_key(&patch.name) {
            return Err(SolverError::MeshConversion {
                entity: patch.brep_tag.clone(),
                details: format!(
                    "boundary patch '{}' (BRep tag '{}') has no assigned OpenFOAM boundary condition",
                    patch.name, patch.brep_tag
                ),
            });
        }
    }

    let patch_comments: Vec<String> = mesh
        .boundary
        .iter()
        .map(|p| format!("Patch: {} (BRep Tag {}, {} faces)", p.name, p.brep_tag, p.n_faces))
        .collect();

    // 1. 0/U and 0/p
    write_velocity_field(case_dir, mesh, cfg, &patch_comments)?;
    write_pressure_field(case_dir, mesh, cfg, &patch_comments)?;

    // Optional RANS turbulence fields with Playbook strictly positive floors.
    if let TurbulenceModel::KOmegaSst { k, omega } = cfg.turbulence {
        let k_safe = k.max(MIN_TURBULENCE_K);
        let omega_safe = omega.max(MIN_TURBULENCE_OMEGA);
        write_turbulence_fields(case_dir, mesh, cfg, k_safe, omega_safe, &patch_comments)?;
    }

    // 2. constant/transportProperties & constant/turbulenceProperties
    let transport = FoamDocument::new(
        "dictionary",
        "\"constant\"",
        "transportProperties",
        vec![
            ("transportModel".to_string(), FoamValue::word("Newtonian")),
            ("nu".to_string(), FoamValue::Scalar(cfg.nu)),
        ],
    );
    transport.write_to_file(&case_dir.join("constant/transportProperties"))?;

    let turb_entries = match cfg.turbulence {
        TurbulenceModel::Laminar => vec![("simulationType".to_string(), FoamValue::word("laminar"))],
        TurbulenceModel::KOmegaSst { .. } => vec![
            ("simulationType".to_string(), FoamValue::word("RAS")),
            (
                "RAS".to_string(),
                FoamValue::dict(vec![
                    ("RASModel", FoamValue::word("kOmegaSST")),
                    ("turbulence", FoamValue::word("on")),
                    ("printCoeffs", FoamValue::word("on")),
                ]),
            ),
        ],
        TurbulenceModel::LesWale => vec![
            ("simulationType".to_string(), FoamValue::word("LES")),
            (
                "LES".to_string(),
                FoamValue::dict(vec![
                    ("LESModel", FoamValue::word("WALE")),
                    ("turbulence", FoamValue::word("on")),
                    ("printCoeffs", FoamValue::word("on")),
                    ("delta", FoamValue::word("cubeRootVol")),
                ]),
            ),
        ],
    };
    let turb_doc = FoamDocument::new("dictionary", "\"constant\"", "turbulenceProperties", turb_entries);
    turb_doc.write_to_file(&case_dir.join("constant/turbulenceProperties"))?;

    // 3. system/controlDict (with injected residuals + optional forces functionObjects)
    let residual_fields: Vec<&str> = match cfg.turbulence {
        TurbulenceModel::KOmegaSst { .. } => vec!["U", "p", "k", "omega"],
        _ => vec!["U", "p"],
    };
    let functions = build_function_objects(&residual_fields, &cfg.force_patches, cfg.rho, [0.0, 0.0, 0.0]);
    let control_dict = FoamDocument::new(
        "dictionary",
        "\"system\"",
        "controlDict",
        vec![
            ("application".to_string(), FoamValue::word(cfg.solver.binary_name())),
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
            ("functions".to_string(), functions),
        ],
    )
    .with_comments(patch_comments);
    control_dict.write_to_file(&case_dir.join("system/controlDict"))?;

    // 4. system/fvSchemes
    write_fv_schemes(case_dir, cfg)?;

    // 5. system/fvSolution
    write_fv_solution(case_dir, cfg, cfg.non_orthogonal_correctors)?;

    // 6. Optional system/decomposeParDict for MPI
    if let Some(ranks) = cfg.mpi_ranks.filter(|&r| r > 1) {
        write_decompose_par_dict(&case_dir.join("system/decomposeParDict"), ranks)?;
    }

    Ok(())
}

fn write_velocity_field(
    case_dir: &Path,
    mesh: &PolyMesh,
    cfg: &CfdCaseConfig,
    comments: &[String],
) -> Result<(), SolverError> {
    let mut bfield: Vec<(String, FoamValue)> = Vec::new();
    for patch in &mesh.boundary {
        let bc = cfg.patches.get(&patch.name).ok_or_else(|| SolverError::MeshConversion {
            entity: patch.name.clone(),
            details: "missing velocity BC".to_string(),
        })?;
        let val = match bc {
            PatchBc::NoSlipWall => FoamValue::dict(vec![("type", FoamValue::word("noSlip"))]),
            PatchBc::MovingWall { velocity } | PatchBc::VelocityInlet { velocity } => FoamValue::dict(vec![
                ("type", FoamValue::word("fixedValue")),
                ("value", FoamValue::uniform_vector(*velocity)),
            ]),
            PatchBc::PressureOutlet { .. } => FoamValue::dict(vec![
                ("type", FoamValue::word("zeroGradient")),
            ]),
            PatchBc::SymmetryPlane => FoamValue::dict(vec![("type", FoamValue::word("symmetryPlane"))]),
            PatchBc::Empty => FoamValue::dict(vec![("type", FoamValue::word("empty"))]),
        };
        bfield.push((patch.name.clone(), val));
    }

    let doc = FoamDocument::new(
        "volVectorField",
        "\"0\"",
        "U",
        vec![
            ("dimensions".to_string(), FoamValue::Dimensions([0, 1, -1, 0, 0, 0, 0])),
            ("internalField".to_string(), FoamValue::uniform_vector(cfg.initial_velocity)),
            ("boundaryField".to_string(), FoamValue::Dict(bfield)),
        ],
    )
    .with_comments(comments.to_vec());
    doc.write_to_file(&case_dir.join("0/U"))
}

fn write_pressure_field(
    case_dir: &Path,
    mesh: &PolyMesh,
    cfg: &CfdCaseConfig,
    comments: &[String],
) -> Result<(), SolverError> {
    let mut bfield: Vec<(String, FoamValue)> = Vec::new();
    for patch in &mesh.boundary {
        let bc = cfg.patches.get(&patch.name).ok_or_else(|| SolverError::MeshConversion {
            entity: patch.name.clone(),
            details: "missing pressure BC".to_string(),
        })?;
        let val = match bc {
            PatchBc::NoSlipWall | PatchBc::MovingWall { .. } | PatchBc::VelocityInlet { .. } => {
                FoamValue::dict(vec![("type", FoamValue::word("zeroGradient"))])
            }
            PatchBc::PressureOutlet { pressure } => FoamValue::dict(vec![
                ("type", FoamValue::word("fixedValue")),
                ("value", FoamValue::uniform_scalar(*pressure)),
            ]),
            PatchBc::SymmetryPlane => FoamValue::dict(vec![("type", FoamValue::word("symmetryPlane"))]),
            PatchBc::Empty => FoamValue::dict(vec![("type", FoamValue::word("empty"))]),
        };
        bfield.push((patch.name.clone(), val));
    }

    let doc = FoamDocument::new(
        "volScalarField",
        "\"0\"",
        "p",
        vec![
            ("dimensions".to_string(), FoamValue::Dimensions([0, 2, -2, 0, 0, 0, 0])),
            ("internalField".to_string(), FoamValue::uniform_scalar(cfg.initial_pressure)),
            ("boundaryField".to_string(), FoamValue::Dict(bfield)),
        ],
    )
    .with_comments(comments.to_vec());
    doc.write_to_file(&case_dir.join("0/p"))
}

fn write_turbulence_fields(
    case_dir: &Path,
    mesh: &PolyMesh,
    cfg: &CfdCaseConfig,
    k_val: f64,
    omega_val: f64,
    comments: &[String],
) -> Result<(), SolverError> {
    let mut k_bf = Vec::new();
    let mut w_bf = Vec::new();
    let mut nut_bf = Vec::new();

    for patch in &mesh.boundary {
        let bc = cfg.patches.get(&patch.name).ok_or_else(|| SolverError::MeshConversion {
            entity: patch.name.clone(),
            details: "missing turbulence BC".to_string(),
        })?;
        match bc {
            PatchBc::NoSlipWall | PatchBc::MovingWall { .. } => {
                k_bf.push((
                    patch.name.clone(),
                    FoamValue::dict(vec![
                        ("type", FoamValue::word("kqRWallFunction")),
                        ("value", FoamValue::uniform_scalar(k_val)),
                    ]),
                ));
                w_bf.push((
                    patch.name.clone(),
                    FoamValue::dict(vec![
                        ("type", FoamValue::word("omegaWallFunction")),
                        ("value", FoamValue::uniform_scalar(omega_val)),
                    ]),
                ));
                nut_bf.push((
                    patch.name.clone(),
                    FoamValue::dict(vec![
                        ("type", FoamValue::word("nutkWallFunction")),
                        ("value", FoamValue::uniform_scalar(0.0)),
                    ]),
                ));
            }
            PatchBc::VelocityInlet { .. } => {
                k_bf.push((
                    patch.name.clone(),
                    FoamValue::dict(vec![
                        ("type", FoamValue::word("fixedValue")),
                        ("value", FoamValue::uniform_scalar(k_val)),
                    ]),
                ));
                w_bf.push((
                    patch.name.clone(),
                    FoamValue::dict(vec![
                        ("type", FoamValue::word("fixedValue")),
                        ("value", FoamValue::uniform_scalar(omega_val)),
                    ]),
                ));
                nut_bf.push((
                    patch.name.clone(),
                    FoamValue::dict(vec![
                        ("type", FoamValue::word("calculated")),
                        ("value", FoamValue::uniform_scalar(0.0)),
                    ]),
                ));
            }
            PatchBc::PressureOutlet { .. } => {
                k_bf.push((patch.name.clone(), FoamValue::dict(vec![("type", FoamValue::word("zeroGradient"))])));
                w_bf.push((patch.name.clone(), FoamValue::dict(vec![("type", FoamValue::word("zeroGradient"))])));
                nut_bf.push((
                    patch.name.clone(),
                    FoamValue::dict(vec![
                        ("type", FoamValue::word("calculated")),
                        ("value", FoamValue::uniform_scalar(0.0)),
                    ]),
                ));
            }
            PatchBc::SymmetryPlane => {
                k_bf.push((patch.name.clone(), FoamValue::dict(vec![("type", FoamValue::word("symmetryPlane"))])));
                w_bf.push((patch.name.clone(), FoamValue::dict(vec![("type", FoamValue::word("symmetryPlane"))])));
                nut_bf.push((patch.name.clone(), FoamValue::dict(vec![("type", FoamValue::word("symmetryPlane"))])));
            }
            PatchBc::Empty => {
                k_bf.push((patch.name.clone(), FoamValue::dict(vec![("type", FoamValue::word("empty"))])));
                w_bf.push((patch.name.clone(), FoamValue::dict(vec![("type", FoamValue::word("empty"))])));
                nut_bf.push((patch.name.clone(), FoamValue::dict(vec![("type", FoamValue::word("empty"))])));
            }
        }
    }

    FoamDocument::new(
        "volScalarField",
        "\"0\"",
        "k",
        vec![
            ("dimensions".to_string(), FoamValue::Dimensions([0, 2, -2, 0, 0, 0, 0])),
            ("internalField".to_string(), FoamValue::uniform_scalar(k_val)),
            ("boundaryField".to_string(), FoamValue::Dict(k_bf)),
        ],
    )
    .with_comments(comments.to_vec())
    .write_to_file(&case_dir.join("0/k"))?;

    FoamDocument::new(
        "volScalarField",
        "\"0\"",
        "omega",
        vec![
            ("dimensions".to_string(), FoamValue::Dimensions([0, 0, -1, 0, 0, 0, 0])),
            ("internalField".to_string(), FoamValue::uniform_scalar(omega_val)),
            ("boundaryField".to_string(), FoamValue::Dict(w_bf)),
        ],
    )
    .with_comments(comments.to_vec())
    .write_to_file(&case_dir.join("0/omega"))?;

    FoamDocument::new(
        "volScalarField",
        "\"0\"",
        "nut",
        vec![
            ("dimensions".to_string(), FoamValue::Dimensions([0, 2, -1, 0, 0, 0, 0])),
            ("internalField".to_string(), FoamValue::uniform_scalar(0.0)),
            ("boundaryField".to_string(), FoamValue::Dict(nut_bf)),
        ],
    )
    .with_comments(comments.to_vec())
    .write_to_file(&case_dir.join("0/nut"))
}

fn write_fv_schemes(case_dir: &Path, cfg: &CfdCaseConfig) -> Result<(), SolverError> {
    let ddt_scheme = match cfg.solver {
        FoamSolverApp::SimpleFoam => "steadyState",
        FoamSolverApp::PimpleFoam | FoamSolverApp::ChtMultiRegionFoam => "Euler",
    };
    let div_u = match cfg.solver {
        FoamSolverApp::SimpleFoam => "bounded Gauss linearUpwind grad(U)",
        FoamSolverApp::PimpleFoam | FoamSolverApp::ChtMultiRegionFoam => "Gauss linearUpwind grad(U)",
    };

    let mut div_entries = vec![
        ("default", FoamValue::word("none")),
        ("div(phi,U)", FoamValue::word(div_u)),
        ("div((nuEff*dev2(T(grad(U)))))", FoamValue::word("Gauss linear")),
    ];
    if matches!(cfg.turbulence, TurbulenceModel::KOmegaSst { .. }) {
        div_entries.push(("div(phi,k)", FoamValue::word("bounded Gauss limitedLinear 1")));
        div_entries.push(("div(phi,omega)", FoamValue::word("bounded Gauss limitedLinear 1")));
    }

    let doc = FoamDocument::new(
        "dictionary",
        "\"system\"",
        "fvSchemes",
        vec![
            (
                "ddtSchemes".to_string(),
                FoamValue::dict(vec![("default", FoamValue::word(ddt_scheme))]),
            ),
            (
                "gradSchemes".to_string(),
                FoamValue::dict(vec![
                    ("default", FoamValue::word("Gauss linear")),
                    ("grad(U)", FoamValue::word("cellLimited Gauss linear 1")),
                ]),
            ),
            ("divSchemes".to_string(), FoamValue::dict(div_entries)),
            (
                "laplacianSchemes".to_string(),
                FoamValue::dict(vec![("default", FoamValue::word("Gauss linear corrected"))]),
            ),
            (
                "interpolationSchemes".to_string(),
                FoamValue::dict(vec![("default", FoamValue::word("linear"))]),
            ),
            (
                "snGradSchemes".to_string(),
                FoamValue::dict(vec![("default", FoamValue::word("corrected"))]),
            ),
            (
                "wallDist".to_string(),
                FoamValue::dict(vec![("method", FoamValue::word("meshWave"))]),
            ),
        ],
    );
    doc.write_to_file(&case_dir.join("system/fvSchemes"))
}

/// Write `system/fvSolution` with explicit `nNonOrthogonalCorrectors` (callable again by the
/// automated `checkMesh` pre-flight gate when non-orthogonality exceeds 70 deg).
pub fn write_fv_solution(
    case_dir: &Path,
    cfg: &CfdCaseConfig,
    non_orth_correctors: u32,
) -> Result<(), SolverError> {
    let mut solvers = vec![
        (
            "p".to_string(),
            FoamValue::dict(vec![
                ("solver", FoamValue::word("GAMG")),
                ("smoother", FoamValue::word("GaussSeidel")),
                ("tolerance", FoamValue::Scalar(1e-7)),
                ("relTol", FoamValue::Scalar(0.01)),
            ]),
        ),
        (
            "\"(U|k|omega)\"".to_string(),
            FoamValue::dict(vec![
                ("solver", FoamValue::word("smoothSolver")),
                ("smoother", FoamValue::word("symGaussSeidel")),
                ("tolerance", FoamValue::Scalar(1e-8)),
                ("relTol", FoamValue::Scalar(0.01)),
            ]),
        ),
    ];

    let mut simple_entries = vec![
        ("nNonOrthogonalCorrectors", FoamValue::Int(i64::from(non_orth_correctors))),
        ("consistent", FoamValue::word("yes")),
        (
            "residualControl",
            FoamValue::dict(vec![
                ("p", FoamValue::Scalar(cfg.residual_tolerance)),
                ("U", FoamValue::Scalar(cfg.residual_tolerance)),
            ]),
        ),
    ];
    if cfg.p_ref_required {
        simple_entries.push(("pRefCell", FoamValue::Int(0)));
        simple_entries.push(("pRefValue", FoamValue::Scalar(0.0)));
    }

    if cfg.solver == FoamSolverApp::PimpleFoam {
        solvers.push((
            "pFinal".to_string(),
            FoamValue::dict(vec![
                ("solver", FoamValue::word("GAMG")),
                ("smoother", FoamValue::word("GaussSeidel")),
                ("tolerance", FoamValue::Scalar(1e-7)),
                ("relTol", FoamValue::Scalar(0.0)),
            ]),
        ));
    }

    let doc = FoamDocument::new(
        "dictionary",
        "\"system\"",
        "fvSolution",
        vec![
            ("solvers".to_string(), FoamValue::Dict(solvers)),
            ("SIMPLE".to_string(), FoamValue::dict(simple_entries)),
            (
                "PIMPLE".to_string(),
                FoamValue::dict(vec![
                    ("nOuterCorrectors", FoamValue::Int(2)),
                    ("nCorrectors", FoamValue::Int(2)),
                    ("nNonOrthogonalCorrectors", FoamValue::Int(i64::from(non_orth_correctors))),
                ]),
            ),
            (
                "relaxationFactors".to_string(),
                FoamValue::dict(vec![
                    (
                        "fields",
                        FoamValue::dict(vec![("p", FoamValue::Scalar(0.3))]),
                    ),
                    (
                        "equations",
                        FoamValue::dict(vec![
                            ("U", FoamValue::Scalar(0.7)),
                            ("k", FoamValue::Scalar(0.7)),
                            ("omega", FoamValue::Scalar(0.7)),
                        ]),
                    ),
                ]),
            ),
        ],
    );
    doc.write_to_file(&case_dir.join("system/fvSolution"))
}

/// Patch `nNonOrthogonalCorrectors` inside an existing `system/fvSolution` when the `checkMesh`
/// gate detects non-orthogonality > 70 degrees.
pub fn inject_non_orthogonal_correctors(fv_solution_path: &Path, count: u32) -> Result<(), SolverError> {
    let raw = std::fs::read_to_string(fv_solution_path)
        .map_err(|e| SolverError::io(fv_solution_path.display().to_string(), e))?;
    let mut updated = String::with_capacity(raw.len() + 32);
    let mut replaced = false;
    for line in raw.lines() {
        if line.contains("nNonOrthogonalCorrectors") {
            let indent_len = line.len() - line.trim_start().len();
            let indent = &line[..indent_len];
            updated.push_str(&format!("{indent}nNonOrthogonalCorrectors {count};\n"));
            replaced = true;
        } else {
            updated.push_str(line);
            updated.push('\n');
        }
    }
    if !replaced {
        updated.push_str(&format!("\nSIMPLE\n{{\n    nNonOrthogonalCorrectors {count};\n}}\n"));
    }
    std::fs::write(fv_solution_path, updated)
        .map_err(|e| SolverError::io(fv_solution_path.display().to_string(), e))
}

/// Write a `system/decomposeParDict` using `scotch` (load-balanced general unstructured decomposition).
pub fn write_decompose_par_dict(path: &Path, ranks: u32) -> Result<(), SolverError> {
    let doc = FoamDocument::new(
        "dictionary",
        "\"system\"",
        "decomposeParDict",
        vec![
            ("numberOfSubdomains".to_string(), FoamValue::Int(i64::from(ranks))),
            ("method".to_string(), FoamValue::word("scotch")),
        ],
    );
    doc.write_to_file(path)
}
