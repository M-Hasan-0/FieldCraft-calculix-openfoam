//! Deterministic, modular, human-readable Abaqus/CalculiX `.inp` deck serializer
//! (`mesh.inc`, `materials.inc`, and master control deck `job.inp`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

use fieldcraft_model::{
    BoundaryCondition, Directional, Distribution, Elastic, Load, Material, Model, Plastic, Procedure, SectionKind,
    Step, Target,
};
use fieldcraft_solver_api::{SimulationCase, SolverError, sanitize_identifier};

use crate::element_map::{CalculixElementType, CalculixMesh};

/// Rendered modular CalculiX deck files ready to write to a run directory.
#[derive(Debug, Clone)]
pub struct CalculixDeck {
    pub mesh_inc: String,
    pub materials_inc: String,
    pub job_inp: String,
}

impl CalculixDeck {
    /// Materialize `mesh.inc`, `materials.inc`, and `job.inp` inside `run_dir`.
    pub fn write_to_dir(&self, run_dir: &Path) -> Result<(), SolverError> {
        for (name, content) in [
            ("mesh.inc", &self.mesh_inc),
            ("materials.inc", &self.materials_inc),
            ("job.inp", &self.job_inp),
        ] {
            let path = run_dir.join(name);
            std::fs::write(&path, content)
                .map_err(|e| SolverError::io(path.display().to_string(), e))?;
        }
        Ok(())
    }
}

/// Serialize `case` and its promoted [`CalculixMesh`] into deterministic `mesh.inc`,
/// `materials.inc`, and `job.inp` strings.
pub fn build_deck(case: &SimulationCase, mesh: &CalculixMesh) -> Result<CalculixDeck, SolverError> {
    let step = case
        .model
        .step(&case.step_name)
        .ok_or_else(|| SolverError::MeshConversion {
            entity: case.step_name.clone(),
            details: format!("step '{}' does not exist in model", case.step_name),
        })?;

    let mesh_inc = serialize_mesh_inc(case, mesh);
    let materials_inc = serialize_materials_inc(&case.model, mesh)?;
    let job_inp = serialize_job_inp(case, step, mesh)?;

    Ok(CalculixDeck {
        mesh_inc,
        materials_inc,
        job_inp,
    })
}

fn serialize_mesh_inc(case: &SimulationCase, mesh: &CalculixMesh) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "** ============================================================================");
    let _ = writeln!(out, "** FieldCraft Generated Mesh Include (mesh.inc)");
    let _ = writeln!(out, "** Case: {} | Nodes: {} | Elements: {}", case.name, mesh.nodes.len(), mesh.elements.len());
    if mesh.blended_midnodes > 0 {
        let _ = writeln!(
            out,
            "** Note: {} curved mid-side node(s) blended toward straight midpoints to maintain J_min >= 0.2",
            mesh.blended_midnodes
        );
    }
    let _ = writeln!(out, "** Units: SI (m, kg, s, N, Pa, K)");
    let _ = writeln!(out, "** ============================================================================");
    let _ = writeln!(out, "*NODE, NSET=NALL");
    for (idx, xyz) in mesh.nodes.iter().enumerate() {
        let id = idx + 1;
        // CalculiX's input card parser buffers each comma-separated field in a 20-char slot;
        // {:.11e} guarantees at most 19 characters even with negative sign and 3-digit exponent.
        let _ = writeln!(out, "{id}, {:.11e}, {:.11e}, {:.11e}", xyz[0], xyz[1], xyz[2]);
    }
    let _ = writeln!(out);

    // Group elements by CalculiX element type deterministically.
    let mut by_type: BTreeMap<CalculixElementType, Vec<&crate::element_map::CalculixElement>> = BTreeMap::new();
    for elem in &mesh.elements {
        by_type.entry(elem.elem_type).or_default().push(elem);
    }

    for (etype, elems) in by_type {
        let elset_name = format!("EALL_{}", etype.keyword());
        let _ = writeln!(out, "** {} element(s) of type {}", elems.len(), etype.keyword());
        let _ = writeln!(out, "*ELEMENT, TYPE={}, ELSET={elset_name}", etype.keyword());
        for elem in elems {
            write_element_line(&mut out, elem.id, &elem.nodes);
        }
        let _ = writeln!(out);
    }

    // Global EALL set for convenient default section/output referencing.
    let all_eids: Vec<u32> = mesh.elements.iter().map(|e| e.id).collect();
    let _ = writeln!(out, "** All solid elements");
    write_id_set(&mut out, "*ELSET, ELSET=EALL", &all_eids);
    let _ = writeln!(out);

    // Named node sets.
    for (name, ids) in &mesh.node_sets {
        let safe = sanitize_identifier(name);
        let _ = writeln!(out, "** Node Set: {name} ({} nodes)", ids.len());
        write_id_set(&mut out, &format!("*NSET, NSET={safe}"), ids);
        let _ = writeln!(out);
    }

    // Named element sets.
    for (name, ids) in &mesh.element_sets {
        let safe = sanitize_identifier(name);
        let _ = writeln!(out, "** Element Set: {name} ({} elements)", ids.len());
        write_id_set(&mut out, &format!("*ELSET, ELSET={safe}"), ids);
        let _ = writeln!(out);
    }

    // Named surfaces mapped back to SolidCraft B-rep tags.
    for surf in &mesh.surfaces {
        let safe = sanitize_identifier(&surf.name);
        let _ = writeln!(
            out,
            "** Surface: {} (BRep Tag {}, {} faces)",
            surf.name,
            surf.brep_tag,
            surf.faces.len()
        );
        let _ = writeln!(out, "*SURFACE, NAME={safe}, TYPE=ELEMENT");
        for f in &surf.faces {
            let _ = writeln!(out, "{}, {}", f.element_id, f.face_key);
        }
        let _ = writeln!(out);
    }

    out
}

/// Write an element connectivity record, wrapping after 15 node IDs (required for 20-node C3D20R).
fn write_element_line(out: &mut String, elem_id: u32, nodes: &[u32]) {
    if nodes.len() <= 15 {
        let _ = write!(out, "{elem_id}");
        for &n in nodes {
            let _ = write!(out, ", {n}");
        }
        let _ = writeln!(out);
    } else {
        // First line: elem_id + first 15 nodes + trailing comma
        let _ = write!(out, "{elem_id}");
        for &n in &nodes[..15] {
            let _ = write!(out, ", {n}");
        }
        let _ = writeln!(out, ",");
        // Continuation line: remaining nodes
        for (i, &n) in nodes[15..].iter().enumerate() {
            if i == 0 {
                let _ = write!(out, "{n}");
            } else {
                let _ = write!(out, ", {n}");
            }
        }
        let _ = writeln!(out);
    }
}

fn write_id_set(out: &mut String, header: &str, ids: &[u32]) {
    let _ = writeln!(out, "{header}");
    for chunk in ids.chunks(16) {
        for (i, &id) in chunk.iter().enumerate() {
            if i == 0 {
                let _ = write!(out, "{id}");
            } else {
                let _ = write!(out, ", {id}");
            }
        }
        let _ = writeln!(out);
    }
}

fn serialize_materials_inc(model: &Model, mesh: &CalculixMesh) -> Result<String, SolverError> {
    let mut out = String::new();
    let _ = writeln!(out, "** ============================================================================");
    let _ = writeln!(out, "** FieldCraft Generated Materials & Sections Include (materials.inc)");
    let _ = writeln!(out, "** ============================================================================");

    for (mat_name, mat) in model.materials() {
        write_material_block(&mut out, mat_name, mat)?;
        let _ = writeln!(out);
    }

    for (sec_name, sec) in model.sections() {
        match &sec.kind {
            SectionKind::Solid {} => {
                let safe_mat = sanitize_identifier(&sec.material);
                let safe_elset = if mesh.element_sets.contains_key(&sec.set) {
                    sanitize_identifier(&sec.set)
                } else {
                    "EALL".to_string()
                };
                let _ = writeln!(
                    out,
                    "** Section: {sec_name} (Set '{}', Material '{}')",
                    sec.set, sec.material
                );
                let _ = writeln!(out, "*SOLID SECTION, ELSET={safe_elset}, MATERIAL={safe_mat}");
                let _ = writeln!(out);
            }
            other => {
                return Err(SolverError::MeshConversion {
                    entity: sec_name.clone(),
                    details: format!("section kind '{}' is not supported by CalculiX solid backend", other.name()),
                });
            }
        }
    }

    Ok(out)
}

fn write_material_block(out: &mut String, name: &str, mat: &Material) -> Result<(), SolverError> {
    let safe = sanitize_identifier(name);
    let _ = writeln!(out, "** Material: {name}");
    let _ = writeln!(out, "*MATERIAL, NAME={safe}");

    if let Some(elastic) = &mat.elastic {
        match *elastic {
            Elastic::Isotropic { young, poisson } => {
                let _ = writeln!(out, "*ELASTIC");
                let _ = writeln!(out, "{young:.12e}, {poisson:.12e}");
            }
            Elastic::EngineeringConstants { young, poisson, shear } => {
                let _ = writeln!(out, "*ELASTIC, TYPE=ENGINEERING CONSTANTS");
                let _ = writeln!(
                    out,
                    "{:.12e}, {:.12e}, {:.12e}, {:.12e}, {:.12e}, {:.12e}, {:.12e}, {:.12e}",
                    young[0], young[1], young[2], poisson[0], poisson[1], poisson[2], shear[0], shear[1]
                );
                let _ = writeln!(out, "{:.12e}", shear[2]);
            }
        }
    }

    if let Some(rho) = mat.density {
        let _ = writeln!(out, "*DENSITY");
        let _ = writeln!(out, "{rho:.12e}");
    }

    if let Some(plastic) = &mat.plastic {
        match plastic {
            Plastic::Bilinear {
                yield_stress,
                hardening_modulus,
                ..
            } => {
                let _ = writeln!(out, "*PLASTIC");
                let _ = writeln!(out, "{yield_stress:.12e}, 0.0");
                if *hardening_modulus > 0.0 {
                    let s1 = yield_stress + hardening_modulus;
                    let _ = writeln!(out, "{s1:.12e}, 1.0");
                }
            }
            Plastic::Table { points } => {
                let _ = writeln!(out, "*PLASTIC");
                for pt in points {
                    let _ = writeln!(out, "{:.12e}, {:.12e}", pt.stress, pt.strain);
                }
            }
            other => {
                return Err(SolverError::MeshConversion {
                    entity: name.to_string(),
                    details: format!("plasticity model '{}' is not supported by CalculiX writer", other.name()),
                });
            }
        }
    }

    if let Some(thermal) = &mat.thermal {
        if let Some(k) = thermal.conductivity {
            match k {
                Directional::Isotropic(v) => {
                    let _ = writeln!(out, "*CONDUCTIVITY");
                    let _ = writeln!(out, "{v:.12e}");
                }
                Directional::Orthotropic([kx, ky, kz]) => {
                    let _ = writeln!(out, "*CONDUCTIVITY, TYPE=ORTHO");
                    let _ = writeln!(out, "{kx:.12e}, {ky:.12e}, {kz:.12e}");
                }
            }
        }
        if let Some(cp) = thermal.specific_heat {
            let _ = writeln!(out, "*SPECIFIC HEAT");
            let _ = writeln!(out, "{cp:.12e}");
        }
        if let Some(alpha) = thermal.expansion {
            match alpha {
                Directional::Isotropic(v) => {
                    let _ = writeln!(out, "*EXPANSION, ZERO={:.12e}", thermal.reference_temperature);
                    let _ = writeln!(out, "{v:.12e}");
                }
                Directional::Orthotropic([ax, ay, az]) => {
                    let _ = writeln!(
                        out,
                        "*EXPANSION, TYPE=ORTHO, ZERO={:.12e}",
                        thermal.reference_temperature
                    );
                    let _ = writeln!(out, "{ax:.12e}, {ay:.12e}, {az:.12e}");
                }
            }
        }
    }

    Ok(())
}

fn serialize_job_inp(
    case: &SimulationCase,
    step: &Step,
    mesh: &CalculixMesh,
) -> Result<String, SolverError> {
    let mut out = String::new();
    let _ = writeln!(out, "*HEADING");
    let _ = writeln!(out, "FieldCraft CalculiX Job: {} (Step: {})", case.name, step.name);
    let _ = writeln!(out, "**");
    let _ = writeln!(out, "*INCLUDE, INPUT=mesh.inc");
    let _ = writeln!(out, "*INCLUDE, INPUT=materials.inc");
    let _ = writeln!(out);

    let is_thermal_or_coupled = matches!(
        step.procedure,
        Procedure::HeatTransfer { .. } | Procedure::CoupledTemperatureDisplacement {}
    );
    if is_thermal_or_coupled {
        // Emit initial temperature if any initial temperature field or thermal reference temperature exists.
        if let Some(t_init) = find_initial_temperature(&case.model) {
            let _ = writeln!(out, "*INITIAL CONDITIONS, TYPE=TEMPERATURE");
            let _ = writeln!(out, "NALL, {t_init:.12e}");
            let _ = writeln!(out);
        }
    }

    // Step header
    match &step.procedure {
        Procedure::NonlinearStatic(nl) => {
            if nl.nonlinear_geometry {
                let _ = writeln!(out, "*STEP, NLGEOM, INC={}", nl.max_increments);
            } else {
                let _ = writeln!(out, "*STEP, INC={}", nl.max_increments);
            }
            let _ = writeln!(out, "*STATIC");
            let _ = writeln!(
                out,
                "{:.6e}, 1.0, {:.6e}, {:.6e}",
                nl.initial_increment, nl.min_increment, nl.max_increment
            );
        }
        Procedure::Static {} => {
            let _ = writeln!(out, "*STEP");
            let _ = writeln!(out, "*STATIC");
        }
        Procedure::Frequency { modes, min_hz, max_hz } => {
            let _ = writeln!(out, "*STEP");
            let _ = writeln!(out, "*FREQUENCY");
            match (min_hz, max_hz) {
                (Some(lo), Some(hi)) => {
                    let _ = writeln!(out, "{modes}, {lo:.12e}, {hi:.12e}");
                }
                (Some(lo), None) => {
                    let _ = writeln!(out, "{modes}, {lo:.12e}");
                }
                _ => {
                    let _ = writeln!(out, "{modes}");
                }
            }
        }
        Procedure::HeatTransfer { transient } => {
            let _ = writeln!(out, "*STEP");
            match transient {
                Some(tr) => {
                    let _ = writeln!(out, "*HEAT TRANSFER");
                    let _ = writeln!(out, "{:.6e}, {:.6e}", tr.increment, tr.end_time);
                }
                None => {
                    let _ = writeln!(out, "*HEAT TRANSFER, STEADY STATE");
                }
            }
        }
        Procedure::CoupledTemperatureDisplacement {} => {
            let _ = writeln!(out, "*STEP");
            let _ = writeln!(out, "*COUPLED TEMPERATURE-DISPLACEMENT, STEADY STATE");
        }
        other => {
            return Err(SolverError::MeshConversion {
                entity: step.name.clone(),
                details: format!("step procedure '{:?}' is not supported by CalculiX backend", other),
            });
        }
    }
    let _ = writeln!(out);

    // Boundary conditions active in this step
    write_boundary_conditions(&mut out, &case.model, step, mesh)?;

    // Loads active in this step
    write_loads(&mut out, &case.model, step, mesh)?;

    // Output requests (.frd results)
    let has_plastic = case.model.materials().values().any(|m| m.plastic.is_some());
    match step.procedure {
        Procedure::HeatTransfer { .. } => {
            let _ = writeln!(out, "*NODE FILE");
            let _ = writeln!(out, "NT");
            let _ = writeln!(out, "*EL FILE");
            let _ = writeln!(out, "HFL");
        }
        Procedure::CoupledTemperatureDisplacement {} => {
            let _ = writeln!(out, "*NODE FILE");
            let _ = writeln!(out, "U, NT");
            let _ = writeln!(out, "*EL FILE");
            if has_plastic {
                let _ = writeln!(out, "S, E, PEEQ, HFL");
            } else {
                let _ = writeln!(out, "S, E, HFL");
            }
        }
        Procedure::Frequency { .. } => {
            let _ = writeln!(out, "*NODE FILE");
            let _ = writeln!(out, "U");
            let _ = writeln!(out, "*EL FILE");
            let _ = writeln!(out, "S");
        }
        _ => {
            let _ = writeln!(out, "*NODE FILE");
            let _ = writeln!(out, "U");
            let _ = writeln!(out, "*EL FILE");
            if has_plastic {
                let _ = writeln!(out, "S, E, PEEQ");
            } else {
                let _ = writeln!(out, "S, E");
            }
        }
    }
    let _ = writeln!(out, "*END STEP");

    Ok(out)
}

fn find_initial_temperature(model: &Model) -> Option<f64> {
    for mat in model.materials().values() {
        if let Some(t) = mat.thermal {
            return Some(t.reference_temperature);
        }
    }
    None
}

fn write_boundary_conditions(
    out: &mut String,
    model: &Model,
    step: &Step,
    mesh: &CalculixMesh,
) -> Result<(), SolverError> {
    if step.boundary_conditions.is_empty() {
        return Ok(());
    }
    let mut lines: Vec<String> = Vec::new();
    for bc_name in &step.boundary_conditions {
        let bc = model
            .boundary_condition(bc_name)
            .ok_or_else(|| SolverError::MeshConversion {
                entity: bc_name.clone(),
                details: format!("boundary condition '{bc_name}' referenced by step '{}' was not found", step.name),
            })?;
        let target_set = match bc.target() {
            Target::Set(s) => s,
            Target::ReferencePoint(rp) => {
                return Err(SolverError::MeshConversion {
                    entity: rp.clone(),
                    details: "reference point boundary conditions are not yet mapped for CalculiX".to_string(),
                });
            }
        };
        if !mesh.node_sets.contains_key(target_set) {
            return Err(SolverError::MeshConversion {
                entity: target_set.clone(),
                details: format!("boundary condition '{bc_name}' targets node set '{target_set}' which resolved to 0 nodes"),
            });
        }
        let safe_set = sanitize_identifier(target_set);
        lines.push(format!("** BC: {bc_name} on set '{target_set}'"));
        match bc {
            BoundaryCondition::Fixed { .. } => {
                // 3D continuum solid elements have translational DOFs 1..=3.
                lines.push(format!("{safe_set}, 1, 3, 0.0"));
            }
            BoundaryCondition::Displacement { values, .. } => {
                for (i, val_opt) in values.iter().enumerate() {
                    if let Some(val) = val_opt {
                        let dof = i + 1;
                        if dof <= 3 {
                            lines.push(format!("{safe_set}, {dof}, {dof}, {val:.12e}"));
                        }
                    }
                }
            }
            BoundaryCondition::Symmetry { plane, .. } => {
                let axis = plane.axis().ok_or_else(|| SolverError::MeshConversion {
                    entity: bc_name.clone(),
                    details: "inclined symmetry planes require *TRANSFORM (axis-aligned X/Y/Z supported)".to_string(),
                })?;
                let dof = axis + 1;
                lines.push(format!("{safe_set}, {dof}, {dof}, 0.0"));
            }
            BoundaryCondition::Temperature { value, .. } => {
                lines.push(format!("{safe_set}, 11, 11, {value:.12e}"));
            }
        }
    }

    if !lines.is_empty() {
        let _ = writeln!(out, "*BOUNDARY");
        for l in lines {
            let _ = writeln!(out, "{l}");
        }
        let _ = writeln!(out);
    }
    Ok(())
}

fn write_loads(
    out: &mut String,
    model: &Model,
    step: &Step,
    mesh: &CalculixMesh,
) -> Result<(), SolverError> {
    if step.loads.is_empty() {
        return Ok(());
    }

    let surface_names: BTreeSet<&str> = mesh.surfaces.iter().map(|s| s.name.as_str()).collect();
    let mut cload_lines = Vec::new();
    let mut dsload_lines = Vec::new();
    let mut dload_lines = Vec::new();
    let mut film_lines = Vec::new();
    let mut dflux_lines = Vec::new();

    for load_name in &step.loads {
        let load = model.load(load_name).ok_or_else(|| SolverError::MeshConversion {
            entity: load_name.clone(),
            details: format!("load '{load_name}' referenced by step '{}' was not found", step.name),
        })?;

        match load {
            Load::Force {
                target,
                vector,
                distribution,
            } => {
                let set_name = match target {
                    Target::Set(s) => s,
                    Target::ReferencePoint(rp) => {
                        return Err(SolverError::MeshConversion {
                            entity: rp.clone(),
                            details: "reference point forces are not yet mapped for CalculiX".to_string(),
                        });
                    }
                };
                let nids = mesh.node_sets.get(set_name).ok_or_else(|| SolverError::MeshConversion {
                    entity: set_name.clone(),
                    details: format!("force load '{load_name}' targets empty or missing node set '{set_name}'"),
                })?;
                let scale = match distribution {
                    Distribution::Total => 1.0 / (nids.len() as f64),
                    Distribution::PerNode => 1.0,
                };
                let safe_set = sanitize_identifier(set_name);
                cload_lines.push(format!("** Load: {load_name} on set '{set_name}'"));
                for (axis, &comp) in vector.iter().enumerate() {
                    if comp != 0.0 {
                        cload_lines.push(format!("{safe_set}, {}, {:.12e}", axis + 1, comp * scale));
                    }
                }
            }
            Load::Pressure { set, magnitude } => {
                let matched_surface = resolve_surface_name(set, &surface_names, mesh).ok_or_else(|| {
                    SolverError::MeshConversion {
                        entity: set.clone(),
                        details: format!(
                            "pressure load '{load_name}' targets set '{set}', which has no tagged *SURFACE faces"
                        ),
                    }
                })?;
                let safe_surf = sanitize_identifier(&matched_surface);
                dsload_lines.push(format!("** Load: {load_name} (Pressure on '{set}')"));
                dsload_lines.push(format!("{safe_surf}, P, {magnitude:.12e}"));
            }
            Load::Gravity { acceleration, set } => {
                let mag = (acceleration[0].powi(2) + acceleration[1].powi(2) + acceleration[2].powi(2)).sqrt();
                if mag > 0.0 {
                    let elset = match set {
                        Some(s) if mesh.element_sets.contains_key(s) => sanitize_identifier(s),
                        _ => "EALL".to_string(),
                    };
                    dload_lines.push(format!("** Load: {load_name} (Gravity)"));
                    dload_lines.push(format!(
                        "{elset}, GRAV, {mag:.12e}, {:.12e}, {:.12e}, {:.12e}",
                        acceleration[0] / mag,
                        acceleration[1] / mag,
                        acceleration[2] / mag
                    ));
                }
            }
            Load::Convection { set, film, sink } => {
                let matched_surface = resolve_surface_name(set, &surface_names, mesh).ok_or_else(|| {
                    SolverError::MeshConversion {
                        entity: set.clone(),
                        details: format!(
                            "convection load '{load_name}' targets set '{set}', which has no tagged *SURFACE faces"
                        ),
                    }
                })?;
                let safe_surf = sanitize_identifier(&matched_surface);
                film_lines.push(format!("** Load: {load_name} (Convection on '{set}')"));
                film_lines.push(format!("{safe_surf}, F, {sink:.12e}, {film:.12e}"));
            }
            Load::SurfaceFlux { set, flux } => {
                let matched_surface = resolve_surface_name(set, &surface_names, mesh).ok_or_else(|| {
                    SolverError::MeshConversion {
                        entity: set.clone(),
                        details: format!(
                            "surface heat flux '{load_name}' targets set '{set}', which has no tagged *SURFACE faces"
                        ),
                    }
                })?;
                let safe_surf = sanitize_identifier(&matched_surface);
                dflux_lines.push(format!("** Load: {load_name} (Surface flux on '{set}')"));
                dflux_lines.push(format!("{safe_surf}, S, {flux:.12e}"));
            }
            other => {
                return Err(SolverError::MeshConversion {
                    entity: load_name.clone(),
                    details: format!("load kind '{}' is not supported by CalculiX writer yet", other.kind()),
                });
            }
        }
    }

    if !cload_lines.is_empty() {
        let _ = writeln!(out, "*CLOAD");
        for l in cload_lines {
            let _ = writeln!(out, "{l}");
        }
        let _ = writeln!(out);
    }
    if !dsload_lines.is_empty() {
        let _ = writeln!(out, "*DSLOAD");
        for l in dsload_lines {
            let _ = writeln!(out, "{l}");
        }
        let _ = writeln!(out);
    }
    if !dload_lines.is_empty() {
        let _ = writeln!(out, "*DLOAD");
        for l in dload_lines {
            let _ = writeln!(out, "{l}");
        }
        let _ = writeln!(out);
    }
    if !film_lines.is_empty() {
        let _ = writeln!(out, "*FILM");
        for l in film_lines {
            let _ = writeln!(out, "{l}");
        }
        let _ = writeln!(out);
    }
    if !dflux_lines.is_empty() {
        let _ = writeln!(out, "*DFLUX");
        for l in dflux_lines {
            let _ = writeln!(out, "{l}");
        }
        let _ = writeln!(out);
    }

    Ok(())
}

fn resolve_surface_name(set: &str, surface_names: &BTreeSet<&str>, mesh: &CalculixMesh) -> Option<String> {
    if surface_names.contains(set) {
        return Some(set.to_string());
    }
    let sanitized = sanitize_identifier(set);
    if surface_names.contains(sanitized.as_str()) {
        return Some(sanitized);
    }
    mesh.surfaces
        .iter()
        .find(|s| s.brep_tag == set || s.name.eq_ignore_ascii_case(set))
        .map(|s| s.name.clone())
}
