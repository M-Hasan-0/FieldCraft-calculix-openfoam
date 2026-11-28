//! Direct Rust `constant/polyMesh` writer implementing the exact 5-step deterministic
//! face-addressed OpenFOAM mesh algorithm (`points`, `faces`, `owner`, `neighbour`, `boundary`)
//! plus [`verify_upper_triangular_and_winding`] pre-write invariant verification.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use fieldcraft_model::ElementKind;
use fieldcraft_solver_api::{SolverError, VolumeMesh};
use smallvec::SmallVec;

use crate::dict_ast::FoamDocument;

/// Canonical sorted vertex key for a triangular or quadrilateral face.
pub type SortedFaceKey = SmallVec<[u32; 4]>;

/// One boundary patch descriptor in `constant/polyMesh/boundary`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolyBoundaryPatch {
    pub name: String,
    pub brep_tag: String,
    pub patch_type: String,
    pub start_face: usize,
    pub n_faces: usize,
    /// Optional extra entries (e.g. `sampleMode`, `sampleRegion`, `samplePatch` for CHT `mappedWall`).
    pub extra_entries: Vec<(String, String)>,
}

/// Complete face-addressed OpenFOAM `polyMesh` ready to verify and serialize to disk.
#[derive(Debug, Clone)]
pub struct PolyMesh {
    /// 0-based vertex coordinates in SI metres.
    pub points: Vec<[f64; 3]>,
    /// Cell centroids `[0..n_cells)` used for winding & geometric verification.
    pub cell_centers: Vec<[f64; 3]>,
    /// Ordered face vertex lists: internal faces `[0..n_internal_faces)` followed by contiguous boundary patches.
    pub faces: Vec<SmallVec<[u32; 4]>>,
    /// Owner cell index for every face `[0..faces.len())`.
    pub owner: Vec<u32>,
    /// Neighbour cell index for every internal face `[0..n_internal_faces)`.
    pub neighbour: Vec<u32>,
    /// Contiguous boundary patch definitions covering `[n_internal_faces..faces.len())`.
    pub boundary: Vec<PolyBoundaryPatch>,
    /// Number of internal faces.
    pub n_internal_faces: usize,
    /// Number of volume cells.
    pub n_cells: usize,
}

#[derive(Debug, Clone)]
struct FaceRecord {
    vertices: SmallVec<[u32; 4]>,
    owner: u32,
    neighbour: Option<u32>,
    patch_name: Option<String>,
    brep_tag: Option<String>,
    patch_type: Option<String>,
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Newell / fan area vector `2 * A * n` and centroid of a convex planar/mildly-warped polygon face.
pub fn face_area_vector_and_center(points: &[[f64; 3]], verts: &[u32]) -> ([f64; 3], [f64; 3]) {
    if verts.len() < 3 {
        return ([0.0; 3], [0.0; 3]);
    }
    let mut center = [0.0; 3];
    for &v in verts {
        let p = points[v as usize];
        center = add3(center, p);
    }
    let inv_n = 1.0 / (verts.len() as f64);
    center = [center[0] * inv_n, center[1] * inv_n, center[2] * inv_n];

    let mut area_vec = [0.0; 3];
    for i in 0..verts.len() {
        let p0 = points[verts[i] as usize];
        let p1 = points[verts[(i + 1) % verts.len()] as usize];
        let c = cross3(sub3(p0, center), sub3(p1, center));
        area_vec = add3(area_vec, [0.5 * c[0], 0.5 * c[1], 0.5 * c[2]]);
    }
    (area_vec, center)
}

fn canonical_face_key(verts: &[u32]) -> SortedFaceKey {
    let mut key: SortedFaceKey = SmallVec::from_slice(verts);
    key.sort_unstable();
    key
}

/// Convert a [`VolumeMesh`] (`Tet4`, `Hex8`, `Wedge6`/`Prism6`, `Pyramid5`, or any conforming mix)
/// into a verified OpenFOAM [`PolyMesh`] via the 5-step deterministic algorithm.
pub fn build_polymesh(mesh: &VolumeMesh) -> Result<PolyMesh, SolverError> {
    build_polymesh_with_patch_types(mesh, &BTreeMap::new())
}

/// Convert a [`VolumeMesh`] into a verified [`PolyMesh`] with explicit per-patch OpenFOAM types
/// (`"wall"`, `"patch"`, `"empty"`, `"symmetryPlane"`, `"mappedWall"`, etc.).
pub fn build_polymesh_with_patch_types(
    mesh: &VolumeMesh,
    patch_types: &BTreeMap<String, String>,
) -> Result<PolyMesh, SolverError> {
    if mesh.nodes.is_empty() || mesh.elements.is_empty() {
        return Err(SolverError::MeshConversion {
            entity: "VolumeMesh".to_string(),
            details: "cannot export empty mesh to OpenFOAM polyMesh".to_string(),
        });
    }

    // Step 1: 0-based vertex coordinates in SI metres.
    let mut points: Vec<[f64; 3]> = Vec::with_capacity(mesh.nodes.len());
    let mut orig_to_zero_node: BTreeMap<u32, u32> = BTreeMap::new();
    for (&orig_id, &xyz) in &mesh.nodes {
        if !xyz.iter().all(|c| c.is_finite()) {
            return Err(SolverError::MeshConversion {
                entity: format!("node {orig_id}"),
                details: format!("non-finite coordinates {xyz:?}"),
            });
        }
        let idx = u32::try_from(points.len()).map_err(|_| SolverError::MeshConversion {
            entity: format!("node {orig_id}"),
            details: "point count overflowed u32".to_string(),
        })?;
        points.push(xyz);
        orig_to_zero_node.insert(orig_id, idx);
    }

    // Map tagged boundary faces from (orig_elem_id, local_face) -> (patch_name, brep_tag, patch_type).
    let mut elem_face_tags: BTreeMap<(u32, u8), (String, String, Option<String>)> = BTreeMap::new();
    for bf in &mesh.boundary_faces {
        elem_face_tags.insert(
            (bf.element_id, bf.local_face),
            (bf.patch_name.clone(), bf.brep_tag.clone(), bf.patch_type.clone()),
        );
    }

    // Step 2 & Step 3: Face canonicalization + Right-Hand Rule owner/neighbour orientation.
    let mut cell_centers: Vec<[f64; 3]> = Vec::with_capacity(mesh.elements.len());
    let mut face_map: BTreeMap<SortedFaceKey, FaceRecord> = BTreeMap::new();

    for (&orig_eid, elem) in &mesh.elements {
        let cell_id = u32::try_from(cell_centers.len()).map_err(|_| SolverError::MeshConversion {
            entity: format!("element {orig_eid}"),
            details: "cell count overflowed u32".to_string(),
        })?;

        let corner_count = match elem.kind {
            ElementKind::Tet4 | ElementKind::Tet10 => 4,
            ElementKind::Pyramid5 => 5,
            ElementKind::Wedge6 => 6,
            ElementKind::Hex8 | ElementKind::Hex20 => 8,
            other => {
                return Err(SolverError::MeshConversion {
                    entity: format!("element {orig_eid}"),
                    details: format!("unsupported 3D cell kind '{}' for OpenFOAM polyMesh", other.name()),
                });
            }
        };

        if elem.nodes.len() < corner_count {
            return Err(SolverError::MeshConversion {
                entity: format!("element {orig_eid}"),
                details: format!("expected at least {corner_count} corner nodes, got {}", elem.nodes.len()),
            });
        }

        // Compute cell centroid from corner vertices.
        let mut cell_center = [0.0; 3];
        let mut cell_corners: SmallVec<[u32; 8]> = SmallVec::with_capacity(corner_count);
        for &orig_nid in elem.nodes.iter().take(corner_count) {
            let z = *orig_to_zero_node.get(&orig_nid).ok_or_else(|| SolverError::MeshConversion {
                entity: format!("element {orig_eid}"),
                details: format!("references missing node {orig_nid}"),
            })?;
            cell_corners.push(z);
            cell_center = add3(cell_center, points[z as usize]);
        }
        let inv_c = 1.0 / (corner_count as f64);
        cell_center = [cell_center[0] * inv_c, cell_center[1] * inv_c, cell_center[2] * inv_c];
        cell_centers.push(cell_center);

        // Emit local faces for this cell with guaranteed outward-pointing vertex winding.
        let local_faces = elem.kind.faces();
        for (f_idx, local) in local_faces.iter().enumerate() {
            let f_corners = match elem.kind {
                ElementKind::Tet4 | ElementKind::Tet10 => 3,
                ElementKind::Hex8 | ElementKind::Hex20 => 4,
                ElementKind::Wedge6 => if f_idx < 2 { 3 } else { 4 },
                ElementKind::Pyramid5 => if f_idx == 0 { 4 } else { 3 },
                _ => local.len(),
            };
            let mut verts: SmallVec<[u32; 4]> = SmallVec::with_capacity(f_corners);
            for &pos in local.iter().take(f_corners) {
                let z = *cell_corners.get(pos).ok_or_else(|| SolverError::MeshConversion {
                    entity: format!("element {orig_eid}"),
                    details: format!("local face corner index {pos} out of bounds"),
                })?;
                verts.push(z);
            }

            // Guarantee outward right-hand winding relative to cell centroid.
            let (area_vec, face_center) = face_area_vector_and_center(&points, &verts);
            if dot3(area_vec, sub3(face_center, cell_center)) < 0.0 {
                verts.reverse();
            }

            let key = canonical_face_key(&verts);
            let local_face_num = u8::try_from(f_idx + 1).unwrap_or(0);
            let tag_info = elem_face_tags.get(&(orig_eid, local_face_num));

            if let Some(existing) = face_map.get_mut(&key) {
                if existing.neighbour.is_some() {
                    return Err(SolverError::MeshConversion {
                        entity: format!("element {orig_eid}"),
                        details: format!("non-manifold face {key:?} shared by more than 2 cells"),
                    });
                }
                let c1 = existing.owner;
                let c2 = cell_id;
                let new_owner = c1.min(c2);
                let new_neighbour = c1.max(c2);
                if new_owner != c1 {
                    existing.vertices.reverse();
                }
                existing.owner = new_owner;
                existing.neighbour = Some(new_neighbour);

                // Step 3 Right-Hand Rule Check: normal MUST point from owner into neighbour.
                let (nvec, _) = face_area_vector_and_center(&points, &existing.vertices);
                let d_on = sub3(cell_centers[new_neighbour as usize], cell_centers[new_owner as usize]);
                if dot3(nvec, d_on) < 0.0 {
                    existing.vertices.reverse();
                }
            } else {
                face_map.insert(
                    key,
                    FaceRecord {
                        vertices: verts,
                        owner: cell_id,
                        neighbour: None,
                        patch_name: tag_info.map(|t| t.0.clone()),
                        brep_tag: tag_info.map(|t| t.1.clone()),
                        patch_type: tag_info.and_then(|t| t.2.clone()),
                    },
                );
            }
        }
    }

    // Partition into internal faces and boundary faces.
    let mut internal: Vec<FaceRecord> = Vec::new();
    let mut boundary_by_patch: BTreeMap<String, Vec<FaceRecord>> = BTreeMap::new();

    for rec in face_map.into_values() {
        if rec.neighbour.is_some() {
            internal.push(rec);
        } else {
            let patch = rec
                .patch_name
                .clone()
                .unwrap_or_else(|| "defaultFaces".to_string());
            boundary_by_patch.entry(patch).or_default().push(rec);
        }
    }

    // Step 4: Strict upper-triangular lexicographical sort of internal faces by (owner, neighbour).
    internal.sort_by_key(|f| (f.owner, f.neighbour.unwrap_or(u32::MAX)));

    let n_internal_faces = internal.len();
    let total_faces = n_internal_faces + boundary_by_patch.values().map(Vec::len).sum::<usize>();
    let mut faces: Vec<SmallVec<[u32; 4]>> = Vec::with_capacity(total_faces);
    let mut owner: Vec<u32> = Vec::with_capacity(total_faces);
    let mut neighbour: Vec<u32> = Vec::with_capacity(n_internal_faces);

    for rec in internal {
        let nb = rec.neighbour.ok_or_else(|| SolverError::MeshConversion {
            entity: "internal_face".to_string(),
            details: "internal face missing neighbour cell".to_string(),
        })?;
        faces.push(rec.vertices);
        owner.push(rec.owner);
        neighbour.push(nb);
    }

    // Step 5: Append boundary faces grouped contiguously by persistent SolidCraft B-rep tag / patch.
    let mut boundary: Vec<PolyBoundaryPatch> = Vec::with_capacity(boundary_by_patch.len());
    for (patch_name, mut recs) in boundary_by_patch {
        // Deterministic ordering inside each patch by owner cell index.
        recs.sort_by_key(|r| (r.owner, canonical_face_key(&r.vertices)));
        let start_face = faces.len();
        let n_faces = recs.len();
        let brep_tag = recs
            .first()
            .and_then(|r| r.brep_tag.clone())
            .unwrap_or_else(|| patch_name.clone());
        let patch_type = patch_types
            .get(&patch_name)
            .cloned()
            .or_else(|| recs.first().and_then(|r| r.patch_type.clone()))
            .unwrap_or_else(|| "wall".to_string());

        for rec in recs {
            faces.push(rec.vertices);
            owner.push(rec.owner);
        }

        boundary.push(PolyBoundaryPatch {
            name: patch_name,
            brep_tag,
            patch_type,
            start_face,
            n_faces,
            extra_entries: Vec::new(),
        });
    }

    let poly = PolyMesh {
        points,
        n_cells: cell_centers.len(),
        cell_centers,
        faces,
        owner,
        neighbour,
        boundary,
        n_internal_faces,
    };

    verify_upper_triangular_and_winding(&poly)?;
    Ok(poly)
}

/// Debugging Playbook invariant verification pass executed before writing `constant/polyMesh`:
/// verifies strict upper-triangular `(owner, neighbour)` ordering, outward right-hand face winding,
/// contiguous boundary patch ranges, and strictly positive cell volumes.
pub fn verify_upper_triangular_and_winding(mesh: &PolyMesh) -> Result<(), SolverError> {
    if mesh.faces.len() != mesh.owner.len() {
        return Err(SolverError::MeshConversion {
            entity: "polyMesh".to_string(),
            details: format!(
                "face count ({}) != owner count ({})",
                mesh.faces.len(),
                mesh.owner.len()
            ),
        });
    }
    if mesh.neighbour.len() != mesh.n_internal_faces {
        return Err(SolverError::MeshConversion {
            entity: "polyMesh".to_string(),
            details: format!(
                "neighbour count ({}) != n_internal_faces ({})",
                mesh.neighbour.len(),
                mesh.n_internal_faces
            ),
        });
    }

    let n_cells = u32::try_from(mesh.n_cells).unwrap_or(u32::MAX);
    let mut cell_vol6 = vec![0.0_f64; mesh.n_cells];

    // Verify internal faces: owner < neighbour, strict lexicographical ascending order, positive normal dot.
    let mut prev: Option<(u32, u32)> = None;
    for f in 0..mesh.n_internal_faces {
        let own = mesh.owner[f];
        let nb = mesh.neighbour[f];
        if own >= n_cells || nb >= n_cells {
            return Err(SolverError::MeshConversion {
                entity: format!("face {f}"),
                details: format!("face {f} cell index out of bounds (owner={own}, neighbour={nb}, nCells={n_cells})"),
            });
        }
        if own >= nb {
            return Err(SolverError::MeshConversion {
                entity: format!("face {f}"),
                details: format!("upper-triangular violation: face {f} owner {own} >= neighbour {nb}"),
            });
        }
        if let Some((po, pn)) = prev
            && (own, nb) <= (po, pn)
        {
            return Err(SolverError::MeshConversion {
                entity: format!("face {f}"),
                details: format!(
                    "upper-triangular sort violation at face {f}: ({own}, {nb}) is not strictly greater than previous ({po}, {pn})"
                ),
            });
        }
        prev = Some((own, nb));

        let (area_vec, face_center) = face_area_vector_and_center(&mesh.points, &mesh.faces[f]);
        let d_on = sub3(mesh.cell_centers[nb as usize], mesh.cell_centers[own as usize]);
        let proj = dot3(area_vec, d_on);
        if !(proj > 0.0) {
            return Err(SolverError::MeshConversion {
                entity: format!("face {f}"),
                details: format!(
                    "right-hand winding violation on internal face {f} (owner={own}, neighbour={nb}): dot(Sf, Cn-Co) = {proj:.6e} <= 0"
                ),
            });
        }

        // Accumulate signed cell volumes (divergence theorem: 3*V = sum(Sf · (xf - xc)))
        cell_vol6[own as usize] += dot3(area_vec, sub3(face_center, mesh.cell_centers[own as usize]));
        cell_vol6[nb as usize] -= dot3(area_vec, sub3(face_center, mesh.cell_centers[nb as usize]));
    }

    // Verify boundary faces: contiguous coverage, outward normal pointing away from owner cell.
    let mut expected_start = mesh.n_internal_faces;
    for patch in &mesh.boundary {
        if patch.start_face != expected_start {
            return Err(SolverError::MeshConversion {
                entity: patch.name.clone(),
                details: format!(
                    "boundary patch '{}' startFace {} does not match expected {}",
                    patch.name, patch.start_face, expected_start
                ),
            });
        }
        for f in patch.start_face..(patch.start_face + patch.n_faces) {
            let own = mesh.owner[f];
            if own >= n_cells {
                return Err(SolverError::MeshConversion {
                    entity: patch.name.clone(),
                    details: format!("boundary face {f} owner {own} >= nCells {n_cells}"),
                });
            }
            let (area_vec, face_center) = face_area_vector_and_center(&mesh.points, &mesh.faces[f]);
            let d_out = sub3(face_center, mesh.cell_centers[own as usize]);
            let proj = dot3(area_vec, d_out);
            if !(proj > 0.0) {
                return Err(SolverError::MeshConversion {
                    entity: patch.name.clone(),
                    details: format!(
                        "reversed boundary normal on patch '{}' face {f} (owner={own}): dot(Sf, xf-xc) = {proj:.6e} <= 0",
                        patch.name
                    ),
                });
            }
            cell_vol6[own as usize] += proj;
        }
        expected_start += patch.n_faces;
    }

    if expected_start != mesh.faces.len() {
        return Err(SolverError::MeshConversion {
            entity: "polyMesh/boundary".to_string(),
            details: format!(
                "boundary patches cover {} faces, expected {}",
                expected_start,
                mesh.faces.len()
            ),
        });
    }

    for (c, &v3) in cell_vol6.iter().enumerate() {
        if !(v3 > 0.0 && v3.is_finite()) {
            return Err(SolverError::MeshConversion {
                entity: format!("cell {c}"),
                details: format!("non-positive or degenerate cell volume on cell {c} (3*V = {v3:.6e})"),
            });
        }
    }

    Ok(())
}

/// Write `points`, `faces`, `owner`, `neighbour`, and `boundary` directly into `polymesh_dir`
/// (e.g. `<case_dir>/constant/polyMesh` or `<case_dir>/constant/<region>/polyMesh`).
pub fn write_polymesh(mesh: &PolyMesh, polymesh_dir: &Path) -> Result<(), SolverError> {
    verify_upper_triangular_and_winding(mesh)?;

    std::fs::create_dir_all(polymesh_dir)
        .map_err(|e| SolverError::io(polymesh_dir.display().to_string(), e))?;

    let note = format!(
        "nPoints:{} nCells:{} nFaces:{} nInternalFaces:{}",
        mesh.points.len(),
        mesh.n_cells,
        mesh.faces.len(),
        mesh.n_internal_faces
    );

    // 1. points
    {
        let doc = FoamDocument::new("vectorField", "\"constant/polyMesh\"", "points", Vec::new());
        let mut s = doc.render_header();
        let _ = writeln!(s, "{}\n(", mesh.points.len());
        for p in &mesh.points {
            let _ = writeln!(s, "({:.15e} {:.15e} {:.15e})", p[0], p[1], p[2]);
        }
        s.push_str(")\n\n// ************************************************************************* //\n");
        let path = polymesh_dir.join("points");
        std::fs::write(&path, s).map_err(|e| SolverError::io(path.display().to_string(), e))?;
    }

    // 2. faces
    {
        let doc = FoamDocument::new("faceList", "\"constant/polyMesh\"", "faces", Vec::new());
        let mut s = doc.render_header();
        let _ = writeln!(s, "{}\n(", mesh.faces.len());
        for face in &mesh.faces {
            let _ = write!(s, "{}(", face.len());
            for (i, &v) in face.iter().enumerate() {
                if i > 0 {
                    s.push(' ');
                }
                let _ = write!(s, "{v}");
            }
            s.push_str(")\n");
        }
        s.push_str(")\n\n// ************************************************************************* //\n");
        let path = polymesh_dir.join("faces");
        std::fs::write(&path, s).map_err(|e| SolverError::io(path.display().to_string(), e))?;
    }

    // 3. owner
    {
        let doc = FoamDocument::new("labelList", "\"constant/polyMesh\"", "owner", Vec::new()).with_note(&note);
        let mut s = doc.render_header();
        let _ = writeln!(s, "{}\n(", mesh.owner.len());
        for &o in &mesh.owner {
            let _ = writeln!(s, "{o}");
        }
        s.push_str(")\n\n// ************************************************************************* //\n");
        let path = polymesh_dir.join("owner");
        std::fs::write(&path, s).map_err(|e| SolverError::io(path.display().to_string(), e))?;
    }

    // 4. neighbour
    {
        let doc = FoamDocument::new("labelList", "\"constant/polyMesh\"", "neighbour", Vec::new()).with_note(&note);
        let mut s = doc.render_header();
        let _ = writeln!(s, "{}\n(", mesh.neighbour.len());
        for &nb in &mesh.neighbour {
            let _ = writeln!(s, "{nb}");
        }
        s.push_str(")\n\n// ************************************************************************* //\n");
        let path = polymesh_dir.join("neighbour");
        std::fs::write(&path, s).map_err(|e| SolverError::io(path.display().to_string(), e))?;
    }

    // 5. boundary
    {
        let doc = FoamDocument::new("polyBoundaryMesh", "\"constant/polyMesh\"", "boundary", Vec::new());
        let mut s = doc.render_header();
        let _ = writeln!(s, "{}\n(", mesh.boundary.len());
        for patch in &mesh.boundary {
            let _ = writeln!(
                s,
                "    // Patch: {} (BRep Tag {}, {} faces)",
                patch.name, patch.brep_tag, patch.n_faces
            );
            let _ = writeln!(s, "    {}", patch.name);
            s.push_str("    {\n");
            let _ = writeln!(s, "        type            {};", patch.patch_type);
            let _ = writeln!(s, "        nFaces          {};", patch.n_faces);
            let _ = writeln!(s, "        startFace       {};", patch.start_face);
            for (k, v) in &patch.extra_entries {
                let _ = writeln!(s, "        {k:<15} {v};");
            }
            s.push_str("    }\n");
        }
        s.push_str(")\n\n// ************************************************************************* //\n");
        let path = polymesh_dir.join("boundary");
        std::fs::write(&path, s).map_err(|e| SolverError::io(path.display().to_string(), e))?;
    }

    Ok(())
}
