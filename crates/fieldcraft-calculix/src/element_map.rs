//! Quadratic mesh promotion (`Tet4 -> C3D10`), solid element mapping (`C3D8I`, `C3D20R`),
//! Jacobian verification with curved-fillet blend-back, and `*SURFACE` face key resolution.

use std::collections::{BTreeMap, BTreeSet};

use fieldcraft_model::ElementKind;
use fieldcraft_solver_api::{BrepProjection, SolverError, TaggedBoundaryFace, VolumeMesh};

/// Canonical local edge definitions for a 4-node tetrahedron matching Abaqus/CalculiX `C3D10`:
/// `[N1, N2, N3, N4, N12, N23, N13, N14, N24, N34]`.
pub const C3D10_EDGES: [(usize, usize); 6] = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)];

/// Local corner face definitions matching Abaqus/CalculiX `S1..S4` for `C3D4` / `C3D10`.
pub const TET_FACE_CORNERS: [[usize; 3]; 4] = [
    [0, 1, 2], // S1
    [0, 3, 1], // S2
    [1, 3, 2], // S3
    [2, 3, 0], // S4
];

/// Local corner face definitions matching Abaqus/CalculiX `S1..S6` for `C3D8` / `C3D20`.
pub const HEX_FACE_CORNERS: [[usize; 4]; 6] = [
    [0, 1, 2, 3], // S1
    [4, 7, 6, 5], // S2
    [0, 4, 5, 1], // S3
    [1, 5, 6, 2], // S4
    [2, 6, 7, 3], // S5
    [3, 7, 4, 0], // S6
];

/// Minimum acceptable scaled Jacobian before triggering curved mid-side node blend-back.
pub const JACOBIAN_TRIGGER_MIN: f64 = 0.1;

/// Target scaled Jacobian after blending curved mid-side nodes back toward straight midpoints.
pub const JACOBIAN_TARGET_MIN: f64 = 0.2;

/// Abaqus/CalculiX 3D continuum element types produced by [`promote_and_map_mesh`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CalculixElementType {
    C3D4,
    C3D10,
    C3D6,
    C3D8I,
    C3D20R,
}

impl CalculixElementType {
    pub fn keyword(self) -> &'static str {
        match self {
            Self::C3D4 => "C3D4",
            Self::C3D10 => "C3D10",
            Self::C3D6 => "C3D6",
            Self::C3D8I => "C3D8I",
            Self::C3D20R => "C3D20R",
        }
    }
}

/// One mapped CalculiX element with 1-based contiguous element and node IDs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CalculixElement {
    pub id: u32,
    pub orig_id: u32,
    pub elem_type: CalculixElementType,
    pub nodes: Vec<u32>,
}

/// One `*SURFACE` face entry `(element_id, "S1".."S6")`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SurfaceFaceKey {
    pub element_id: u32,
    pub face_key: &'static str,
}

/// A named `*SURFACE` grouping with its original human-readable SolidCraft B-rep tag.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CalculixSurface {
    pub name: String,
    pub brep_tag: String,
    pub faces: Vec<SurfaceFaceKey>,
}

/// Complete promoted and deterministically re-indexed CalculiX mesh ready for `.inp` export.
#[derive(Debug, Clone)]
pub struct CalculixMesh {
    /// 1-based contiguous node coordinates (`nodes[id - 1]` is node `id`).
    pub nodes: Vec<[f64; 3]>,
    /// 1-based contiguous elements.
    pub elements: Vec<CalculixElement>,
    /// Original model node ID -> 1-based CalculiX node ID.
    pub orig_to_ccx_node: BTreeMap<u32, u32>,
    /// Original model element ID -> 1-based CalculiX element ID.
    pub orig_to_ccx_elem: BTreeMap<u32, u32>,
    /// Named node sets (1-based CalculiX node IDs, including promoted mid-side nodes on set edges).
    pub node_sets: BTreeMap<String, Vec<u32>>,
    /// Named element sets (1-based CalculiX element IDs).
    pub element_sets: BTreeMap<String, Vec<u32>>,
    /// Named `*SURFACE` definitions mapped to `(element_id, S1..S6)`.
    pub surfaces: Vec<CalculixSurface>,
    /// Count of curved mid-side nodes that had to be blended back to satisfy `J_min >= 0.2`.
    pub blended_midnodes: usize,
}

/// Options governing element mapping and quadratic promotion.
#[derive(Debug, Clone, Copy)]
pub struct MappingOptions {
    /// Automatically promote linear `Tet4` meshes to quadratic `C3D10` (default `true`).
    pub promote_tet4: bool,
}

impl Default for MappingOptions {
    fn default() -> Self {
        Self { promote_tet4: true }
    }
}

#[derive(Debug, Clone)]
struct MidNodeRecord {
    ccx_id: u32,
    straight: [f64; 3],
    projected: [f64; 3],
    blend_alpha: f64,
    was_curved: bool,
}

fn canonical_edge(a: u32, b: u32) -> (u32, u32) {
    if a <= b { (a, b) } else { (b, a) }
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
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

fn midpoint3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        0.5 * (a[0] + b[0]),
        0.5 * (a[1] + b[1]),
        0.5 * (a[2] + b[2]),
    ]
}

fn lerp3(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [
        a[0] + t * (b[0] - a[0]),
        a[1] + t * (b[1] - a[1]),
        a[2] + t * (b[2] - a[2]),
    ]
}

fn dist_sq3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = sub3(a, b);
    dot3(d, d)
}

/// Signed volume determinant `det([p1-p0, p2-p0, p3-p0])` of a linear tetrahedron.
pub fn tet4_det_jacobian(p: &[[f64; 3]; 4]) -> f64 {
    let e1 = sub3(p[1], p[0]);
    let e2 = sub3(p[2], p[0]);
    let e3 = sub3(p[3], p[0]);
    dot3(cross3(e1, e2), e3)
}

/// Evaluate the Jacobian determinant `det(dx/d(r,s,t))` of a CalculiX `C3D10` element at barycentric
/// coordinates `(r, s, t)` where `u = 1 - r - s - t` corresponds to `N1`, `r -> N2`, `s -> N3`, `t -> N4`.
///
/// Shape functions for CalculiX C3D10 (`[N1, N2, N3, N4, N12, N23, N13, N14, N24, N34]`):
/// - `N_0 = u (2u - 1)`, `N_1 = r (2r - 1)`, `N_2 = s (2s - 1)`, `N_3 = t (2t - 1)`
/// - `N_4 = 4 u r` (1-2), `N_5 = 4 r s` (2-3), `N_6 = 4 s u` (3-1)
/// - `N_7 = 4 u t` (1-4), `N_8 = 4 r t` (2-4), `N_9 = 4 s t` (3-4)
pub fn c3d10_det_jacobian_at(coords: &[[f64; 3]; 10], r: f64, s: f64, t: f64) -> f64 {
    let u = 1.0 - r - s - t;

    let dndr: [f64; 10] = [
        1.0 - 4.0 * u,
        4.0 * r - 1.0,
        0.0,
        0.0,
        4.0 * (u - r),
        4.0 * s,
        -4.0 * s,
        -4.0 * t,
        4.0 * t,
        0.0,
    ];
    let dnds: [f64; 10] = [
        1.0 - 4.0 * u,
        0.0,
        4.0 * s - 1.0,
        0.0,
        -4.0 * r,
        4.0 * r,
        4.0 * (u - s),
        -4.0 * t,
        0.0,
        4.0 * t,
    ];
    let dndt: [f64; 10] = [
        1.0 - 4.0 * u,
        0.0,
        0.0,
        4.0 * t - 1.0,
        -4.0 * r,
        0.0,
        -4.0 * s,
        4.0 * (u - t),
        4.0 * r,
        4.0 * s,
    ];

    let mut dxdr = [0.0; 3];
    let mut dxds = [0.0; 3];
    let mut dxdt = [0.0; 3];
    for k in 0..10 {
        for axis in 0..3 {
            dxdr[axis] += dndr[k] * coords[k][axis];
            dxds[axis] += dnds[k] * coords[k][axis];
            dxdt[axis] += dndt[k] * coords[k][axis];
        }
    }
    dot3(cross3(dxdr, dxds), dxdt)
}

/// Minimum scaled Jacobian `min(det J(r,s,t) / det J_linear)` of a `C3D10` element evaluated at
/// all 4 corners, all 6 edge midpoints, the centroid, and the 4 CalculiX Gauss integration points.
pub fn c3d10_min_scaled_jacobian(coords: &[[f64; 3]; 10]) -> f64 {
    let linear_det = tet4_det_jacobian(&[coords[0], coords[1], coords[2], coords[3]]);
    if !(linear_det > 0.0 && linear_det.is_finite()) {
        return -1.0;
    }

    // 4-point tetrahedral Gauss rule (CalculiX C3D10 integration points)
    let a = 0.585_410_196_624_968_5_f64;
    let b = 0.138_196_601_125_010_5_f64;

    let sample_points: [(f64, f64, f64); 15] = [
        // 4 corners
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        // 6 edge midpoints
        (0.5, 0.0, 0.0),
        (0.5, 0.5, 0.0),
        (0.0, 0.5, 0.0),
        (0.0, 0.0, 0.5),
        (0.5, 0.0, 0.5),
        (0.0, 0.5, 0.5),
        // centroid
        (0.25, 0.25, 0.25),
        // 4 Gauss points
        (b, b, b),
        (a, b, b),
        (b, a, b),
        (b, b, a),
    ];

    let mut j_min = f64::INFINITY;
    for (r, s, t) in sample_points {
        let det = c3d10_det_jacobian_at(coords, r, s, t);
        let scaled = det / linear_det;
        if !scaled.is_finite() {
            return -1.0;
        }
        if scaled < j_min {
            j_min = scaled;
        }
    }
    j_min
}

/// Convert a 1-based local face index of a solid element into its Abaqus/CalculiX face key (`S1`–`S6`).
pub fn surface_face_key(elem_type: CalculixElementType, local_face: u8) -> Result<&'static str, SolverError> {
    match elem_type {
        CalculixElementType::C3D4 | CalculixElementType::C3D10 => match local_face {
            1 => Ok("S1"),
            2 => Ok("S2"),
            3 => Ok("S3"),
            4 => Ok("S4"),
            _ => Err(SolverError::MeshConversion {
                entity: format!("{:?}", elem_type),
                details: format!("invalid tetrahedral local face index {local_face} (expected 1..=4)"),
            }),
        },
        CalculixElementType::C3D8I | CalculixElementType::C3D20R => match local_face {
            1 => Ok("S1"),
            2 => Ok("S2"),
            3 => Ok("S3"),
            4 => Ok("S4"),
            5 => Ok("S5"),
            6 => Ok("S6"),
            _ => Err(SolverError::MeshConversion {
                entity: format!("{:?}", elem_type),
                details: format!("invalid hexahedral local face index {local_face} (expected 1..=6)"),
            }),
        },
        CalculixElementType::C3D6 => match local_face {
            1 => Ok("S1"),
            2 => Ok("S2"),
            3 => Ok("S3"),
            4 => Ok("S4"),
            5 => Ok("S5"),
            _ => Err(SolverError::MeshConversion {
                entity: format!("{:?}", elem_type),
                details: format!("invalid wedge local face index {local_face} (expected 1..=5)"),
            }),
        },
    }
}

/// Find the Abaqus/CalculiX local face key (`S1`–`S6`) of `elem` whose corner vertices match `face_corners`.
pub fn match_local_face_key(
    elem_type: CalculixElementType,
    elem_nodes: &[u32],
    face_corners: &[u32],
) -> Option<&'static str> {
    let mut query: Vec<u32> = face_corners.to_vec();
    query.sort_unstable();
    match elem_type {
        CalculixElementType::C3D4 | CalculixElementType::C3D10 => {
            if query.len() != 3 || elem_nodes.len() < 4 {
                return None;
            }
            const KEYS: [&str; 4] = ["S1", "S2", "S3", "S4"];
            for (idx, corners) in TET_FACE_CORNERS.iter().enumerate() {
                let mut f = [
                    elem_nodes[corners[0]],
                    elem_nodes[corners[1]],
                    elem_nodes[corners[2]],
                ];
                f.sort_unstable();
                if f.as_slice() == query.as_slice() {
                    return Some(KEYS[idx]);
                }
            }
            None
        }
        CalculixElementType::C3D8I | CalculixElementType::C3D20R => {
            if query.len() != 4 || elem_nodes.len() < 8 {
                return None;
            }
            const KEYS: [&str; 6] = ["S1", "S2", "S3", "S4", "S5", "S6"];
            for (idx, corners) in HEX_FACE_CORNERS.iter().enumerate() {
                let mut f = [
                    elem_nodes[corners[0]],
                    elem_nodes[corners[1]],
                    elem_nodes[corners[2]],
                    elem_nodes[corners[3]],
                ];
                f.sort_unstable();
                if f.as_slice() == query.as_slice() {
                    return Some(KEYS[idx]);
                }
            }
            None
        }
        CalculixElementType::C3D6 => {
            if elem_nodes.len() < 6 {
                return None;
            }
            const TRI: [[usize; 3]; 2] = [[0, 2, 1], [3, 4, 5]];
            const QUAD: [[usize; 4]; 3] = [[0, 1, 4, 3], [1, 2, 5, 4], [2, 0, 3, 5]];
            if query.len() == 3 {
                for (i, c) in TRI.iter().enumerate() {
                    let mut f = [elem_nodes[c[0]], elem_nodes[c[1]], elem_nodes[c[2]]];
                    f.sort_unstable();
                    if f.as_slice() == query.as_slice() {
                        return Some(if i == 0 { "S1" } else { "S2" });
                    }
                }
            } else if query.len() == 4 {
                const QKEYS: [&str; 3] = ["S3", "S4", "S5"];
                for (i, c) in QUAD.iter().enumerate() {
                    let mut f = [elem_nodes[c[0]], elem_nodes[c[1]], elem_nodes[c[2]], elem_nodes[c[3]]];
                    f.sort_unstable();
                    if f.as_slice() == query.as_slice() {
                        return Some(QKEYS[i]);
                    }
                }
            }
            None
        }
    }
}

/// Promote `Tet4 -> C3D10` (with optional B-rep curve/surface projection and Jacobian blend-back),
/// map `Hex8 -> C3D8I` / `Hex20 -> C3D20R`, renumber contiguously from 1, and resolve `*SURFACE` face keys.
pub fn promote_and_map_mesh(
    mesh: &VolumeMesh,
    projection: Option<&dyn BrepProjection>,
    options: MappingOptions,
) -> Result<CalculixMesh, SolverError> {
    if mesh.nodes.is_empty() || mesh.elements.is_empty() {
        return Err(SolverError::MeshConversion {
            entity: "VolumeMesh".to_string(),
            details: "mesh contains no nodes or no volume elements".to_string(),
        });
    }

    // 1. Re-index existing corner nodes to contiguous 1-based IDs in deterministic BTree order.
    let mut nodes: Vec<[f64; 3]> = Vec::with_capacity(mesh.nodes.len());
    let mut orig_to_ccx_node: BTreeMap<u32, u32> = BTreeMap::new();
    for (&orig_id, &xyz) in &mesh.nodes {
        if !xyz.iter().all(|v| v.is_finite()) {
            return Err(SolverError::MeshConversion {
                entity: format!("node {orig_id}"),
                details: format!("non-finite coordinates {xyz:?}"),
            });
        }
        let ccx_id = u32::try_from(nodes.len() + 1).map_err(|_| SolverError::MeshConversion {
            entity: format!("node {orig_id}"),
            details: "node count overflowed u32".to_string(),
        })?;
        nodes.push(xyz);
        orig_to_ccx_node.insert(orig_id, ccx_id);
    }

    // 2. Map every boundary edge (canonical CCX node pair) to ALL tagged B-rep faces incident
    //    on that edge (seam edges between a planar cap and a curved cylinder must query both!).
    let mut boundary_edge_tags: BTreeMap<(u32, u32), Vec<String>> = BTreeMap::new();
    for bf in &mesh.boundary_faces {
        if let Some(elem) = mesh.elements.get(&bf.element_id) {
            let faces = elem.kind.faces();
            if let Some(face_local) = usize::from(bf.local_face)
                .checked_sub(1)
                .and_then(|i| faces.get(i))
            {
                let corner_count = match elem.kind {
                    ElementKind::Tet4 | ElementKind::Tet10 => 3,
                    ElementKind::Hex8 | ElementKind::Hex20 => 4,
                    ElementKind::Wedge6 => if bf.local_face <= 2 { 3 } else { 4 },
                    _ => face_local.len(),
                };
                let n = corner_count.min(face_local.len());
                for i in 0..n {
                    let a_orig = elem.nodes.get(face_local[i]).copied();
                    let b_orig = elem.nodes.get(face_local[(i + 1) % n]).copied();
                    if let (Some(ao), Some(bo)) = (a_orig, b_orig)
                        && let (Some(&ac), Some(&bc)) = (orig_to_ccx_node.get(&ao), orig_to_ccx_node.get(&bo))
                    {
                        let tags = boundary_edge_tags.entry(canonical_edge(ac, bc)).or_default();
                        if !tags.contains(&bf.brep_tag) {
                            tags.push(bf.brep_tag.clone());
                        }
                    }
                }
            }
        }
    }

    // 3. Map elements and generate mid-side nodes for promoted Tet4 -> C3D10 elements.
    let mut mid_nodes: BTreeMap<(u32, u32), MidNodeRecord> = BTreeMap::new();
    let mut elements: Vec<CalculixElement> = Vec::with_capacity(mesh.elements.len());
    let mut orig_to_ccx_elem: BTreeMap<u32, u32> = BTreeMap::new();
    let mut promoted_tet_indices: Vec<usize> = Vec::new();
    // Track if a Tet4 had corners 1 and 2 swapped to restore positive signed volume.
    let mut swapped_tets: BTreeSet<u32> = BTreeSet::new();

    for (&orig_eid, elem) in &mesh.elements {
        let ccx_eid = u32::try_from(elements.len() + 1).map_err(|_| SolverError::MeshConversion {
            entity: format!("element {orig_eid}"),
            details: "element count overflowed u32".to_string(),
        })?;
        let mapped_nodes: Vec<u32> = elem
            .nodes
            .iter()
            .map(|&nid| {
                orig_to_ccx_node.get(&nid).copied().ok_or_else(|| SolverError::MeshConversion {
                    entity: format!("element {orig_eid}"),
                    details: format!("references missing node {nid}"),
                })
            })
            .collect::<Result<Vec<u32>, _>>()?;

        match elem.kind {
            ElementKind::Tet4 => {
                if mapped_nodes.len() != 4 {
                    return Err(SolverError::MeshConversion {
                        entity: format!("element {orig_eid}"),
                        details: format!("Tet4 expected 4 nodes, found {}", mapped_nodes.len()),
                    });
                }
                let mut corners = [mapped_nodes[0], mapped_nodes[1], mapped_nodes[2], mapped_nodes[3]];
                let corner_coords = [
                    nodes[(corners[0] - 1) as usize],
                    nodes[(corners[1] - 1) as usize],
                    nodes[(corners[2] - 1) as usize],
                    nodes[(corners[3] - 1) as usize],
                ];
                let det = tet4_det_jacobian(&corner_coords);
                if det < 0.0 {
                    corners.swap(1, 2);
                    swapped_tets.insert(orig_eid);
                } else if !(det > 0.0) {
                    return Err(SolverError::MeshConversion {
                        entity: format!("element {orig_eid}"),
                        details: format!("degenerate zero-volume Tet4 (det J = {det})"),
                    });
                }

                if options.promote_tet4 {
                    let mut c3d10_nodes = Vec::with_capacity(10);
                    c3d10_nodes.extend_from_slice(&corners);
                    for &(i, j) in &C3D10_EDGES {
                        let key = canonical_edge(corners[i], corners[j]);
                        let mid_id = if let Some(rec) = mid_nodes.get(&key) {
                            rec.ccx_id
                        } else {
                            let pa = nodes[(key.0 - 1) as usize];
                            let pb = nodes[(key.1 - 1) as usize];
                            let straight = midpoint3(pa, pb);
                            let projected_opt = projection.and_then(|proj| {
                                boundary_edge_tags.get(&key).and_then(|tags| {
                                    tags.iter()
                                        .find_map(|tag| proj.project_edge_midpoint(tag, pa, pb))
                                })
                            });
                            let (projected, was_curved) = match projected_opt {
                                Some(q) if q.iter().all(|v| v.is_finite()) => {
                                    let moved = dist_sq3(q, straight) > 1e-24;
                                    (q, moved)
                                }
                                _ => (straight, false),
                            };
                            let id = u32::try_from(nodes.len() + 1).map_err(|_| SolverError::MeshConversion {
                                entity: format!("element {orig_eid}"),
                                details: "node count overflowed u32 during C3D10 promotion".to_string(),
                            })?;
                            nodes.push(projected);
                            mid_nodes.insert(
                                key,
                                MidNodeRecord {
                                    ccx_id: id,
                                    straight,
                                    projected,
                                    blend_alpha: 1.0,
                                    was_curved,
                                },
                            );
                            id
                        };
                        c3d10_nodes.push(mid_id);
                    }
                    promoted_tet_indices.push(elements.len());
                    elements.push(CalculixElement {
                        id: ccx_eid,
                        orig_id: orig_eid,
                        elem_type: CalculixElementType::C3D10,
                        nodes: c3d10_nodes,
                    });
                } else {
                    elements.push(CalculixElement {
                        id: ccx_eid,
                        orig_id: orig_eid,
                        elem_type: CalculixElementType::C3D4,
                        nodes: corners.to_vec(),
                    });
                }
            }
            ElementKind::Tet10 => {
                if mapped_nodes.len() != 10 {
                    return Err(SolverError::MeshConversion {
                        entity: format!("element {orig_eid}"),
                        details: format!("Tet10 expected 10 nodes, found {}", mapped_nodes.len()),
                    });
                }
                let coords = extract_c3d10_coords(&nodes, &mapped_nodes)?;
                let j_min = c3d10_min_scaled_jacobian(&coords);
                if !(j_min > 0.0) {
                    return Err(SolverError::MeshConversion {
                        entity: format!("element {orig_eid}"),
                        details: format!("nonpositive Jacobian determinant on Tet10 (J_min = {j_min:.6})"),
                    });
                }
                elements.push(CalculixElement {
                    id: ccx_eid,
                    orig_id: orig_eid,
                    elem_type: CalculixElementType::C3D10,
                    nodes: mapped_nodes,
                });
            }
            ElementKind::Hex8 => {
                if mapped_nodes.len() != 8 {
                    return Err(SolverError::MeshConversion {
                        entity: format!("element {orig_eid}"),
                        details: format!("Hex8 expected 8 nodes, found {}", mapped_nodes.len()),
                    });
                }
                elements.push(CalculixElement {
                    id: ccx_eid,
                    orig_id: orig_eid,
                    elem_type: CalculixElementType::C3D8I,
                    nodes: mapped_nodes,
                });
            }
            ElementKind::Hex20 => {
                if mapped_nodes.len() != 20 {
                    return Err(SolverError::MeshConversion {
                        entity: format!("element {orig_eid}"),
                        details: format!("Hex20 expected 20 nodes, found {}", mapped_nodes.len()),
                    });
                }
                elements.push(CalculixElement {
                    id: ccx_eid,
                    orig_id: orig_eid,
                    elem_type: CalculixElementType::C3D20R,
                    nodes: mapped_nodes,
                });
            }
            ElementKind::Wedge6 => {
                if mapped_nodes.len() != 6 {
                    return Err(SolverError::MeshConversion {
                        entity: format!("element {orig_eid}"),
                        details: format!("Wedge6 expected 6 nodes, found {}", mapped_nodes.len()),
                    });
                }
                elements.push(CalculixElement {
                    id: ccx_eid,
                    orig_id: orig_eid,
                    elem_type: CalculixElementType::C3D6,
                    nodes: mapped_nodes,
                });
            }
            other => {
                return Err(SolverError::MeshConversion {
                    entity: format!("element {orig_eid}"),
                    details: format!("element kind '{}' is not supported by CalculiX solid backend", other.name()),
                });
            }
        }
        orig_to_ccx_elem.insert(orig_eid, ccx_eid);
    }

    // 4. Playbook Jacobian guard for promoted C3D10 elements:
    //    If J_min < 0.1 after curved projection, linearly blend affected curved mid-side nodes
    //    back toward straight midpoints until J_min >= 0.2 (bounded loop).
    let mut blended_keys: BTreeSet<(u32, u32)> = BTreeSet::new();
    const BLEND_STEPS: usize = 20;
    for _pass in 0..BLEND_STEPS {
        let mut any_adjusted = false;
        for &elem_idx in &promoted_tet_indices {
            let elem = elements.get(elem_idx).ok_or_else(|| SolverError::MeshConversion {
                entity: format!("element_idx {elem_idx}"),
                details: "internal promoted element index out of bounds".to_string(),
            })?;
            let coords = extract_c3d10_coords(&nodes, &elem.nodes)?;
            let j_min = c3d10_min_scaled_jacobian(&coords);
            let needs_blend = j_min < JACOBIAN_TRIGGER_MIN
                || (j_min < JACOBIAN_TARGET_MIN
                    && C3D10_EDGES.iter().any(|&(i, j)| {
                        blended_keys.contains(&canonical_edge(elem.nodes[i], elem.nodes[j]))
                    }));
            if needs_blend {
                for &(i, j) in &C3D10_EDGES {
                    let key = canonical_edge(elem.nodes[i], elem.nodes[j]);
                    if let Some(rec) = mid_nodes.get_mut(&key)
                        && rec.was_curved
                        && rec.blend_alpha > 0.0
                    {
                        rec.blend_alpha = (rec.blend_alpha - 0.1).max(0.0);
                        if let Some(slot) = nodes.get_mut((rec.ccx_id - 1) as usize) {
                            *slot = lerp3(rec.straight, rec.projected, rec.blend_alpha);
                        }
                        blended_keys.insert(key);
                        any_adjusted = true;
                    }
                }
            }
        }
        if !any_adjusted {
            break;
        }
    }

    // Final hard verification: every promoted C3D10 must have strictly positive scaled Jacobian.
    for &elem_idx in &promoted_tet_indices {
        let elem = elements.get(elem_idx).ok_or_else(|| SolverError::MeshConversion {
            entity: format!("element_idx {elem_idx}"),
            details: "internal promoted element index out of bounds".to_string(),
        })?;
        let coords = extract_c3d10_coords(&nodes, &elem.nodes)?;
        let j_min = c3d10_min_scaled_jacobian(&coords);
        if !(j_min > 0.0) {
            return Err(SolverError::MeshConversion {
                entity: format!("element {} (C3D10)", elem.orig_id),
                details: format!(
                    "inverted or degenerate curved C3D10 element after Jacobian blend-back (J_min = {j_min:.6})"
                ),
            });
        }
    }

    // 5. Remap NSETs (automatically including mid-side nodes whose both edge endpoints are in the set).
    let mut node_sets: BTreeMap<String, Vec<u32>> = BTreeMap::new();
    for (name, orig_nids) in &mesh.node_sets {
        let mut set: BTreeSet<u32> = BTreeSet::new();
        for orig_nid in orig_nids {
            if let Some(&ccx_nid) = orig_to_ccx_node.get(orig_nid) {
                set.insert(ccx_nid);
            }
        }
        // Promote edge mid-side nodes when both corner endpoints lie in the same node set.
        let mut extra_mids = Vec::new();
        for (&(a, b), rec) in &mid_nodes {
            if set.contains(&a) && set.contains(&b) {
                extra_mids.push(rec.ccx_id);
            }
        }
        set.extend(extra_mids);
        if !set.is_empty() {
            node_sets.insert(name.clone(), set.into_iter().collect());
        }
    }

    // 6. Remap ELSETs.
    let mut element_sets: BTreeMap<String, Vec<u32>> = BTreeMap::new();
    for (name, orig_eids) in &mesh.element_sets {
        let mut set: BTreeSet<u32> = BTreeSet::new();
        for orig_eid in orig_eids {
            if let Some(&ccx_eid) = orig_to_ccx_elem.get(orig_eid) {
                set.insert(ccx_eid);
            }
        }
        if !set.is_empty() {
            element_sets.insert(name.clone(), set.into_iter().collect());
        }
    }

    // 7. Resolve `*SURFACE` face keys grouped deterministically by patch name.
    let surfaces = build_surfaces(mesh, &elements, &orig_to_ccx_elem, &swapped_tets)?;

    Ok(CalculixMesh {
        nodes,
        elements,
        orig_to_ccx_node,
        orig_to_ccx_elem,
        node_sets,
        element_sets,
        surfaces,
        blended_midnodes: blended_keys.len(),
    })
}

fn extract_c3d10_coords(nodes: &[[f64; 3]], elem_nodes: &[u32]) -> Result<[[f64; 3]; 10], SolverError> {
    let mut coords = [[0.0; 3]; 10];
    for (slot, &nid) in coords.iter_mut().zip(elem_nodes.iter()) {
        let idx = nid.checked_sub(1).ok_or_else(|| SolverError::MeshConversion {
            entity: "C3D10".to_string(),
            details: "node id 0 is invalid in 1-based CalculiX mesh".to_string(),
        })? as usize;
        *slot = nodes.get(idx).copied().ok_or_else(|| SolverError::MeshConversion {
            entity: format!("node {nid}"),
            details: "node id out of bounds during Jacobian check".to_string(),
        })?;
    }
    Ok(coords)
}

fn build_surfaces(
    mesh: &VolumeMesh,
    elements: &[CalculixElement],
    orig_to_ccx_elem: &BTreeMap<u32, u32>,
    swapped_tets: &BTreeSet<u32>,
) -> Result<Vec<CalculixSurface>, SolverError> {
    let mut grouped: BTreeMap<String, (String, Vec<SurfaceFaceKey>)> = BTreeMap::new();
    for bf in &mesh.boundary_faces {
        let ccx_eid = *orig_to_ccx_elem
            .get(&bf.element_id)
            .ok_or_else(|| SolverError::MeshConversion {
                entity: bf.brep_tag.clone(),
                details: format!("boundary face references missing parent element {}", bf.element_id),
            })?;
        let elem = elements
            .get((ccx_eid - 1) as usize)
            .ok_or_else(|| SolverError::MeshConversion {
                entity: bf.brep_tag.clone(),
                details: format!("internal element lookup failed for element {ccx_eid}"),
            })?;
        // If corners 1 and 2 were swapped for Tet4 right-handedness, local face 2 (0-1-3) and
        // local face 4 (0-3-2) swap roles while faces 1 (0-1-2) and 3 (1-2-3) keep their sets.
        let adjusted_face = if swapped_tets.contains(&bf.element_id) {
            match bf.local_face {
                2 => 4,
                4 => 2,
                other => other,
            }
        } else {
            bf.local_face
        };
        let face_key = surface_face_key(elem.elem_type, adjusted_face)?;
        let entry = grouped
            .entry(bf.patch_name.clone())
            .or_insert_with(|| (bf.brep_tag.clone(), Vec::new()));
        entry.1.push(SurfaceFaceKey {
            element_id: ccx_eid,
            face_key,
        });
    }

    let mut surfaces = Vec::with_capacity(grouped.len());
    for (name, (brep_tag, mut faces)) in grouped {
        faces.sort_by(|a, b| a.element_id.cmp(&b.element_id).then_with(|| a.face_key.cmp(b.face_key)));
        faces.dedup();
        surfaces.push(CalculixSurface {
            name,
            brep_tag,
            faces,
        });
    }
    Ok(surfaces)
}

/// Helper to build [`TaggedBoundaryFace`] records from raw boundary polygons (triangles/quads)
/// by matching each polygon's corner nodes against parent volume elements in `mesh`.
pub fn tag_boundary_polygons(
    mesh: &VolumeMesh,
    patch_name: &str,
    brep_tag: &str,
    polygons: &[Vec<u32>],
) -> Result<Vec<TaggedBoundaryFace>, SolverError> {
    // Index every volume element face by sorted corner node IDs -> (elem_id, 1-based local_face).
    let mut face_index: BTreeMap<Vec<u32>, (u32, u8)> = BTreeMap::new();
    for (&eid, elem) in &mesh.elements {
        let corner_lists = elem.kind.faces();
        for (f_idx, local) in corner_lists.iter().enumerate() {
            let corner_count = match elem.kind {
                ElementKind::Tet4 | ElementKind::Tet10 => 3,
                ElementKind::Hex8 | ElementKind::Hex20 => 4,
                ElementKind::Wedge6 => if f_idx < 2 { 3 } else { 4 },
                _ => local.len(),
            };
            let mut key: Vec<u32> = local
                .iter()
                .take(corner_count)
                .filter_map(|&pos| elem.nodes.get(pos).copied())
                .collect();
            key.sort_unstable();
            let face_num = u8::try_from(f_idx + 1).unwrap_or(0);
            face_index.insert(key, (eid, face_num));
        }
    }

    let mut out = Vec::with_capacity(polygons.len());
    for poly in polygons {
        let mut key = poly.clone();
        key.sort_unstable();
        let &(element_id, local_face) = face_index.get(&key).ok_or_else(|| SolverError::MeshConversion {
            entity: brep_tag.to_string(),
            details: format!("boundary polygon {poly:?} does not match any face of a parent volume element"),
        })?;
        out.push(TaggedBoundaryFace {
            element_id,
            local_face,
            brep_tag: brep_tag.to_string(),
            patch_name: patch_name.to_string(),
            patch_type: None,
        });
    }
    Ok(out)
}
