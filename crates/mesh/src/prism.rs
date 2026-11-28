//! Wall boundary-layer prism (`Wedge6` / `Prism6`) extrusion from triangulated CAD wall surfaces.
//!
//! Generates geometrically graded inflation layers (`h_k = h_0 * r^k`) along area-weighted
//! smooth vertex normals, verifying strictly positive prism volumes on every extruded layer.

use crate::{Error, Result};

/// Configuration for geometric boundary-layer prism extrusion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrismLayerOptions {
    /// Number of inflation layers to extrude off the wall (e.g. `8`).
    pub num_layers: usize,
    /// Height of the first wall-adjacent layer in SI metres (`y+` sizing).
    pub first_layer_height: f64,
    /// Geometric expansion ratio between successive layers (`>= 1.0`, typically `1.15..=1.3`).
    pub growth_ratio: f64,
    /// Optional cap on total boundary layer thickness; if exceeded, heights are scaled uniformly.
    pub max_total_thickness: Option<f64>,
    /// If `true`, extrude along `-normal` (inward into a fluid cavity); otherwise `+normal`.
    pub inward: bool,
}

impl PrismLayerOptions {
    /// Validate all numerical parameters before allocation.
    pub fn validate(&self) -> Result<()> {
        if self.num_layers == 0 || self.num_layers > 256 {
            return Err(Error::Invalid(format!("prism num_layers must be in 1..=256, got {}", self.num_layers)));
        }
        if !(self.first_layer_height > 0.0 && self.first_layer_height.is_finite()) {
            return Err(Error::Invalid(format!("first_layer_height must be a finite positive number, got {}", self.first_layer_height)));
        }
        if !(self.growth_ratio >= 1.0 && self.growth_ratio <= 5.0 && self.growth_ratio.is_finite()) {
            return Err(Error::Invalid(format!("growth_ratio must be in [1.0, 5.0], got {}", self.growth_ratio)));
        }
        if let Some(cap) = self.max_total_thickness
            && !(cap > 0.0 && cap.is_finite())
        {
            return Err(Error::Invalid(format!("max_total_thickness must be positive and finite, got {cap}")));
        }
        Ok(())
    }

    /// Compute the deterministic vector of per-layer thicknesses `[h_0, h_1, ..., h_{n-1}]`.
    pub fn layer_heights(&self) -> Result<Vec<f64>> {
        self.validate()?;
        let mut heights = Vec::with_capacity(self.num_layers);
        let mut h = self.first_layer_height;
        let mut total = 0.0_f64;
        for _ in 0..self.num_layers {
            heights.push(h);
            total += h;
            h *= self.growth_ratio;
        }
        if let Some(cap) = self.max_total_thickness
            && total > cap
        {
            let scale = cap / total;
            for v in &mut heights {
                *v *= scale;
            }
        }
        Ok(heights)
    }
}

/// Result of extruding `num_layers` boundary-layer prisms from a triangulated wall patch.
#[derive(Debug, Clone)]
pub struct PrismLayerMesh {
    /// All mesh vertices (`(num_layers + 1) * wall_vertices.len()`), layer 0 = original wall.
    pub points: Vec<[f64; 3]>,
    /// Extruded 6-node prisms (`Wedge6` / `Prism6`), ordered `[b0, b1, b2, t0, t1, t2]` with
    /// positive right-handed volume from bottom triangle `(b0, b1, b2)` to top `(t0, t1, t2)`.
    pub prisms: Vec<[u32; 6]>,
    /// Wall base triangles on layer 0 (indices into `points`).
    pub wall_triangles: Vec<[u32; 3]>,
    /// Exposed top-cap triangles on layer `num_layers` (ready to stitch into tetrahedral core).
    pub cap_triangles: Vec<[u32; 3]>,
    /// Actual per-layer heights used.
    pub layer_heights: Vec<f64>,
    /// Number of extruded layers.
    pub num_layers: usize,
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

/// Signed volume of a 6-node wedge (`[b0, b1, b2, t0, t1, t2]`) computed via exact 3-tet sum.
pub fn prism6_signed_volume(pts: &[[f64; 3]], w: &[u32; 6]) -> Result<f64> {
    let p = |id: u32| -> Result<[f64; 3]> { pts.get(id as usize).copied().ok_or_else(|| Error::Failed(format!("prism vertex {id} out of range"))) };
    let (p0, p1, p2, p3, p4, p5) = (p(w[0])?, p(w[1])?, p(w[2])?, p(w[3])?, p(w[4])?, p(w[5])?);
    let tet_vol6 = |a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]| -> f64 { dot3(cross3(sub3(b, a), sub3(c, a)), sub3(d, a)) };
    let v6 = tet_vol6(p0, p1, p2, p3) + tet_vol6(p1, p2, p4, p3) + tet_vol6(p2, p5, p4, p3);
    Ok(v6 / 6.0)
}

/// Extrude `options.num_layers` wall prism layers (`Wedge6`) off a triangulated wall surface.
pub fn extrude_prism_layers(wall_points: &[[f64; 3]], wall_triangles: &[[u32; 3]], options: PrismLayerOptions) -> Result<PrismLayerMesh> {
    let layer_heights = options.layer_heights()?;
    if wall_points.is_empty() || wall_triangles.is_empty() {
        return Err(Error::Invalid("wall surface for prism extrusion is empty".into()));
    }

    let n_wall = wall_points.len();
    for (i, p) in wall_points.iter().enumerate() {
        if !p.iter().all(|c| c.is_finite()) {
            return Err(Error::Invalid(format!("non-finite wall point {i}: {p:?}")));
        }
    }

    // 1. Compute area-weighted vertex marching normals from incident wall triangles.
    let mut normals = vec![[0.0_f64; 3]; n_wall];
    for (ti, tri) in wall_triangles.iter().enumerate() {
        let p0 = wall_points.get(tri[0] as usize).copied().ok_or_else(|| Error::Invalid(format!("triangle {ti} vertex {} out of bounds", tri[0])))?;
        let p1 = wall_points.get(tri[1] as usize).copied().ok_or_else(|| Error::Invalid(format!("triangle {ti} vertex {} out of bounds", tri[1])))?;
        let p2 = wall_points.get(tri[2] as usize).copied().ok_or_else(|| Error::Invalid(format!("triangle {ti} vertex {} out of bounds", tri[2])))?;
        let n_area = cross3(sub3(p1, p0), sub3(p2, p0));
        if !(norm3(n_area) > 0.0) {
            return Err(Error::Invalid(format!("degenerate zero-area wall triangle {ti}")));
        }
        for &vid in tri {
            if let Some(slot) = normals.get_mut(vid as usize) {
                slot[0] += n_area[0];
                slot[1] += n_area[1];
                slot[2] += n_area[2];
            }
        }
    }

    let sign = if options.inward { -1.0 } else { 1.0 };
    for (vi, n) in normals.iter_mut().enumerate() {
        let len = norm3(*n);
        if !(len > 0.0) {
            return Err(Error::Failed(format!("wall vertex {vi} has zero accumulated normal (unreferenced or opposing triangles)")));
        }
        n[0] = sign * n[0] / len;
        n[1] = sign * n[1] / len;
        n[2] = sign * n[2] / len;
    }

    // 2. Generate vertices for layers 0..=num_layers.
    let total_pts = n_wall.checked_mul(options.num_layers + 1).ok_or_else(|| Error::Limit("prism layer vertex count overflow".into()))?;
    let mut points = Vec::with_capacity(total_pts);
    points.extend_from_slice(wall_points);

    let mut cumulative = 0.0_f64;
    for &h in &layer_heights {
        cumulative += h;
        for (p, n) in wall_points.iter().zip(normals.iter()) {
            points.push([p[0] + cumulative * n[0], p[1] + cumulative * n[1], p[2] + cumulative * n[2]]);
        }
    }

    // 3. Emit Wedge6 prisms layer-by-layer with guaranteed positive right-handed volume.
    let mut prisms = Vec::with_capacity(wall_triangles.len() * options.num_layers);
    for layer in 0..options.num_layers {
        let base_off = u32::try_from(layer * n_wall).map_err(|_| Error::Limit("vertex id overflow".into()))?;
        let top_off = u32::try_from((layer + 1) * n_wall).map_err(|_| Error::Limit("vertex id overflow".into()))?;
        for (ti, tri) in wall_triangles.iter().enumerate() {
            let mut wedge = [base_off + tri[0], base_off + tri[1], base_off + tri[2], top_off + tri[0], top_off + tri[1], top_off + tri[2]];
            let vol = prism6_signed_volume(&points, &wedge)?;
            if vol < 0.0 {
                // Flip triangle winding so right-hand normal points from bottom (0-1-2) to top (3-4-5).
                wedge.swap(1, 2);
                wedge.swap(4, 5);
                let vol_fixed = prism6_signed_volume(&points, &wedge)?;
                if !(vol_fixed > 0.0) {
                    return Err(Error::Failed(format!("inverted or collapsed prism at layer {layer}, triangle {ti} (vol = {vol_fixed:.3e})")));
                }
            } else if !(vol > 0.0) {
                return Err(Error::Failed(format!("degenerate zero-volume prism at layer {layer}, triangle {ti}")));
            }
            prisms.push(wedge);
        }
    }

    let top_layer_off = u32::try_from(options.num_layers * n_wall).map_err(|_| Error::Limit("top layer vertex id overflow".into()))?;
    let cap_triangles: Vec<[u32; 3]> = wall_triangles.iter().map(|t| [top_layer_off + t[0], top_layer_off + t[1], top_layer_off + t[2]]).collect();

    Ok(PrismLayerMesh { points, prisms, wall_triangles: wall_triangles.to_vec(), cap_triangles, layer_heights, num_layers: options.num_layers })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn phase6_prism_extrusion_generates_8_wall_layers_with_positive_volumes() {
        // 2x2 triangulated flat wall patch (8 triangles, 9 vertices) on z = 0
        let mut wall_pts = Vec::new();
        for iy in 0..3 {
            for ix in 0..3 {
                wall_pts.push([ix as f64 * 0.05, iy as f64 * 0.05, 0.0]);
            }
        }
        let mut wall_tris = Vec::new();
        for iy in 0..2 {
            for ix in 0..2 {
                let v00 = (iy * 3 + ix) as u32;
                let v10 = v00 + 1;
                let v01 = v00 + 3;
                let v11 = v01 + 1;
                wall_tris.push([v00, v10, v11]);
                wall_tris.push([v00, v11, v01]);
            }
        }

        let opts = PrismLayerOptions { num_layers: 8, first_layer_height: 1.0e-4, growth_ratio: 1.2, max_total_thickness: None, inward: false };
        let res = extrude_prism_layers(&wall_pts, &wall_tris, opts).unwrap();

        assert_eq!(res.num_layers, 8);
        assert_eq!(res.layer_heights.len(), 8);
        assert_eq!(res.prisms.len(), 8 * wall_tris.len());
        assert_eq!(res.points.len(), 9 * wall_pts.len());
        assert_eq!(res.cap_triangles.len(), wall_tris.len());

        // Verify geometric progression h_k = h_0 * r^k and strictly positive prism volumes.
        let expected_total: f64 = (0..8).map(|k| 1.0e-4 * 1.2_f64.powi(k)).sum();
        let top_z = res.points[res.cap_triangles[0][0] as usize][2];
        assert!((top_z - expected_total).abs() < 1e-12);

        for (i, w) in res.prisms.iter().enumerate() {
            let v = prism6_signed_volume(&res.points, w).unwrap();
            assert!(v > 0.0, "prism {i} had non-positive volume {v}");
        }
    }
}
