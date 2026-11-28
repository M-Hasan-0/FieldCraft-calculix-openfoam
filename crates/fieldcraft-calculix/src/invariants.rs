//! Parallel stress tensor invariants (Von Mises equivalent stress and principal stresses)
//! computed via `rayon` with deterministic output ordering.

use rayon::prelude::*;

/// Compute Von Mises equivalent stress from the 6-component symmetric Cauchy stress tensor
/// `[σ_xx, σ_yy, σ_zz, σ_xy, σ_yz, σ_xz]`.
///
/// Formula:
/// `σ_vm = sqrt(0.5 * ((σ_xx - σ_yy)^2 + (σ_yy - σ_zz)^2 + (σ_zz - σ_xx)^2 + 6*(σ_xy^2 + σ_yz^2 + σ_xz^2)))`
#[inline]
pub fn von_mises(s: &[f64; 6]) -> f64 {
    let [sxx, syy, szz, sxy, syz, sxz] = *s;
    let d1 = sxx - syy;
    let d2 = syy - szz;
    let d3 = szz - sxx;
    let val = 0.5 * (d1 * d1 + d2 * d2 + d3 * d3 + 6.0 * (sxy * sxy + syz * syz + sxz * sxz));
    if val > 0.0 { val.sqrt() } else { 0.0 }
}

/// Compute the three principal stresses `[σ_1, σ_2, σ_3]` (`σ_1 >= σ_2 >= σ_3`) of the symmetric
/// 3x3 Cauchy stress tensor `[σ_xx, σ_yy, σ_zz, σ_xy, σ_yz, σ_xz]` via Smith's (1961) closed-form
/// trigonometric eigenvalue decomposition.
pub fn principal_stresses(s: &[f64; 6]) -> [f64; 3] {
    let [a11, a22, a33, a12, a23, a13] = *s;
    let p1 = a12 * a12 + a13 * a13 + a23 * a23;
    if p1 == 0.0 {
        let mut eig = [a11, a22, a33];
        eig.sort_by(|x, y| y.total_cmp(x));
        return eig;
    }

    let q = (a11 + a22 + a33) / 3.0;
    let b11 = a11 - q;
    let b22 = a22 - q;
    let b33 = a33 - q;
    let p2 = b11 * b11 + b22 * b22 + b33 * b33 + 2.0 * p1;
    let p = (p2 / 6.0).sqrt();

    if p == 0.0 {
        return [q, q, q];
    }

    let inv_p = 1.0 / p;
    let c11 = b11 * inv_p;
    let c22 = b22 * inv_p;
    let c33 = b33 * inv_p;
    let c12 = a12 * inv_p;
    let c13 = a13 * inv_p;
    let c23 = a23 * inv_p;

    let det_b = c11 * (c22 * c33 - c23 * c23)
        - c12 * (c12 * c33 - c23 * c13)
        + c13 * (c12 * c23 - c22 * c13);
    let r = (0.5 * det_b).clamp(-1.0, 1.0);
    let phi = r.acos() / 3.0;

    let eig1 = q + 2.0 * p * phi.cos();
    let eig3 = q + 2.0 * p * (phi + (2.0 * std::f64::consts::PI / 3.0)).cos();
    let eig2 = 3.0 * q - eig1 - eig3;

    let mut out = [eig1, eig2, eig3];
    out.sort_by(|x, y| y.total_cmp(x));
    out
}

/// Compute Von Mises equivalent stress across all nodes in parallel via `rayon`.
pub fn von_mises_parallel(tensors: &[[f64; 6]]) -> Vec<f64> {
    tensors.par_iter().map(von_mises).collect()
}

/// Compute sorted principal stresses `[σ_1, σ_2, σ_3]` across all nodes in parallel via `rayon`.
pub fn principal_stresses_parallel(tensors: &[[f64; 6]]) -> Vec<[f64; 3]> {
    tensors.par_iter().map(principal_stresses).collect()
}
