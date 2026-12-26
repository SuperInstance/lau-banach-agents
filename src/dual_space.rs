//! Dual space: B(X*) = space of bounded linear functionals.

use crate::banach_space::NormType;
use crate::hahn_banach::LinearFunctional;
use nalgebra::DVector;
use serde::{Deserialize, Serialize};

/// The dual space X* of a Banach space X.
/// Consists of all bounded linear functionals f: X → ℝ.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DualSpace {
    pub dimension: usize,
    pub norm_type: NormType,
}

impl DualSpace {
    pub fn new(dimension: usize, norm_type: NormType) -> Self {
        Self {
            dimension,
            norm_type,
        }
    }

    /// A functional in the dual space.
    pub fn functional(&self, coefficients: Vec<f64>) -> LinearFunctional {
        // the functional carries the norm of the space it acts on; its
        // `dual_norm` is then the norm in the dual space
        LinearFunctional::new(coefficients, self.norm_type)
    }

    /// The dual norm type.
    /// (Lᵖ)* = Lᵍ where 1/p + 1/q = 1, with convention L∞* = L1, L1* = L∞.
    pub fn dual_norm_type(&self) -> NormType {
        match &self.norm_type {
            NormType::L1 => NormType::LInf,
            NormType::L2 => NormType::L2, // Hilbert space: self-dual
            NormType::LInf => NormType::L1,
            NormType::Lp(p) => {
                let q = 1.0 / (1.0 - 1.0 / p);
                NormType::Lp(q)
            }
        }
    }

    /// Dimension of the dual space (same as X for finite-dimensional spaces).
    pub fn dual_dimension(&self) -> usize {
        self.dimension
    }

    /// The canonical embedding J: X → X** (double dual).
    /// J(x)(f) = f(x).
    pub fn canonical_embedding(&self, x: &DVector<f64>, f: &LinearFunctional) -> f64 {
        f.evaluate(x)
    }

    /// Reflexivity check: X is reflexive if the canonical embedding is surjective.
    /// All finite-dimensional spaces are reflexive.
    pub fn is_reflexive(&self) -> bool {
        true // Finite-dimensional spaces are always reflexive
    }
}

/// A basis of the functionals that vanish on the span of `subspace_basis`,
/// by Gram-Schmidt. An error if a vector has the wrong size or is not finite,
/// or the dimension is above 2000.
pub fn annihilator(
    subspace_basis: &[DVector<f64>],
    dimension: usize,
    norm_type: NormType,
) -> Result<Vec<LinearFunctional>, String> {
    if dimension > 2000 {
        return Err("dimension above 2000".into());
    }
    if subspace_basis
        .iter()
        .any(|v| v.len() != dimension || v.iter().any(|x| !x.is_finite()))
    {
        return Err("basis vectors must be finite and of the space's dimension".into());
    }
    let mut basis: Vec<DVector<f64>> = Vec::new();
    let extend = |basis: &mut Vec<DVector<f64>>, v: DVector<f64>| {
        let top = v.amax();
        if top == 0.0 {
            return false;
        }
        let mut r = v / top;
        let size = r.norm();
        for _ in 0..2 {
            for q in basis.iter() {
                let along = q.dot(&r);
                r -= q * along;
            }
        }
        let left = r.norm();
        let new = left > 1e-10 * size;
        if new {
            basis.push(r / left);
        }
        new
    };
    for v in subspace_basis {
        extend(&mut basis, v.clone());
    }
    let mut out = Vec::new();
    for i in 0..dimension {
        let mut unit = DVector::zeros(dimension);
        unit[i] = 1.0;
        if extend(&mut basis, unit) {
            let q = &basis[basis.len() - 1];
            out.push(LinearFunctional::new(
                q.iter().copied().collect(),
                norm_type,
            ));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_dual_space_dimension() {
        let dual = DualSpace::new(3, NormType::L2);
        assert_eq!(dual.dual_dimension(), 3);
    }

    #[test]
    fn test_dual_norm_l2() {
        let dual = DualSpace::new(3, NormType::L2);
        assert_eq!(dual.dual_norm_type(), NormType::L2);
    }

    #[test]
    fn test_dual_norm_l1() {
        let dual = DualSpace::new(3, NormType::L1);
        assert_eq!(dual.dual_norm_type(), NormType::LInf);
    }

    #[test]
    fn test_dual_norm_linf() {
        let dual = DualSpace::new(3, NormType::LInf);
        assert_eq!(dual.dual_norm_type(), NormType::L1);
    }

    #[test]
    fn test_functional_in_dual() {
        let dual = DualSpace::new(3, NormType::L2);
        let f = dual.functional(vec![1.0, 2.0, 3.0]);
        let x = DVector::from_vec(vec![1.0, 0.0, 0.0]);
        assert_relative_eq!(f.evaluate(&x), 1.0);
    }

    #[test]
    fn test_reflexive() {
        let dual = DualSpace::new(5, NormType::L2);
        assert!(dual.is_reflexive());
    }

    #[test]
    fn test_canonical_embedding() {
        let dual = DualSpace::new(2, NormType::L2);
        let x = DVector::from_vec(vec![3.0, 4.0]);
        let f = dual.functional(vec![1.0, 0.0]);
        let val = dual.canonical_embedding(&x, &f);
        assert_relative_eq!(val, 3.0);
    }

    #[test]
    fn test_annihilator_empty() {
        let an = annihilator(&[], 3, NormType::L2).unwrap();
        assert_eq!(an.len(), 3);
    }
}
