//! Hahn-Banach theorem: extend linear functionals (separation theorem).

use crate::banach_space::compute_norm;
use crate::banach_space::NormType;
use nalgebra::DVector;
use serde::{Deserialize, Serialize};

/// A bounded linear functional f: X → ℝ.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinearFunctional {
    /// Coefficient vector: f(x) = cᵀx.
    pub coefficients: DVector<f64>,
    pub norm_type: NormType,
}

impl LinearFunctional {
    pub fn new(coefficients: Vec<f64>, norm_type: NormType) -> Self {
        Self {
            coefficients: DVector::from_vec(coefficients),
            norm_type,
        }
    }

    /// Evaluate the functional: f(x) = Σ c_i x_i. NaN if the size is wrong.
    pub fn evaluate(&self, x: &DVector<f64>) -> f64 {
        if x.len() != self.coefficients.len() {
            return f64::NAN;
        }
        self.coefficients.dot(x)
    }

    /// The norm of the functional on the space with norm `norm_type`, which is
    /// the conjugate norm of its coefficients.
    pub fn dual_norm(&self) -> f64 {
        let dual = match self.norm_type {
            NormType::L1 => NormType::LInf,
            NormType::L2 => NormType::L2,
            NormType::LInf => NormType::L1,
            NormType::Lp(p) if p >= 1.0 => NormType::Lp(1.0 / (1.0 - 1.0 / p)),
            NormType::Lp(_) => return f64::NAN,
        };
        compute_norm(&self.coefficients, &dual)
    }

    /// Extend by zeros to `full_dimension`, which keeps the dual norm. An
    /// error if that would drop coefficients, the norm exceeds `bound`, or the
    /// dimension is above a million.
    pub fn extend(&self, full_dimension: usize, bound: f64) -> Result<LinearFunctional, String> {
        let k = self.coefficients.len();
        if full_dimension < k || full_dimension > 1_000_000 {
            return Err("cannot extend to that dimension".into());
        }
        let mut extended: Vec<f64> = self.coefficients.iter().copied().collect();
        extended.resize(full_dimension, 0.0);
        let f = LinearFunctional::new(extended, self.norm_type);
        if !(f.dual_norm() <= bound + 1e-10) {
            return Err(format!("norm {} exceeds the bound {bound}", f.dual_norm()));
        }
        Ok(f)
    }
}

/// A closed convex set in ℝⁿ, represented as the intersection of half-spaces.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConvexSet {
    /// Each row aᵢ defines a half-space: aᵢᵀx ≤ bᵢ.
    pub halfspaces_a: Vec<DVector<f64>>,
    pub halfspaces_b: Vec<f64>,
}

impl ConvexSet {
    pub fn new(halfspaces_a: Vec<DVector<f64>>, halfspaces_b: Vec<f64>) -> Self {
        Self {
            halfspaces_a,
            halfspaces_b,
        }
    }

    /// Check if a point is in the convex set.
    pub fn contains(&self, x: &DVector<f64>) -> bool {
        self.halfspaces_a.len() == self.halfspaces_b.len()
            && self.halfspaces_a.iter().all(|a| a.len() == x.len())
            && self
                .halfspaces_a
                .iter()
                .zip(&self.halfspaces_b)
                .all(|(a, b)| a.dot(x) <= *b + 1e-10)
    }
}

/// The hyperplane halfway between two points. It separates two sets only if
/// each set lies on its own side, which is not checked.
pub fn separate_convex_sets(
    a_center: &DVector<f64>,
    b_center: &DVector<f64>,
) -> (LinearFunctional, f64) {
    if a_center.len() != b_center.len() || a_center == b_center {
        // nothing separates a point from itself
        let zero = LinearFunctional::new(vec![0.0; a_center.len()], NormType::L2);
        return (zero, f64::NAN);
    }
    // The separating hyperplane is perpendicular to the line connecting centers
    let diff = b_center - a_center;
    let norm = diff.norm();
    let normal = if norm > 1e-10 {
        &diff / norm
    } else {
        diff.clone()
    };

    let f = LinearFunctional {
        coefficients: normal,
        norm_type: NormType::L2,
    };

    let midpoint = (a_center + b_center) * 0.5;
    let alpha = f.evaluate(&midpoint);

    (f, alpha)
}

/// Verify the Hahn-Banach extension theorem:
/// The extended functional agrees with the original on the subspace
/// and doesn't increase in norm.
pub fn verify_extension(
    original: &LinearFunctional,
    extended: &LinearFunctional,
    subspace_dim: usize,
) -> bool {
    // Check agreement on subspace
    if subspace_dim > original.coefficients.len() || subspace_dim > extended.coefficients.len() {
        return false;
    }
    for i in 0..subspace_dim {
        if (original.coefficients[i] - extended.coefficients[i]).abs() > 1e-10 {
            return false;
        }
    }
    // Check norm doesn't increase
    extended.dual_norm() <= original.dual_norm() + 1e-10
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_functional_evaluation() {
        let f = LinearFunctional::new(vec![1.0, 2.0, 3.0], NormType::L2);
        let x = DVector::from_vec(vec![1.0, 1.0, 1.0]);
        assert_relative_eq!(f.evaluate(&x), 6.0);
    }

    #[test]
    fn test_dual_norm_l2() {
        let f = LinearFunctional::new(vec![3.0, 4.0], NormType::L2);
        assert_relative_eq!(f.dual_norm(), 5.0, epsilon = 1e-10);
    }

    #[test]
    fn test_dual_norm_l1() {
        // Dual of L1 is LInf
        let f = LinearFunctional::new(vec![1.0, -3.0, 2.0], NormType::L1);
        assert_relative_eq!(f.dual_norm(), 3.0, epsilon = 1e-10);
    }

    #[test]
    fn test_dual_norm_linf() {
        // Dual of LInf is L1
        let f = LinearFunctional::new(vec![1.0, 2.0, 3.0], NormType::LInf);
        assert_relative_eq!(f.dual_norm(), 6.0, epsilon = 1e-10);
    }

    #[test]
    fn test_hahn_banach_extension() {
        let f = LinearFunctional::new(vec![1.0, 2.0], NormType::L2);
        let bound = f.dual_norm() * 2.0; // generous bound
        let extended = f.extend(4, bound).unwrap();
        assert_eq!(extended.coefficients.nrows(), 4);
        assert_eq!(extended.coefficients[0], 1.0);
        assert_eq!(extended.coefficients[1], 2.0);
        assert_eq!(extended.coefficients[2], 0.0);
    }

    #[test]
    fn test_verify_extension() {
        let original = LinearFunctional::new(vec![1.0, 2.0], NormType::L2);
        let extended = original.extend(4, original.dual_norm() + 0.1).unwrap();
        assert!(verify_extension(&original, &extended, 2));
    }

    #[test]
    fn test_separation_simple() {
        let a = DVector::from_vec(vec![0.0, 0.0]);
        let b = DVector::from_vec(vec![4.0, 0.0]);
        let (f, alpha) = separate_convex_sets(&a, &b);
        assert_relative_eq!(f.evaluate(&a), 0.0, epsilon = 1e-10);
        assert!(f.evaluate(&b) > alpha - 1e-10);
    }

    #[test]
    fn test_convex_set_contains() {
        let a = vec![
            DVector::from_vec(vec![1.0, 0.0]),
            DVector::from_vec(vec![0.0, 1.0]),
            DVector::from_vec(vec![-1.0, 0.0]),
            DVector::from_vec(vec![0.0, -1.0]),
        ];
        let b = vec![1.0, 1.0, 1.0, 1.0];
        let set = ConvexSet::new(a, b);
        assert!(set.contains(&DVector::from_vec(vec![0.0, 0.0])));
        assert!(!set.contains(&DVector::from_vec(vec![2.0, 2.0])));
    }

    #[test]
    fn test_extension_preserves_norm_bound() {
        let f = LinearFunctional::new(vec![3.0], NormType::L2);
        let bound = f.dual_norm() + 1.0;
        let ext = f.extend(3, bound).unwrap();
        assert!(ext.dual_norm() <= bound + 1e-10);
    }
}
