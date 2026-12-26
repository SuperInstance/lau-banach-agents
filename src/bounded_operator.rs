//! Bounded linear operators: ‖T‖ = sup‖Tx‖/‖x‖.

use crate::banach_space::{compute_norm, BanachElement, NormType};
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

/// A bounded linear operator T: X → Y between Banach spaces.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoundedOperator {
    /// Matrix representation of the operator.
    pub matrix: DMatrix<f64>,
    /// Domain norm type.
    pub domain_norm: NormType,
    /// Codomain norm type.
    pub codomain_norm: NormType,
}

impl BoundedOperator {
    pub fn new(matrix: DMatrix<f64>, domain_norm: NormType, codomain_norm: NormType) -> Self {
        Self {
            matrix,
            domain_norm,
            codomain_norm,
        }
    }

    /// Apply the operator to a vector: T(x). All NaN if the size is wrong.
    pub fn apply(&self, x: &DVector<f64>) -> DVector<f64> {
        if x.len() != self.ncols() {
            return DVector::from_element(self.nrows(), f64::NAN);
        }
        &self.matrix * x
    }

    /// Apply to a BanachElement.
    pub fn apply_element(&self, x: &BanachElement) -> BanachElement {
        let result = self.apply(&x.data);
        BanachElement {
            data: result,
            norm_type: self.codomain_norm,
        }
    }

    /// Number of rows (codomain dimension).
    pub fn nrows(&self) -> usize {
        self.matrix.nrows()
    }

    /// Number of columns (domain dimension).
    pub fn ncols(&self) -> usize {
        self.matrix.ncols()
    }

    /// The operator norm, sup ||Tx|| / ||x||, between the two norms.
    ///
    /// Exact for: domain L1; codomain L-infinity; L2 to L2; domain
    /// L-infinity with at most 20 columns; L2 to L1 with at most 20 rows.
    /// Anything else is not computed and gives NaN. `samples` is not used.
    pub fn operator_norm(&self, _samples: usize) -> f64 {
        let (p, q) = (exponent(&self.domain_norm), exponent(&self.codomain_norm));
        let (m, n) = (self.nrows(), self.ncols());
        if !(p >= 1.0 && q >= 1.0) || self.matrix.iter().any(|v| !v.is_finite()) {
            return f64::NAN;
        }
        if m == 0 || n == 0 {
            return 0.0;
        }
        let largest = |values: &mut dyn Iterator<Item = f64>| values.fold(0.0f64, f64::max);
        let signs = |bits: u32, len: usize| {
            DVector::from_fn(len, |i, _| if bits >> i & 1 == 1 { -1.0 } else { 1.0 })
        };
        if p == 1.0 {
            // the extreme points of the L1 ball are the unit vectors
            largest(
                &mut (0..n).map(|j| {
                    compute_norm(&self.matrix.column(j).into_owned(), &self.codomain_norm)
                }),
            )
        } else if q.is_infinite() {
            // the largest dual norm of a row
            let dual = NormType::Lp(1.0 / (1.0 - 1.0 / p));
            largest(&mut (0..m).map(|i| compute_norm(&self.matrix.row(i).transpose(), &dual)))
        } else if p == 2.0 && q == 2.0 {
            self.operator_norm_l2()
        } else if p.is_infinite() && n <= 20 {
            // the extreme points of the cube are the sign vectors
            largest(
                &mut (0..1u32 << n)
                    .map(|b| compute_norm(&(&self.matrix * signs(b, n)), &self.codomain_norm)),
            )
        } else if p == 2.0 && q == 1.0 && m <= 20 {
            let transposed = self.matrix.transpose();
            largest(&mut (0..1u32 << m).map(|b| (&transposed * signs(b, m)).norm()))
        } else {
            f64::NAN
        }
    }

    /// Operator norm from L2 to L2: the largest singular value. NaN if the
    /// matrix is not finite or the iteration does not finish.
    pub fn operator_norm_l2(&self) -> f64 {
        singular_values(&self.matrix).map_or(f64::NAN, |s| s.into_iter().fold(0.0, f64::max))
    }

    /// Compose two operators: S ∘ T.
    pub fn compose(&self, other: &BoundedOperator) -> Result<BoundedOperator, String> {
        if self.ncols() != other.nrows() {
            return Err("Dimension mismatch for composition".into());
        }
        let product = &self.matrix * &other.matrix;
        Ok(BoundedOperator::new(
            product,
            other.domain_norm,
            self.codomain_norm,
        ))
    }

    /// Add two operators (must have same dimensions).
    pub fn add(&self, other: &BoundedOperator) -> Result<BoundedOperator, String> {
        if self.nrows() != other.nrows() || self.ncols() != other.ncols() {
            return Err("Dimension mismatch".into());
        }
        Ok(BoundedOperator::new(
            &self.matrix + &other.matrix,
            self.domain_norm,
            self.codomain_norm,
        ))
    }

    /// Scalar multiplication of operator.
    pub fn scale(&self, scalar: f64) -> BoundedOperator {
        BoundedOperator::new(
            self.matrix.scale(scalar),
            self.domain_norm,
            self.codomain_norm,
        )
    }

    /// Identity operator.
    pub fn identity(n: usize, norm: NormType) -> Self {
        Self::new(DMatrix::identity(n, n), norm, norm)
    }

    /// Zero operator.
    pub fn zero(m: usize, n: usize, domain_norm: NormType, codomain_norm: NormType) -> Self {
        Self::new(DMatrix::zeros(m, n), domain_norm, codomain_norm)
    }

    /// Verify linearity: T(αx + βy) = αT(x) + βT(y).
    pub fn verify_linearity(
        &self,
        x: &DVector<f64>,
        y: &DVector<f64>,
        alpha: f64,
        beta: f64,
    ) -> bool {
        let lhs = self.apply(&(x * alpha + y * beta));
        let rhs = self.apply(x) * alpha + self.apply(y) * beta;
        (lhs - rhs).iter().all(|v| v.abs() < 1e-10)
    }

    /// Verify boundedness: ‖Tx‖ ≤ ‖T‖·‖x‖.
    pub fn verify_boundedness(&self, x: &DVector<f64>) -> bool {
        let op_norm = self.operator_norm(100);
        let tx_norm = compute_norm(&self.apply(x), &self.codomain_norm);
        let x_norm = compute_norm(x, &self.domain_norm);
        tx_norm <= op_norm * x_norm + 1e-8
    }
}

fn exponent(norm: &NormType) -> f64 {
    match norm {
        NormType::L1 => 1.0,
        NormType::L2 => 2.0,
        NormType::LInf => f64::INFINITY,
        NormType::Lp(p) => *p,
    }
}

/// Singular values, or `None` for a non-finite matrix or no convergence.
pub(crate) fn singular_values(m: &DMatrix<f64>) -> Option<Vec<f64>> {
    if m.iter().any(|v| !v.is_finite()) {
        return None;
    }
    if m.nrows() == 0 || m.ncols() == 0 {
        return Some(Vec::new());
    }
    let svd = m.clone().try_svd(false, false, f64::EPSILON, 10_000)?;
    Some(svd.singular_values.iter().copied().collect())
}

/// Number of singular values above 1e-10.
pub(crate) fn rank(m: &DMatrix<f64>) -> Option<usize> {
    Some(singular_values(m)?.iter().filter(|s| **s > 1e-10).count())
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_operator_apply() {
        let m = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 2.0]);
        let op = BoundedOperator::new(m, NormType::L2, NormType::L2);
        let x = DVector::from_vec(vec![3.0, 4.0]);
        let result = op.apply(&x);
        assert_relative_eq!(result[0], 3.0);
        assert_relative_eq!(result[1], 8.0);
    }

    #[test]
    fn test_operator_norm_l2_diagonal() {
        let m = DMatrix::from_row_slice(2, 2, &[3.0, 0.0, 0.0, 4.0]);
        let op = BoundedOperator::new(m, NormType::L2, NormType::L2);
        assert_relative_eq!(op.operator_norm_l2(), 4.0, epsilon = 1e-10);
    }

    #[test]
    fn test_linearity() {
        let m = DMatrix::from_row_slice(2, 2, &[1.0, 2.0, 3.0, 4.0]);
        let op = BoundedOperator::new(m, NormType::L2, NormType::L2);
        let x = DVector::from_vec(vec![1.0, 0.0]);
        let y = DVector::from_vec(vec![0.0, 1.0]);
        assert!(op.verify_linearity(&x, &y, 2.0, 3.0));
    }

    #[test]
    fn test_boundedness() {
        let m = DMatrix::from_row_slice(2, 2, &[1.0, 2.0, 3.0, 4.0]);
        let op = BoundedOperator::new(m, NormType::L2, NormType::L2);
        let x = DVector::from_vec(vec![1.0, 1.0]);
        assert!(op.verify_boundedness(&x));
    }

    #[test]
    fn test_identity_operator() {
        let id = BoundedOperator::identity(3, NormType::L2);
        let x = DVector::from_vec(vec![1.0, 2.0, 3.0]);
        let result = id.apply(&x);
        assert_relative_eq!(result[0], 1.0);
        assert_relative_eq!(result[1], 2.0);
        assert_relative_eq!(result[2], 3.0);
    }

    #[test]
    fn test_composition() {
        let a = BoundedOperator::new(
            DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 2.0]),
            NormType::L2,
            NormType::L2,
        );
        let b = BoundedOperator::new(
            DMatrix::from_row_slice(2, 2, &[2.0, 0.0, 0.0, 3.0]),
            NormType::L2,
            NormType::L2,
        );
        let c = a.compose(&b).unwrap();
        assert_relative_eq!(c.matrix[(0, 0)], 2.0);
        assert_relative_eq!(c.matrix[(1, 1)], 6.0);
    }

    #[test]
    fn test_zero_operator() {
        let z = BoundedOperator::zero(2, 3, NormType::L2, NormType::L2);
        let x = DVector::from_vec(vec![1.0, 2.0, 3.0]);
        let result = z.apply(&x);
        assert_relative_eq!(result[0], 0.0);
        assert_relative_eq!(result[1], 0.0);
    }

    #[test]
    fn test_scalar_mult_operator() {
        let m = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 1.0]);
        let op = BoundedOperator::new(m, NormType::L2, NormType::L2);
        let scaled = op.scale(3.0);
        assert_relative_eq!(scaled.matrix[(0, 0)], 3.0);
    }
}
