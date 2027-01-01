use lau_banach_agents::*;
use nalgebra::{DMatrix, DVector};

fn norms(v: &[f64], p: f64) -> f64 {
    if p.is_infinite() {
        v.iter().fold(0.0, |a, x| x.abs().max(a))
    } else {
        v.iter().map(|x| x.abs().powf(p)).sum::<f64>().powf(1.0 / p)
    }
}

#[test]
fn operator_norm_is_never_below_any_ratio() {
    let kinds = [
        (NormType::L1, 1.0),
        (NormType::L2, 2.0),
        (NormType::LInf, f64::INFINITY),
    ];
    let mut seed = 11u64;
    let mut next = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) % 7) as f64 - 3.0
    };
    for _ in 0..40 {
        let a = DMatrix::from_fn(3, 3, |_, _| next());
        for &(dom, p) in &kinds {
            for &(cod, q) in &kinds {
                if dom == NormType::L2 && cod == NormType::L2 {
                    continue;
                }
                let norm = BoundedOperator::new(a.clone(), dom, cod).operator_norm(1);
                let mut best: f64 = 0.0;
                for _ in 0..400 {
                    let x = DVector::from_fn(3, |_, _| next());
                    let n = norms(x.as_slice(), p);
                    if n > 0.0 {
                        best = best.max(norms((&a * &x).as_slice(), q) / n);
                    }
                }
                assert!(norm >= best - 1e-9, "{dom:?}->{cod:?}: {norm} < {best}");
            }
        }
    }
}

#[test]
fn contraction_is_judged_in_its_own_norm() {
    // max row sum 1.2: not a contraction for the max norm, though L2 norm < 1
    let a = DMatrix::from_row_slice(2, 2, &[0.6, 0.6, 0.0, 0.0]);
    let m = ContractionMapping::new(a, DVector::zeros(2), NormType::LInf);
    assert!((m.contraction_constant() - 1.2).abs() < 1e-12);
}

#[test]
fn dual_space_functionals_have_the_dual_norm() {
    let f = DualSpace::new(3, NormType::L1).functional(vec![1.0, -2.0, 1.0]);
    assert_eq!(f.dual_norm(), 2.0);
}

#[test]
fn nothing_is_not_evidence() {
    assert!(!CauchySequence::new(Vec::new()).is_cauchy(1.0));
    let limit = BanachElement::new(vec![0.0], NormType::L2);
    assert!(!check_strong_convergence(&[], &limit, 1.0));
    assert!(!MultiAgentSystem::new(Vec::new()).all_converge());
}

#[test]
fn a_functional_of_the_wrong_size_does_not_panic() {
    let f = LinearFunctional::new(vec![1.0, 1.0], NormType::L2);
    assert!(f.evaluate(&DVector::zeros(3)).is_nan());
}

#[test]
fn annihilator_of_a_line_in_space() {
    let line = vec![DVector::from_vec(vec![1.0, 1.0, 0.0])];
    let found = annihilator(&line, 3, NormType::L2).unwrap();
    assert_eq!(found.len(), 2);
    for f in &found {
        assert!(f.evaluate(&line[0]).abs() < 1e-12);
    }
    assert!(annihilator(&line, 4, NormType::L2).is_err());
}
