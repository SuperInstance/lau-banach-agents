//! # lau-banach-agents
//!
//! Banach space theory for agents — the functional analysis framework.
//!
//! Provides core structures and theorems from functional analysis:
//! - Banach spaces (complete normed vector spaces)
//! - Bounded linear operators
//! - Banach fixed point theorem (contractions)
//! - Hahn-Banach theorem (functional extension & separation)
//! - Open mapping theorem
//! - Closed graph theorem
//! - Uniform boundedness principle
//! - Dual spaces and weak topology
//! - Riesz representation (Lᵖ duality)
//! - Spectral theory for bounded operators
//! - Application: iterative agent learning convergence

// `!(x >= 1.0)` is used on purpose: it also rejects NaN
#![allow(clippy::neg_cmp_op_on_partial_ord)]

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

pub mod agent_learning;
pub mod banach_space;
pub mod bounded_operator;
pub mod closed_graph;
pub mod dual_space;
pub mod fixed_point;
pub mod hahn_banach;
pub mod open_mapping;
pub mod riesz_representation;
pub mod spectral;
pub mod uniform_boundedness;
pub mod weak_topology;

pub use agent_learning::*;
pub use banach_space::*;
pub use bounded_operator::*;
pub use closed_graph::*;
pub use dual_space::*;
pub use fixed_point::*;
pub use hahn_banach::*;
pub use open_mapping::*;
pub use riesz_representation::*;
pub use spectral::*;
pub use uniform_boundedness::*;
pub use weak_topology::*;
