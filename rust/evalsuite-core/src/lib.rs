//! Compiled kernels of EvalSuite.
//!
//! Every function here is a direct port of a reference implementation in the `evalsuite` Python package and is
//! tested to return exactly the same result: same counts, same tie-breaks and, where floating point is involved,
//! the same operations in the same order. Words are passed as integer ids (the caller maps each distinct token
//! to an id), characters as Unicode code points.

pub mod agreement;
pub mod coco;
pub mod curve;
pub mod groups;
pub mod hash;
pub mod kdtree;
pub mod meteor;
pub mod permutation;
pub mod qa;
pub mod rank;
pub mod ranks;
pub mod resample;
pub mod special;
pub mod surface;
pub mod survival;
pub mod ter;
pub mod text;
pub mod transport;
