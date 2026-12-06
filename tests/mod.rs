//! Run each Burn configuration in a fresh process; registration and stats are process-wide.

use mini_neptune::{install, stats};

mod utils;

mod attention;
mod normalization;
mod precision;
mod sampling;
mod softmax;
