pub mod dual;
pub mod tdclm;

pub use dual::{dual_step_parallel, dual_step_parallel_chunked};
pub use tdclm::{tdclm_step_parallel, tdclm_step_parallel_chunked};

// 64K elements (~256 KB per f32 buffer) keeps working sets L2/L3-resident and saturates multi-core CPUs.
pub const ELEM_CHUNK_SIZE: usize = 65_536;
