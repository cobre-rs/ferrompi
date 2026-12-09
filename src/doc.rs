//! Long-form documentation for ferrompi.
//!
//! This module embeds the Markdown files from the `docs/` directory directly
//! into rustdoc via `#[doc = include_str!(...)]`. Each sub-module corresponds
//! to one documentation artifact. The same content is available as plain
//! Markdown on GitHub at `docs/` and `docs/adr/`; see [`docs/README.md`] for
//! a navigable index with relative-link support.
//!
//! [`docs/README.md`]: https://github.com/cobre-rs/ferrompi/blob/main/docs/README.md
//!
//! The tutorial, which teaches MPI through ferrompi programs, is HTML rather
//! than Markdown, so it is not embedded here. It is published beside this API
//! reference at <https://cobre-rs.github.io/ferrompi/tutorial/>.

#[doc = include_str!("../docs/architecture.md")]
pub mod architecture {}

#[doc = include_str!("../docs/migrating-from-rsmpi.md")]
#[allow(
    clippy::doc_overindented_list_items,
    reason = "the Migration Checklist aligns its continuation lines under the task-list text"
)]
pub mod migrating_from_rsmpi {}

#[doc = include_str!("../docs/migrating-0.6-to-0.7.md")]
pub mod migrating_0_6_to_0_7 {}

#[doc = include_str!("../docs/mpi-compatibility.md")]
pub mod mpi_compatibility {}

#[doc = include_str!("../docs/adr/0001-why-c-wrapper.md")]
pub mod adr_0001_why_c_wrapper {}

#[doc = include_str!("../docs/adr/0002-handle-tables.md")]
pub mod adr_0002_handle_tables {}

#[doc = include_str!("../docs/adr/0003-generic-mpi-datatype.md")]
pub mod adr_0003_generic_mpi_datatype {}

#[doc = include_str!("../docs/adr/0004-persistent-collective-approach.md")]
pub mod adr_0004_persistent_collective_approach {}

#[doc = include_str!("../docs/adr/0005-mpi-op-create.md")]
pub mod adr_0005_mpi_op_create {}

#[doc = include_str!("../docs/adr/0006-mpi5-abi-direction.md")]
pub mod adr_0006_mpi5_abi_direction {}

#[doc = include_str!("../docs/adr/0007-buffer-safety-and-handle-lifetimes.md")]
pub mod adr_0007_buffer_safety_and_handle_lifetimes {}

#[doc = include_str!("../docs/adr/0008-window-memory-access-model.md")]
pub mod adr_0008_window_memory_access_model {}

#[doc = include_str!("../docs/adr/0009-by-value-handles.md")]
pub mod adr_0009_by_value_handles {}
