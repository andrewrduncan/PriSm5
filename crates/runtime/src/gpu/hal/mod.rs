//! The backend-neutral GPU interface (docs/gpu-backends.md).
//!
//! The emulation core (command processors, `exec`, `images`, `fe2`, `resident` ...) describes its
//! GPU work with the types here; a backend turns them into its API. The backend is chosen at
//! compile time (`backend`): Vulkan on Linux and Windows. macOS uses the Vulkan backend (on
//! MoltenVK) until the Metal backend lands.
//!
//! The migration is incremental: an area of the core moves onto `hal` one step at a time, and the
//! Vulkan backend emits exactly what that area recorded before. Until every area has moved, parts
//! of the interface have no users yet.
#![allow(dead_code)]

/// A set of flags with named members (`Stages`, `Access`, `BufUsage` ...).
macro_rules! flag_set {
    ($(#[$doc:meta])* $name:ident { $($(#[$fdoc:meta])* $flag:ident = $bit:expr,)* }) => {
        $(#[$doc])*
        #[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
        pub struct $name(u32);
        impl $name {
            $($(#[$fdoc])* pub const $flag: Self = Self(1 << $bit);)*
            pub const fn empty() -> Self { Self(0) }
            pub const fn bits(self) -> u32 { self.0 }
            pub const fn is_empty(self) -> bool { self.0 == 0 }
            pub const fn contains(self, other: Self) -> bool { self.0 & other.0 == other.0 }
            pub const fn intersects(self, other: Self) -> bool { self.0 & other.0 != 0 }
            pub const fn union(self, other: Self) -> Self { Self(self.0 | other.0) }
            /// Every flag with its name, for backends' tables and for `Debug`.
            pub const ALL_FLAGS: &[(&str, Self)] = &[$((stringify!($flag), Self::$flag),)*];
        }
        impl std::ops::BitOr for $name {
            type Output = Self;
            fn bitor(self, o: Self) -> Self { Self(self.0 | o.0) }
        }
        impl std::ops::BitOrAssign for $name {
            fn bitor_assign(&mut self, o: Self) { self.0 |= o.0 }
        }
        impl std::fmt::Debug for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                let names: Vec<&str> = Self::ALL_FLAGS.iter().filter(|(_, v)| self.contains(*v)).map(|(n, _)| *n).collect();
                write!(f, "{}({})", stringify!($name), if names.is_empty() { "empty".to_string() } else { names.join(" | ") })
            }
        }
    };
}

mod api;
mod api_gpu;
mod bind;
mod format;
mod state;
mod sync;
pub use api::*;
pub use api_gpu::*;
pub use bind::DescKind;
pub use format::Format;
pub use state::*;
pub use sync::*;

#[cfg(gpu_vulkan)]
pub mod vulkan;
#[cfg(gpu_vulkan)]
mod vulkan_gpu;
#[cfg(all(unix, gpu_vulkan))]
pub(crate) mod gfx_replay;

#[cfg(gpu_vulkan)]
pub use vulkan as backend;
/// The selected backend (`Backend` implementation).
#[cfg(gpu_vulkan)]
pub type B = backend::Vulkan;
#[cfg(gpu_vulkan)]
pub use vulkan::loads_without_format;

#[cfg(gpu_metal)]
pub mod metal;
#[cfg(gpu_metal)]
pub use metal::backend;
/// The selected backend (`Backend` implementation).
#[cfg(gpu_metal)]
pub type B = backend::Metal;
/// Whether a storage image view of `f` can be loaded from by a program that names no format
/// (Metal's textures carry their own).
#[cfg(gpu_metal)]
pub fn loads_without_format(_f: Format) -> bool {
    true
}

mod cmd;
pub use cmd::*;

/// A range of a buffer bound to a shader (`buffer`, `offset`, `range`).
pub type BufferRange = <B as GpuBackend>::BufferRange;
/// An image view or a sampler bound to a shader.
pub type ImageBinding = <B as GpuBackend>::ImageBinding;

/// A sampled or storage image binding of `view`.
#[inline]
pub fn buffer_range(buffer: Buffer, offset: u64, range: u64) -> BufferRange {
    <B as GpuBackend>::buffer_range(buffer, offset, range)
}

#[inline]
pub fn image_binding(view: ImageView) -> ImageBinding {
    <B as GpuBackend>::image_binding(view)
}

/// A sampler binding.
#[inline]
pub fn sampler_binding(sampler: Sampler) -> ImageBinding {
    <B as GpuBackend>::sampler_binding(sampler)
}

#[inline]
pub fn binding_view(b: &ImageBinding) -> ImageView {
    <B as GpuBackend>::binding_view(b)
}

/// `GpuBackend::set_binding_view`.
#[inline]
pub fn set_binding_view(b: &mut ImageBinding, view: ImageView, shader_access: bool) {
    <B as GpuBackend>::set_binding_view(b, view, shader_access)
}

#[inline]
pub fn binding_key(b: &ImageBinding) -> [u64; 3] {
    <B as GpuBackend>::binding_key(b)
}

/// A handle's raw value (logs, hashing, signatures), and back (tests that need distinct
/// handles without objects behind them).
pub trait AsRaw: Sized {
    fn as_raw(self) -> u64;
    fn from_raw(raw: u64) -> Self;
}

impl<T: ash::vk::Handle> AsRaw for T {
    fn as_raw(self) -> u64 {
        ash::vk::Handle::as_raw(self)
    }
    fn from_raw(raw: u64) -> Self {
        <T as ash::vk::Handle>::from_raw(raw)
    }
}

/// The size meaning "to the end of the buffer" (fills, buffer ranges).
pub const WHOLE_SIZE: u64 = u64::MAX;
