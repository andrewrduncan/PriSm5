//! The Metal device: a Metal 4 command queue, the residency set every allocation joins, the GPU's
//! capabilities, and timelines.
//!
//! Timelines are `MTLSharedEvent`s: the GPU signals and waits on values, and the host signals
//! and waits too, as the runtime does with its Vulkan timeline semaphores (batch progress, the
//! host-signalled `cpu_done`).

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTL4CommandBuffer, MTL4CommandQueue, MTLCreateSystemDefaultDevice, MTLDevice, MTLGPUFamily, MTLResidencySet, MTLResidencySetDescriptor, MTLSharedEvent,
};
use std::ptr::NonNull;

/// What the GPU offers that the backend chooses routes by (Metal Feature Set Tables).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Caps {
    /// The highest Apple GPU family (7: M1, 8: M2, 9: M3/M4, 10: M5).
    pub apple_family: u32,
    /// `vertex_value<T>` per-vertex fragment inputs (Apple10); otherwise mesh stages
    /// (`rdna::translate::mesh`).
    pub per_vertex_inputs: bool,
    /// Sampler LOD bias, min/max reduction and depth bounds in hardware (Apple10).
    pub sampler_lod_bias: bool,
    pub depth_bounds: bool,
    /// Placement sparse buffers and textures (Apple8).
    pub placement_sparse: bool,
}

impl Caps {
    pub fn of(dev: &ProtocolObject<dyn MTLDevice>) -> Caps {
        let fam = [(MTLGPUFamily::Apple10, 10), (MTLGPUFamily::Apple9, 9), (MTLGPUFamily::Apple8, 8), (MTLGPUFamily::Apple7, 7)];
        let apple_family = fam.iter().find(|(f, _)| dev.supportsFamily(*f)).map_or(0, |(_, n)| *n);
        Caps { apple_family, per_vertex_inputs: apple_family >= 10, sampler_lod_bias: apple_family >= 10, depth_bounds: apple_family >= 10, placement_sparse: apple_family >= 8 }
    }
}

pub struct Device {
    pub dev: Retained<ProtocolObject<dyn MTLDevice>>,
    pub queue: Retained<ProtocolObject<dyn MTL4CommandQueue>>,
    /// Ordered async compute (`DS_ASYNC_COMPUTE` 2 or more at boot, as on Vulkan): a second queue
    /// the compute rings' batches run on beside the main queue (`Queue::Compute`).
    pub compute_queue: Option<Retained<ProtocolObject<dyn MTL4CommandQueue>>>,
    /// Every buffer and texture the backend makes joins it; it is attached to the queue.
    pub residency: Retained<ProtocolObject<dyn MTLResidencySet>>,
    pub caps: Caps,
    pub name: String,
}

impl Device {
    /// The system's Metal device (Apple7 or later: Metal 4 command queues and argument tables).
    pub fn new() -> Result<Device, String> {
        let dev = MTLCreateSystemDefaultDevice().ok_or("no Metal device")?;
        let caps = Caps::of(&dev);
        let name = dev.name().to_string();
        if caps.apple_family < 7 {
            return Err(format!("{name}: an Apple7 or later GPU is needed (Metal 4)"));
        }
        let queue = dev.newMTL4CommandQueue().ok_or("no Metal 4 command queue")?;
        let rd = MTLResidencySetDescriptor::new();
        let residency = dev.newResidencySetWithDescriptor_error(&rd).map_err(|e| format!("residency set: {}", e.localizedDescription()))?;
        queue.addResidencySet(&residency);
        let compute_queue = if crate::gpu::tune::async_compute() >= 2 {
            let q = dev.newMTL4CommandQueue().ok_or("no Metal 4 command queue for async compute")?;
            q.addResidencySet(&residency);
            crate::info!("metal: ordered async compute: the compute rings' batches on a second queue");
            Some(q)
        } else {
            None
        };
        Ok(Device { dev, queue, compute_queue, residency, caps, name })
    }

    /// A new timeline at value 0.
    pub fn timeline(&self) -> Result<Timeline, String> {
        Ok(Timeline { event: self.dev.newSharedEvent().ok_or("no shared event")? })
    }

    /// Commits `cmds` after the GPU reaches every wait value, then signals.
    pub fn submit(&self, cmds: &[&ProtocolObject<dyn MTL4CommandBuffer>], waits: &[(&Timeline, u64)], signals: &[(&Timeline, u64)]) {
        for (t, v) in waits {
            self.queue.waitForEvent_value(t.event.as_ref(), *v);
        }
        if !cmds.is_empty() {
            let ptrs: Vec<NonNull<ProtocolObject<dyn MTL4CommandBuffer>>> = cmds.iter().map(|c| NonNull::from(*c)).collect();
            unsafe { self.queue.commit_count(NonNull::new(ptrs.as_ptr() as *mut _).unwrap(), ptrs.len()) };
        }
        for (t, v) in signals {
            self.queue.signalEvent_value(t.event.as_ref(), *v);
        }
    }
}

/// A timeline the GPU and the host signal and wait on.
pub struct Timeline {
    pub event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
}

impl Timeline {
    pub fn value(&self) -> u64 {
        self.event.signaledValue()
    }

    /// Signals `v` from the host.
    pub fn host_signal(&self, v: u64) {
        self.event.setSignaledValue(v);
    }

    /// Waits on the host until the timeline reaches `v`; false after `timeout_ms`.
    pub fn wait(&self, v: u64, timeout_ms: u64) -> bool {
        self.event.waitUntilSignaledValue_timeoutMS(v, timeout_ms)
    }
}

// The event and queue are thread-safe Metal objects.
unsafe impl Send for Device {}
unsafe impl Sync for Device {}
unsafe impl Send for Timeline {}
unsafe impl Sync for Timeline {}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_foundation::NSString;
    use objc2_metal::{
        MTL4ArgumentTable, MTL4ArgumentTableDescriptor, MTL4CommandEncoder, MTL4ComputeCommandEncoder, MTLBuffer, MTLCompileOptions, MTLLanguageVersion, MTLLibrary, MTLResourceOptions, MTLSize,
    };

    /// A Metal 4 round trip: a kernel writes through a buffer bound in an argument table, the
    /// queue signals a timeline, the host waits on it and reads the result.
    #[test]
    fn metal4_dispatch_and_timeline() {
        let d = Device::new().expect("device");
        assert!(d.caps.apple_family >= 7, "{:?}", d.caps);
        let opts = MTLCompileOptions::new();
        opts.setLanguageVersion(MTLLanguageVersion::Version3_1);
        let src = "#include <metal_stdlib>\nusing namespace metal;\nkernel void k(device uint* out [[buffer(0)]], uint i [[thread_position_in_grid]]) { out[i] = i * 3u + 42u; }";
        let lib = d.dev.newLibraryWithSource_options_error(&NSString::from_str(src), Some(&opts)).expect("library");
        let f = lib.newFunctionWithName(&NSString::from_str("k")).expect("function");
        let ps = d.dev.newComputePipelineStateWithFunction_error(&f).expect("pipeline");
        let buf = d.dev.newBufferWithLength_options(64 * 4, MTLResourceOptions::StorageModeShared).expect("buffer");
        d.residency.addAllocation(buf.as_ref());
        d.residency.commit();
        let atd = MTL4ArgumentTableDescriptor::new();
        atd.setMaxBufferBindCount(1);
        let table = d.dev.newArgumentTableWithDescriptor_error(&atd).expect("argument table");
        unsafe { table.setAddress_atIndex(buf.gpuAddress(), 0) };
        let alloc = d.dev.newCommandAllocator().expect("allocator");
        let cb = d.dev.newCommandBuffer().expect("command buffer");
        cb.beginCommandBufferWithAllocator(&alloc);
        let enc = cb.computeCommandEncoder().expect("encoder");
        enc.setComputePipelineState(&ps);
        enc.setArgumentTable(Some(&table));
        enc.dispatchThreads_threadsPerThreadgroup(MTLSize { width: 64, height: 1, depth: 1 }, MTLSize { width: 64, height: 1, depth: 1 });
        enc.endEncoding();
        cb.endCommandBuffer();
        let t = d.timeline().expect("timeline");
        let host = d.timeline().expect("timeline");
        // The GPU waits for a host signal before running (the runtime's cpu_done).
        d.submit(&[&cb], &[(&host, 1)], &[(&t, 7)]);
        assert!(!t.wait(7, 50), "ran before the host signalled");
        host.host_signal(1);
        assert!(t.wait(7, 5000), "timeline not signalled");
        assert_eq!(t.value(), 7);
        let out = unsafe { std::slice::from_raw_parts(buf.contents().as_ptr() as *const u32, 64) };
        for (i, v) in out.iter().enumerate() {
            assert_eq!(*v, i as u32 * 3 + 42);
        }
    }
}
