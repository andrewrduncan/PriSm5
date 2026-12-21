//! The Metal device and a command queue per guest queue: where [`Gpu::execute`]'s work goes.
//! The recorder (draws, dispatches) comes next; until then a span of GPU work is an empty
//! command buffer, committed and waited for, so the path and its timings are real.

use crate::queue::Gpu;
use gpu_backend::{QueueId, WorkList};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLCommandBuffer, MTLCommandQueue, MTLCreateSystemDefaultDevice, MTLDevice};
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Mutex;

type Device = Retained<ProtocolObject<dyn MTLDevice>>;
type CommandQueue = Retained<ProtocolObject<dyn MTLCommandQueue>>;

pub struct MetalGpu {
    device: Device,
    queues: Mutex<HashMap<QueueId, CommandQueue>>,
}

// (Metal devices and command queues are thread-safe.)
unsafe impl Send for MetalGpu {}
unsafe impl Sync for MetalGpu {}

impl MetalGpu {
    pub fn open() -> Result<MetalGpu, String> {
        let device = MTLCreateSystemDefaultDevice().ok_or("no Metal device")?;
        Ok(MetalGpu { device, queues: Mutex::new(HashMap::new()) })
    }

    pub fn name(&self) -> String {
        self.device.name().to_string()
    }

    /// Recommended working set and what is allocated now, in bytes.
    pub fn memory(&self) -> (u64, u64) {
        (self.device.recommendedMaxWorkingSetSize(), self.device.currentAllocatedSize() as u64)
    }

    fn queue(&self, q: QueueId) -> CommandQueue {
        let mut queues = self.queues.lock().unwrap();
        queues.entry(q).or_insert_with(|| self.device.newCommandQueue().expect("a Metal command queue")).clone()
    }
}

impl Gpu for MetalGpu {
    fn execute(&self, queue: QueueId, _list: &WorkList, _nodes: Range<usize>) {
        let cb = self.queue(queue).commandBuffer().expect("a Metal command buffer");
        cb.commit();
        cb.waitUntilCompleted();
    }
}
