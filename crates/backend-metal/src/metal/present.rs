//! GPU display-buffer conversion and spatial scaling.
use super::*;
use gpu_backend::{PresentResult, Ticket};
use objc2::{
    msg_send,
    runtime::{AnyClass, AnyObject},
};

use objc2_core_graphics::{CGColorSpace, kCGColorSpaceITUR_2100_PQ, kCGColorSpaceSRGB};
use objc2_quartz_core::{CAMetalDrawable, CAMetalLayer};

/// The guest pixel packing. The registered VideoOut format also selects
/// whether the drawable uses SDR or PQ BT.2020.
#[derive(Clone, Copy, Debug)]
#[repr(u32)]
pub enum DisplayFormat {
    Rgba8Srgb,
    Bgra8Srgb,
    B10G11R11,
    A2R10G10B10,
    A2B10G10R10,
}

#[derive(Clone, Copy, Debug)]
pub struct DisplaySurface {
    pub width: u32,
    pub height: u32,
    /// gfx10 thin swizzle mode (zero for linear).
    pub swizzle: u32,
    /// Registered row pitch in pixels. Zero uses the gfx10 default.
    pub pitch: u32,
    pub format: DisplayFormat,
}

#[derive(Clone, Copy)]
pub(super) struct RenderedColor {
    pub generation: u64,
    pub width: u32,
    pub height: u32,
    pub swizzle: u32,
    pub format: Option<DisplayFormat>,
}

type Texture = Retained<ProtocolObject<dyn MTLTexture>>;
type Event = Retained<ProtocolObject<dyn MTLSharedEvent>>;
type Command = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

#[link(name = "MetalFX", kind = "framework")]
unsafe extern "C" {}
const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void unpack(device const uint* src [[buffer(0)]], constant uint* a [[buffer(1)]],
                   constant ulong* pattern [[buffer(2)]], texture2d<float, access::write> out [[texture(0)]],
                   uint2 p [[thread_position_in_grid]]) {
    if (p.x >= out.get_width() || p.y >= out.get_height()) return;
    uint offset;
    if (a[0] == 0) offset = (p.y * a[1] + p.x) * 4;
    else {
        uint inner = 0;
        for (uint bit = 0; bit < a[4]; ++bit) {
            ulong m = pattern[bit];
            inner |= ((popcount(uint(m & 65535) & p.x) + popcount(uint((m >> 16) & 65535) & p.y)) & 1) << bit;
        }
        offset = (((p.y / a[3]) * (a[1] / a[2]) + p.x / a[2]) << a[4]) + inner;
    }
    uint v = src[offset / 4];
    float4 c;
    if (a[5] == 2) c = float4(float(as_type<half>(ushort((v & 2047) << 4))),
        float(as_type<half>(ushort(((v >> 11) & 2047) << 4))),
        float(as_type<half>(ushort(((v >> 22) & 1023) << 5))), 1);
    else if (a[5] >= 3) {
        c = float4(float3(v & 1023, (v >> 10) & 1023, (v >> 20) & 1023) / 1023., float(v >> 30) / 3.);
        if (a[5] == 3) c = c.bgra;
    } else {
        c = float4(v & 255, (v >> 8) & 255, (v >> 16) & 255, v >> 24) / 255.;
        if (a[5] == 1) c = c.bgra;
    }
    out.write(c, p);
}
kernel void unpack_owned(texture2d<float, access::read> src [[texture(1)]],
                         texture2d<float, access::write> out [[texture(0)]],
                         constant uint& swap_rb [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {
    if (p.x >= out.get_width() || p.y >= out.get_height()) return;
    float4 c = src.read(p);
    out.write(swap_rb ? c.bgra : c, p);
}
struct V { float4 pos [[position]]; float2 uv; };
vertex V vs(uint i [[vertex_id]]) {
    float2 p = float2((i << 1) & 2, i & 2);
    return {float4(p.x * 2 - 1, 1 - p.y * 2, 0, 1), p};
}
fragment float4 fs(V v [[stage_in]], texture2d<float> tex [[texture(0)]]) {
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    return tex.sample(s, v.uv);
}
"#;

pub(super) struct Presenter {
    queue: CommandQueue,
    library: archive::Library,
    unpack: Pipeline,
    unpack_owned: Pipeline,
    busy: std::sync::atomic::AtomicBool,
    render: Mutex<HashMap<MTLPixelFormat, Retained<ProtocolObject<dyn MTLRenderPipelineState>>>>,
    scaler: Mutex<Option<([usize; 4], Option<Retained<AnyObject>>)>>,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl Presenter {
    pub(super) fn new(device: &Device) -> Result<Self, String> {
        let queue = device.newCommandQueue().ok_or("present queue")?;
        let library = device
            .newLibraryWithSource_options_error(
                &NSString::from_str(SOURCE),
                Some(&compile_options()),
            )
            .map_err(|e| e.localizedDescription().to_string())?;
        let pipeline = |name: &str| {
            let function = library.newFunctionWithName(&NSString::from_str(name))
                .ok_or_else(|| format!("{name} function"))?;
            device.newComputePipelineStateWithFunction_error(&function)
                .map_err(|e| e.localizedDescription().to_string())
        };
        let unpack = pipeline("unpack")?;
        let unpack_owned = pipeline("unpack_owned")?;
        Ok(Self {
            queue,
            library,
            unpack,
            unpack_owned,
            busy: Default::default(),
            render: Mutex::default(),
            scaler: Mutex::default(),
            worker: Mutex::default(),
        })
    }

    fn texture(device: &Device, w: usize, h: usize) -> Option<Texture> {
        let desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::RGBA16Float,
                w,
                h,
                false,
            )
        };
        desc.setStorageMode(MTLStorageMode::Private);
        desc.setUsage(
            MTLTextureUsage::ShaderRead
                | MTLTextureUsage::ShaderWrite
                | MTLTextureUsage::RenderTarget,
        );
        device.newTextureWithDescriptor(&desc)
    }

    fn spatial_scaler(device: &Device, dimensions: [usize; 4]) -> Option<Retained<AnyObject>> {
        let [iw, ih, ow, oh] = dimensions;
        let class = AnyClass::get(c"MTLFXSpatialScalerDescriptor")?;
        unsafe {
            let supported: bool = msg_send![class, supportsDevice: &**device];
            if !supported {
                return None;
            }
            let desc: Retained<AnyObject> = msg_send![class, new];
            let _: () = msg_send![&*desc, setInputWidth: iw];
            let _: () = msg_send![&*desc, setInputHeight: ih];
            let _: () = msg_send![&*desc, setOutputWidth: ow];
            let _: () = msg_send![&*desc, setOutputHeight: oh];
            let _: () = msg_send![&*desc, setColorTextureFormat: MTLPixelFormat::RGBA16Float];
            let _: () = msg_send![&*desc, setOutputTextureFormat: MTLPixelFormat::RGBA16Float];
            // The input stores the perceptually encoded display signal, including PQ.
            let _: () = msg_send![&*desc, setColorProcessingMode: 0isize];
            msg_send![&*desc, newSpatialScalerWithDevice: &**device]
        }
    }

    fn spatial(
        &self,
        device: &Device,
        cb: &Command,
        input: &Texture,
        w: usize,
        h: usize,
    ) -> Option<Texture> {
        if w < input.width() || h < input.height() || (w == input.width() && h == input.height()) {
            return None;
        }
        let dimensions = [input.width(), input.height(), w, h];
        let mut cached = self.scaler.lock().unwrap();
        if cached.as_ref().is_none_or(|(key, _)| *key != dimensions) {
            *cached = Some((dimensions, Self::spatial_scaler(device, dimensions)));
        }
        let scaler = cached.as_ref()?.1.as_ref()?;
        let output = Self::texture(device, w, h)?;
        unsafe {
            let input_usage: MTLTextureUsage = msg_send![&**scaler, colorTextureUsage];
            let output_usage: MTLTextureUsage = msg_send![&**scaler, outputTextureUsage];
            if !input.usage().contains(input_usage) || !output.usage().contains(output_usage) {
                return None;
            }
            let _: () = msg_send![&**scaler, setInputContentWidth: input.width()];
            let _: () = msg_send![&**scaler, setInputContentHeight: input.height()];
            let _: () = msg_send![&**scaler, setColorTexture: &**input];
            let _: () = msg_send![&**scaler, setOutputTexture: &*output];
            let _: () = msg_send![&**scaler, encodeToCommandBuffer: &**cb];
        }
        Some(output)
    }

    pub(super) fn shut_down(&self) {
        if let Some(worker) = self.worker.lock().unwrap().take() {
            let _ = worker.join();
        }
        // Only shutdown drains the present queue. Flip submission never waits.
        if let Some(cb) = self.queue.commandBuffer() {
            cb.commit();
            cb.waitUntilCompleted();
        }
    }
}

impl MetalGpu {
    pub(super) fn event(&self, queue: QueueId) -> Event {
        self.events
            .lock()
            .unwrap()
            .entry(queue)
            .or_insert_with(|| self.device.newSharedEvent().expect("shared event"))
            .clone()
    }

    /// Encode a flip into an offscreen texture or a drawable. Caller commits the returned buffer.
    pub fn encode_present(
        &self,
        address: u64,
        mut surface: DisplaySurface,
        target: &ProtocolObject<dyn MTLTexture>,
        after: Ticket,
        metalfx: bool,
    ) -> Result<(Command, bool), String> {
        let regions = self.regions.lock().unwrap();
        // The registered VideoOut format sets the output color space. The
        // matching CB_COLOR attachment describes the actual source bytes.
        let last_render = self.rendered_colors.lock().unwrap().get(&address).copied();
        if let Some(color) = last_render.filter(|color| {
            (color.width, color.height) == (surface.width, surface.height)
                && regions.find(address, 1).is_some_and(|(_, region)| region.generation == color.generation)
        }) && let Some(format) = color.format {
            surface.swizzle = color.swizzle;
            surface.format = format;
            surface.pitch = 0;
        }
        let DisplaySurface {
            width,
            height,
            swizzle,
            pitch,
            format,
        } = surface;
        if width == 0 || height == 0 || width > 16384 || height > 16384 || address % 4 != 0 {
            return Err("invalid display surface".into());
        }
        if pitch != 0 && (pitch < width || pitch > 16384) {
            return Err("display pitch".into());
        }
        let layout = crate::tiling::layout(swizzle, 2, width.max(pitch), height, 1)
            .ok_or("display tiling")?;
        let pitch = if swizzle == 0 && pitch != 0 {
            pitch
        } else {
            layout.mips[0].pitch
        };
        if pitch < width {
            return Err("display pitch".into());
        }
        let bytes = if swizzle == 0 {
            pitch as u64 * height as u64 * 4
        } else {
            layout.slice_size
        };
        let (base, region) = regions.find(address, 1).ok_or("unmapped display buffer")?;
        let mut images = self.images.lock().unwrap();
        let owned = images.display_image(address, region.generation, width, height, swizzle);
        let buffer = if owned.is_some() {
            None
        } else {
            if bytes > region.size - (address - base) {
                return Err("unmapped display buffer".into());
            }
            let visible = address..address + bytes;
            if images.overlaps_owned(&visible) {
                let mut resolve = Span::new(self, QueueId(u32::MAX));
                images.give_back(&mut resolve, &visible, image::GiveBack::DisplayRead)?;
                resolve.finish_buffer("display image materialization")?;
            }
            Some((region.buffer.clone(), (address - base) as usize))
        };
        drop(images);
        drop(regions);
        let p = &self.presenter;
        let cb = p.queue.commandBuffer().ok_or("present command buffer")?;
        if after.seq != 0 {
            cb.encodeWaitForEvent_value(
                ProtocolObject::from_ref(&*self.event(after.queue)),
                after.seq,
            );
        }
        if let Some((_, Some(ready), _)) = &owned && ready.event.signaledValue() < ready.value {
            cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*ready.event), ready.value);
        }
        let input = Presenter::texture(&self.device, width as usize, height as usize)
            .ok_or("display texture")?;
        let encoder = cb
            .computeCommandEncoder()
            .ok_or("display compute encoder")?;
        if let Some((owned, _, native_bgra)) = owned {
            encoder.setComputePipelineState(&p.unpack_owned);
            let swap_rb = u32::from(matches!(format, DisplayFormat::Bgra8Srgb | DisplayFormat::A2R10G10B10) != native_bgra);
            unsafe {
                encoder.setTexture_atIndex(Some(&owned), 1);
                encoder.setBytes_length_atIndex(NonNull::from(&swap_rb).cast(), 4, 1);
            }
        } else {
            encoder.setComputePipelineState(&p.unpack);
            let (buffer, offset) = buffer.as_ref().ok_or("display source buffer")?;
            let args = [
                swizzle, pitch, layout.block_w, layout.block_h, layout.block_log2, format as u32,
            ];
            let pattern = crate::tiling::pattern(swizzle, 2).unwrap_or([0; 20]);
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(buffer), *offset, 0);
                encoder.setBytes_length_atIndex(NonNull::from(&args).cast(), std::mem::size_of_val(&args), 1);
                encoder.setBytes_length_atIndex(NonNull::from(&pattern).cast(), std::mem::size_of_val(&pattern), 2);
            }
        }
        unsafe { encoder.setTexture_atIndex(Some(&input), 0) };
        encoder.dispatchThreads_threadsPerThreadgroup(size([width, height, 1]), size([8, 8, 1]));
        encoder.endEncoding();
        let tw = target.width();
        let th = target.height();
        let (fw, fh) = if width as usize * th > tw * height as usize {
            (tw, (tw * height as usize / width as usize).max(1))
        } else {
            ((th * width as usize / height as usize).max(1), th)
        };
        let scaled = if metalfx {
            p.spatial(&self.device, &cb, &input, fw, fh)
        } else {
            None
        };
        let used_metalfx = scaled.is_some();
        let input = scaled.unwrap_or(input);
        let pipeline = {
            let mut cache = p.render.lock().unwrap();
            if let Some(pipeline) = cache.get(&target.pixelFormat()) {
                pipeline.clone()
            } else {
                let desc = MTLRenderPipelineDescriptor::new();
                desc.setVertexFunction(
                    p.library
                        .newFunctionWithName(&NSString::from_str("vs"))
                        .as_deref(),
                );
                desc.setFragmentFunction(
                    p.library
                        .newFunctionWithName(&NSString::from_str("fs"))
                        .as_deref(),
                );
                unsafe { desc.colorAttachments().objectAtIndexedSubscript(0) }
                    .setPixelFormat(target.pixelFormat());
                let pipeline = self
                    .device
                    .newRenderPipelineStateWithDescriptor_error(&desc)
                    .map_err(|e| e.localizedDescription().to_string())?;
                cache.insert(target.pixelFormat(), pipeline.clone());
                pipeline
            }
        };
        let pass = MTLRenderPassDescriptor::new();
        let color = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
        color.setTexture(Some(target));
        color.setLoadAction(MTLLoadAction::Clear);
        color.setClearColor(MTLClearColor {
            red: 0.,
            green: 0.,
            blue: 0.,
            alpha: 1.,
        });
        color.setStoreAction(MTLStoreAction::Store);
        let encoder = cb
            .renderCommandEncoderWithDescriptor(&pass)
            .ok_or("display render encoder")?;
        encoder.setRenderPipelineState(&pipeline);
        encoder.setViewport(MTLViewport {
            originX: ((tw - fw) / 2) as f64,
            originY: ((th - fh) / 2) as f64,
            width: fw as f64,
            height: fh as f64,
            znear: 0.,
            zfar: 1.,
        });
        unsafe {
            encoder.setFragmentTexture_atIndex(Some(&input), 0);
        }
        unsafe {
            encoder.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
        }
        encoder.endEncoding();
        Ok((cb, used_metalfx))
    }

    /// Read the display conversion into an RGBA8 texture for the runtime screenshot.
    pub fn screenshot(&self, address: u64, surface: DisplaySurface) -> Result<Vec<u8>, String> {
        autoreleasepool(|_| {
            let (w, h) = (surface.width as usize, surface.height as usize);
            let desc = unsafe {
                MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                    MTLPixelFormat::RGBA8Unorm, w, h, false)
            };
            desc.setStorageMode(MTLStorageMode::Shared);
            desc.setUsage(MTLTextureUsage::RenderTarget);
            let target = self.device.newTextureWithDescriptor(&desc).ok_or("screenshot texture")?;
            let (cb, _) = self.encode_present(address, surface, &target, Ticket::global(0), false)?;
            cb.commit();
            cb.waitUntilCompleted();
            if cb.status() != MTLCommandBufferStatus::Completed { return Err("Metal screenshot command failed".into()); }
            let mut bytes = vec![0u8; w * h * 4];
            unsafe {
                target.getBytes_bytesPerRow_fromRegion_mipmapLevel(
                    NonNull::new(bytes.as_mut_ptr().cast()).unwrap(), w * 4,
                    MTLRegion { origin: MTLOrigin { x: 0, y: 0, z: 0 }, size: MTLSize { width: w, height: h, depth: 1 } }, 0);
            }
            Ok(bytes)
        })
    }

    pub(super) fn submit_layer(
        self: Arc<Self>,
        address: u64,
        surface: DisplaySurface,
        layer: Retained<CAMetalLayer>,
        after: Ticket,
    ) -> PresentResult {
        use std::sync::atomic::Ordering;
        if self.presenter.busy.swap(true, Ordering::AcqRel) {
            return PresentResult::Deferred;
        }
        // CAMetalLayer's nextDrawable can wait for the display. Keep it on the
        // presentation worker, and bound the number of pending frames.
        struct Layer(Retained<CAMetalLayer>);
        // CAMetalLayer permits drawable acquisition from a rendering thread.
        unsafe impl Send for Layer {}
        impl Layer {
            fn show(self, gpu: &MetalGpu, address: u64, surface: DisplaySurface, after: Ticket) {
                gpu.present_layer(address, surface, self.0, after);
            }
        }
        let layer = Layer(layer);
        let gpu = self.clone();
        let mut worker = self.presenter.worker.lock().unwrap();
        match std::thread::Builder::new()
            .name("metal-present".into())
            .spawn(move || {
                layer.show(&gpu, address, surface, after);
                gpu.presenter.busy.store(false, Ordering::Release);
            }) {
            Ok(thread) => *worker = Some(thread),
            Err(_) => {
                self.presenter.busy.store(false, Ordering::Release);
                return PresentResult::Failed;
            }
        }
        PresentResult::Presented
    }

    fn present_layer(
        &self,
        address: u64,
        surface: DisplaySurface,
        layer: Retained<CAMetalLayer>,
        after: Ticket,
    ) -> PresentResult {
        // The scene can be presented before the recorder reaches its last
        // drawing command. Resolve the owned display image after its ticket.
        if after.seq != 0 && !self.event(after.queue).waitUntilSignaledValue_timeoutMS(after.seq, 30_000) {
            return PresentResult::Deferred;
        }
        autoreleasepool(|_| {
            let hdr = matches!(
                surface.format,
                DisplayFormat::A2R10G10B10 | DisplayFormat::A2B10G10R10
            );
            if layer.device().as_deref() != Some(&*self.device) {
                layer.setDevice(Some(&self.device));
            }
            let format = if hdr {
                MTLPixelFormat::RGB10A2Unorm
            } else {
                MTLPixelFormat::BGRA8Unorm
            };
            if layer.pixelFormat() != format {
                layer.setPixelFormat(format);
            }
            let name = unsafe {
                if hdr {
                    kCGColorSpaceITUR_2100_PQ
                } else {
                    kCGColorSpaceSRGB
                }
            };
            let previous = layer.colorspace();
            if CGColorSpace::get_name(previous.as_deref()).as_deref() != Some(name) {
                let space = CGColorSpace::with_name(Some(name));
                layer.setColorspace(space.as_deref());
            }
            if layer.wantsExtendedDynamicRangeContent() != hdr {
                layer.setWantsExtendedDynamicRangeContent(hdr);
            }
            let Some(drawable) = layer.nextDrawable() else {
                return PresentResult::Deferred;
            };
            let target = drawable.texture();
            match self.encode_present(address, surface, &target, after, true) {
                Ok((cb, _)) => {
                    cb.presentDrawable(ProtocolObject::from_ref(&*drawable));
                    cb.commit();
                    PresentResult::Presented
                }
                Err(e) => {
                    eprintln!("Metal present: {e}");
                    PresentResult::Failed
                }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpu_backend::{GuestRange, MappingKind};

    #[test]
    fn backend_present_returns_before_its_ticket_is_complete() {
        use crate::{MetalBackend, MetalHost};
        use gpu_backend::{Backend, FlipItem, WaitResult};
        use guest_gpu::{
            ir::{Node, Op, Release, Source, Wait},
            pm4::{WaitAddress, WaitComparison},
            worklist::Builder,
        };
        use std::time::{Duration, Instant};
        let gpu = match MetalGpu::open(None) {
            Ok(gpu) => Arc::new(gpu),
            Err(e) => {
                assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none(), "{e}");
                return;
            }
        };
        struct Host {
            address: u64,
            target: Texture,
        }
        // Metal textures are thread-safe.
        unsafe impl Send for Host {}
        unsafe impl Sync for Host {}
        impl crate::cp::Guest for Host {
            fn valid(&self, address: u64, bytes: u64) -> bool {
                address >= self.address
                    && address
                        .checked_add(bytes)
                        .is_some_and(|end| end <= self.address + 16384)
            }
            fn gpu_clock(&self) -> u64 {
                0
            }
        }
        impl MetalHost for Host {
            fn metal_display(&self, _: &FlipItem) -> Option<DisplaySurface> {
                Some(DisplaySurface {
                    width: 1,
                    height: 1,
                    swizzle: 0,
                    pitch: 1,
                    format: DisplayFormat::Rgba8Srgb,
                })
            }
            fn metal_present_target(&self) -> Option<Texture> {
                Some(self.target.clone())
            }
            fn present(&self, _: &FlipItem) -> PresentResult {
                panic!("legacy host present")
            }
            fn refuse(&self, reason: &str) -> ! {
                panic!("{reason}")
            }
        }
        let allocation = std::alloc::Layout::from_size_align(16384, 16384).unwrap();
        let ptr = unsafe { std::alloc::alloc_zeroed(allocation) };
        let address = ptr as u64;
        let desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::RGBA8Unorm,
                1,
                1,
                false,
            )
        };
        desc.setStorageMode(MTLStorageMode::Shared);
        desc.setUsage(MTLTextureUsage::RenderTarget);
        let host = Arc::new(Host {
            address,
            target: gpu.device.newTextureWithDescriptor(&desc).unwrap(),
        });
        let backend =
            MetalBackend::with_gpu(host.clone(), gpu.clone(), gpu.name(), Box::new(|| (0, 0)));
        backend.mapped(&MapEvent {
            range: GuestRange {
                start: address,
                size: 16384,
            },
            generation: 1,
            seq: 0,
            kind: MappingKind::Direct,
            protection: 0,
            memory_type: 0,
            physical: 0,
            section_offset: 0,
            backing: None,
            name: "present ticket",
        });
        let mut builder = Builder::new(0x2000, 0x400, 0x4000, &[]);
        for op in [
            Op::Wait(Wait {
                at: WaitAddress {
                    control: 3 | 1 << 4,
                    address: address + 4,
                    wide: false,
                },
                test: WaitComparison {
                    function: 3,
                    reference: 1,
                    mask: 0xffffffff,
                },
            }),
            Op::Release(Release {
                event: 0x28,
                select: 1 << 29,
                address,
                data: 0xff804020,
                context: 0,
            }),
        ] {
            builder
                .push(
                    Node {
                        source: Source {
                            address: 0x1000,
                            words: 1,
                        },
                        header: 0,
                        op,
                    },
                    &|_| 0,
                )
                .unwrap();
        }
        let after = backend.submit(QueueId(0), builder.take(None).0);
        let started = Instant::now();
        std::thread::scope(|scope| {
            let (tx, rx) = std::sync::mpsc::channel::<()>();
            scope.spawn(move || {
                // Release even if a regression blocks present, so the test fails
                // on elapsed time rather than hanging indefinitely.
                let _ = rx.recv_timeout(Duration::from_secs(2));
                unsafe {
                    ((address + 4) as *mut u32).write_volatile(1);
                }
            });
            assert_eq!(
                backend.present(
                    &FlipItem {
                        address,
                        attribute_set: 0
                    },
                    after
                ),
                PresentResult::Presented
            );
            assert!(!backend.done(after));
            assert!(started.elapsed() < Duration::from_secs(2));
            tx.send(()).unwrap();
        });
        assert_eq!(
            backend.wait(after, Duration::from_secs(5)),
            WaitResult::Complete
        );
        let fence = gpu.presenter.queue.commandBuffer().unwrap();
        fence.commit();
        fence.waitUntilCompleted();
        let mut pixel = [0u8; 4];
        unsafe {
            host.target.getBytes_bytesPerRow_fromRegion_mipmapLevel(
                NonNull::from(&mut pixel).cast(),
                4,
                MTLRegion {
                    origin: MTLOrigin { x: 0, y: 0, z: 0 },
                    size: MTLSize {
                        width: 1,
                        height: 1,
                        depth: 1,
                    },
                },
                0,
            );
        }
        assert_eq!(pixel, [32, 64, 128, 255]);
        backend.shut_down();
        drop(backend);
        drop(gpu);
        unsafe {
            std::alloc::dealloc(ptr, allocation);
        }
    }

    #[test]
    fn offscreen_formats_tilings_and_event() {
        let gpu = match MetalGpu::open(None) {
            Ok(gpu) => gpu,
            Err(e) => {
                assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none(), "{e}");
                return;
            }
        };
        let allocation = std::alloc::Layout::from_size_align(1024 * 1024, 16384).unwrap();
        let ptr = unsafe { std::alloc::alloc_zeroed(allocation) };
        let address = ptr as u64;
        gpu.mapped(&MapEvent {
            range: GuestRange {
                start: address,
                size: allocation.size() as u64,
            },
            generation: 1,
            seq: 0,
            kind: MappingKind::Direct,
            protection: 0,
            memory_type: 0,
            physical: 0,
            section_offset: 0,
            backing: None,
            name: "display test",
        });
        let make_target = |w, h, format| {
            let desc = unsafe {
                MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                    format, w, h, false,
                )
            };
            desc.setStorageMode(MTLStorageMode::Shared);
            desc.setUsage(MTLTextureUsage::RenderTarget);
            gpu.device.newTextureWithDescriptor(&desc).unwrap()
        };
        let read = |target: &Texture| {
            let mut bytes = vec![0u8; target.width() * target.height() * 4];
            unsafe {
                target.getBytes_bytesPerRow_fromRegion_mipmapLevel(
                    NonNull::new(bytes.as_mut_ptr().cast()).unwrap(),
                    target.width() * 4,
                    MTLRegion {
                        origin: MTLOrigin { x: 0, y: 0, z: 0 },
                        size: MTLSize {
                            width: target.width(),
                            height: target.height(),
                            depth: 1,
                        },
                    },
                    0,
                );
            }
            bytes
        };
        let (w, h) = (137, 73);
        let target = make_target(w as usize, h as usize, MTLPixelFormat::RGBA8Unorm);
        let ticket = Ticket {
            queue: QueueId(99),
            seq: 1,
        };
        for swizzle in [0, 1, 2, 5, 6, 9, 10, 17, 18, 21, 22, 24, 25, 26, 27] {
            let layout = crate::tiling::layout(swizzle, 2, w + 64, h, 1).unwrap();
            for format in [
                DisplayFormat::Rgba8Srgb,
                DisplayFormat::Bgra8Srgb,
                DisplayFormat::B10G11R11,
                DisplayFormat::A2R10G10B10,
                DisplayFormat::A2B10G10R10,
            ] {
                // Vary both coordinates and every channel so swapped or repeated
                // blocks cannot pass merely by matching a checkerboard parity.
                for y in 0..h {
                    for x in 0..w {
                        let r = (x * 7 + y * 13) & 255;
                        let g = (x * 3 + y * 17) & 255;
                        let b = (x * 19 + y * 5) & 255;
                        let value = match format {
                            DisplayFormat::Rgba8Srgb => r | (g << 8) | (b << 16) | 0xff000000,
                            DisplayFormat::Bgra8Srgb => b | (g << 8) | (r << 16) | 0xff000000,
                            DisplayFormat::B10G11R11 => {
                                (r + 512) | ((g + 512) << 11) | ((b / 2 + 256) << 22)
                            }
                            DisplayFormat::A2R10G10B10 => {
                                b * 4 | (g * 4 << 10) | (r * 4 << 20) | 0xc0000000
                            }
                            DisplayFormat::A2B10G10R10 => {
                                r * 4 | (g * 4 << 10) | (b * 4 << 20) | 0xc0000000
                            }
                        };
                        unsafe {
                            ptr.add(layout.offset(0, 0, x, y) as usize)
                                .cast::<u32>()
                                .write(value);
                        }
                    }
                }
                let surface = DisplaySurface {
                    width: w,
                    height: h,
                    swizzle,
                    pitch: layout.mips[0].pitch,
                    format,
                };
                let (cb, used_metalfx) = gpu
                    .encode_present(address, surface, &target, ticket, false)
                    .unwrap();
                assert!(!used_metalfx);
                cb.commit();
                // A pending event must not stop submission. Release it only after commit.
                gpu.complete_ticket(ticket);
                cb.waitUntilCompleted();
                assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
                let unorm = |n: u32, max: u32| ((n as f32 / max as f32) * 255.).round() as u8;
                let uf = |n: u32, mantissa: u32| {
                    let exponent = n >> mantissa;
                    let fraction = (n & ((1 << mantissa) - 1)) as f32 / (1 << mantissa) as f32;
                    let value = if exponent == 0 {
                        fraction * 2f32.powi(-14)
                    } else {
                        (1. + fraction) * 2f32.powi(exponent as i32 - 15)
                    };
                    (value.clamp(0., 1.) * 255.).round() as u8
                };
                for (i, pixel) in read(&target).chunks_exact(4).enumerate() {
                    let x = i as u32 % w;
                    let y = i as u32 / w;
                    let v = unsafe {
                        ptr.add(layout.offset(0, 0, x, y) as usize)
                            .cast::<u32>()
                            .read()
                    };
                    let want = match format {
                        DisplayFormat::Rgba8Srgb => {
                            [v as u8, (v >> 8) as u8, (v >> 16) as u8, (v >> 24) as u8]
                        }
                        DisplayFormat::Bgra8Srgb => {
                            [(v >> 16) as u8, (v >> 8) as u8, v as u8, (v >> 24) as u8]
                        }
                        DisplayFormat::B10G11R11 => [
                            uf(v & 2047, 6),
                            uf((v >> 11) & 2047, 6),
                            uf(v >> 22, 5),
                            255,
                        ],
                        DisplayFormat::A2R10G10B10 => [
                            unorm((v >> 20) & 1023, 1023),
                            unorm((v >> 10) & 1023, 1023),
                            unorm(v & 1023, 1023),
                            unorm(v >> 30, 3),
                        ],
                        DisplayFormat::A2B10G10R10 => [
                            unorm(v & 1023, 1023),
                            unorm((v >> 10) & 1023, 1023),
                            unorm((v >> 20) & 1023, 1023),
                            unorm(v >> 30, 3),
                        ],
                    };
                    assert!(
                        pixel.iter().zip(want).all(|(&a, b)| a.abs_diff(b) <= 1),
                        "{swizzle} {format:?} {i}: {pixel:?} != {want:?}"
                    );
                }
            }
        }
        // A PQ frame written to a 10-bit drawable retains all ten channel bits.
        let pq = [
            0xc0000000u32 | (129 << 20) | (513 << 10) | 997,
            0x40000000 | (1019 << 20) | (9 << 10) | 2,
        ];
        unsafe {
            ptr.cast::<u32>()
                .copy_from_nonoverlapping(pq.as_ptr(), pq.len());
        }
        let hdr = DisplaySurface {
            width: 2,
            height: 1,
            swizzle: 0,
            pitch: 2,
            format: DisplayFormat::A2R10G10B10,
        };
        let hdr_target = make_target(2, 1, MTLPixelFormat::RGB10A2Unorm);
        let (cb, _) = gpu
            .encode_present(address, hdr, &hdr_target, ticket, false)
            .unwrap();
        cb.commit();
        cb.waitUntilCompleted();
        assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
        for (native, guest) in read(&hdr_target).chunks_exact(4).zip(pq) {
            let expected = (guest & 0xc00ffc00) | ((guest & 1023) << 20) | ((guest >> 20) & 1023);
            assert_eq!(u32::from_ne_bytes(native.try_into().unwrap()), expected);
        }
        let surface = DisplaySurface {
            width: 64,
            height: 32,
            swizzle: 0,
            pitch: 64,
            format: DisplayFormat::Rgba8Srgb,
        };
        for y in 0..32 {
            for x in 0..64 {
                let v = x * 4;
                unsafe {
                    ptr.cast::<u32>()
                        .add(y * 64 + x)
                        .write(0xff000000 | v as u32 * 0x010101);
                }
            }
        }
        let target = make_target(128, 64, MTLPixelFormat::RGBA8Unorm);
        let pending = Ticket {
            queue: ticket.queue,
            seq: 2,
        };
        let started = std::time::Instant::now();
        let (cb, used_metalfx) = gpu
            .encode_present(address, surface, &target, pending, true)
            .unwrap();
        assert!(
            used_metalfx,
            "MetalFX spatial path unavailable on test device"
        );
        cb.commit();
        assert!(started.elapsed() < std::time::Duration::from_secs(1));
        assert!(gpu.event(pending.queue).signaledValue() < pending.seq);
        gpu.complete_ticket(pending);
        cb.waitUntilCompleted();
        assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
        let bytes = read(&target);
        let row = &bytes[32 * 128 * 4..33 * 128 * 4];
        assert!(row[0] < 16 && row[127 * 4] > 230);
        assert!(
            row.chunks_exact(4)
                .map(|p| p[0])
                .collect::<Vec<_>>()
                .windows(2)
                .all(|p| p[0] <= p[1].saturating_add(4))
        );
        drop(gpu);
        unsafe {
            std::alloc::dealloc(ptr, allocation);
        }
    }
}
