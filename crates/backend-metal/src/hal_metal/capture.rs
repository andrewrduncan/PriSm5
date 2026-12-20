//! Metal frame capture (`gpucapture` control command; diagnosis): the GPU work of the next
//! moments recorded to a `.gputrace` document for Xcode's Metal debugger (each draw's vertices
//! after the vertex stage, its bound buffers and textures, the shader debugger). Needs the process
//! started with `MTL_CAPTURE_ENABLED=1`.

use super::backend::device;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSString, NSURL};
use objc2_metal::{MTLCaptureDescriptor, MTLCaptureDestination, MTLCaptureManager};
use std::path::PathBuf;

/// Records the GPU work of the next `ms` milliseconds to `path` (a `.gputrace` bundle), from a
/// thread of its own; the result is logged.
pub fn capture_for(path: PathBuf, ms: u64) -> Result<(), String> {
    if std::env::var("MTL_CAPTURE_ENABLED").ok().as_deref() != Some("1") {
        return Err("frame capture needs the game started with MTL_CAPTURE_ENABLED=1".into());
    }
    let m = unsafe { MTLCaptureManager::sharedCaptureManager() };
    if !m.supportsDestination(MTLCaptureDestination::GPUTraceDocument) {
        return Err("this Metal does not write .gputrace documents".into());
    }
    if m.isCapturing() {
        return Err("a capture is already running".into());
    }
    let d = MTLCaptureDescriptor::new();
    let dev: &ProtocolObject<dyn objc2_metal::MTLDevice> = &device().dev;
    unsafe { d.setCaptureObject(Some(dev.as_ref())) };
    d.setDestination(MTLCaptureDestination::GPUTraceDocument);
    d.setOutputURL(Some(&NSURL::fileURLWithPath(&NSString::from_str(&path.to_string_lossy()))));
    m.startCaptureWithDescriptor_error(&d).map_err(|e| format!("starting the capture: {}", e.localizedDescription()))?;
    crate::info!("gpucapture: recording {ms} ms to {}", path.display());
    std::thread::Builder::new()
        .name("gpucapture".into())
        .spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(ms));
            unsafe { MTLCaptureManager::sharedCaptureManager() }.stopCapture();
            crate::info!("gpucapture: written {}", path.display());
        })
        .map_err(|e| e.to_string())?;
    Ok(())
}
