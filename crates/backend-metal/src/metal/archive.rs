//! Persistent pipelines and their offline function libraries.
use super::*;
use objc2_foundation::{NSArray, NSURL};
use sha2::{Digest, Sha256};
use std::{
    os::fd::AsRawFd,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

pub(super) type Library = Retained<ProtocolObject<dyn MTLLibrary>>;
type Binary = Retained<ProtocolObject<dyn MTLBinaryArchive>>;

fn url(path: &Path) -> Retained<NSURL> {
    NSURL::fileURLWithPath(&NSString::from_str(&path.to_string_lossy()))
}

pub(super) fn state_key(state: &impl std::fmt::Debug) -> String {
    key_for_version(shader_msl::VERSION, state, "")
}

pub(super) fn key(state: &impl std::fmt::Debug, source: &str) -> String {
    key_for_version(shader_msl::VERSION, state, source)
}

fn key_for_version(version: u32, state: &impl std::fmt::Debug, source: &str) -> String {
    let mut hash = Sha256::new();
    hash.update(version.to_le_bytes());
    hash.update(format!("{state:?}"));
    hash.update(source.as_bytes());
    format!("{:x}", hash.finalize())
}

fn valid_key(key: &str) -> bool {
    key.len() == 64 && key.bytes().all(|b| b.is_ascii_hexdigit())
}

pub(super) struct Archive {
    pub(super) dir: PathBuf,
    // Held until after Drop saves, preventing competing writers from replacing
    // each other's archives and index.
    _lock: std::fs::File,
    binary: Binary,
    dirty: usize,
    pub(super) strict: bool,
    pub(super) hits: Vec<std::time::Duration>,
    pub(super) indexed_hits: usize,
    pub(super) misses: usize,
    pub(super) add_errors: usize,
    pub(super) save_errors: usize,
    index: BTreeMap<String, String>,
    index_dirty: bool,
}

impl Archive {
    pub fn open(device: &Device, dir: PathBuf) -> Option<Self> {
        let dir = dir.join(format!("v{}", shader_msl::VERSION));
        std::fs::create_dir_all(&dir).ok()?;
        let lock = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(dir.join("writer.lock"))
            .ok()?;
        if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            return None;
        }
        let desc = MTLBinaryArchiveDescriptor::new();
        if dir.join("pipelines.metalarc").is_file() {
            desc.setUrl(Some(&url(&dir.join("pipelines.metalarc"))));
        }
        let binary = device
            .newBinaryArchiveWithDescriptor_error(&desc)
            .or_else(|_| {
                desc.setUrl(None);
                device.newBinaryArchiveWithDescriptor_error(&desc)
            })
            .ok()?;
        let index = std::fs::read_to_string(dir.join("index.tsv"))
            .unwrap_or_default()
            .lines()
            .filter_map(|line| line.split_once('\t'))
            .filter(|(_, value)| value.split_whitespace().next().is_some_and(valid_key))
            .map(|(key, desc)| (key.to_owned(), desc.to_owned()))
            .collect();
        Some(Self {
            dir,
            _lock: lock,
            binary,
            dirty: 0,
            strict: false,
            hits: Vec::new(),
            indexed_hits: 0,
            misses: 0,
            add_errors: 0,
            save_errors: 0,
            index,
            index_dirty: false,
        })
    }

    pub fn libraries(&self, device: &Device, key: &str, source: &str) -> Option<Library> {
        if self.strict {
            return device
                .newLibraryWithURL_error(&url(&self.dir.join(format!("{key}.metallib"))))
                .ok();
        }
        Self::library_at(&self.dir, device, key, source)
    }

    pub fn library_at(dir: &Path, device: &Device, key: &str, source: &str) -> Option<Library> {
        let lib = dir.join(format!("{key}.metallib"));
        if let Ok(library) = device.newLibraryWithURL_error(&url(&lib)) {
            return Some(library);
        }
        // Metal's runtime source compiler has no public API for exporting its
        // library. Use the offline toolchain when available. Keep all derived
        // files in the title cache, and suppress compiler source diagnostics.
        let nonce = std::process::id();
        let input = dir.join(format!("{key}.{nonce}.metal"));
        let air = dir.join(format!("{key}.{nonce}.air"));
        let tmp = dir.join(format!("{key}.{nonce}.tmp.metallib"));
        let linker = Command::new("xcrun")
            .args(["-sdk", "macosx", "--find", "metallib"])
            .output()
            .ok()?;
        let linker = PathBuf::from(String::from_utf8(linker.stdout).ok()?.trim());
        let compiler = linker.with_file_name("metal");
        std::fs::write(&input, source).ok()?;
        let success = Command::new(compiler)
            .args(["-std=metal3.0", "-fno-fast-math", "-c"])
            .arg(&input)
            .arg("-o")
            .arg(&air)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
            && Command::new(linker)
                .arg(&air)
                .arg("-o")
                .arg(&tmp)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .is_ok_and(|s| s.success());
        let _ = std::fs::remove_file(input);
        let _ = std::fs::remove_file(air);
        if success {
            std::fs::rename(&tmp, &lib).ok()?;
            device.newLibraryWithURL_error(&url(&lib)).ok()
        } else {
            let _ = std::fs::remove_file(tmp);
            None
        }
    }

    pub fn indexed_library(
        &self,
        device: &Device,
        state: &impl std::fmt::Debug,
    ) -> Option<Library> {
        let entry = self.index.get(&state_key(state))?;
        let id = entry.split_whitespace().next().filter(|id| valid_key(id))?;
        device
            .newLibraryWithURL_error(&url(&self.dir.join(format!("{id}.metallib"))))
            .ok()
    }

    pub fn record(&mut self, key: &str, descriptor: String) {
        if self.index.get(key) != Some(&descriptor) {
            self.index.insert(key.to_owned(), descriptor);
            self.index_dirty = true;
        }
    }

    pub fn binaries(&self) -> Retained<NSArray<ProtocolObject<dyn MTLBinaryArchive>>> {
        NSArray::from_retained_slice(&[self.binary.clone()])
    }

    pub fn compute(&mut self, desc: &MTLComputePipelineDescriptor) {
        self.misses += 1;
        if self
            .binary
            .addComputePipelineFunctionsWithDescriptor_error(desc)
            .is_ok()
        {
            self.changed();
        } else {
            self.add_errors += 1;
        }
    }

    pub fn mesh(&mut self, desc: &MTLMeshRenderPipelineDescriptor) {
        self.misses += 1;
        if self
            .binary
            .addMeshRenderPipelineFunctionsWithDescriptor_error(desc)
            .is_ok()
        {
            self.changed();
        } else {
            self.add_errors += 1;
        }
    }

    fn changed(&mut self) {
        self.dirty += 1;
        if self.dirty >= 32 {
            self.save();
        }
    }

    pub fn save(&mut self) {
        if self.index_dirty {
            let text: String = self
                .index
                .iter()
                .map(|(key, value)| format!("{key}\t{value}\n"))
                .collect();
            let path = self.dir.join("index.tmp.tsv");
            if std::fs::write(&path, text).is_ok()
                && std::fs::rename(path, self.dir.join("index.tsv")).is_ok()
            {
                self.index_dirty = false;
            }
        }
        if self.dirty == 0 {
            return;
        }
        let tmp = self.dir.join("pipelines.tmp.metalarc");
        if self.binary.serializeToURL_error(&url(&tmp)).is_ok()
            && std::fs::rename(tmp, self.dir.join("pipelines.metalarc")).is_ok()
        {
            self.dirty = 0;
        } else {
            self.save_errors += 1;
        }
    }
}

impl Drop for Archive {
    fn drop(&mut self) {
        self.save();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn archive_round_trip() {
        let Some(device) = MTLCreateSystemDefaultDevice() else {
            assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
            return;
        };
        let dir = std::env::temp_dir().join(format!("prism5-archive-test-{}", std::process::id()));
        let source = "#include <metal_stdlib>\nusing namespace metal; kernel void run(device uint* out [[buffer(0)]]) { out[0] = 42; }";
        let id = key(&42, source);
        assert_ne!(id, key_for_version(shader_msl::VERSION + 1, &42, source));
        assert_ne!(id, key(&43, source));
        let mut archive = Archive::open(&device, dir.clone()).unwrap();
        assert!(Archive::open(&device, dir.clone()).is_none());
        let library = archive
            .libraries(&device, &id, source)
            .expect("offline Metal library");
        let desc = MTLComputePipelineDescriptor::new();
        let function = library
            .newFunctionWithName(&NSString::from_str("run"))
            .unwrap();
        desc.setComputeFunction(Some(&function));
        desc.setBinaryArchives(Some(&archive.binaries()));
        assert!(
            device
                .newComputePipelineStateWithDescriptor_options_reflection_error(
                    &desc,
                    MTLPipelineOption::FailOnBinaryArchiveMiss,
                    None
                )
                .is_err()
        );
        device
            .newComputePipelineStateWithDescriptor_options_reflection_error(
                &desc,
                MTLPipelineOption::None,
                None,
            )
            .expect("compile with empty archive");
        archive.compute(&desc);
        drop(archive);
        let archive = Archive::open(&device, dir.clone()).unwrap();
        let library = device
            .newLibraryWithURL_error(&url(&archive.dir.join(format!("{id}.metallib"))))
            .unwrap();
        let function = library
            .newFunctionWithName(&NSString::from_str("run"))
            .unwrap();
        desc.setComputeFunction(Some(&function));
        desc.setBinaryArchives(Some(&archive.binaries()));
        let started = std::time::Instant::now();
        device
            .newComputePipelineStateWithDescriptor_options_reflection_error(
                &desc,
                MTLPipelineOption::FailOnBinaryArchiveMiss,
                None,
            )
            .expect("archive hit");
        println!("archive creation: {:?}", started.elapsed());
        let path = archive.dir.join("pipelines.metalarc");
        drop(archive);
        std::fs::write(&path, b"invalid archive").unwrap();
        let mut archive = Archive::open(&device, dir.clone()).unwrap();
        desc.setBinaryArchives(Some(&archive.binaries()));
        assert!(
            device
                .newComputePipelineStateWithDescriptor_options_reflection_error(
                    &desc,
                    MTLPipelineOption::FailOnBinaryArchiveMiss,
                    None
                )
                .is_err()
        );
        device
            .newComputePipelineStateWithDescriptor_options_reflection_error(
                &desc,
                MTLPipelineOption::None,
                None,
            )
            .expect("compile after corruption");
        archive.compute(&desc);
        drop(archive);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn mesh_archive_round_trip() {
        let Some(device) = MTLCreateSystemDefaultDevice() else {
            assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
            return;
        };
        let dir =
            std::env::temp_dir().join(format!("prism5-mesh-archive-test-{}", std::process::id()));
        let source = r#"
#include <metal_stdlib>
using namespace metal;
struct V { float4 position [[position]]; };
struct P {};
[[mesh]] void mesh_main(mesh<V,P,3,1,topology::triangle> out, uint tid [[thread_index_in_threadgroup]]) {
    if(tid==0) { out.set_primitive_count(1); for(uint i=0;i<3;i++){ V v;v.position=float4(i==1?1.0f:-1.0f,i==2?1.0f:-1.0f,0.0f,1.0f);out.set_vertex(i,v);out.set_index(i,i); } }
}
fragment float4 fragment_main() { return float4(1.0f); }
"#;
        let id = key(&"mesh", source);
        let mut archive = Archive::open(&device, dir.clone()).unwrap();
        let library = archive
            .libraries(&device, &id, source)
            .expect("offline mesh library");
        let desc = MTLMeshRenderPipelineDescriptor::new();
        let fill = |library: &Library| {
            let mesh = library
                .newFunctionWithName(&NSString::from_str("mesh_main"))
                .unwrap();
            let fragment = library
                .newFunctionWithName(&NSString::from_str("fragment_main"))
                .unwrap();
            unsafe {
                desc.setMeshFunction(Some(&mesh));
                desc.setFragmentFunction(Some(&fragment));
            }
            desc.setMaxTotalThreadsPerMeshThreadgroup(32);
            unsafe { desc.colorAttachments().objectAtIndexedSubscript(0) }
                .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        };
        fill(&library);
        archive.mesh(&desc);
        drop(archive);
        let archive = Archive::open(&device, dir.clone()).unwrap();
        let library = device
            .newLibraryWithURL_error(&url(&archive.dir.join(format!("{id}.metallib"))))
            .unwrap();
        fill(&library);
        desc.setBinaryArchives(Some(&archive.binaries()));
        device
            .newRenderPipelineStateWithMeshDescriptor_options_reflection_error(
                &desc,
                MTLPipelineOption::FailOnBinaryArchiveMiss,
                None,
            )
            .expect("mesh archive hit");
        drop(archive);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
