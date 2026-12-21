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

/// The integer gather lowering changes only programs containing a color
/// gather. Keep the indexed pipelines of other shaders reusable.
pub(super) fn program_state_key(state: &impl std::fmt::Debug, programs: &[&[u32]]) -> String {
    let mut color_gather = false;
    let mut cube_sample = false;
    let mut compare_sample = false;
    for words in programs {
        if let Ok(program) = rdna::decode_words(words) {
            cube_sample |= shader_msl::has_cube_sample(&program);
            color_gather |= program.iter().any(|i| {
                matches!(i.base_name(), Some("image_gather4_lz" | "image_gather4_lz_o"))
            });
            compare_sample |= program.iter().any(|i| i.base_name() == Some("image_sample_c_lz"));
        }
    }
    if cube_sample || compare_sample {
        state_key(&(state, "descriptor shape and point taps", color_gather, cube_sample, compare_sample))
    } else if color_gather {
        state_key(&(state, "typed color gather"))
    } else {
        state_key(state)
    }
}

pub(super) fn compute_state_key(state: &impl std::fmt::Debug, program: &[u32]) -> String {
    if shader_msl::per_lane_dispatch(program) {
        program_state_key(&(state, "per-lane EXEC with source-lane votes"), &[program])
    } else {
        program_state_key(state, &[program])
    }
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
    writer_lock: std::fs::File,
    binary: Binary,
    device: Device,
    compact: bool,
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
        let text = std::fs::read_to_string(dir.join("index.tsv")).unwrap_or_default();
        let version = format!("v{}", shader_msl::VERSION);
        let mut migrate = false;
        let index = text
            .lines()
            .filter_map(|line| {
                let (first, rest) = line.split_once('\t')?;
                let (key, value) = if first.starts_with('v') {
                    if first != version {
                        migrate = true;
                        return None;
                    }
                    rest.split_once('\t')?
                } else {
                    // Legacy indexes lived in a translator-version directory.
                    migrate = true;
                    (first, rest)
                };
                if !valid_key(key) || !value.split_whitespace().next().is_some_and(valid_key) {
                    migrate = true;
                    return None;
                }
                Some((key.to_owned(), value.to_owned()))
            })
            .collect();
        Some(Self {
            dir: dir.clone(),
            writer_lock: lock,
            binary,
            device: device.clone(),
            compact: migrate && dir.join("pipelines.metalarc").is_file(),
            dirty: 0,
            strict: false,
            hits: Vec::new(),
            indexed_hits: 0,
            misses: 0,
            add_errors: 0,
            save_errors: 0,
            index,
            index_dirty: migrate,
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
        state_key: &str,
    ) -> Option<Library> {
        let entry = self.index.get(state_key)?;
        let id = entry.split_whitespace().next().filter(|id| valid_key(id))?;
        device
            .newLibraryWithURL_error(&url(&self.dir.join(format!("{id}.metallib"))))
            .ok()
    }

    pub fn record(&mut self, key: &str, descriptor: String) {
        if self.index.get(key) != Some(&descriptor) {
            let replaced = self.index.insert(key.to_owned(), descriptor).is_some();
            self.compact |= replaced;
            self.index_dirty = true;
        }
        // A compact save rebuilds the whole index. Leave it to an explicit
        // archive flush or shutdown, where it cannot block another recorder's
        // pipeline lookup on this archive lock.
        if self.dirty >= 32 && !self.compact {
            self.save();
        }
    }

    pub fn binaries(&self) -> Retained<NSArray<ProtocolObject<dyn MTLBinaryArchive>>> {
        NSArray::from_retained_slice(&[self.binary.clone()])
    }

    pub fn compute(&mut self, desc: &MTLComputePipelineDescriptor) -> bool {
        self.misses += 1;
        if self
            .binary
            .addComputePipelineFunctionsWithDescriptor_error(desc)
            .is_ok()
        {
            self.changed();
            true
        } else {
            self.add_errors += 1;
            false
        }
    }

    pub fn mesh(&mut self, desc: &MTLMeshRenderPipelineDescriptor) -> bool {
        self.misses += 1;
        if self
            .binary
            .addMeshRenderPipelineFunctionsWithDescriptor_error(desc)
            .is_ok()
        {
            self.changed();
            true
        } else {
            self.add_errors += 1;
            false
        }
    }

    pub fn vertex(&mut self, desc: &MTLRenderPipelineDescriptor) -> bool {
        self.misses += 1;
        if self.binary.addRenderPipelineFunctionsWithDescriptor_error(desc).is_ok() {
            self.changed();
            true
        } else {
            self.add_errors += 1;
            false
        }
    }

    fn changed(&mut self) {
        self.dirty += 1;
        self.compact |= self.dir.join("pipelines.metalarc").is_file();
    }

    fn compact_binary(&self) -> Option<Binary> {
        let fresh = self
            .device
            .newBinaryArchiveWithDescriptor_error(&MTLBinaryArchiveDescriptor::new())
            .ok()?;
        for entry in self.index.values() {
            autoreleasepool(|_| -> Option<()> {
                let mut fields = entry.split_whitespace();
                let id = fields.next()?;
                let kind = fields.next()?;
                let _filename = fields.next()?;
                let entry_name = fields.next()?;
                let library = self
                    .device
                    .newLibraryWithURL_error(&url(&self.dir.join(format!("{id}.metallib"))))
                    .ok()?;
                if kind == "compute" {
                    let desc = MTLComputePipelineDescriptor::new();
                    let function = library.newFunctionWithName(&NSString::from_str(entry_name))?;
                    desc.setComputeFunction(Some(&function));
                    desc.setBinaryArchives(Some(&self.binaries()));
                    fresh
                        .addComputePipelineFunctionsWithDescriptor_error(&desc)
                        .ok()?;
                } else if matches!(kind, "mesh" | "vertex") {
                    let threads = entry
                        .split_once("mesh_threads: ")?
                        .1
                        .split(|c: char| !c.is_ascii_digit())
                        .next()?
                        .parse()
                        .ok()?;
                    let formats = entry
                        .split_once("formats=[")?
                        .1
                        .split_once(']')?
                        .0
                        .split(", ")
                        .map(|v| {
                            v.strip_prefix("MTLPixelFormat(")?
                                .strip_suffix(')')?
                                .parse()
                                .ok()
                                .map(MTLPixelFormat)
                        })
                        .collect::<Option<Vec<_>>>()?
                        .try_into()
                        .ok()?;
                    let depth = MTLPixelFormat(
                        entry
                            .split_once("depth=MTLPixelFormat(")?
                            .1
                            .split_once(')')?
                            .0
                            .parse()
                            .ok()?,
                    );
                    let stencil = entry.split_once("stencil=MTLPixelFormat(")
                        .and_then(|(_, tail)| tail.split_once(')'))
                        .and_then(|(value, _)| value.parse().ok())
                        .map(MTLPixelFormat).unwrap_or(MTLPixelFormat::Invalid);
                    let blends = entry
                        .split_once("blends=[")?
                        .1
                        .split_once(']')?
                        .0
                        .split(", ")
                        .map(|v| v.parse().ok())
                        .collect::<Option<Vec<_>>>()?
                        .try_into()
                        .ok()?;
                    let masks = entry.split_once("masks=")?.1.parse().ok()?;
                    if kind == "vertex" {
                        let desc = draw::vertex_descriptor(&library, formats, depth, stencil, blends, masks).ok()?;
                        desc.setBinaryArchives(Some(&self.binaries()));
                        fresh.addRenderPipelineFunctionsWithDescriptor_error(&desc).ok()?;
                    } else {
                        let desc = draw::descriptor_for_archive(
                            &library, threads, formats, depth, stencil, blends, masks,
                        ).ok()?;
                        desc.setBinaryArchives(Some(&self.binaries()));
                        fresh.addMeshRenderPipelineFunctionsWithDescriptor_error(&desc).ok()?;
                    }
                } else {
                    return None;
                }
                Some(())
            })?;
        }
        Some(fresh)
    }

    pub fn save(&mut self) {
        if self.strict {
            return;
        }
        if self.dirty != 0 || self.compact {
            let fresh = if self.compact && (!self.index.is_empty() || self.index_dirty) {
                match self.compact_binary() {
                    Some(binary) => binary,
                    None => {
                        self.save_errors += 1;
                        return;
                    }
                }
            } else {
                self.binary.clone()
            };
            let tmp = self.dir.join("pipelines.tmp.metalarc");
            if fresh.serializeToURL_error(&url(&tmp)).is_err()
                || std::fs::rename(tmp, self.dir.join("pipelines.metalarc")).is_err()
            {
                self.save_errors += 1;
                return;
            }
            self.binary = fresh;
            self.compact = false;
            self.dirty = 0;
        }
        if self.index_dirty {
            let text: String = self
                .index
                .iter()
                .map(|(key, value)| format!("v{}\t{key}\t{value}\n", shader_msl::VERSION))
                .collect();
            let path = self.dir.join("index.tmp.tsv");
            if std::fs::write(&path, text).is_ok()
                && std::fs::rename(path, self.dir.join("index.tsv")).is_ok()
            {
                self.index_dirty = false;
            } else {
                self.save_errors += 1;
            }
        }
    }
}

impl Drop for Archive {
    fn drop(&mut self) {
        self.save();
        // A compiler launched on another thread can briefly inherit this
        // descriptor before exec. Release the lock before closing our handle.
        unsafe { libc::flock(self.writer_lock.as_raw_fd(), libc::LOCK_UN); }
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
    fn compact_incremental_archive_drops_stale_index_entries() {
        use std::io::Write;
        let Some(device) = MTLCreateSystemDefaultDevice() else {
            assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
            return;
        };
        let root = std::env::temp_dir().join(format!("prism5-compact-test-{}", std::process::id()));
        let descriptor = |archive: &Archive, n: u32| {
            let source = format!(
                "#include <metal_stdlib>\nusing namespace metal; kernel void rdna_main(device uint* out [[buffer(0)]]) {{ out[0] = {n}; }}"
            );
            let id = key(&n, &source);
            let library = archive.libraries(&device, &id, &source).unwrap();
            let desc = MTLComputePipelineDescriptor::new();
            desc.setComputeFunction(
                library
                    .newFunctionWithName(&NSString::from_str("rdna_main"))
                    .as_deref(),
            );
            desc.setBinaryArchives(Some(&archive.binaries()));
            (id, desc)
        };
        let add = |archive: &mut Archive, n| {
            let (id, desc) = descriptor(archive, n);
            assert!(archive.compute(&desc));
            archive.record(
                &state_key(&n),
                format!("{id} compute {id}.metallib rdna_main"),
            );
        };
        let mut archive = Archive::open(&device, root.clone()).unwrap();
        add(&mut archive, 1);
        let index = archive.dir.join("index.tsv");
        drop(archive);
        let stale = "0".repeat(64);
        writeln!(
            std::fs::OpenOptions::new()
                .append(true)
                .open(&index)
                .unwrap(),
            "v{}\t{stale}\t{stale} compute missing.metallib rdna_main",
            shader_msl::VERSION + 1
        )
        .unwrap();
        let mut archive = Archive::open(&device, root.clone()).unwrap();
        assert!(!archive.index.contains_key(&stale));
        add(&mut archive, 2);
        archive.save();
        assert_eq!(archive.save_errors, 0);
        drop(archive);
        let mut archive = Archive::open(&device, root.clone()).unwrap();
        archive.strict = true;
        assert_eq!(archive.index.len(), 2);
        for n in [1u32, 2] {
            let (_, desc) = descriptor(&archive, n);
            device
                .newComputePipelineStateWithDescriptor_options_reflection_error(
                    &desc,
                    MTLPipelineOption::FailOnBinaryArchiveMiss,
                    None,
                )
                .expect("compacted binary hit");
        }
        drop(archive);
        std::fs::remove_dir_all(root).unwrap();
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
