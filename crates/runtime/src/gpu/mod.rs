//! GPU emulation front end for the PS5 (AGC): submission queues, the gfx10
//! PM4 command processor (`cp`) and flips.
//!
//! Command buffers submitted through libSceAgcDriver are queued per hardware
//! queue (graphics, or a compute queue id) and executed in submission order
//! by one command-processor thread per queue, concurrently with the CPU, as
//! on the console. Dispatches run on Vulkan with `DS_GPU=1` (`exec`); draws
//! are decoded but not rendered yet (docs/STATUS.md).

// (Metal bring-up: the Vulkan-only features' helpers go unused there.)
#![cfg_attr(gpu_metal, allow(dead_code))]

pub mod cpu_profile;
pub mod record_opts;
pub mod capture;
pub mod nan_probe;
pub mod planes;
pub mod cp;
pub mod front;
pub mod ircheck;
pub mod labelhold;
pub mod linearback;
pub mod pace;
pub mod shaderpause;
pub mod buildfirst;
mod buildtrace;
mod admission;
pub mod desc;
pub mod emucheck;
pub mod drawring;
pub mod frameprobe;
pub mod slotcensus;
pub mod firsttex;
pub mod hitch;
pub mod runprobe;
pub mod smalltrack;
/// Run-time switches for A/B measurements within one run (`tune <name>
/// <value>`; slowly varying load from other GPU users cancels out), each
/// seeded from its environment variable.
pub mod tune {
    use std::sync::atomic::{AtomicU64, Ordering};

    struct Tunable {
        name: &'static str,
        env: &'static str,
        default: u64,
        value: AtomicU64,
    }

    const UNSET: u64 = u64::MAX;

    static ALL: [Tunable; 380] = [
        Tunable { name: "promises", env: "DS_PROMISES", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "lazy", env: "DS_LAZY_BARRIERS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "shadow_min", env: "DS_GPU_SHADOW_MIN", default: 64 << 10, value: AtomicU64::new(UNSET) },
        Tunable { name: "ring_vram", env: "DS_RING_VRAM", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "snap_index", env: "DS_SNAP_INDEX", default: 4 << 20, value: AtomicU64::new(UNSET) },
        Tunable { name: "ring_lo", env: "DS_RING_LO", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "ring_hi", env: "DS_RING_HI", default: u64::MAX >> 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "shadow_keep", env: "DS_SHADOW_KEEP", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "block_chain", env: "DS_BLOCK_CHAIN", default: 3, value: AtomicU64::new(UNSET) },
        Tunable { name: "gpu_indirect", env: "DS_GPU_INDIRECT", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "lazy_wait_submit", env: "DS_LAZY_WAIT_SUBMIT", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "slots", env: "DS_GPU_SLOTS", default: 12, value: AtomicU64::new(UNSET) },
        Tunable { name: "lod_stats", env: "DS_LOD_STATS", default: 3, value: AtomicU64::new(UNSET) },
        Tunable { name: "cmp_emulate", env: "DS_CMP_EMULATE", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "tex_waits", env: "DS_TEX_WAITS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "pre_max", env: "DS_PRE_MAX", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "scratch_writes", env: "DS_SCRATCH_WRITES", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "trace_sync", env: "DS_TRACE_SYNC_N", default: 0, value: AtomicU64::new(UNSET) },
        // (Off on Metal: the CPU and GPU share one memory there, so a home's video-memory copy
        // only costs; without write watching each check compared whole homes with their
        // snapshots: ~40 GiB in 70 s of the attract movie on the graphics queue's thread, its
        // flips at 18 ms, 60 Hz missed and the movie slower than its sound. Off: 3 ms a flip.)
        Tunable { name: "homes", env: "DS_HOMES", default: if cfg!(gpu_metal) { 0 } else { 1 }, value: AtomicU64::new(UNSET) },
        Tunable { name: "reg_vars", env: "DS_REG_VARS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "map_ranges", env: "DS_MAP_RANGES", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "pre_cs", env: "DS_PRE_CS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "par", env: "DS_PAR", default: 1000, value: AtomicU64::new(UNSET) },
        Tunable { name: "pre_share", env: "DS_PRE_SHARE", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "pending_set", env: "DS_PENDING_SET", default: 1, value: AtomicU64::new(UNSET) },
        // (macOS: 0. Mode 2 reads the OS's write-watch marks, which macOS does not keep: it found
        // no CPU write and, being on, turned off the per-use page hashes that do (Madden 27's
        // menu movies stuck on stale frames, 32 of 59 textures stale).)
        Tunable { name: "tex_scrub", env: "DS_TEX_SCRUB", default: if cfg!(target_os = "macos") { 0 } else { 2 }, value: AtomicU64::new(UNSET) },
        Tunable { name: "pre_share_min", env: "DS_PRE_SHARE_MIN", default: 16384, value: AtomicU64::new(UNSET) },
        Tunable { name: "pre_share_mib", env: "DS_PRE_SHARE_MIB", default: 4096, value: AtomicU64::new(UNSET) },
        Tunable { name: "submit_thread", env: "DS_SUBMIT_THREAD", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "push_desc", env: "DS_PUSH_DESC", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "lean_regs", env: "DS_LEAN_REGS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "span_cache", env: "DS_SPAN_CACHE", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "fill_dma", env: "DS_FILL_DMA", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "lean_cmd", env: "DS_LEAN_CMD", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "exact_big", env: "DS_EXACT_BIG", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "lean_notes", env: "DS_LEAN_NOTES", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "pre_keep", env: "DS_PRE_KEEP", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "clean_pages", env: "DS_CLEAN_PAGES", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "upload_parts", env: "DS_UPLOAD_PARTS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "cp_priority", env: "DS_CP_PRIORITY", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "cp_cpus", env: "DS_CP_CPUS", default: u64::MAX - 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "guest_cpus", env: "DS_GUEST_CPUS", default: u64::MAX - 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "push_partial", env: "DS_PUSH_PARTIAL", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "per_lane", env: "DS_PER_LANE", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "copy_queue", env: "DS_COPY_QUEUE_USE", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "skip_read_waits", env: "DS_SKIP_READ_WAITS", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "par_split", env: "DS_PAR_SPLIT", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "par_weight", env: "DS_PAR_WEIGHT", default: 500, value: AtomicU64::new(UNSET) },
        Tunable { name: "skip_barriers", env: "DS_SKIP_BARRIERS", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "exact_indirect", env: "DS_EXACT_INDIRECT", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "merge_barriers", env: "DS_MERGE_BARRIERS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "feedback_exact", env: "DS_FEEDBACK_EXACT", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "cp_classes", env: "DS_CP_CLASSES", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "race_checks", env: "DS_RACE_CHECKS", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "data_snapshots", env: "DS_DATA_SNAPSHOTS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "forward_copies", env: "DS_FORWARD_COPIES", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "sync_cs", env: "DS_SYNC_CS_ON", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "par_min", env: "DS_PAR_MIN", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "label_early", env: "DS_LABEL_EARLY", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "par_min_compute", env: "DS_PAR_MIN_COMPUTE", default: 192, value: AtomicU64::new(UNSET) },
        Tunable { name: "chain_memo", env: "DS_CHAIN_MEMO", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "wait_yields", env: "DS_WAIT_YIELDS", default: 800, value: AtomicU64::new(UNSET) },
        Tunable { name: "timer_sleep", env: "DS_TIMER_SLEEP", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "cp_classes_acb", env: "DS_CP_CLASSES_ACB", default: 0x50, value: AtomicU64::new(UNSET) },
        Tunable { name: "shadow_args", env: "DS_SHADOW_ARGS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "skip_copies", env: "DS_SKIP_COPIES", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "zero_fill_clears", env: "DS_ZERO_FILL_CLEARS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "flip_async", env: "DS_FLIP_ASYNC", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "wait_ahead", env: "DS_WAIT_AHEAD", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "marks_unlocked", env: "DS_MARKS_UNLOCKED", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "lock_relief", env: "DS_LOCK_RELIEF", default: 3, value: AtomicU64::new(UNSET) },
        Tunable { name: "prep_pool", env: "DS_PREP_POOL", default: 2, value: AtomicU64::new(UNSET) },
        Tunable { name: "ww_probe", env: "DS_WW_PROBE", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "cmdbuf_merge", env: "DS_CMDBUF_MERGE", default: 2, value: AtomicU64::new(UNSET) },
        Tunable { name: "par_spins", env: "DS_PAR_SPINS", default: 512, value: AtomicU64::new(UNSET) },
        Tunable { name: "slots_gfx", env: "DS_GPU_SLOTS_GFX", default: 12, value: AtomicU64::new(UNSET) },
        Tunable { name: "split_every", env: "DS_SPLIT_EVERY", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "plan_check", env: "DS_PLAN_CHECK", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "homes_watch", env: "DS_HOMES_WATCH", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "image_homes", env: "DS_IMAGE_HOMES", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "attachless_draws", env: "DS_ATTACHLESS_DRAWS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "block_tails", env: "DS_BLOCK_TAILS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "mip_views", env: "DS_MIP_VIEWS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "compile_ahead", env: "DS_COMPILE_AHEAD", default: COMPILE_AHEAD_AUTO, value: AtomicU64::new(UNSET) },
        Tunable { name: "label_latency", env: "DS_LABEL_LATENCY", default: 2000, value: AtomicU64::new(UNSET) },
        Tunable { name: "precompile", env: "DS_PRECOMPILE", default: 2, value: AtomicU64::new(UNSET) },
        Tunable { name: "precompile_workers", env: "DS_PRECOMPILE_WORKERS", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "depth_views", env: "DS_DEPTH_VIEWS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "pre_trust", env: "DS_PRE_TRUST", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "draw_repeat", env: "DS_DRAW_REPEAT", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "cpu_args_base", env: "DS_CPU_ARGS_BASE", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "sgpr_pc", env: "DS_SGPR_PC", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "fill_skip", env: "DS_FILL_SKIP", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "image_evict", env: "DS_IMAGE_EVICT", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "vram_high", env: "DS_VRAM_HIGH", default: 85, value: AtomicU64::new(UNSET) },
        Tunable { name: "vram_low", env: "DS_VRAM_LOW", default: 75, value: AtomicU64::new(UNSET) },
        Tunable { name: "skip_cmds", env: "DS_SKIP_CMDS", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "xwait_skip", env: "DS_XWAIT_SKIP", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "batch_cs", env: "DS_BATCH_CS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "job_idle", env: "DS_JOB_IDLE", default: crate::jobidle::DEFAULT_IDLE, value: AtomicU64::new(UNSET) },
        Tunable { name: "job_sleep", env: "DS_JOB_SLEEP", default: crate::jobidle::DEFAULT_SLEEP, value: AtomicU64::new(UNSET) },
        Tunable { name: "job_watch", env: "DS_JOB_WATCH", default: crate::jobidle::DEFAULT_WATCH, value: AtomicU64::new(UNSET) },
        Tunable { name: "sgpr_ubo", env: "DS_SGPR_UBO", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "power_optout", env: "DS_POWER_OPTOUT", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "flip_grid", env: "DS_FLIP_GRID", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "present_fit", env: "DS_PRESENT_FIT", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "frame_cap", env: "DS_FRAME_CAP", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "scrub_ms", env: "DS_SCRUB_MS", default: 10, value: AtomicU64::new(UNSET) },
        Tunable { name: "skip_steps", env: "DS_SKIP_STEPS", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "stencil_export", env: "DS_STENCIL_EXPORT", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "shadow_share_min", env: "DS_SHADOW_SHARE_MIN", default: 16384, value: AtomicU64::new(UNSET) },
        Tunable { name: "past_runs", env: "DS_PAST_RUNS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "past_drop", env: "DS_PAST_DROP", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "acm_reverb", env: "DS_ACM_REVERB", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "trace_waits", env: "DS_TRACE_WAITS_N", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "plan_fast", env: "DS_PLAN_FAST", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "async_particles", env: "DS_ASYNC_PARTICLES", default: 2, value: AtomicU64::new(UNSET) },
        Tunable { name: "shadow_pre", env: "DS_SHADOW_PRE", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "home_read_min", env: "DS_HOME_READ_MIN", default: 1 << 20, value: AtomicU64::new(UNSET) },
        Tunable { name: "shadow_max", env: "DS_SHADOW_MAX", default: 4 << 20, value: AtomicU64::new(UNSET) },
        Tunable { name: "acb_cpus", env: "DS_ACB_CPUS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "host_census", env: "DS_HOST_CENSUS", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "placement", env: "DS_PLACEMENT", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "acb50_cpus", env: "DS_ACB50_CPUS", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "home_check_unlocked", env: "DS_HOME_CHECK_UNLOCKED", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "home_check_win", env: "DS_HOME_CHECK_WIN", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "gpu_chains", env: "DS_GPU_CHAINS", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "forward_earlier", env: "DS_FORWARD_EARLIER", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "forward_held", env: "DS_FORWARD_HELD", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "past_backoff", env: "DS_PAST_BACKOFF", default: 16, value: AtomicU64::new(UNSET) },
        Tunable { name: "submit_coalesce", env: "DS_SUBMIT_COALESCE", default: 16, value: AtomicU64::new(UNSET) },
        Tunable { name: "past_check", env: "DS_PAST_CHECK", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "past_hot", env: "DS_PAST_HOT", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "past_conflict_hold", env: "DS_PAST_CONFLICT_HOLD", default: 600, value: AtomicU64::new(UNSET) },
        Tunable { name: "fe2_wide_pages", env: "DS_FE2_WIDE_PAGES", default: 64, value: AtomicU64::new(UNSET) },
        Tunable { name: "par_floor", env: "DS_PAR_FLOOR", default: 48, value: AtomicU64::new(UNSET) },
        Tunable { name: "fe2_cpw_close", env: "DS_FE2_CPW_CLOSE", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "fe2_cpw_waited", env: "DS_FE2_CPW_WAITED", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "early_auto", env: "DS_EARLY_AUTO", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "write_marks", env: "DS_WRITE_MARKS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "lod_late", env: "DS_LOD_LATE", default: 8, value: AtomicU64::new(UNSET) },
        Tunable { name: "lod_skip", env: "DS_LOD_SKIP", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "gpu_detile", env: "DS_GPU_DETILE", default: 8, value: AtomicU64::new(UNSET) },
        Tunable { name: "mark_touch", env: "DS_MARK_TOUCH", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "upload_batch", env: "DS_UPLOAD_BATCH", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "record_defer", env: "DS_RECORD_DEFER", default: 5, value: AtomicU64::new(UNSET) },
        Tunable { name: "fill_partial", env: "DS_FILL_PARTIAL", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "fe2_back_granule", env: "DS_FE2_BACK_GRANULE", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "ballast_ns", env: "DS_BALLAST_NS", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "ballast_at", env: "DS_BALLAST_AT", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "async_compute", env: "DS_ASYNC_COMPUTE", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "vram_others", env: "DS_VRAM_OTHERS", default: 512, value: AtomicU64::new(UNSET) },
        Tunable { name: "mirror_cold", env: "DS_MIRROR_COLD", default: 3600, value: AtomicU64::new(UNSET) },
        Tunable { name: "buffer_delta", env: "DS_BUFFER_DELTA", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "lod_cs", env: "DS_LOD_CS", default: 8, value: AtomicU64::new(UNSET) },
        Tunable { name: "tr_ballast", env: "DS_TR_BALLAST", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "prep_memo", env: "DS_PREP_MEMO", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "fe3_scan", env: "DS_FE3_SCAN", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "uncapped", env: "DS_UNCAPPED", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "cpw_lazy", env: "DS_CPW_LAZY", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "wb_probe", env: "DS_WB_PROBE", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "wb_probe_site", env: "DS_WB_PROBE_SITE", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "unb_bound", env: "DS_UNB_BOUND", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "kco", env: "DS_KCO", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "r2", env: "DS_R2", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "past_subs", env: "DS_PAST_SUBS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "par_compute", env: "DS_PAR_COMPUTE", default: 1000, value: AtomicU64::new(UNSET) },
        Tunable { name: "submit_fuse", env: "DS_SUBMIT_FUSE", default: 2, value: AtomicU64::new(UNSET) },
        Tunable { name: "behind_quiet", env: "DS_BEHIND_QUIET", default: 2, value: AtomicU64::new(UNSET) },
        Tunable { name: "behind_us", env: "DS_BEHIND_US", default: 300, value: AtomicU64::new(UNSET) },
        Tunable { name: "async_gfx", env: "DS_ASYNC_GFX", default: if cfg!(target_os = "macos") { 1 } else { 0 }, value: AtomicU64::new(UNSET) },
        Tunable { name: "async_gfx_workers", env: "DS_ASYNC_GFX_WORKERS", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "held_runs", env: "DS_HELD_RUNS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "past_repair", env: "DS_PAST_REPAIR", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "held_min", env: "DS_HELD_MIN", default: 192, value: AtomicU64::new(UNSET) },
        Tunable { name: "async_gfx_inline", env: "DS_ASYNC_GFX_INLINE", default: 12, value: AtomicU64::new(UNSET) },
        Tunable { name: "zk", env: "DS_ZK", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "xq_pre_c", env: "DS_XQ_PRE_C", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "lean", env: "DS_LEAN", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "lane", env: "DS_LANE", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "join", env: "DS_JOIN", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "copy_snap", env: "DS_COPY_SNAP", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "headless_present", env: "DS_HEADLESS_PRESENT", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "pace_step", env: "DS_PACE_STEP", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "pace_smooth", env: "DS_PACE_SMOOTH", default: 8, value: AtomicU64::new(UNSET) },
        Tunable { name: "pace_phys", env: "DS_PACE_PHYS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "vrr", env: "DS_VRR", default: 2, value: AtomicU64::new(UNSET) },
        Tunable { name: "tick_lead", env: "DS_TICK_LEAD", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "layer_clears", env: "DS_LAYER_CLEARS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "arm_inline_max", env: "DS_ARM_INLINE_MAX", default: 1024, value: AtomicU64::new(UNSET) },
        Tunable { name: "fast_read", env: "DS_FAST_READ", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "submit_hold", env: "DS_SUBMIT_HOLD", default: 3000, value: AtomicU64::new(UNSET) },
        Tunable { name: "image_reload_gpu", env: "DS_IMAGE_RELOAD_GPU", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "clear_gpu", env: "DS_CLEAR_GPU", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "draw_args_gpu", env: "DS_DRAW_ARGS_GPU", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "adopt_written", env: "DS_ADOPT_WRITTEN", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "forward_cp", env: "DS_FORWARD_CP", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "cleared_reads", env: "DS_CLEARED_READS", default: 3, value: AtomicU64::new(UNSET) },
        Tunable { name: "marks_lean", env: "DS_MARKS_LEAN", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "keep_part_hashes", env: "DS_KEEP_PART_HASHES", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "share_checks", env: "DS_SHARE_CHECKS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "forward_claims", env: "DS_FORWARD_CLAIMS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "granule_spans", env: "DS_GRANULE_SPANS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "shared_picks", env: "DS_SHARED_PICKS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "forward_cp_copies", env: "DS_FORWARD_CP_COPIES", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "picks_span", env: "DS_PICKS_SPAN", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "table_views", env: "DS_TABLE_VIEWS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "learn_tables", env: "DS_LEARN_TABLES", default: 3, value: AtomicU64::new(UNSET) },
        Tunable { name: "open_lengths", env: "DS_OPEN_LENGTHS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "still_reads", env: "DS_STILL_READS", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "share_outside", env: "DS_SHARE_OUTSIDE", default: if cfg!(target_os = "macos") { 0 } else { 1 }, value: AtomicU64::new(UNSET) },
        Tunable { name: "gpu_clock", env: "DS_GPU_CLOCK", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "rt_hw", env: "DS_RT_HW", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "mirror_still", env: "DS_MIRROR_STILL", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "noop_ps", env: "DS_NOOP_PS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "par_chunk", env: "DS_PAR_CHUNK", default: 16, value: AtomicU64::new(UNSET) },
        Tunable { name: "par_wake", env: "DS_PAR_WAKE", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "submit_hold_run", env: "DS_SUBMIT_HOLD_RUN", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "par_cut", env: "DS_PAR_CUT", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "gfx_handshakes", env: "DS_GFX_HANDSHAKES", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "skip_free", env: "DS_SKIP_FREE", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "eop_marker", env: "DS_EOP_MARKER", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "group_picks", env: "DS_GROUP_PICKS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "open_grow", env: "DS_OPEN_GROW", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "seg_reserve", env: "DS_SEG_RESERVE", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "count_cap", env: "DS_COUNT_CAP", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "rays", env: "DS_RAYS", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "submit_behind", env: "DS_SUBMIT_BEHIND", default: 2, value: AtomicU64::new(UNSET) },
        Tunable { name: "async_big", env: "DS_ASYNC_BIG", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "read_mark_end", env: "DS_READ_MARK_END", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "evict_short", env: "DS_EVICT_SHORT", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "evict_by_time", env: "DS_EVICT_BY_TIME", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "own_narrow", env: "DS_OWN_NARROW", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "cond_narrow", env: "DS_COND_NARROW", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "odd_copies", env: "DS_ODD_COPIES", default: if cfg!(target_os = "macos") { 0 } else { 1 }, value: AtomicU64::new(UNSET) },
        Tunable { name: "tr_set", env: "DS_TR_SET", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "feed_by", env: "DS_FEED_BY", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "chain_numbers", env: "DS_CHAIN_NUMBERS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "chain_stats", env: "DS_CHAIN_STATS", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "lean_chains", env: "DS_LEAN_CHAINS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "lean_tables", env: "DS_LEAN_TABLES", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "store_arrays", env: "DS_STORE_ARRAYS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "reload_check", env: "DS_RELOAD_CHECK", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "reload_log", env: "DS_RELOAD_LOG", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "reload_rows", env: "DS_RELOAD_ROWS", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "run_multi_start", env: "DS_RUN_MULTI_START", default: 2, value: AtomicU64::new(UNSET) },
        Tunable { name: "multi_share", env: "DS_MULTI_SHARE", default: if cfg!(target_os = "macos") { 1 } else { 8 }, value: AtomicU64::new(UNSET) },
        Tunable { name: "textures_back", env: "DS_TEXTURES_BACK", default: if cfg!(target_os = "macos") { 0 } else { 1 }, value: AtomicU64::new(UNSET) },
        Tunable { name: "empty_slabs", env: "DS_EMPTY_SLABS", default: if cfg!(target_os = "macos") { 0 } else { 1 }, value: AtomicU64::new(UNSET) },
        Tunable { name: "image_ages", env: "DS_IMAGE_AGES", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "old_drop", env: "DS_OLD_DROP", default: if cfg!(target_os = "macos") { 0 } else { 2 }, value: AtomicU64::new(UNSET) },
        Tunable { name: "old_drop_l1", env: "DS_OLD_DROP_L1", default: 2, value: AtomicU64::new(UNSET) },
        Tunable { name: "old_drop_l2", env: "DS_OLD_DROP_L2", default: 10, value: AtomicU64::new(UNSET) },
        Tunable { name: "old_drop_l2_over", env: "DS_OLD_DROP_L2_OVER", default: 5, value: AtomicU64::new(UNSET) },
        Tunable { name: "old_drop_cap_mib", env: "DS_OLD_DROP_CAP_MIB", default: 64, value: AtomicU64::new(UNSET) },
        Tunable { name: "system_stock", env: "DS_SYSTEM_STOCK", default: if cfg!(target_os = "macos") { 0 } else { 4 }, value: AtomicU64::new(UNSET) },
        Tunable { name: "staging_mib", env: "DS_STAGING_MIB", default: if cfg!(target_os = "macos") { 0 } else { 128 }, value: AtomicU64::new(UNSET) },
        Tunable { name: "copy_blocks", env: "DS_COPY_BLOCKS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "copy_blocks_mib", env: "DS_COPY_BLOCKS_MIB", default: 384, value: AtomicU64::new(UNSET) },
        Tunable { name: "title_order", env: "DS_TITLE_ORDER", default: if cfg!(target_os = "macos") { 0 } else { 1 }, value: AtomicU64::new(UNSET) },
        Tunable { name: "slots_read", env: "DS_SLOTS_READ", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "slot_check_all", env: "DS_SLOT_CHECK_ALL", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "cost_by_program", env: "DS_COST_BY_PROGRAM", default: if cfg!(target_os = "macos") { 0 } else { 2 }, value: AtomicU64::new(UNSET) },
        Tunable { name: "pick_base", env: "DS_PICK_BASE", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "shared_parts", env: "DS_SHARED_PARTS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "tex_large", env: "DS_TEX_LARGE", default: if cfg!(target_os = "macos") { 0 } else { 2 }, value: AtomicU64::new(UNSET) },
        Tunable { name: "clear_outside", env: "DS_CLEAR_OUTSIDE", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "lean_ways", env: "DS_LEAN_WAYS", default: 4, value: AtomicU64::new(UNSET) },
        Tunable { name: "tex_census", env: "DS_TEX_CENSUS", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "first_tex", env: "DS_FIRST_TEX", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "tex_helpers", env: "DS_TEX_HELPERS", default: if cfg!(target_os = "macos") { 0 } else { 4 }, value: AtomicU64::new(UNSET) },
        Tunable { name: "lockfree_due", env: "DS_LOCKFREE_DUE", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "fill_index", env: "DS_FILL_INDEX", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "scrub_steps", env: "DS_SCRUB_STEPS", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "empty_views", env: "DS_EMPTY_VIEWS", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "import_exact", env: "DS_IMPORT_EXACT", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "flip_raise", env: "DS_FLIP_RAISE", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "ngs2_user_fx", env: "DS_NGS2_USER_FX", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "ngs2_ramp", env: "DS_NGS2_RAMP", default: 1, value: AtomicU64::new(UNSET) },
        // (1: want of memory drops no import window programs read through the page table.)
        Tunable { name: "keep_read", env: "DS_KEEP_READ", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "share_groups", env: "DS_SHARE_GROUPS", default: 4, value: AtomicU64::new(UNSET) },
        Tunable { name: "retire_moved", env: "DS_RETIRE_MOVED", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "image_keep_mib", env: "DS_IMAGE_KEEP_MIB", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "stencil_feed", env: "DS_STENCIL_FEED", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "lfe_fold", env: "DS_LFE_FOLD", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "reserved_285", env: "DS_RESERVED_285", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "fuse_in_place", env: "DS_FUSE_IN_PLACE", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "fill_formats", env: "DS_FILL_FORMATS", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "single_clears", env: "DS_SINGLE_CLEARS", default: 3, value: AtomicU64::new(UNSET) },
        Tunable { name: "relay_waits", env: "DS_RELAY_WAITS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "mirror_share", env: "DS_MIRROR_SHARE", default: 30, value: AtomicU64::new(UNSET) },
        Tunable { name: "mirror_room", env: "DS_MIRROR_ROOM", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "ngs2_mix", env: "DS_NGS2_MIX", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "hole_rebuild", env: "DS_HOLE_REBUILD", default: 2, value: AtomicU64::new(UNSET) },
        Tunable { name: "reserved_294", env: "DS_RESERVED_294", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "index_room", env: "DS_INDEX_ROOM", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "tess", env: "DS_TESS", default: if cfg!(gpu_metal) { 0 } else { 1 }, value: AtomicU64::new(UNSET) },
        Tunable { name: "gs_mesh", env: "DS_GS_MESH", default: if cfg!(gpu_metal) { 0 } else { 1 }, value: AtomicU64::new(UNSET) },
        Tunable { name: "seam_note", env: "DS_SEAM_NOTE", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "odd_formats", env: "DS_ODD_FORMATS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "rt_first_contents", env: "DS_RT_FIRST_CONTENTS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "record_firsts", env: "DS_RECORD_FIRSTS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "base_word", env: "DS_BASE_WORD", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "first_clears", env: "DS_FIRST_CLEARS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "one_depth", env: "DS_ONE_DEPTH", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "htile_block", env: "DS_HTILE_BLOCK", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "clear_each", env: "DS_CLEAR_EACH", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "depth_layers", env: "DS_DEPTH_LAYERS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "depth_first_contents", env: "DS_DEPTH_FIRST_CONTENTS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "applied_fills", env: "DS_APPLIED_FILLS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "msaa_real", env: "DS_MSAA_REAL", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "metal_stages", env: "DS_METAL_STAGES", default: 7, value: AtomicU64::new(UNSET) },
        Tunable { name: "metal_quiet", env: "DS_METAL_QUIET", default: 31, value: AtomicU64::new(UNSET) },
        Tunable { name: "free_keeps_pool", env: "DS_FREE_KEEPS_POOL", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "draw_args_buffer", env: "DS_DRAW_ARGS_BUFFER", default: 2, value: AtomicU64::new(UNSET) },
        Tunable { name: "live_memo", env: "DS_LIVE_MEMO", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "bind_split", env: "DS_BIND_SPLIT", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "key_lists", env: "DS_KEY_LISTS", default: 3, value: AtomicU64::new(UNSET) },
        Tunable { name: "lean_learned", env: "DS_LEAN_LEARNED", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "table_ahead", env: "DS_TABLE_AHEAD", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "list_memo", env: "DS_LIST_MEMO", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "show_registered", env: "DS_SHOW_REGISTERED", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "place_out_mib", env: "DS_PLACE_OUT_MIB", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "room_moves", env: "DS_ROOM_MOVES", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "room_textures", env: "DS_ROOM_TEXTURES", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "htile_marks", env: "DS_HTILE_MARKS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "order_stamps", env: "DS_ORDER_STAMPS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "whole_runs", env: "DS_WHOLE_RUNS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "ray_walk", env: "DS_RAY_WALK", default: 3, value: AtomicU64::new(UNSET) },
        Tunable { name: "ring_stock", env: "DS_RING_STOCK", default: if cfg!(any(target_os = "linux", windows)) { 448 } else { 0 }, value: AtomicU64::new(UNSET) },
        Tunable { name: "linear_memory", env: "DS_LINEAR_MEMORY", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "single_targets", env: "DS_SINGLE_TARGETS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "own_in_place", env: "DS_OWN_IN_PLACE", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "seen_raw", env: "DS_SEEN_RAW", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "key_list_room", env: "DS_KEY_LIST_ROOM", default: 4096, value: AtomicU64::new(UNSET) },
        Tunable { name: "moves_beside_copies", env: "DS_MOVES_BESIDE_COPIES", default: cfg!(windows) as u64, value: AtomicU64::new(UNSET) },
        Tunable { name: "mirror_cold_secs", env: "DS_MIRROR_COLD_SECS", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "filter_minmax", env: "DS_FILTER_MINMAX", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "volumes_ride", env: "DS_VOLUMES_RIDE", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "keep_parts", env: "DS_KEEP_PARTS", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "split_by_card", env: "DS_SPLIT_BY_CARD", default: 2, value: AtomicU64::new(UNSET) },
        Tunable { name: "clear_words", env: "DS_CLEAR_WORDS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "label_merges", env: "DS_LABEL_MERGES", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "stencil_sides", env: "DS_STENCIL_SIDES", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "table_base", env: "DS_TABLE_BASE", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "pause_direct", env: "DS_PAUSE_DIRECT", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "first_sample", env: "DS_FIRST_SAMPLE", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "picked_null", env: "DS_PICKED_NULL", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "first_feeds", env: "DS_FIRST_FEEDS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "whole_arrays", env: "DS_WHOLE_ARRAYS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "two_stencils", env: "DS_TWO_STENCILS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "table_memo", env: "DS_TABLE_MEMO", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "depth_looks", env: "DS_DEPTH_LOOKS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "map_run_memo", env: "DS_MAP_RUN_MEMO", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "texture_facts", env: "DS_TEXTURE_FACTS", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "sync_census", env: "DS_SYNC_CENSUS", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "stock_holds", env: "DS_STOCK_HOLDS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "unbind_words", env: "DS_UNBIND_WORDS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "page_sums", env: "DS_PAGE_SUMS", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "reset_twins", env: "DS_RESET_TWINS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "mark_blocks", env: "DS_MARK_BLOCKS", default: 1, value: AtomicU64::new(UNSET) },
        // The absolute ends of the title's waits count from its own time of day (0: from the host's).
        Tunable { name: "abs_wait_clock", env: "DS_ABS_WAIT_CLOCK", default: 1, value: AtomicU64::new(UNSET) },
        // A thread that only asks with waits of zero, over and over, waits this long (us; 0: never).
        Tunable { name: "spin_wait", env: "DS_SPIN_WAIT", default: 200, value: AtomicU64::new(UNSET) },
        Tunable { name: "linear_kin", env: "DS_LINEAR_KIN", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "stock_apart", env: "DS_STOCK_APART", default: 1, value: AtomicU64::new(UNSET) },
        // Microseconds a thread rests that is caught searching for work (`searchers`; 0: off), and the
        // bytes of the place such threads stand in (0: its own size).
        Tunable { name: "search_rest", env: "DS_SEARCH_REST", default: 1000, value: AtomicU64::new(UNSET) },
        Tunable { name: "search_place", env: "DS_SEARCH_PLACE", default: 0, value: AtomicU64::new(UNSET) },
        // (512 since a placement over a hole is never refused while the mappings are held: refused, it
        // read as zeros, and a ray tree program of Galactic Racer looped until the watchdog, 2027-01-02.)
        Tunable { name: "hole_pieces", env: "DS_HOLE_PIECES", default: 512, value: AtomicU64::new(UNSET) },
        Tunable { name: "linear_giveback", env: "DS_LINEAR_GIVEBACK", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "fill_kin", env: "DS_FILL_KIN", default: 1, value: AtomicU64::new(UNSET) },
        // (8: GTA VI on the still boat by turns, +0.10 ms of 58.9, and the pairs do not agree, 2027-01-02.)
        Tunable { name: "filled_ways", env: "DS_FILLED_WAYS", default: 8, value: AtomicU64::new(UNSET) },
        // (Off: nothing for it to do in most titles, and a little slower in GTA VI by turns,
        // +0.33 ms a frame (+-0.22), 2027-01-01. For the packs that need it.)
        Tunable { name: "alias_clears", env: "DS_ALIAS_CLEARS", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "rewind_marks", env: "DS_REWIND_MARKS", default: if cfg!(target_os = "macos") { 0 } else { 1 }, value: AtomicU64::new(UNSET) },
        // (On: where a title sends such packets, 5.1 ms a frame shorter, 7 of 7 pairs in two starts;
        // no effect in two titles without any it can take, 2027-01-02. Not on macOS: never run there.)
        Tunable { name: "bundle_draws", env: "DS_BUNDLE_DRAWS", default: if cfg!(target_os = "macos") { 0 } else { 3 }, value: AtomicU64::new(UNSET) },
        Tunable { name: "volume_reloads", env: "DS_VOLUME_RELOADS", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "push_room", env: "DS_PUSH_ROOM", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "chunk_snaps", env: "DS_CHUNK_SNAPS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "sample_locations", env: "DS_SAMPLE_LOCATIONS", default: 0, value: AtomicU64::new(UNSET) },
        Tunable { name: "store_orders", env: "DS_STORE_ORDERS", default: 1, value: AtomicU64::new(UNSET) },
        Tunable { name: "queue_depth", env: "DS_QUEUE_DEPTH", default: 1, value: AtomicU64::new(UNSET) },
    ];

    /// A switch's value: one relaxed load once set (inlined into every
    /// caller; the per-command paths read dozens of switches).
    #[inline(always)]
    fn get(i: usize) -> u64 {
        let v = ALL[i].value.load(Ordering::Relaxed);
        if v != UNSET {
            return v;
        }
        first_get(i)
    }

    /// One step of a countdown switch (`tune trace_waits <n>` and the
    /// like): true while it was above 0. Found by name: removing a switch
    /// renumbers the positions `get` reads (a literal position here once
    /// counted down `shadow_pre` instead of `trace_waits`).
    #[cold]
    fn count_down(name: &str) -> bool {
        ALL.iter().find(|t| t.name == name).is_some_and(|t| t.value.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| if v != UNSET && v > 0 { Some(v - 1) } else { None }).is_ok())
    }

    /// The first read of a switch: its environment variable, else the player's choice where the
    /// advanced settings list a setting of its name (`dsconfig::advanced`, numeric keys), else its
    /// default.
    #[cold]
    #[inline(never)]
    fn first_get(i: usize) -> u64 {
        let t = &ALL[i];
        let chosen = || {
            let s = dsconfig::advanced::CATALOGUE.iter().find(|s| s.id == t.name)?;
            s.chosen(&dsconfig::paths::Paths::current())?.parse().ok()
        };
        let v = std::env::var(t.env).ok().and_then(|x| x.trim().parse().ok()).or_else(chosen).unwrap_or(t.default);
        t.value.store(v, Ordering::Relaxed);
        v
    }

    /// Images whose memory GPU buffer writes covered get its bytes in the command stream (0:
    /// after a drain, through the CPU; 1: in a batch submitted at once; 2: a drain after it, 4: the
    /// batch left open, both diagnosis; 3: only inside front end
    /// 2's mirror, the others after a drain, as before 2026-12-25). Outside the mirror the bytes
    /// are read from the guest memory's own import, as a buffer binding there reads them (also
    /// the metadata words a fast clear decided in the stream reads, `Exec::clear_on_gpu`).
    #[inline]
    pub fn image_reload_gpu() -> u64 {
        get(IMAGE_RELOAD_GPU)
    }

    /// Fast clears whose metadata shaders may have written are decided in the command stream
    /// (`Exec::clear_on_gpu`; 0: after a drain, by the CPU).
    #[inline]
    pub fn clear_gpu() -> bool {
        get(CLEAR_GPU) != 0
    }

    /// Indirect draws whose arguments GPU work is still to write take them on the GPU
    /// (`Exec::args_pending`; 0: the CPU waits for that work and reads them: one 7 ms wait a frame
    /// in Gran Turismo 7 on Metal, 2026-12-28).
    #[inline]
    pub fn draw_args_gpu() -> bool {
        get(DRAW_ARGS_GPU) != 0
    }

    /// A draw whose record the GPU reads binds its index buffer as far as the title has mapped it
    /// (`exec::index_room`; 0: by its stated size, and the draw is lost when that goes past the
    /// mapping: Black Flag states 512 MiB for a pool of 256, and Edward's face was missing in some
    /// close-ups, 2026-12-31).
    pub fn index_room() -> bool {
        get(295) != 0
    }

    const BUNDLE_DRAWS: usize = 373;

    /// Multi-draw packets whose count stands in the packet, as one indirect command that takes all
    /// its records on the GPU (`Cp::draw_bundle`): 0 off; 1 only counted, by what stands in the
    /// way; 2 where GPU work still writes the records; 3 wherever the GPU can read them.
    pub fn bundle_draws() -> u64 {
        get(BUNDLE_DRAWS)
    }

    /// Indirect records outside the mirror are read from their producer's published buffer
    /// (`Exec::args_pending`; 0: the CPU waits for the producer and reads them). 1: plain records
    /// alone; 2: indexed ones too, and those of a producer handed over before and still running
    /// (Ghost of Yotei, walking at the home base, 2026-12-30, turns of 1 and 2: 6.1 against 0.2 ms
    /// a frame of waiting for them).
    pub fn draw_args_buffer() -> u64 {
        get(314)
    }

    /// Textures stored into while GPU work still writes their memory get its bytes in the command
    /// stream (`Exec::adopt_stored_textures`; 0: after a drain, through the CPU).
    #[inline]
    pub fn adopt_written() -> bool {
        get(ADOPT_WRITTEN) != 0
    }

    /// Small data writes of the command processors, done by the GPU, are read before they ran
    /// (`forward::add_cp`; 0: their readers wait for the write).
    #[inline]
    pub fn forward_cp() -> bool {
        get(FORWARD_CP) != 0
    }

    /// Images read after a fast clear and no draw get the clear (`Images::claim_cleared`): 1 those
    /// dispatches read, 2 those draws read too, 3 also with no write to their memory under way; 0:
    /// what their memory holds, after a wait for its writers.
    #[inline]
    pub fn cleared_reads() -> u64 {
        get(CLEARED_READS)
    }

    /// Cleared metadata blocks remembered under one hash for `cleared_reads` (`images::Filled`), up
    /// to 8. 1: as before, two of one hash forget each other; 0: one block in all, for tests.
    #[inline]
    pub fn filled_ways() -> u64 {
        get(FILLED_WAYS)
    }
    const FILLED_WAYS: usize = 370;

    /// A blocking push of sound (`sceAudioOut2ContextPush`) returns once the title's queue has room
    /// again, not as soon as its grain is in. 0: as before. Live.
    #[inline]
    pub fn push_room() -> bool {
        get(PUSH_ROOM) != 0
    }
    const PUSH_ROOM: usize = 375;

    /// Each lane of a store marks its own words in the written-bit map, after a look whether they
    /// are marked (`rdna::translate::Spec::marks_lean`); 0: the subgroup's lanes combine theirs.
    /// Read when a stage is prepared.
    #[inline]
    pub fn marks_lean() -> bool {
        get(MARKS_LEAN) != 0
    }

    /// Hashes of the guest bytes under parts of a texture the GPU wrote stand until a write to them
    /// is noticed (`images::parts_to_hash`); 0: taken again at each store.
    pub fn keep_part_hashes() -> bool {
        get(KEEP_PART_HASHES) != 0
    }

    /// Recorders that need the same pages checked for CPU writes let one of them do it
    /// (`fe2::mirror_pages`); 0: each checks them itself.
    pub fn share_checks() -> bool {
        get(SHARE_CHECKS) != 0
    }

    /// Structures a command processor wrote stay known to their readers past a program that binds
    /// a much larger buffer over them, once it was found to leave them alone
    /// (`forward::claimed`); 0: every reader after it waits for it.
    pub fn forward_claims() -> bool {
        get(FORWARD_CLAIMS) != 0
    }

    /// A shader input reader keeps the readable granules the readability map answered for as
    /// spans of its own (`Reader::readable_full`); 0: it asks the map at every such read.
    pub fn granule_spans() -> bool {
        get(GRANULE_SPANS) != 0
    }

    /// The textures a draw's records name, worked out by one recording thread, are kept for all
    /// of them (`shaders::picks_get`); 0: each thread keeps its own.
    pub fn shared_picks() -> bool {
        get(SHARED_PICKS) != 0
    }

    /// A command processor's memory copy whose source no GPU work still writes is forwarded to
    /// its readers like a write of the words (`Exec::gpu_cp_copy`); 0: they wait for the copy.
    pub fn forward_cp_copies() -> bool {
        get(FORWARD_CP_COPIES) != 0
    }

    /// Texture tables with more entries than are bound, read at offsets only the GPU knows, bind
    /// the entries their programs were seen to use (`tablelearn`); 0: the table's first ones. 2:
    /// also where the offsets come from more records than are looked at. 3: and those of at most
    /// `tablelearn::WHOLE` entries are bound whole.
    pub fn learn_tables() -> u64 {
        get(LEARN_TABLES)
    }

    /// A buffer whose length its program reads itself counts as written up to that length, where
    /// no GPU work still writes it (`Exec::open_written`); 0: up to all that is bound.
    pub fn open_lengths() -> bool {
        get(OPEN_LENGTHS) != 0
    }

    /// Import windows that programs read through the page table stay while memory is short, but for
    /// the last of it (`exec::keeps_read`).
    #[inline]
    pub fn keep_read() -> bool {
        get(KEEP_READ) != 0
    }

    /// Programs whose waits for GPU writes never changed a word they read do without (`still`).
    #[inline]
    pub fn still_reads() -> bool {
        get(STILL_READS) != 0
    }

    /// Batch-start copies of memory outside front end 2's mirror are shared across batches
    /// (`precache::shares`); 2: buffers over `pre_max` too (`precache::big`). A title whose whole
    /// heap lies out there copied 116 MB a frame, 91% of it a range copied before in the same
    /// frame: shared, the card's time fell from 41.8 to 36.4 ms a frame, and from 64.2 to 55.1 in
    /// a heavier view with the larger ones as well (one launch, switched live, 2026-12-24). On (1)
    /// since 2026-12-31, with at most `precache::OUTSIDE_MIB` of video memory: a still view 2.35 ms
    /// a frame faster in 10 of 10 pairs, a film 72.1 to 73.2 ms against 74.3; driving is not
    /// settled. (Not measured on macOS: off there.)
    #[inline]
    pub fn share_outside() -> bool {
        get(SHARE_OUTSIDE) != 0
    }

    #[inline]
    pub fn share_outside_big() -> bool {
        get(SHARE_OUTSIDE) >= 2 && pre_max() != 0
    }

    /// A steady power state asked of an AMD card (`vk::clocks`): 0 its own, 1 standard, 4 peak, 5 its own
    /// with short spells of peak when it sinks (`vk::clocks::Kicks`).
    pub fn gpu_clock() -> u64 {
        get(GPU_CLOCK)
    }

    /// Ray tests run as the device's instruction where it offers one (`Spec::bvh_hw`); 0: in
    /// arithmetic. Switching translates the programs that trace anew.
    pub fn rt_hw() -> bool {
        get(RT_HW) != 0
    }

    /// Commands that read guest memory through the page table look at the mirror's chunks only
    /// when something changed since the last look (`pagetable::point_at_mirror`); 0: always.
    #[inline]
    pub fn mirror_still() -> bool {
        get(MIRROR_STILL) != 0
    }

    /// Draws nothing comes of the pixel stage of run none (`shaders::ps_addr_run`); 0: whatever
    /// program the registers hold runs.
    #[inline]
    pub fn noop_ps() -> bool {
        get(NOOP_PS) != 0
    }

    /// The fewest commands of a parallel run's chunk when `par_min` is low (`cp::par_plan`: a
    /// third of the run's threshold, not under this). Runs shorter than twice it stay serial.
    #[inline]
    pub fn par_chunk() -> usize {
        (get(PAR_CHUNK) as usize).clamp(2, 64)
    }

    /// A parallel run wakes the one thread its step is for (`par::Run::direct`): the worker
    /// whose chunk's turn came, each on a word of its own, and the command processor only for
    /// a chunk it has to act on (one that stopped, or the run's last). 0: every step wakes all
    /// the run's waiters through its condition variable, one after another. Read once a run.
    /// Raced alone 2026-12-31 (16 logical processors, 9 threads, no card): a run takes 0.1 to 3 %
    /// less, shorter in 127 of 128 blocks; the default since.
    #[inline]
    pub fn par_wake() -> bool {
        get(PAR_WAKE) != 0
    }

    /// The submission thread keeps the batches it took for at most this many microseconds
    /// while the graphics queue's parallel run still has chunks to post and the main queue has
    /// a submission unfinished (`exec::hold_for_more`; `submit_hold` holds only behind two):
    /// the run's parts then go to Vulkan in one submission, their seams cut
    /// (`exec::seamless_replay`), instead of one submission a chunk. 0: no such hold.
    #[inline]
    pub fn submit_hold_run() -> u64 {
        get(SUBMIT_HOLD_RUN)
    }

    /// A graphics run one of whose chunks was dropped at its turn (it read or uploaded over an
    /// earlier part's write, `par::commit`: recorded by its worker for nothing, then again by
    /// the command processor while the chunks after it wait) ends before that chunk's first
    /// command when it is planned again (`Cp::par_plan`): the commands from there are the next
    /// run's, planned once the writer is submitted. On since 2026-12-31: GTA VI's standing boat, 12
    /// turns with it, mean frame faster in 11 of them (0.35 of 69 ms). 0: runs end only where the
    /// stream ends them.
    #[inline]
    pub fn par_cut() -> bool {
        get(PAR_CUT) != 0
    }

    /// The graphics queue's parallel runs go on through its own label handshakes, acquires and
    /// flushes (`cp::gfx_handshakes`).
    #[inline]
    pub fn gfx_handshakes() -> bool {
        get(GFX_HANDSHAKES) != 0
    }

    /// The title's barriers before dispatches they guard nothing for are left out
    /// (`Exec::skip_free`). 1: every queue's, and a wait on a label of the batch's own asks for
    /// the barrier instead of recording it (recorded, it is what most of the barriers that guard
    /// nothing come right after); 2: the same on the graphics queue alone; 3: every queue's, such
    /// waits as without the switch; 4: every queue's such waits ask for the barrier, as the title's
    /// own flushes do, and none is left out: the order stays, only two barriers in a row with no
    /// work between them become one. (1 at GTA VI's prison window: 2.4 flips/s instead of
    /// 12.3, its ray tracing trees built from arguments not there yet, on the compute queues.)
    #[inline]
    pub fn skip_free() -> u64 {
        get(SKIP_FREE)
    }

    /// End-of-pipe labels written by the GPU's own end-of-pipe event (`exec::eop_marker`).
    #[inline]
    pub fn eop_marker() -> bool {
        get(EOP_MARKER) != 0
    }

    /// A texture table whose offset is a record's word, bounded by a count where the program
    /// branches, plus a base word (`rdna::analysis::BufLoad::by_branch`: a ring of descriptors
    /// that moves each frame) binds the entries its records name, each frame anew; 0: learned
    /// from what the program was seen to read, as before (one release, for pairs).
    #[inline]
    pub fn pick_base() -> u64 {
        get(PICK_BASE)
    }

    /// Fast clears whose metadata lies outside front end 2's span (no store counted there) are
    /// decided in the command stream from the metadata's words in the guest memory's own import, as
    /// without front end 2 (`images::gated_clears`, `exec::clear_on_gpu`; the default); 0: read back
    /// on the CPU after a drain of the executor's own batches; 2: as 1, and each such decision is
    /// compared with the CPU's from the words read back after a drain (`exec::CLEAR_CHECK`).
    #[inline]
    pub fn clear_outside() -> u64 {
        get(CLEAR_OUTSIDE)
    }

    /// Without front end 2 (Metal), clears and reloads the GPU decides read the guest memory's import
    /// unless a CPU write of ours still to run reaches what they read (`Exec::guest_import_place`;
    /// 0: unless any is to come at all, and the CPU waits for the GPU then: 22 ms of a 53 ms frame
    /// in STAR WARS: Galactic Racer, 2026-12-28).
    pub fn import_exact() -> bool {
        get(IMPORT_EXACT) != 0
    }

    /// Metal: at most this many MiB of large images let go are kept for the next ones of the same
    /// shape (`metal::backend::Spare`), as the slabs keep their memory on Vulkan. 0: none.
    pub fn image_keep_mib() -> u64 {
        get(IMAGE_KEEP_MIB)
    }

    /// Large images whose memory others were written over go after some flips (`Images::retire`)
    /// also where the backend keeps no freed image memory for the next ones
    /// (`hal::keeps_image_memory`, Metal); 0: there only once video memory is full.
    pub fn retire_moved() -> bool {
        get(RETIRE_MOVED) != 0
    }

    /// The most workgroups per GPU core of a dispatch whose groups are all alike and share one queue
    /// of work (`exec::share_groups`), where the backend asks for it (`GpuBackend::waiting_cores`); 0: as
    /// many as the title asks for. STAR WARS: Galactic Racer on an M4 Max, 32 cores, 2026-12-28:
    /// frozen half a second at a time with 16 and with the title's 45 a core, never with 2, 4 or 8;
    /// and a frame 3 ms shorter.
    pub fn share_groups() -> u32 {
        get(SHARE_GROUPS) as u32
    }

    /// A flip queued behind GPU work counts as an interrupt does (`Exec::raise_after_gpu`): it marks
    /// the frame ready to show and writes no guest memory. 0: as a CPU write of unknown reach, so
    /// that the next frame's first read of the guest memory's import waits for all of this frame.
    pub fn flip_raise() -> bool {
        get(FLIP_RAISE) != 0
    }

    /// The lean lane's compiled plans per thread: entries a key may take in the table
    /// (initially 1,024; grows on repeated evictions): 1 direct-mapped (a key's one slot, the old way), 2, 4 (default) or 8: sets of
    /// that many, the least recently used given up. Live (a plan placed under another value is
    /// compiled again at worst).
    #[inline]
    pub fn lean_ways() -> u64 {
        get(LEAN_WAYS)
    }

    /// Helper threads for texture uploads left for after the image cache's lock
    /// (`images::hand_over`): they read, hash, untile and commit them while the thread that bound
    /// them records on; each batch's hand-over waits for those not committed yet
    /// (`images::handed_wait`), a re-upload after a mapping change too (without them its draws
    /// sample the image's old contents until it is done). 0: none, the binding thread runs them
    /// itself. The count is taken at the first hand-over; 0 again later stops handing over.
    /// 0 on macOS: NBA 2K27 in play ran 22.4 fps with 4 and 23.1 without (three runs each,
    /// 2026-12-28), more threads waiting for the image cache's lock.
    #[inline]
    pub fn tex_helpers() -> u64 {
        get(TEX_HELPERS)
    }

    /// Texture uploads' census (`images::tex_census_line`): per step of an upload (as the hitch
    /// lines name them) ms and minor page faults by thread class, fresh or reused staging; the
    /// thread's own time in its deferred uploads and its waits for other threads'; the cache
    /// lock's wait at their commit; draws sampling an image whose re-upload is with a background
    /// worker. 0: off.
    #[inline]
    pub fn tex_census() -> bool {
        get(TEX_CENSUS) != 0
    }

    /// Textures met for the first time: their steps under the image cache's lock and the waits
    /// for that lock, per flip beside frames of 60 ms or more, per window and on the status line
    /// (`firsttex`). 0: off.
    #[inline]
    pub fn first_tex() -> bool {
        get(FIRST_TEX) != 0
    }

    /// The fill kernel (`verify::FILL`) through a buffer format that converts its value: 1, its
    /// element as the formatted store packs it (`verify::stored_element`) is its value when
    /// that element repeats one 32-bit word over the stride, so the dispatch becomes a buffer fill
    /// in place and a GPU-written colour image it covers whole is cleared to that texel
    /// (`Images::word_filled`) instead of reloaded; 0: such a fill stays a dispatch, its writes
    /// reload what they cover, as before; 2: as 0, and each such dispatch's output is compared
    /// with that element once it has run (`verify::fill`; differences warned).
    #[inline]
    pub fn fill_formats() -> u64 {
        get(FILL_FORMATS)
    }

    /// Commands that ask the image cache whether block copies are due for their textures
    /// (`Exec::sync_block_textures`) or HTILE blocks wait to be marked for their depth target
    /// (`Exec::expand_htile`) answered without its lock when nothing is due there
    /// (`images::block_copies_due`, `images::htile_waits_for`): 0 the lock each time (the old
    /// way), 1 the lock only when something may be due, 2 compare: the lock each time, and the
    /// answers the lock-free check would have given counted against it ('lock-free due:' on
    /// the status line). Live.
    #[inline]
    pub fn lockfree_due() -> u64 {
        get(LOCKFREE_DUE)
    }

    /// The images over a fill's range, for whether its stores can be left out or cut
    /// (`Images::fill_covered`, `Images::gpu_written_spans`), found by an index of every image's
    /// span (`Images::spans`) instead of a walk over all of them under the image cache's lock;
    /// and the shown image's (`Images::rendered_at`, each flip) from those at its address
    /// (`by_base`): 0 the walk (the old way), 1 the index (default since 2026-12-31: GTA VI walked
    /// 12,215 images a fill, 0.4 ms a frame), 2 compare: the walk's answer taken,
    /// the index's counted against it ('fill index:' on the status line). Live.
    #[inline]
    pub fn fill_index() -> u64 {
        get(FILL_INDEX)
    }

    /// The write-watch scrubber's turns (`Images::scrub_regions`) over a set of every image kept
    /// at insert and removal (`Images::scrub_set`), 64 textures a turn, instead of a list made by
    /// a walk over every image under the cache's lock whenever any image came or went
    /// (`LOOKUP_GEN`: nearly every turn; 0.9 ms a hold in NBA, 12 s in hold131); and a range's
    /// write marks taken after the lock only if the tracker still holds that texture's region
    /// over the same range, unmarked. 0: the old way. Live.
    #[inline]
    pub fn scrub_steps() -> bool {
        get(SCRUB_STEPS) != 0
    }

    /// Images read compressed whose DCC keys all say "the block's colour is its first texel"
    /// (GFX9-10.3 key 0x10, Mesa's GFX9_DCC_CLEAR_SINGLE) and whose block origins a recognised
    /// pass stored one element into (`verify::block_origin_fill`): 1, such an image is cleared
    /// to that element where the pass runs, its overwrite mark taken (no reload of the pass's
    /// bytes, which show one texel a block: `Images::single_colour`); 0: the pass's writes reload
    /// the image as before; 3: as 0, but that reload, where it stands, is the clear, which is
    /// what the console shows (the pass's bytes alone hold one texel a block; nothing read over the bus; the recording stops and goes on as at 0) while the pass is still the last to
    /// have written there; 2: as 0, each such pass logged with the clear it would be (once per
    /// image and colour). The status line counts them and the refusals.
    #[inline]
    pub fn single_clears() -> u64 {
        get(SINGLE_CLEARS)
    }

    const SINGLE_TARGETS: usize = 331;
    /// A drawn image cleared by DCC keys 0x10 ("the block's colour is its first texel") takes the
    /// colour that a recognised pass stored at its blocks' starts (`exec::block_pass_colour`).
    /// 0: the clear registers' colour, as before. Live (from the image's next clear on).
    #[inline]
    pub fn single_targets() -> bool {
        get(SINGLE_TARGETS) != 0
    }

    const OWN_IN_PLACE: usize = 332;
    /// A program that may read back through the guest page table what it writes gets no video
    /// memory shadows for the buffers it writes: it writes them in guest memory itself, where the
    /// table leads. A shadow is merged there after the program, whose own reads found the words of
    /// an earlier frame (Ghost of Yotei's hair: its last step takes the points it has just moved
    /// through a V# it picks when it runs; the ponytail flew far behind her, 2026-12-31). 1: for
    /// programs with a buffer whose V# is only known when they run; 2: for all that read memory at
    /// addresses they compute (rays, pointers) too; 0: shadows as for others. Live.
    #[inline]
    pub fn own_in_place() -> u64 {
        get(OWN_IN_PLACE)
    }

    /// The textures that all tables of a stage name are answered at once (`shaders::PickGroup`);
    /// 0: each table's own answer, 2: both, compared (the status line counts differences).
    #[inline]
    pub fn group_picks() -> u64 {
        get(GROUP_PICKS)
    }

    /// How many batch slots' system memory (a snapshot segment and a ring, 2.5 MiB a slot) is set
    /// aside once, with 144 MiB of upload staging, when the first slot is made (`segreserve`). To
    /// be set before the start (`DS_SEG_RESERVE`): set later, it is filled then, with the stalls
    /// it is to avoid. GTA 6 uses ~280. 0: each is allocated at its first use.
    #[inline]
    pub fn seg_reserve() -> u64 {
        get(SEG_RESERVE)
    }

    /// Their places in `ALL`. (Branches that add switches take the same numbers: the test catches it.)
    const PROMISES: usize = 0;
    const LAZY: usize = 1;
    const SHADOW_MIN: usize = 2;
    const RING_VRAM: usize = 3;
    const SNAP_INDEX: usize = 4;
    const RING_LO: usize = 5;
    const RING_HI: usize = 6;
    const SHADOW_KEEP: usize = 7;
    const BLOCK_CHAIN: usize = 8;
    const GPU_INDIRECT: usize = 9;
    const LAZY_WAIT_SUBMIT: usize = 10;
    const SLOTS: usize = 11;
    const LOD_STATS: usize = 12;
    const CMP_EMULATE: usize = 13;
    const TEX_WAITS: usize = 14;
    const PRE_MAX: usize = 15;
    const SCRATCH_WRITES: usize = 16;
    const TRACE_SYNC: usize = 17;
    const HOMES: usize = 18;
    const REG_VARS: usize = 19;
    const MAP_RANGES: usize = 20;
    const PRE_CS: usize = 21;
    const PAR: usize = 22;
    const PRE_SHARE: usize = 23;
    const PENDING_SET: usize = 24;
    const TEX_SCRUB: usize = 25;
    const PRE_SHARE_MIN: usize = 26;
    const PRE_SHARE_MIB: usize = 27;
    const SUBMIT_THREAD: usize = 28;
    const PUSH_DESC: usize = 29;
    const LEAN_REGS: usize = 30;
    const SPAN_CACHE: usize = 31;
    const FILL_DMA: usize = 32;
    const LEAN_CMD: usize = 33;
    const EXACT_BIG: usize = 34;
    const LEAN_NOTES: usize = 35;
    const PRE_KEEP: usize = 36;
    const CLEAN_PAGES: usize = 37;
    const UPLOAD_PARTS: usize = 38;
    const CP_PRIORITY: usize = 39;
    const CP_CPUS: usize = 40;
    const GUEST_CPUS: usize = 41;
    const PUSH_PARTIAL: usize = 42;
    const PER_LANE: usize = 43;
    const COPY_QUEUE: usize = 44;
    const SKIP_READ_WAITS: usize = 45;
    const PAR_SPLIT: usize = 46;
    const PAR_WEIGHT: usize = 47;
    const SKIP_BARRIERS: usize = 48;
    const EXACT_INDIRECT: usize = 49;
    const MERGE_BARRIERS: usize = 50;
    const FEEDBACK_EXACT: usize = 51;
    const CP_CLASSES: usize = 52;
    const RACE_CHECKS: usize = 53;
    const DATA_SNAPSHOTS: usize = 54;
    const FORWARD_COPIES: usize = 55;
    const SYNC_CS: usize = 56;
    const PAR_MIN: usize = 57;
    const LABEL_EARLY: usize = 58;
    const PAR_MIN_COMPUTE: usize = 59;
    const CHAIN_MEMO: usize = 60;
    const WAIT_YIELDS: usize = 61;
    const TIMER_SLEEP: usize = 62;
    const CP_CLASSES_ACB: usize = 63;
    const SHADOW_ARGS: usize = 64;
    const SKIP_COPIES: usize = 65;
    const ZERO_FILL_CLEARS: usize = 66;
    const FLIP_ASYNC: usize = 67;
    const WAIT_AHEAD: usize = 68;
    const MARKS_UNLOCKED: usize = 69;
    const LOCK_RELIEF: usize = 70;
    const PREP_POOL: usize = 71;
    const WW_PROBE: usize = 72;
    const CMDBUF_MERGE: usize = 73;
    const PAR_SPINS: usize = 74;
    const SLOTS_GFX: usize = 75;
    const SPLIT_EVERY: usize = 76;
    const PLAN_CHECK: usize = 77;
    const HOMES_WATCH: usize = 78;
    const IMAGE_HOMES: usize = 79;
    const ATTACHLESS_DRAWS: usize = 80;
    const BLOCK_TAILS: usize = 81;
    const MIP_VIEWS: usize = 82;
    const COMPILE_AHEAD: usize = 83;
    const LABEL_LATENCY: usize = 84;
    const PRECOMPILE: usize = 85;
    const PRECOMPILE_WORKERS: usize = 86;
    const DEPTH_VIEWS: usize = 87;
    const PRE_TRUST: usize = 88;
    const DRAW_REPEAT: usize = 89;
    const CPU_ARGS_BASE: usize = 90;
    const SGPR_PC: usize = 91;
    const FILL_SKIP: usize = 92;
    const IMAGE_EVICT: usize = 93;
    const VRAM_HIGH: usize = 94;
    const VRAM_LOW: usize = 95;
    const SKIP_CMDS: usize = 96;
    const XWAIT_SKIP: usize = 97;
    const BATCH_CS: usize = 98;
    const JOB_IDLE: usize = 99;
    const JOB_SLEEP: usize = 100;
    const JOB_WATCH: usize = 101;
    const SGPR_UBO: usize = 102;
    const POWER_OPTOUT: usize = 103;
    const FLIP_GRID: usize = 104;
    const PRESENT_FIT: usize = 105;
    const FRAME_CAP: usize = 106;
    const SCRUB_MS: usize = 107;
    const SKIP_STEPS: usize = 108;
    const STENCIL_EXPORT: usize = 109;
    const SHADOW_SHARE_MIN: usize = 110;
    const PAST_RUNS: usize = 111;
    const PAST_DROP: usize = 112;
    const ACM_REVERB: usize = 113;
    const TRACE_WAITS: usize = 114;
    const PLAN_FAST: usize = 115;
    const ASYNC_PARTICLES: usize = 116;
    const SHADOW_PRE: usize = 117;
    const HOME_READ_MIN: usize = 118;
    const SHADOW_MAX: usize = 119;
    const ACB_CPUS: usize = 120;
    const HOST_CENSUS: usize = 121;
    const PLACEMENT: usize = 122;
    const ACB50_CPUS: usize = 123;
    const HOME_CHECK_UNLOCKED: usize = 124;
    const HOME_CHECK_WIN: usize = 125;
    const GPU_CHAINS: usize = 126;
    const FORWARD_EARLIER: usize = 127;
    const FORWARD_HELD: usize = 128;
    const PAST_BACKOFF: usize = 129;
    const SUBMIT_COALESCE: usize = 130;
    const PAST_CHECK: usize = 131;
    const PAST_HOT: usize = 132;
    const PAST_CONFLICT_HOLD: usize = 133;
    const FE2_WIDE_PAGES: usize = 134;
    const PAR_FLOOR: usize = 135;
    const FE2_CPW_CLOSE: usize = 136;
    const FE2_CPW_WAITED: usize = 137;
    const EARLY_AUTO: usize = 138;
    const WRITE_MARKS: usize = 139;
    const LOD_LATE: usize = 140;
    const LOD_SKIP: usize = 141;
    const GPU_DETILE: usize = 142;
    const MARK_TOUCH: usize = 143;
    const UPLOAD_BATCH: usize = 144;
    const RECORD_DEFER: usize = 145;
    const FILL_PARTIAL: usize = 146;
    const FE2_BACK_GRANULE: usize = 147;
    const BALLAST_NS: usize = 148;
    const BALLAST_AT: usize = 149;
    const ASYNC_COMPUTE: usize = 150;
    const VRAM_OTHERS: usize = 151;
    const MIRROR_COLD: usize = 152;
    const BUFFER_DELTA: usize = 153;
    const LOD_CS: usize = 154;
    const TR_BALLAST: usize = 155;
    const PREP_MEMO: usize = 156;
    const FE3_SCAN: usize = 157;
    const UNCAPPED: usize = 158;
    const CPW_LAZY: usize = 159;
    const WB_PROBE: usize = 160;
    const WB_PROBE_SITE: usize = 161;
    const UNB_BOUND: usize = 162;
    const KCO: usize = 163;
    const R2: usize = 164;
    const PAST_SUBS: usize = 165;
    const PAR_COMPUTE: usize = 166;
    const SUBMIT_FUSE: usize = 167;
    const BEHIND_QUIET: usize = 168;
    const BEHIND_US: usize = 169;
    const ASYNC_GFX: usize = 170;
    const ASYNC_GFX_WORKERS: usize = 171;
    const HELD_RUNS: usize = 172;
    const PAST_REPAIR: usize = 173;
    const HELD_MIN: usize = 174;
    const ASYNC_GFX_INLINE: usize = 175;
    const ZK: usize = 176;
    const XQ_PRE_C: usize = 177;
    const LEAN: usize = 178;
    const LANE: usize = 179;
    const JOIN: usize = 180;
    const COPY_SNAP: usize = 181;
    const HEADLESS_PRESENT: usize = 182;
    const PACE_STEP: usize = 183;
    const PACE_SMOOTH: usize = 184;
    const PACE_PHYS: usize = 185;
    const VRR: usize = 186;
    const TICK_LEAD: usize = 187;
    const LAYER_CLEARS: usize = 188;
    const ARM_INLINE_MAX: usize = 189;
    const FAST_READ: usize = 190;
    const SUBMIT_HOLD: usize = 191;
    const IMAGE_RELOAD_GPU: usize = 192;
    const CLEAR_GPU: usize = 193;
    const DRAW_ARGS_GPU: usize = 194;
    const ADOPT_WRITTEN: usize = 195;
    const FORWARD_CP: usize = 196;
    const CLEARED_READS: usize = 197;
    const MARKS_LEAN: usize = 198;
    const KEEP_PART_HASHES: usize = 199;
    const SHARE_CHECKS: usize = 200;
    const FORWARD_CLAIMS: usize = 201;
    const GRANULE_SPANS: usize = 202;
    const SHARED_PICKS: usize = 203;
    const FORWARD_CP_COPIES: usize = 204;
    const PICKS_SPAN: usize = 205;
    const TABLE_VIEWS: usize = 206;
    const LEARN_TABLES: usize = 207;

    /// A multisampled draw's samples lie where the title sets them (`sample_locs`); 0: in the
    /// device's standard places. Only with `msaa_real` on from the start. Live.
    pub fn sample_locations() -> bool {
        get(SAMPLE_LOCATIONS) != 0
    }

    const SAMPLE_LOCATIONS: usize = 377;
    const OPEN_LENGTHS: usize = 208;
    const STILL_READS: usize = 209;
    const KEEP_READ: usize = 279;
    const SHARE_OUTSIDE: usize = 210;
    const GPU_CLOCK: usize = 211;
    const RT_HW: usize = 212;
    const MIRROR_STILL: usize = 213;
    const NOOP_PS: usize = 214;
    const PAR_CHUNK: usize = 215;
    const PAR_WAKE: usize = 216;
    const SUBMIT_HOLD_RUN: usize = 217;
    const PAR_CUT: usize = 218;
    const GFX_HANDSHAKES: usize = 219;
    const SKIP_FREE: usize = 220;
    const EOP_MARKER: usize = 221;
    const GROUP_PICKS: usize = 222;
    const OPEN_GROW: usize = 223;

    /// A buffer whose length its program reads itself is bound as long as that length in memory
    /// now, where it is longer than what such buffers are bound with (`shaders::open_records`); 0:
    /// with that alone.
    pub fn open_grow() -> bool {
        get(OPEN_GROW) != 0
    }
    const SEG_RESERVE: usize = 224;
    /// A V# the program built with a count from memory past belief is bound with 64 MiB
    /// (`shaders::believed_count`); 0: to the end of the mapping.
    pub fn count_cap() -> bool {
        get(COUNT_CAP) != 0
    }
    const COUNT_CAP: usize = 225;

    const RAYS: usize = 226;
    const SUBMIT_BEHIND: usize = 227;
    const ASYNC_BIG: usize = 228;
    const READ_MARK_END: usize = 229;
    const EVICT_SHORT: usize = 230;
    const EVICT_BY_TIME: usize = 231;
    const OWN_NARROW: usize = 232;
    const COND_NARROW: usize = 233;
    const ODD_COPIES: usize = 234;
    const TR_SET: usize = 235;
    const FEED_BY: usize = 236;
    const CHAIN_NUMBERS: usize = 237;
    const CHAIN_STATS: usize = 238;
    const LEAN_CHAINS: usize = 239;
    const LEAN_TABLES: usize = 240;
    const STORE_ARRAYS: usize = 241;
    const RELOAD_CHECK: usize = 242;
    const RELOAD_LOG: usize = 243;
    const RELOAD_ROWS: usize = 244;
    const RUN_MULTI_START: usize = 245;
    const MULTI_SHARE: usize = 246;
    const TEXTURES_BACK: usize = 247;
    const EMPTY_SLABS: usize = 248;
    const IMAGE_AGES: usize = 249;
    const OLD_DROP: usize = 250;
    const OLD_DROP_L1: usize = 251;
    const OLD_DROP_L2: usize = 252;
    const OLD_DROP_L2_OVER: usize = 253;
    const OLD_DROP_CAP_MIB: usize = 254;
    const SYSTEM_STOCK: usize = 255;
    const STAGING_MIB: usize = 256;
    const COPY_BLOCKS: usize = 257;
    const COPY_BLOCKS_MIB: usize = 258;
    const TITLE_ORDER: usize = 259;
    const SLOTS_READ: usize = 260;
    const SLOT_CHECK_ALL: usize = 261;
    const COST_BY_PROGRAM: usize = 262;
    const PICK_BASE: usize = 263;
    const SHARED_PARTS: usize = 264;
    const TEX_LARGE: usize = 265;
    const CLEAR_OUTSIDE: usize = 266;
    const IMPORT_EXACT: usize = 275;
    const FLIP_RAISE: usize = 276;
    const IMAGE_KEEP_MIB: usize = 282;
    const SHARE_GROUPS: usize = 280;
    const RETIRE_MOVED: usize = 281;
    const LEAN_WAYS: usize = 267;
    const TEX_CENSUS: usize = 268;
    const FIRST_TEX: usize = 269;
    const TEX_HELPERS: usize = 270;
    const LOCKFREE_DUE: usize = 271;
    const FILL_INDEX: usize = 272;
    const SCRUB_STEPS: usize = 273;

    /// The own memory of a block view stored in its texture for `EMPTY_AFTER` flips is given back
    /// (`Images::empty_placed`); made again when the two are parted.
    #[inline]
    pub fn empty_views() -> bool {
        get(EMPTY_VIEWS) != 0
    }

    const EMPTY_VIEWS: usize = 274;
    const ROOM_TEXTURES: usize = 324;

    /// Textures every frame uses from system memory are copied into the free room of the slabs,
    /// which is video memory held already, also under pressure (0: `textures_back` alone, which
    /// rests then): at most this many a round, every 100 ms.
    pub fn room_textures() -> u64 {
        get(ROOM_TEXTURES)
    }
    const ROOM_MOVES: usize = 323;

    /// Images the GPU writes that every frame uses from system memory move into the free room of
    /// the slabs, which is video memory held already, also under pressure (0: only while there is
    /// none and room under the mark, one at a time): at most this many a round.
    pub fn room_moves() -> u64 {
        get(ROOM_MOVES)
    }
    const PLACE_OUT_MIB: usize = 322;

    /// A measurement (0: off): this many MiB of the images the GPU writes and every frame uses are
    /// kept in system memory, the largest first, though video memory has room; back at 0. Live, so
    /// that one scene shows what a frame costs with them there (`images::place_test_next`).
    pub fn place_out_mib() -> u64 {
        get(PLACE_OUT_MIB)
    }

    // (275-282: numbers given to other branches, held by placeholders until they come in.)

    /// A depth image's stencil is fed from a GPU-written colour image at its stencil plane of
    /// its size, whose texels hold the samples' stencil bytes (`Exec::feed_stencil`): sample 0,
    /// which our single-sampled rendering stands for. 0 (the default): the stencil keeps what was
    /// drawn into it. Off since 2026-12-26: with it a title's shaded ground came out nearly black
    /// in most starts (which feed does it is open); a title whose lighting needs it sets it to 1.
    #[inline]
    pub fn stencil_feed() -> bool {
        get(STENCIL_FEED) != 0
    }

    /// `DS_SEAM_NOTE` (live, default 1): a run's part loses its leading barrier across submissions
    /// only behind its previous part (`exec::cross_seam`). 0: also with other batches between them
    /// that went in a group replayed in place or had no lists, as before 2026-12-27.
    pub fn seam_note() -> bool {
        get(SEAM_NOTE) != 0
    }

    /// `DS_FUSE_IN_PLACE` (live, default 1): a fused group (`submit_fuse`) plays each batch's
    /// prologue right before its own commands, every barrier kept (`exec::fused_in_place`).
    /// 0: all the group's prologues first, the barriers between them cut
    /// (`exec::seamless_replay`), which let a later batch's uploads, fills and copies run ahead
    /// of earlier batches' commands: whole frames drawn dark in one game (2026-12-26).
    pub fn fuse_in_place() -> bool {
        get(FUSE_IN_PLACE) != 0
    }

    /// `DS_LFE_FOLD` (live, default 1): an 8-channel bed port's LFE channel reaches stereo
    /// speakers and headphones at -3 dB into both sides, like the centre (`audio2`); 0 leaves it
    /// out there, as until 2026-12-28. A title that puts its low effects on the bed alone (#57) otherwise
    /// loses them in stereo. 5.1 and 7.1 have the LFE channel either way.
    pub fn lfe_fold() -> bool {
        get(LFE_FOLD) != 0
    }

    const STENCIL_FEED: usize = 283;
    const LFE_FOLD: usize = 284;
    const FUSE_IN_PLACE: usize = 286;
    const FILL_FORMATS: usize = 287;
    const SINGLE_CLEARS: usize = 288;

    // (284 to 286: numbers given to other branches, held by placeholders until they come in.)

    /// A compute queue that has given no command yet passes its label waits on promises as the
    /// others do (`Cp::relay_ready`). 0: it stands until the value is in memory. Live.
    #[inline]
    pub fn relay_waits() -> bool {
        get(RELAY_WAITS) != 0
    }

    const RELAY_WAITS: usize = 289;

    /// How much of the video memory limit, percent, the mirror's blocks may take before the next
    /// ones come from the PC's memory (`limit::mirror_full`), which the card reads over the bus.
    /// Live: for the blocks made from then on.
    #[inline]
    pub fn mirror_share() -> u64 {
        get(MIRROR_SHARE).min(100)
    }

    const MIRROR_SHARE: usize = 290;

    /// Past its share (`mirror_share`) the mirror still takes video memory while the card has room
    /// (`limit::has_room`). 0: not a block more, however much is free. Live.
    #[inline]
    pub fn mirror_room() -> bool {
        get(MIRROR_ROOM) != 0
    }

    const MIRROR_ROOM: usize = 291;

    /// NGS2's mixer (`hle::libs::ngs2`, #57) renders the title's sound. 0: every render buffer
    /// silent, as before the mixer (the other side of a frame-time pair). Live: from the next
    /// grain.
    #[inline]
    pub fn ngs2_mix() -> bool {
        get(NGS2_MIX) != 0
    }

    const NGS2_MIX: usize = 292;

    /// Workers of the background rebuild of the pairs a plan with grown hole bits is a stage of
    /// (`precompile::hole_rebuild`), at most 2; 0: none (queued jobs wait). Live.
    #[inline]
    pub fn hole_rebuild() -> u64 {
        get(HOLE_REBUILD).min(2)
    }

    const HOLE_REBUILD: usize = 293;

    /// NGS2 submixers' UserFx (param 0x20000004): the title's own handler is called on the bus
    /// each grain after its inputs are mixed (`hle::libs::ngs2_mix`). 0: not called (the
    /// handler set is kept, as before it was handled). Live: from the next grain.
    #[inline]
    pub fn ngs2_user_fx() -> bool {
        get(NGS2_USER_FX) != 0
    }

    const NGS2_USER_FX: usize = 277;

    /// NGS2: a port's volume change goes from the old volume to the new one across the grain
    /// (`hle::libs::ngs2_mix`). 0: it jumps at the grain's start, as before. Live.
    #[inline]
    pub fn ngs2_ramp() -> bool {
        get(NGS2_RAMP) != 0
    }

    const NGS2_RAMP: usize = 278;

    /// Tessellated draws (a patch list with the hull stage on) are drawn: the hull half as a
    /// dispatch, the domain half as a mesh over its patches (`Cp::draw_tess`). 0 (Metal, which has
    /// not run it): such a draw is skipped (its primitive type has no plain form), as it is on a
    /// device without mesh shaders. Read once, at the first draw.
    pub fn tess() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| get(TESS) != 0)
    }

    const TESS: usize = 296;

    /// Draws with a geometry stage run its program joined with the front half's
    /// (`shaders::fused_back_addr`), as a mesh stage. 0 (Metal, which has not run it): the front
    /// half alone, as on a device without mesh shaders. Read once: images made for layered drawing
    /// and translated programs depend on it.
    pub fn gs_mesh() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| get(GS_MESH) != 0)
    }

    const GS_MESH: usize = 297;
    const SEAM_NOTE: usize = 298;

    /// Graphics stages prepared ahead of their draws whose vertex or typed buffers name formats
    /// that do not exist (`shaders::odd_formats`: their tables are not written yet). 1: no
    /// pipeline is made ahead for them, and learned recipes that hold one are passed over (they
    /// stay in the store); the draw itself makes what it binds, as ever. 0: made and learned like
    /// any other. 2: as 0, counting the keys that scans queue and that draws use.
    pub fn odd_formats() -> u64 {
        get(ODD_FORMATS)
    }

    const ODD_FORMATS: usize = 299;

    /// A colour target a draw's lookup makes takes its first contents from its memory when the
    /// card wrote it since our last image at that base, or nothing of ours was there
    /// (`Images::first_contents`). 0: made empty, as before. Live (targets made from then on).
    pub fn rt_first_contents() -> bool {
        get(RT_FIRST_CONTENTS) != 0
    }

    const RT_FIRST_CONTENTS: usize = 300;

    /// An indirect draw leaves out the base vertex and first instance of its record that no register
    /// takes, neither one its packet names nor one its vertex program declares
    /// (`cp::firsts_taken`). 0: added to the vertex index and the instance id, as before. Live.
    #[inline]
    pub fn record_firsts() -> bool {
        get(RECORD_FIRSTS) != 0
    }

    const RECORD_FIRSTS: usize = 301;

    /// Which indirect draws get their base vertex in the register their vertex program declares, and
    /// start at vertex 0 (`cp::base_in_register`). 1: those of programs that do more with the word
    /// than add it to their index; the others' draws carry it, with 0 in the register: the same
    /// picture, and the register stays the same from draw to draw. 0: none, 2: all. Live.
    #[inline]
    pub fn base_word() -> u64 {
        get(BASE_WORD)
    }

    const BASE_WORD: usize = 302;

    /// A fast clear found when its target is first bound (`Images::first_clears`) is left to the
    /// main command processor: a parallel recorder that meets it stops its chunk. 0: whoever
    /// binds the target first applies it, as before. Live.
    #[inline]
    pub fn first_clears() -> bool {
        get(FIRST_CLEARS) != 0
    }

    const FIRST_CLEARS: usize = 303;

    /// A depth surface bound with stencil and without is one image (`Images::depth_to_join`).
    /// 0: an image for each form, neither seeing the other's draws and clears, as before. Live.
    #[inline]
    pub fn one_depth() -> bool {
        get(ONE_DEPTH) != 0
    }

    const ONE_DEPTH: usize = 304;

    /// A clear of unknown value over several layers of a depth array is decided layer by layer
    /// (`images::clear_runs`). 0: consecutive layers together, by the first one's metadata, as
    /// before. Live.
    #[inline]
    pub fn clear_each() -> bool {
        get(CLEAR_EACH) != 0
    }

    const CLEAR_EACH: usize = 306;

    /// A depth array takes each layer from the colour view that stored it last
    /// (`images::layer_sources`). 0: all from the newest view, as before. Live.
    #[inline]
    pub fn depth_layers() -> bool {
        get(DEPTH_LAYERS) != 0
    }

    const DEPTH_LAYERS: usize = 307;

    /// The layers of a depth image that no draw or clear of ours wrote start with what their guest
    /// memory holds, as the console's surface does: taken when the image is made or grown, and
    /// again after a CPU write, a host write or a mapping change over them
    /// (`Images::depth_from_memory`). 0: they start with the plane's fill, as before. Live.
    pub fn depth_first_contents() -> bool {
        get(DEPTH_FIRST_CONTENTS) != 0
    }

    const DEPTH_FIRST_CONTENTS: usize = 308;

    /// A metadata fill already applied as the clear of the image last bound with that metadata is
    /// kept for the next image that uses the block, until something is written to one of them
    /// (`Images::applied_fills`). 0: forgotten with the clear, as before. Live.
    #[inline]
    pub fn applied_fills() -> bool {
        get(APPLIED_FILLS) != 0
    }

    /// The next image may also lie at the same address in another format (1, the default, and 3;
    /// 2: at other addresses alone, as before 2026-12-31). Live.
    #[inline]
    pub fn applied_fills_in_place() -> bool {
        matches!(get(APPLIED_FILLS), 1 | 3)
    }

    /// And at the same address in another size, and depth surfaces' fills are kept as well (1, the
    /// default; 3: neither, as before). Live.
    #[inline]
    pub fn applied_fills_sizes() -> bool {
        get(APPLIED_FILLS) == 1
    }

    const APPLIED_FILLS: usize = 309;

    /// A depth surface's HTILE takes whole blocks of 1024x512 pixels (`images::htile_bytes`), as the
    /// hardware lays it out; 0: blocks of 512x512, as before 2026-12-27 (a 1528x864 surface's last
    /// 32 KiB was never marked expanded and kept the title's clear code: a quarter of the screen
    /// read as cleared by the title's own pass over HTILE).
    pub fn htile_block() -> bool {
        get(HTILE_BLOCK) != 0
    }

    const HTILE_BLOCK: usize = 305;

    /// Targets the title draws with several samples (PA_SC_AA_CONFIG) are multisampled images with
    /// as many samples, its draws rasterize that many (in the title's sample locations where the
    /// device takes them), and its programs read and write those images by sample
    /// (`rdna::translate::Spec::ms_real`). 0: every image single-sampled, a sample index dropped,
    /// as before 2026-12-27. Part of the image and pipeline keys: a change makes the targets anew
    /// (their contents are lost once). Live.
    #[inline]
    pub fn msaa_real() -> bool {
        get(MSAA_REAL) != 0
    }

    const MSAA_REAL: usize = 310;

    /// A draw that runs its pixel program once a sample, into targets kept single-sampled, is drawn
    /// as its first sample: at that sample's place in the pixel (`exec::draw::first_sample_at`).
    /// 0: at the pixel's centre, as before 2026-12-31. 2: also a draw whose depth test can fail, as
    /// before 2027-01-01. Live.
    #[inline]
    pub fn first_sample() -> bool {
        get(FIRST_SAMPLE) != 0
    }

    /// `first_sample` moves depth-tested draws too.
    #[inline]
    pub fn first_sample_tested() -> bool {
        get(FIRST_SAMPLE) == 2
    }

    const FIRST_SAMPLE: usize = 346;

    /// Metal: less waiting between passes (bits): 1 a pass's geometry stages wait for compute work
    /// and shader writes by a fence, not for the pixels of the passes before it; 2 labels are
    /// written together at the next compute encoder or the command buffer's end, not each in an
    /// encoder of its own; 4 a render pass's barriers leave out memory reached at two GPU
    /// addresses. 8 (measurement only, wrong pictures): nothing waits. Live.
    #[inline]
    pub fn metal_stages() -> u64 {
        get(METAL_STAGES)
    }

    const METAL_STAGES: usize = 311;

    /// Metal: vertex pipelines that draw much get a second state without the emulator's page
    /// reports, which make vertex work slow on Apple GPUs whatever they write; one draw in this
    /// many still reports, besides those of new geometry (`hal::metal::backend::gpu::render::quiet`).
    /// 0: every draw reports. Live.
    #[inline]
    pub fn metal_quiet() -> u64 {
        get(METAL_QUIET)
    }

    const METAL_QUIET: usize = 312;

    /// The free of an import window clears no page table entries where the window lay in direct
    /// memory imported once (`dmempool`), which is never freed (`pagetable::clear_leading`). 0:
    /// cleared there as well, as before. Live.
    pub fn free_keeps_pool() -> bool {
        get(FREE_KEEPS_POOL) != 0
    }

    const FREE_KEEPS_POOL: usize = 313;

    /// What `Exec::gpu_hungry` counts as work the card still has when it decides to send the
    /// recording batch early. 0: every numbered batch not completed here (the completion
    /// thread's CPU effects done, any queue's, batches still at the submission thread too). 1:
    /// the batches handed to Vulkan that the card has not finished (its timeline's value, read
    /// at most every 20 us), plus one while any waits at the submission thread: a batch whose
    /// CPU effects lag, or a number given out and not yet submitted, no longer counts as work
    /// the card has (review C5, 2026-12-19). Live.
    #[inline]
    pub fn feed_by() -> u64 {
        get(FEED_BY)
    }

    /// Pointer chains numbered by their plan node on each thread and their values kept by number
    /// within a stage preparation (`shaders::chain_number`, #21): 0 off, 1 on, 2 on and every
    /// value taken by number also resolved the old way and compared (checked; diagnosis). Live.
    /// On by default since NBA's PC check: 0 of 394 M values differed, 2.41 -> 4.59 fps.
    #[inline]
    pub fn chain_numbers() -> u64 {
        get(CHAIN_NUMBERS)
    }

    /// Diagnosis: a numbered chain's first evaluation in a stage preparation counted against the
    /// value it had the last time (`shaders::chain_stats_note`; the profile report's chain line):
    /// how much of that work gives what it gave before. 0 off, 1 on. Live.
    #[inline]
    pub fn chain_stats() -> u64 {
        get(CHAIN_STATS)
    }

    /// `tune lean_chains` (#21, default 1; `shaders::lean`): 1 the lean lane takes plans of up to
    /// 8,192 pointer chain nodes and pointers made of two computed words, an expression's or a
    /// record's word made by the full path's own evaluator (0: 48 nodes, none such); 2 as 1, every
    /// lean preparation checked against the full path's. NBA's hall checked: 0 differing in 6.3 M.
    pub fn lean_chains() -> u64 {
        get(LEAN_CHAINS)
    }

    /// `tune lean_tables` (#21, default 1; `shaders::lean`): 1 the lean lane takes read-only image
    /// tables (`shaders::table_entries`, the full path's own loop); 2 as 1, every lean preparation
    /// checked against the full path's. NBA's hall checked: 0 wrong in 3.1 M.
    ///
    /// What stays on the full path either way: written image tables; learned or pooled ones
    /// (`spec.learn`, `tablelearn`); tables whose entries the draw's records pick and that are not
    /// listed whole (`record_picks`, its group memo); runtime, open and picked buffers; pointers of
    /// words without a value here (unknown, a table's); plans with errors; a translation the lane's
    /// table has not met yet; and any preparation whose descriptor or pointer cannot be read.
    pub fn lean_tables() -> u64 {
        get(LEAN_TABLES)
    }

    /// An array stored a layer at a time through views that name one layer more each keeps one
    /// image, which grows (`Images::grow_stored`), and a block copy takes the layers stored since
    /// the last one only; 0: an image for each layer count, the last one copied whole.
    pub fn store_arrays() -> bool {
        get(STORE_ARRAYS) != 0
    }

    /// Checked mode for overwritten images reloaded in the command stream from the guest memory's
    /// own import (`Exec::reload_on_gpu`, outside front end 2's mirror): at most once a second the
    /// card copies the reload's source into a snapshot beside it; after a drain the image is
    /// compared with the snapshot detiled (a fault of the reload itself), and the snapshot with
    /// guest memory then (bytes that moved after the read, their box and the writers seen);
    /// with `image_reload_gpu` 3 the CPU's source likewise (`exec::RELOAD_CHECK`, the
    /// `cp_classes` lines). 0: off.
    pub fn reload_check() -> bool {
        get(RELOAD_CHECK) != 0
    }

    /// Diagnosis (#21): every reload of an image that buffer writes covered is logged (flip,
    /// queue, batch, image, path: on the GPU from the import or the mirror, on the CPU), and
    /// after it each new reader of that image (program, thread, the attachments it draws to).
    /// 0: off.
    pub fn reload_log() -> bool {
        get(RELOAD_LOG) != 0
    }

    /// Diagnosis: a sample of the source of every image reloaded from the import, as the CPU reads
    /// it at recording, as the card reads it beside the reload and as it is once the card is
    /// through, compared without a wait (`exec::RowCheck`).
    #[inline]
    pub fn reload_rows() -> bool {
        get(RELOAD_ROWS) != 0
    }

    /// Runs for the parallel workers begin at a multi-draw packet too (1; `Cp::begins_run`), and
    /// their length and shares are their draws, not their packets (2, the default since
    /// 2026-12-25: a hall of 6,700 draws, many in multi-draws of ten: 140.5 to 121.8 ms a frame).
    /// 0, as before: a run begins at the next plain draw or dispatch.
    #[inline]
    pub fn run_multi_start() -> u64 {
        get(RUN_MULTI_START)
    }

    /// A run's chunks begin and end inside multi-draw packets too, at one of their draws: the
    /// fewest draws of such a part (`cp::share_places`; needs `run_multi_start` 2). 0: a packet is
    /// one worker's, however many draws it makes (one of 130 took 15 ms, the others waiting).
    /// In play of a title limited by this thread a frame took 69 and 69 ms with 0, 58 and 54 with 8
    /// (two starts on an 8-core desktop, 2026-12-25). 1 on macOS: 122 to 106 ms a frame in a wide view
    /// of NBA 2K27 (five pairs of runs, 2026-12-28), no difference close up.
    #[inline]
    pub fn multi_share() -> u64 {
        get(MULTI_SHARE)
    }

    /// Measurement: the images status line counts the cached images' MiB by kind (GPU-written,
    /// in system memory, textures whose guest memory is unmapped, remapped, written since their
    /// upload, as uploaded) and by last use (2 flips, 1 s, 10 s, 60 s, longer):
    /// `Images::age_census`. 0: off.
    pub fn image_ages() -> bool {
        get(IMAGE_AGES) != 0
    }

    /// Old textures leave video memory before it is full (`images::old_verdict`, a slice of the
    /// cache a flip): 1 those whose guest memory is unmapped or remapped, and those written since
    /// their upload, unused `old_drop_l1` s; 2 also those as uploaded unused `old_drop_l2` s
    /// (`old_drop_l2_over` s with video memory over half the budget; instead of `DS_IMAGE_AGE_S`'s
    /// ageing). Never GPU-written images, block views' textures, what was used in the last 3 flips;
    /// GPU-written images whose memory is unmapped and unused `old_drop_l2` s are counted (how
    /// often their address comes back within 60 s), not dropped. 0: off.
    pub fn old_drop() -> u64 {
        get(OLD_DROP)
    }

    /// `old_drop`'s age for textures whose guest memory is unmapped or remapped, or that were
    /// written since their upload, seconds.
    pub fn old_drop_l1() -> u64 {
        get(OLD_DROP_L1)
    }

    /// `old_drop` 2's age for textures as uploaded, seconds.
    pub fn old_drop_l2() -> u64 {
        get(OLD_DROP_L2)
    }

    /// `old_drop` 2's age for textures as uploaded with video memory over half the budget, seconds.
    pub fn old_drop_l2_over() -> u64 {
        get(OLD_DROP_L2_OVER)
    }

    /// `old_drop`: at most this many MiB of textures dropped a flip.
    pub fn old_drop_cap_mib() -> u64 {
        get(OLD_DROP_CAP_MIB)
    }

    /// How many pieces of system memory (32 MiB) a thread of its own keeps ready from the first
    /// image on for images that leave video memory, with a block of ready batch rings beside them
    /// (`sysstock`): 192 MiB of system memory at 4. 0: each is allocated by the thread that needs it.
    pub fn system_stock() -> u64 {
        get(SYSTEM_STOCK)
    }

    /// 1: on compute queues, a program that reads memory at addresses of its own waits only for the
    /// shadows whose writes the title itself ordered before it (`cp::orders`): the others stay in
    /// their working copies, so the title's unordered dispatches overlap on the card as on its own.
    /// A parallel worker's new shadows then get the guest data in its batch's prologue, not between
    /// barriers of their own. 0: every shadow is written back before each such program.
    #[inline]
    pub fn title_order() -> bool {
        get(TITLE_ORDER) != 0
    }

    /// 1: a parallel run seen for the first time is split at what its programs' draws cost to record
    /// in other runs; 0: every draw of it counts alike until its workers have measured it. (A run
    /// is known by its packets' headers, so one state packet more makes it a new one.)
    #[inline]
    pub fn cost_by_program() -> bool {
        get(COST_BY_PROGRAM) != 0
    }

    /// `cost_by_program` 2: a program's large multi-draw packets have a cost of their own, apart
    /// from its single draws', and one that begins a chunk is measured too (`cp::LARGE`).
    #[inline]
    pub fn large_packet_costs() -> bool {
        get(COST_BY_PROGRAM) >= 2
    }

    /// Uploads of textures detiled on the GPU (`gpu_detile` MiB and more), whose import windows,
    /// comparisons and sums took 2-19 ms each under the image cache's lock: 0: there, as before;
    /// 1: all but the copies' recording after it (`images::place_large`); 2: and bytes in no import
    /// window yet copied into the upload staging, while it has room, instead of imported for one read.
    #[inline]
    pub fn tex_large() -> u64 {
        get(TEX_LARGE) & 3
    }

    /// 4 added to `tex_large`: each such upload checked against the CPU's (`images::gpu_detile_check`).
    #[inline]
    pub fn tex_large_check() -> bool {
        get(TEX_LARGE) & 4 != 0
    }

    /// The lean lane works a part that a program's draw-time expressions share out once a
    /// preparation (`shaders_lean`'s `Part`); 0: again for each expression that has it, as before.
    #[inline]
    pub fn shared_parts() -> bool {
        get(SHARED_PARTS) != 0
    }

    /// MiB of upload staging taken whole at the start (`stagesupply`), by `system_stock`'s thread:
    /// an upload that finds no room there waits for earlier ones instead of asking the driver.
    /// 0: a buffer an upload, kept by size.
    pub fn staging_mib() -> u64 {
        get(STAGING_MIB)
    }

    /// Batch-start copies into blocks of one supply of video memory, given back after their batch's
    /// fence (`copysupply`), in place of a segment per batch slot. On by default since 2026-12-25
    /// (NBA on the PC: ~1 GB less video memory, pictures clean); 0: a segment per slot as before.
    #[inline]
    pub fn copy_blocks() -> bool {
        get(COPY_BLOCKS) != 0
    }

    /// The most video memory the batch-start copies' supply takes (`copysupply`), MiB (384 since
    /// 2026-12-25: NBA's evo boot peaked at 260 with 256).
    #[inline]
    pub fn copy_blocks_mib() -> u64 {
        get(COPY_BLOCKS_MIB)
    }

    /// Chunk table step 3 (`DS_SLOTS_GIB`): placements may read slots; 0: no new placement does
    /// (`resident::slot_range`, `placed_live`), the slots stay filled and writes still throw them out,
    /// so pairs run on and off within one start.
    #[inline]
    pub fn slots_read() -> bool {
        get(SLOTS_READ) != 0
    }

    /// Diagnosis, live (`tune slot_check_all 1`, with `DS_SLOT_CHECK=1`): every slot placement's
    /// pages are compared, not one in 16, and writes fe2 is told of into a held chunk whose MiB
    /// are not out are logged (`resident::unmarked_write`).
    #[inline]
    pub fn slot_check_all() -> bool {
        get(SLOT_CHECK_ALL) != 0
    }

    /// A command processor's read of memory that only batches it submitted before still write
    /// waits for the latest of them (`Exec::own_writer_alone`); 0: for all of its work, the batch
    /// being recorded too. Off until measured.
    #[inline]
    pub fn own_narrow() -> bool {
        get(OWN_NARROW) != 0
    }

    /// A view of a texture the CPU writes again and again is remembered for the frame whose first use
    /// looked for writes to it (`images::ViewMemo`); 0: each use looks the image up in full, under
    /// the image cache's lock (GTA VI on the boat: 3,200 a frame). Live.
    #[inline]
    pub fn live_memo() -> bool {
        get(LIVE_MEMO) != 0
    }

    const LIVE_MEMO: usize = 315;
    /// A stage with an image its thread's memos miss takes that one alone from the image cache, under
    /// its lock, and the rest from the memos as they were found before it (`Exec::bind_stage`); 0:
    /// the whole stage under the lock. 2: both, compared (`profile report` counts differences). Live.
    /// With `live_memo` on the boat of GTA VI: 101.2 to 96.8 ms a frame over five pairs, 2026-12-29.
    #[inline]
    pub fn bind_split() -> u64 {
        get(BIND_SPLIT)
    }

    const BIND_SPLIT: usize = 316;

    /// The image keys of a stage's textures are taken as a whole where this thread has met the same
    /// list (`images::stage_keys`); 0: one look-up a texture. 2: both, compared (`profile report`
    /// counts differences). 3: the lists of all threads are shared, and made under the image
    /// cache's lock too where a look-up took it; 4: as 3, compared. Live.
    #[inline]
    pub fn key_lists() -> u64 {
        get(KEY_LISTS)
    }

    const KEY_LISTS: usize = 317;

    /// Stages with learned image tables, or tables a draw's records pick from, take the lean lane
    /// (`shaders::StageTables`, the full path's own choice of entries); 0: the full path (GTA VI's
    /// boat: 1,650 stages a frame at 32 us, the lane's others 1.6). 2: as 1, every lean preparation
    /// made by the full path too and compared. Live.
    #[inline]
    pub fn lean_learned() -> u64 {
        get(LEAN_LEARNED)
    }

    const LEAN_LEARNED: usize = 318;

    /// The T#s a draw's records name are asked for from memory all at once before they are read
    /// one by one (`shaders::ask_ahead`): they lie apart, each a cache line of its own. A hint to
    /// the processor, nothing a preparation answers depends on it. Raced
    /// (8 threads, tables of 12, 6 pairs a size): T#s in the caches 482 against 485 ns, of 32 MiB in
    /// all 726 against 492, of 256 MiB 1995 against 567. 0: as before. Live.
    #[inline]
    pub fn table_ahead() -> bool {
        get(TABLE_AHEAD) != 0
    }

    const TABLE_AHEAD: usize = 319;

    /// A recording thread keeps a learned table's list until the table changes
    /// (`tablelearn::list`), instead of taking the lock all threads share and copying it from
    /// there for every table. Raced (500 tables' lists of 20, 8 pairs): 8 threads with other work
    /// in between 632 against 44 ns a list, one thread alone 44 against 42. 0: as before. Live.
    #[inline]
    pub fn list_memo() -> bool {
        get(LIST_MEMO) != 0
    }

    const LIST_MEMO: usize = 320;

    /// Entries learned of a texture table are kept as what follows the part of their offset that
    /// the draw's constants say (`Plan::table_bases`), for titles that write each frame's
    /// descriptors into a ring. 0: as whole offsets. Live.
    #[inline]
    pub fn table_base() -> bool {
        get(TABLE_BASE) != 0
    }

    const TABLE_BASE: usize = 344;

    /// While the title is held for its builds (`buildfirst::held`), what the inventory finds goes
    /// to the builders as the stores' records name it missing; each looks for a finished pipeline
    /// itself before it compiles (`pcache::create_pipeline_now`, by the same fingerprint). GTA VI's
    /// first start after an update held the builders for 140 of 289 s behind that look alone,
    /// made for every program on two threads. 0: looked for ahead there too. Live.
    #[inline]
    pub fn pause_direct() -> bool {
        get(PAUSE_DIRECT) != 0
    }

    const PAUSE_DIRECT: usize = 345;

    /// A display buffer is shown in the format it was last drawn in, or for an image of integers in
    /// the registered one (`present::shown_format`). 0: in that of the image, whatever made it. Live.
    #[inline]
    pub fn show_registered() -> bool {
        get(SHOW_REGISTERED) != 0
    }

    const SHOW_REGISTERED: usize = 321;
    const HTILE_MARKS: usize = 325;
    const ORDER_STAMPS: usize = 326;

    /// Writes noted after their images' clears (`images::written_after_clears`) by each thread's own
    /// memo of the images' stamps, without the image cache's lock; 2: also compared with the cache.
    /// 0: a look-up under the lock each, as before. Live.
    #[inline]
    pub fn order_stamps() -> u64 {
        get(ORDER_STAMPS)
    }

    const HOLE_PIECES: usize = 367;

    /// A buffer of at most this many MiB that goes on past a hole in the guest's mappings is
    /// placed in front end 2's mirror with every mapped piece of it, and bound up to the end of the
    /// last one (`exec::Exec::fe2_place`). 0: placed and bound up to the first hole; what lies
    /// behind reads 0 and stores there are lost. Live.
    #[inline]
    pub fn hole_pieces() -> u64 {
        get(HOLE_PIECES)
    }

    const WHOLE_RUNS: usize = 327;

    /// Each thread remembers which ranges it found mapped without a hole (`exec::mapped_short`)
    /// until a mapping change touches them; 2: also compared with the table. 0: the table is walked
    /// under its lock each time, as before. Live.
    #[inline]
    pub fn whole_runs() -> u64 {
        get(WHOLE_RUNS)
    }
    const MOVES_BESIDE_COPIES: usize = 335;
    /// Textures are moved between image slabs (`empty_slabs`) and back from system memory
    /// (`textures_back`, `room_textures`) also on a card with a copy queue of its own, as AMD's
    /// has in Windows (the default there since 2026-12-31). 0 (the default elsewhere): there none of
    /// them moves. Live.
    #[inline]
    pub fn moves_beside_copies() -> bool {
        get(MOVES_BESIDE_COPIES) != 0
    }
    const MIRROR_COLD_SECS: usize = 336;
    /// A mirror word also counts as cold after this many seconds without a placement, when that is
    /// less than `mirror_cold`'s flips: those are one minute at 60 flips a second and five and a
    /// half at 11. 0 (the default until a game has run with it): by flips alone. Live.
    #[inline]
    pub fn mirror_cold_secs() -> u64 {
        get(MIRROR_COLD_SECS)
    }
    const KEY_LIST_ROOM: usize = 334;
    /// How many stages' lists of image keys a thread keeps (`images::stage_keys`) before it forgets
    /// all of them; 0: 512, as before. Live.
    #[inline]
    pub fn key_list_room() -> u64 {
        get(KEY_LIST_ROOM)
    }
    const SEEN_RAW: usize = 333;
    /// The views a command's image tables found are kept by their T#'s words
    /// (`exec::SeenViews`); 0: by the whole decoded T#, as before. Live.
    #[inline]
    pub fn seen_raw() -> bool {
        get(SEEN_RAW) != 0
    }
    const LINEAR_MEMORY: usize = 330;
    /// A linear image is written back to guest memory after every batch storing to it when the CPU
    /// was seen writing any part of that memory, whatever image lay there then
    /// (`exec::CpuSide`). 0: only when it was seen for this very address and size, as before. Live.
    #[inline]
    pub fn linear_memory() -> bool {
        get(LINEAR_MEMORY) != 0
    }
    const KEEP_PARTS: usize = 339;
    /// A part of a parallel run whose uploads into the mirror would go over what an earlier part
    /// writes is submitted all the same, without the copies of pages current at its turn
    /// (`Exec::keep_without`). 0 (the default until a game has run with it): it is dropped and
    /// recorded again. Live.
    #[inline]
    pub fn keep_parts() -> bool {
        get(KEEP_PARTS) != 0
    }
    const FILTER_MINMAX: usize = 337;
    /// Samplers whose S# asks for the least or the greatest of the texels they would blend
    /// (FILTER_MODE) give it, on Vulkan devices that can (`images::filter_mode`). 0: the blend, as
    /// before. Live (samplers bound from then on).
    #[inline]
    pub fn filter_minmax() -> bool {
        get(FILTER_MINMAX) != 0
    }
    const VOLUMES_RIDE: usize = 338;
    /// The copy of a volume (3D texture) detiled on the CPU goes with the shared uploads ahead of
    /// the next batch, as a 2D texture's (`upload_batch`). 0: sent alone and waited for under the
    /// image cache's lock, behind all the card still has, as before. Live.
    #[inline]
    pub fn volumes_ride() -> bool {
        get(VOLUMES_RIDE) != 0
    }
    const SPLIT_BY_CARD: usize = 340;
    /// Automatic `par_min` (`par::graphics_min`): 2 runs are split from 32 commands on while the GPU
    /// is busy under 84% of the frames and from 64 over 85%, 1 with 70 and 85% as until 2026-12-31,
    /// 0 always from 32. Live.
    #[inline]
    pub fn split_by_card() -> u64 {
        get(SPLIT_BY_CARD)
    }
    const CLEAR_WORDS: usize = 341;
    /// Fast clears on metadata inside front end 2's span whose stores nobody counted (a write
    /// bound without marks) are decided in the command stream too, by the words the mirror holds
    /// (`images::gated_clears`; 0: after a drain, by the CPU: once a frame in GTA VI, whose own
    /// program writes the main depth surface's HTILE). `clear_outside` 2 checks them as well. Live.
    #[inline]
    pub fn clear_words() -> bool {
        get(CLEAR_WORDS) != 0
    }

    const RING_STOCK: usize = 329;
    const LABEL_MERGES: usize = 342;
    const STENCIL_SIDES: usize = 343;
    const PICKED_NULL: usize = 347;
    const FIRST_FEEDS: usize = 348;
    const WHOLE_ARRAYS: usize = 349;
    const TWO_STENCILS: usize = 350;
    const MAP_RUN_MEMO: usize = 353;
    const TEXTURE_FACTS: usize = 354;
    const SYNC_CENSUS: usize = 355;

    /// Why the original quick sync refuses, and whether its full path then waited. Census only.
    #[inline]
    pub fn sync_census() -> bool {
        get(SYNC_CENSUS) != 0
    }

    /// Retained-stage texture-range facts, admission counter ONLY: rebuilds the original
    /// list and compares identity hits. No native image, upload or hazard work is omitted.
    #[inline]
    pub fn texture_facts() -> bool {
        get(TEXTURE_FACTS) != 0
    }
    const PAGE_SUMS: usize = 358;
    /// A texture marked written by the CPU compares the marked pages' own bytes with what its
    /// image is known to hold before it asks for an upload (`pagesums`). 0: every mark goes the
    /// long way. Live.
    #[inline]
    pub fn page_sums() -> bool {
        get(PAGE_SUMS) != 0
    }

    const RESET_TWINS: usize = 359;
    /// A fast clear of a metadata block two images share reaches both when their formats differ in
    /// sRGB only (`Images::meta_reach`). 0: only images of exactly one format. Live.
    #[inline]
    pub fn reset_twins() -> bool {
        get(RESET_TWINS) != 0
    }

    const STOCK_HOLDS: usize = 356;
    const ABS_WAIT_CLOCK: usize = 361;
    const SPIN_WAIT: usize = 362;
    const STOCK_APART: usize = 364;
    #[cfg(any(target_os = "linux", windows))]
    const SEARCH_REST: usize = 365;
    #[cfg(any(target_os = "linux", windows))]
    const SEARCH_PLACE: usize = 366;
    const FILL_KIN: usize = 369;
    const REWIND_MARKS: usize = 372;
    const VOLUME_RELOADS: usize = 374;
    /// The stock of system memory (`sysstock`) is filled up again only while the kernel has large
    /// blocks free in ordinary memory. 0: as before, at once, whatever room the kernel has to make
    /// for it first. Live.
    #[inline]
    pub fn stock_holds() -> bool {
        get(STOCK_HOLDS) != 0
    }


    /// Mapping-run memo admission census ONLY: always returns the original walk. 1 counts
    /// exact would-be hits and compares every one; 2 also records the first 200,000 requests.
    /// No memo acceleration is enabled by this switch. Off by default, live.
    #[inline]
    pub fn map_run_memo() -> u64 {
        get(MAP_RUN_MEMO)
    }

    /// The first use of an array as a whole finds the layers the GPU wrote through a smaller view
    /// (`Images::first_whole`). 0: they join at the second use, and the first reads guest memory's
    /// bytes in their place. Live.
    #[inline]
    pub fn whole_arrays() -> bool {
        get(WHOLE_ARRAYS) != 0
    }

    /// A depth surface drawn with another stencil buffer than before keeps each one's contents
    /// (`Exec::swap_stencil`). 0: one stencil for all of them, what is drawn into one is in the
    /// other too. Live, from the next change of buffers on.
    #[inline]
    pub fn two_stencils() -> bool {
        get(TWO_STENCILS) != 0
    }

    /// The first store of GPU work through a view of a depth or stencil plane finds the surface's
    /// contents in it too (`Images::depth_first_feed`). 0: that view starts out as guest memory has
    /// it, and what the program does not write goes back to the surface so. Live.
    #[inline]
    pub fn first_feeds() -> bool {
        get(FIRST_FEEDS) != 0
    }

    const QUEUE_DEPTH: usize = 379;
    /// A compute queue's store through a view of a depth plane takes the layers it stores to from
    /// the surface first and gives them back right behind the dispatch (`Exec::depth_stored`), as
    /// one memory would have them. 0: neither; the graphics queue takes them at its next draw
    /// there, and what reads the plane before that finds the view's other layers stale. Live.
    #[inline]
    pub fn queue_depth() -> bool {
        get(QUEUE_DEPTH) != 0
    }

    const DEPTH_LOOKS: usize = 352;
    /// A recorder in parallel looks itself whether depth images have layers to take from memory
    /// (`Images::depth_looked`), and goes on where none has; 0: it gives its run up to the recorder
    /// in order for the look, as before. Live.
    #[inline]
    pub fn depth_looks() -> bool {
        get(DEPTH_LOOKS) != 0
    }
    const TABLE_MEMO: usize = 351;
    /// The views of an image table of 64 entries and more are kept and found again as a whole
    /// while its words and their images stand (`tableviews`); 2: and compared with the look-up
    /// entry by entry; 0: entry by entry, as before. Live.
    #[inline]
    pub fn table_memo() -> u64 {
        get(TABLE_MEMO)
    }

    /// A stencil write of a draw, clear or copy expires what lookups remember of the colour view of
    /// its plane, and a write to that view what they remember of the stencil
    /// (`Images::watch_stencil_sides`). 0: a remembered view stays until some other image changes,
    /// as before (the lake of Ghost of Yotei without its water, 2026-12-31). A reload after a buffer
    /// write counts likewise, from where the write was noted, and zeros over a depth plane leave the
    /// stencil. Live.
    #[inline]
    pub fn stencil_sides() -> bool {
        get(STENCIL_SIDES) != 0
    }

    /// A texture picked while the program runs that turns out to be none is bound as none by the
    /// short preparation too (`shaders::lean`), in the shape the full path gives it. 0: every
    /// preparation that meets one takes the full path. Live.
    #[inline]
    pub fn picked_null() -> bool {
        get(PICKED_NULL) != 0
    }

    /// A label the GPU writes whose packet writes the L2 back comes after the merge of the working
    /// copies written before it (`Exec::gpu_cp_store`). 0: they are merged when their batch closes,
    /// behind the label, and a CPU that waits for it can read the old result. Not measurable in
    /// GTA VI at the still boat (-0.14 ms a frame, two standard errors 0.48, 2026-12-31). Live.
    #[inline]
    pub fn label_merges() -> bool {
        get(LABEL_MERGES) != 0
    }

    /// How many data rings of 512 KiB are taken from the driver at the start for the batch slots to
    /// come (`segreserve`); a slot made then has one of them and not 2 MiB asked for in play. On
    /// Windows (the default there since 2026-12-31) about 0.4 GiB less of its commit. 0 (the default
    /// elsewhere): as before. Live: it counts for slots made from then on, each keeps the ring it has.
    #[inline]
    pub fn ring_stock() -> u64 {
        get(RING_STOCK)
    }

    /// Blocks of the written-bit maps' pages zeroed in one piece when their first page is bound (1),
    /// not each page at its own bind (0), a submission and a wait every 2 MiB of the mirror. A bind
    /// alone 21 us instead of 268 (2027-01-01, integrated AMD card, by turns); that GTA VI's stop at
    /// the film's first frame gets shorter is not shown (four starts).
    const MARK_BLOCKS: usize = 360;
    #[inline]
    pub fn mark_blocks() -> u64 {
        get(MARK_BLOCKS)
    }

    const LINEAR_GIVEBACK: usize = 368;
    /// A linear image whose bytes went back to guest memory after the card's store is read from there
    /// again once the CPU wrote that memory or the title mapped it anew (`images::lend_linear`). 0:
    /// it stays the card's for good. Live (images lent before stay so).
    #[inline]
    pub fn linear_giveback() -> bool {
        get(LINEAR_GIVEBACK) != 0
    }

    const ALIAS_CLEARS: usize = 371;
    const CHUNK_SNAPS: usize = 376;
    const STORE_ORDERS: usize = 378;

    /// Image stores follow the T#'s channel order in the integer and signed formats too
    /// (`images::storage_order`). 0: those are stored in memory's order, as before 2027-01-02.
    /// Read where a program's resources are resolved: set it before the start.
    #[inline]
    pub fn store_orders() -> bool {
        get(STORE_ORDERS) != 0
    }

    /// A parallel run's chunk is recorded again when it reads a buffer an earlier chunk of the run
    /// writes from a copy made before its turn (`Exec::snapshot_as`, `Exec::pre_copy`'s shared
    /// ones): that write was in no list yet, so nothing refused the copy, which holds the buffer
    /// as it was before the run. 0: such a chunk is kept, as before 2027-01-02. Live.
    pub fn chunk_snaps() -> bool {
        get(CHUNK_SNAPS) != 0
    }

    /// A layer cleared by its metadata alone and read where the cache has another image of the
    /// card's in its place: that image is cleared first (`Images::alias_clear`). 0: its old
    /// contents are read as the layer. Live.
    #[inline]
    pub fn alias_clears() -> bool {
        get(ALIAS_CLEARS) != 0
    }

    const LINEAR_KIN: usize = 363;
    /// Linear images go back to guest memory after every store of a program once seen storing to
    /// memory the CPU writes too, whatever their address (`CpuSide::stored`), without what the CPU writes
    /// there meanwhile (`linearback`). 0: each image's own
    /// memory has to show it. Live.
    #[inline]
    pub fn linear_kin() -> bool {
        get(LINEAR_KIN) != 0
    }

    const UNBIND_WORDS: usize = 357;

    /// How many cold words of the mirror (4 MiB each with pages of 64 KiB) one unbind takes, with a
    /// pause before the next (`resident::unback_cold`). 0: all that are ready in one call (GTA VI,
    /// RX 9070 XT, Linux: 930 MiB took 460 ms and five frames of 244 to 577 ms followed; word by
    /// word 1,034 MiB took 279 steps, 15 ms the longest, and no long frame). Live: read once a sweep.
    #[inline]
    pub fn unbind_words() -> u64 {
        get(UNBIND_WORDS)
    }

    /// Expand only proven HTILE fill bytes at the next draw; 0 leaves the metadata unchanged.
    #[inline]
    pub fn htile_marks() -> bool { get(HTILE_MARKS) != 0 }


    /// COND_EXEC waits for the work that writes its word (`Exec::flush_if_writes`); 0: for all
    /// of its queue's work. Off until measured.
    #[inline]
    pub fn cond_narrow() -> bool {
        get(COND_NARROW) != 0
    }

    /// 1: a REWIND the title had marked valid before the synchronization epoch now began ends no
    /// other one (`rewinds`), on every queue, and at one not marked yet the epoch ends after the wait
    /// for it; 0: each REWIND of the graphics queue ends one, those of compute queues none.
    /// (GTA VI on the still boat: 58 to 56 ms a frame. Not measured on macOS, so off there.)
    #[inline]
    pub fn rewind_marks() -> bool {
        get(REWIND_MARKS) != 0
    }

    /// A DMA_DATA copy between dword addresses whose length is no whole number of dwords may be
    /// done by the GPU in order with its queue's work, as whole ones are (`cp::dma_copy`); 0: by
    /// the CPU after that work, which the queue then waits for (GTA VI copies 0x1002 bytes so
    /// once a flip on its graphics queue; the boat standing still: shorter in 11 of 12 pairs, median
    /// -0.85 ms, 2027-01-01). Not on macOS, where a buffer copy may have to be whole dwords.
    #[inline]
    pub fn odd_copies() -> bool {
        get(ODD_COPIES) != 0
    }

    /// The translation switches as one live set (`rdna::translate::tr_set`'s bits, in every spec
    /// made from then on: `Spec::tr_set`), so that one session compares translations of its
    /// programs. 0: as the environment's switches say. 1: every one of them off. 255: the seven
    /// measured together. 1023: those and the experiment `DS_BUF_RUNS=3`
    /// (2 native waves, 4 native masks, 8 registers start undefined, 16 scalar reads, 32 no
    /// SGPRs in the watchdog's record, 64 every native float part, 128 nothing (once the fixed addresses),
    /// 256 and 512 `DS_BUF_RUNS`; and past those eight, 1024: a store's write marks remember
    /// the map word and page of the store before, `rdna::translate::mark_runs`; 2048: the words
    /// about a program's resources are loaded once, at its start, `rdna::translate::info_once`).
    /// A program is translated and compiled anew
    /// the first time it is used under a set, and found again after.
    #[inline]
    pub fn tr_set() -> u32 {
        get(TR_SET) as u32
    }

    const RAY_WALK: usize = 328;
    /// How programs that test rays in arithmetic look memory up, a sum. 1: as those with the card's
    /// instruction do (`tr_set::WALK_PATHS`); 2: a whole box node by one look-up
    /// (`tr_set::WHOLE_NODES`). The bytes read are the same. Live: each program is translated the
    /// first time it is used under a value. One ray dispatch of GTA VI, recorded and played alone
    /// (2026-12-30, RX 9070 XT, 30 pairs): 1.25 ms at 0, 1.07 at 3, the same bytes written.
    #[inline]
    pub fn ray_walk() -> u32 {
        get(RAY_WALK) as u32
    }

    /// Textures in system memory that every flip uses are copied back to video memory on the card
    /// once it has room (1; `Images::swap_texture`): the way of the others, dropped and made again,
    /// takes none that is in use. 2, to compare the two in one place: those it brought back go to
    /// system memory again. 0: they stay there.
    #[inline]
    pub fn textures_back() -> u64 {
        get(TEXTURES_BACK)
    }

    /// Half-empty slabs of image memory are emptied and given back to the driver, whatever the
    /// budget says (`Images::empty_slabs`), and images the GPU writes, which cannot be moved so,
    /// get slabs apart from the textures'. 1: only textures no open batch looked up are moved; 2:
    /// also those in use, which the way they are moved allows (`Images::swap_texture`: a batch that
    /// looked one up before reads its old image, kept until it is done). 0: a slab stays while
    /// anything is in it.
    #[inline]
    pub fn empty_slabs() -> u64 {
        get(EMPTY_SLABS)
    }

    /// Under video-memory pressure textures go after the short age whether or not system memory
    /// has room for them (`Images::evict`). Not measured: it may only add reloads.
    #[inline]
    pub fn evict_short() -> bool {
        get(EVICT_SHORT) != 0
    }

    /// A file read marks the textures over its bytes as written once they are there (1), not when
    /// it begins (0; `track::HostWrite`). Marked at the beginning, a texture used meanwhile is
    /// uploaded with half its bytes, and what the read brought is found by the scrubbing only,
    /// later: a streamed level showed foreign colours for a second (2026-12-27).
    #[inline]
    pub fn read_mark_end() -> bool {
        get(READ_MARK_END) != 0
    }

    /// Whether textures past their use age by time below 30 flips a second (`images::evict_age`);
    /// 0: by flips alone (`EVICT_AGE`). Off until measured: in GTA VI the memory that eviction cannot
    /// free held use over its mark, so each round dropped every texture past the age (218,226 in 30
    /// minutes, 2026-12-19), and a shorter age drops more of those still wanted.
    #[inline]
    pub fn evict_by_time() -> bool {
        get(EVICT_BY_TIME) != 0
    }

    /// Compute programs of at least so many thousand SPIR-V words compile in the background at
    /// their first use, their dispatches left out until then (as `async_particles`'s); 0: the
    /// command processor waits. GTA VI's ray programs have 700,000-900,000 words, each 2-3 s of
    /// compiling: a first play met 43 slow ones, and its command processors waited 54.8 s of 335
    /// for compute pipelines (2026-12-19). What such a dispatch writes stays as it was meanwhile.
    #[inline]
    pub fn async_big() -> usize {
        get(ASYNC_BIG) as usize * 1000
    }

    /// How many submissions of the main queue must be unfinished for `submit_hold` to hold jobs
    /// back (`exec::hold_for_more`). 2: the next ones go to Vulkan as the GPU begins its last one.
    /// In GTA VI 72 % of the holds ended so, and the GPU then stood still for 0.26 ms before a
    /// submission it had been given 1-3 ms earlier, ~80 times a flip (36 us where it had been given
    /// 3 ms or more earlier; v166p, v170p, 2026-12-19). More: it has one more waiting meanwhile.
    #[inline]
    pub fn submit_behind() -> usize {
        (get(SUBMIT_BEHIND) as usize).clamp(2, 16)
    }

    /// What ray tests answer, live: 0 as `DS_BVH_MISS` says, 1 the scene's hits (rays on), 2
    /// nothing hit in any program. Switching translates the programs that trace anew.
    pub fn rays() -> u64 {
        get(RAYS)
    }

    #[cfg(test)]
    #[test]
    fn switches_read_their_own_place() {
        assert_eq!(ALL[PROMISES].name, "promises");
        assert_eq!(ALL[LAZY].name, "lazy");
        assert_eq!(ALL[SHADOW_MIN].name, "shadow_min");
        assert_eq!(ALL[RING_VRAM].name, "ring_vram");
        assert_eq!(ALL[SNAP_INDEX].name, "snap_index");
        assert_eq!(ALL[RING_LO].name, "ring_lo");
        assert_eq!(ALL[RING_HI].name, "ring_hi");
        assert_eq!(ALL[SHADOW_KEEP].name, "shadow_keep");
        assert_eq!(ALL[BLOCK_CHAIN].name, "block_chain");
        assert_eq!(ALL[GPU_INDIRECT].name, "gpu_indirect");
        assert_eq!(ALL[LAZY_WAIT_SUBMIT].name, "lazy_wait_submit");
        assert_eq!(ALL[SLOTS].name, "slots");
        assert_eq!(ALL[LOD_STATS].name, "lod_stats");
        assert_eq!(ALL[CMP_EMULATE].name, "cmp_emulate");
        assert_eq!(ALL[TEX_WAITS].name, "tex_waits");
        assert_eq!((ALL[PRE_MAX].name, ALL[PRE_MAX].default), ("pre_max", 0));
        assert_eq!(ALL[SCRATCH_WRITES].name, "scratch_writes");
        assert_eq!(ALL[TRACE_SYNC].name, "trace_sync");
        assert_eq!(ALL[HOMES].name, "homes");
        assert_eq!(ALL[REG_VARS].name, "reg_vars");
        assert_eq!(ALL[MAP_RANGES].name, "map_ranges");
        assert_eq!(ALL[PRE_CS].name, "pre_cs");
        assert_eq!(ALL[PAR].name, "par");
        assert_eq!(ALL[PRE_SHARE].name, "pre_share");
        assert_eq!(ALL[PENDING_SET].name, "pending_set");
        assert_eq!(ALL[TEX_SCRUB].name, "tex_scrub");
        assert_eq!(ALL[PRE_SHARE_MIN].name, "pre_share_min");
        assert_eq!(ALL[PRE_SHARE_MIB].name, "pre_share_mib");
        assert_eq!(ALL[SUBMIT_THREAD].name, "submit_thread");
        assert_eq!(ALL[PUSH_DESC].name, "push_desc");
        assert_eq!(ALL[LEAN_REGS].name, "lean_regs");
        assert_eq!(ALL[SPAN_CACHE].name, "span_cache");
        assert_eq!(ALL[FILL_DMA].name, "fill_dma");
        assert_eq!(ALL[LEAN_CMD].name, "lean_cmd");
        assert_eq!(ALL[EXACT_BIG].name, "exact_big");
        assert_eq!(ALL[LEAN_NOTES].name, "lean_notes");
        assert_eq!(ALL[PRE_KEEP].name, "pre_keep");
        assert_eq!(ALL[CLEAN_PAGES].name, "clean_pages");
        assert_eq!(ALL[UPLOAD_PARTS].name, "upload_parts");
        assert_eq!(ALL[CP_PRIORITY].name, "cp_priority");
        assert_eq!(ALL[CP_CPUS].name, "cp_cpus");
        assert_eq!(ALL[GUEST_CPUS].name, "guest_cpus");
        assert_eq!(ALL[PUSH_PARTIAL].name, "push_partial");
        assert_eq!(ALL[PER_LANE].name, "per_lane");
        assert_eq!(ALL[COPY_QUEUE].name, "copy_queue");
        assert_eq!(ALL[SKIP_READ_WAITS].name, "skip_read_waits");
        assert_eq!(ALL[PAR_SPLIT].name, "par_split");
        assert_eq!(ALL[PAR_WEIGHT].name, "par_weight");
        assert_eq!(ALL[SKIP_BARRIERS].name, "skip_barriers");
        assert_eq!(ALL[EXACT_INDIRECT].name, "exact_indirect");
        assert_eq!(ALL[MERGE_BARRIERS].name, "merge_barriers");
        assert_eq!(ALL[FEEDBACK_EXACT].name, "feedback_exact");
        assert_eq!(ALL[CP_CLASSES].name, "cp_classes");
        assert_eq!(ALL[RACE_CHECKS].name, "race_checks");
        assert_eq!(ALL[DATA_SNAPSHOTS].name, "data_snapshots");
        assert_eq!(ALL[FORWARD_COPIES].name, "forward_copies");
        assert_eq!(ALL[SYNC_CS].name, "sync_cs");
        assert_eq!(ALL[PAR_MIN].name, "par_min");
        assert_eq!(ALL[LABEL_EARLY].name, "label_early");
        assert_eq!(ALL[PAR_MIN_COMPUTE].name, "par_min_compute");
        assert_eq!(ALL[CHAIN_MEMO].name, "chain_memo");
        assert_eq!(ALL[WAIT_YIELDS].name, "wait_yields");
        assert_eq!(ALL[TIMER_SLEEP].name, "timer_sleep");
        assert_eq!(ALL[CP_CLASSES_ACB].name, "cp_classes_acb");
        assert_eq!(ALL[SHADOW_ARGS].name, "shadow_args");
        assert_eq!(ALL[SKIP_COPIES].name, "skip_copies");
        assert_eq!(ALL[ZERO_FILL_CLEARS].name, "zero_fill_clears");
        assert_eq!(ALL[FLIP_ASYNC].name, "flip_async");
        assert_eq!(ALL[WAIT_AHEAD].name, "wait_ahead");
        assert_eq!(ALL[MARKS_UNLOCKED].name, "marks_unlocked");
        assert_eq!(ALL[LOCK_RELIEF].name, "lock_relief");
        assert_eq!(ALL[PREP_POOL].name, "prep_pool");
        assert_eq!(ALL[WW_PROBE].name, "ww_probe");
        assert_eq!(ALL[CMDBUF_MERGE].name, "cmdbuf_merge");
        assert_eq!(ALL[PAR_SPINS].name, "par_spins");
        assert_eq!(ALL[SLOTS_GFX].name, "slots_gfx");
        assert_eq!(ALL[SPLIT_EVERY].name, "split_every");
        assert_eq!(ALL[PLAN_CHECK].name, "plan_check");
        assert_eq!(ALL[HOMES_WATCH].name, "homes_watch");
        assert_eq!(ALL[IMAGE_HOMES].name, "image_homes");
        assert_eq!(ALL[ATTACHLESS_DRAWS].name, "attachless_draws");
        assert_eq!(ALL[BLOCK_TAILS].name, "block_tails");
        assert_eq!(ALL[MIP_VIEWS].name, "mip_views");
        assert_eq!(ALL[COMPILE_AHEAD].name, "compile_ahead");
        assert_eq!(ALL[LABEL_LATENCY].name, "label_latency");
        assert_eq!(ALL[PRECOMPILE].name, "precompile");
        assert_eq!(ALL[PRECOMPILE_WORKERS].name, "precompile_workers");
        assert_eq!(ALL[DEPTH_VIEWS].name, "depth_views");
        assert_eq!(ALL[PRE_TRUST].name, "pre_trust");
        assert_eq!(ALL[DRAW_REPEAT].name, "draw_repeat");
        assert_eq!(ALL[CPU_ARGS_BASE].name, "cpu_args_base");
        assert_eq!(ALL[SGPR_PC].name, "sgpr_pc");
        assert_eq!(ALL[FILL_SKIP].name, "fill_skip");
        assert_eq!(ALL[IMAGE_EVICT].name, "image_evict");
        assert_eq!(ALL[VRAM_HIGH].name, "vram_high");
        assert_eq!(ALL[VRAM_LOW].name, "vram_low");
        assert_eq!(ALL[SKIP_CMDS].name, "skip_cmds");
        assert_eq!(ALL[XWAIT_SKIP].name, "xwait_skip");
        assert_eq!(ALL[BATCH_CS].name, "batch_cs");
        assert_eq!(ALL[JOB_IDLE].name, "job_idle");
        assert_eq!(ALL[JOB_SLEEP].name, "job_sleep");
        assert_eq!(ALL[JOB_WATCH].name, "job_watch");
        assert_eq!(ALL[SGPR_UBO].name, "sgpr_ubo");
        assert_eq!(ALL[POWER_OPTOUT].name, "power_optout");
        assert_eq!(ALL[FLIP_GRID].name, "flip_grid");
        assert_eq!(ALL[PRESENT_FIT].name, "present_fit");
        assert_eq!(ALL[FRAME_CAP].name, "frame_cap");
        assert_eq!(ALL[SCRUB_MS].name, "scrub_ms");
        assert_eq!(ALL[SKIP_STEPS].name, "skip_steps");
        assert_eq!(ALL[STENCIL_EXPORT].name, "stencil_export");
        assert_eq!(ALL[SHADOW_SHARE_MIN].name, "shadow_share_min");
        assert_eq!(ALL[PAST_RUNS].name, "past_runs");
        assert_eq!(ALL[PAST_DROP].name, "past_drop");
        assert_eq!(ALL[ACM_REVERB].name, "acm_reverb");
        assert_eq!(ALL[TRACE_WAITS].name, "trace_waits");
        assert_eq!(ALL[PLAN_FAST].name, "plan_fast");
        assert_eq!(ALL[ASYNC_PARTICLES].name, "async_particles");
        assert_eq!(ALL[SHADOW_PRE].name, "shadow_pre");
        assert_eq!(ALL[HOME_READ_MIN].name, "home_read_min");
        assert_eq!(ALL[SHADOW_MAX].name, "shadow_max");
        assert_eq!(ALL[ACB_CPUS].name, "acb_cpus");
        assert_eq!(ALL[HOST_CENSUS].name, "host_census");
        assert_eq!(ALL[PLACEMENT].name, "placement");
        assert_eq!(ALL[ACB50_CPUS].name, "acb50_cpus");
        assert_eq!(ALL[HOME_CHECK_UNLOCKED].name, "home_check_unlocked");
        assert_eq!(ALL[HOME_CHECK_WIN].name, "home_check_win");
        assert_eq!(ALL[GPU_CHAINS].name, "gpu_chains");
        assert_eq!(ALL[FORWARD_EARLIER].name, "forward_earlier");
        assert_eq!(ALL[FORWARD_HELD].name, "forward_held");
        assert_eq!(ALL[PAST_BACKOFF].name, "past_backoff");
        assert_eq!(ALL[SUBMIT_COALESCE].name, "submit_coalesce");
        assert_eq!(ALL[PAST_CHECK].name, "past_check");
        assert_eq!(ALL[PAST_HOT].name, "past_hot");
        assert_eq!(ALL[PAST_CONFLICT_HOLD].name, "past_conflict_hold");
        assert_eq!(ALL[FE2_WIDE_PAGES].name, "fe2_wide_pages");
        assert_eq!(ALL[PAR_FLOOR].name, "par_floor");
        assert_eq!(ALL[FE2_CPW_CLOSE].name, "fe2_cpw_close");
        assert_eq!(ALL[FE2_CPW_WAITED].name, "fe2_cpw_waited");
        assert_eq!(ALL[EARLY_AUTO].name, "early_auto");
        assert_eq!(ALL[WRITE_MARKS].name, "write_marks");
        assert_eq!(ALL[LOD_LATE].name, "lod_late");
        assert_eq!(ALL[LOD_SKIP].name, "lod_skip");
        assert_eq!(ALL[GPU_DETILE].name, "gpu_detile");
        assert_eq!(ALL[MARK_TOUCH].name, "mark_touch");
        assert_eq!(ALL[UPLOAD_BATCH].name, "upload_batch");
        assert_eq!(ALL[RECORD_DEFER].name, "record_defer");
        assert_eq!(ALL[FILL_PARTIAL].name, "fill_partial");
        assert_eq!(ALL[FE2_BACK_GRANULE].name, "fe2_back_granule");
        assert_eq!(ALL[BALLAST_NS].name, "ballast_ns");
        assert_eq!(ALL[BALLAST_AT].name, "ballast_at");
        assert_eq!(ALL[ASYNC_COMPUTE].name, "async_compute");
        assert_eq!(ALL[VRAM_OTHERS].name, "vram_others");
        assert_eq!(ALL[MIRROR_COLD].name, "mirror_cold");
        assert_eq!(ALL[BUFFER_DELTA].name, "buffer_delta");
        assert_eq!(ALL[LOD_CS].name, "lod_cs");
        assert_eq!(ALL[TR_BALLAST].name, "tr_ballast");
        assert_eq!(ALL[PREP_MEMO].name, "prep_memo");
        assert_eq!(ALL[FE3_SCAN].name, "fe3_scan");
        assert_eq!(ALL[UNCAPPED].name, "uncapped");
        assert_eq!(ALL[CPW_LAZY].name, "cpw_lazy");
        assert_eq!(ALL[WB_PROBE].name, "wb_probe");
        assert_eq!(ALL[WB_PROBE_SITE].name, "wb_probe_site");
        assert_eq!(ALL[UNB_BOUND].name, "unb_bound");
        assert_eq!(ALL[KCO].name, "kco");
        assert_eq!(ALL[R2].name, "r2");
        assert_eq!(ALL[PAST_SUBS].name, "past_subs");
        assert_eq!(ALL[PAR_COMPUTE].name, "par_compute");
        assert_eq!(ALL[SUBMIT_FUSE].name, "submit_fuse");
        assert_eq!(ALL[BEHIND_QUIET].name, "behind_quiet");
        assert_eq!(ALL[BEHIND_US].name, "behind_us");
        assert_eq!(ALL[ASYNC_GFX].name, "async_gfx");
        // #42: a draw left out while its pipeline compiles costs picture (a player's jersey
        // missing for two flips at a camera cut): waiting is the default, leaving out opt-in.
        assert_eq!(ALL[ASYNC_GFX].default, if cfg!(target_os = "macos") { 1 } else { 0 });
        // A setting the player can choose has the switch's name, numeric keys, and the switch's
        // default as its automatic value, on the systems that list it.
        for s in dsconfig::advanced::CATALOGUE.iter().filter(|s| s.systems.contains(&std::env::consts::OS)) {
            if let Some(t) = ALL.iter().find(|t| t.name == s.id) {
                assert!(s.choices.iter().all(|c| c.key.parse::<u64>().is_ok()), "{}", s.id);
                assert_eq!(s.automatic.parse::<u64>().ok(), Some(t.default), "{}", s.id);
            }
        }
        assert_eq!(ALL[ASYNC_GFX_WORKERS].name, "async_gfx_workers");
        assert_eq!(ALL[HELD_RUNS].name, "held_runs");
        assert_eq!(ALL[PAST_REPAIR].name, "past_repair");
        assert_eq!(ALL[HELD_MIN].name, "held_min");
        assert_eq!(ALL[ASYNC_GFX_INLINE].name, "async_gfx_inline");
        assert_eq!(ALL[ZK].name, "zk");
        assert_eq!(ALL[XQ_PRE_C].name, "xq_pre_c");
        assert_eq!(ALL[LEAN].name, "lean");
        assert_eq!(ALL[LANE].name, "lane");
        assert_eq!(ALL[JOIN].name, "join");
        assert_eq!(ALL[COPY_SNAP].name, "copy_snap");
        assert_eq!(ALL[HEADLESS_PRESENT].name, "headless_present");
        assert_eq!(ALL[PACE_STEP].name, "pace_step");
        assert_eq!(ALL[PACE_SMOOTH].name, "pace_smooth");
        assert_eq!(ALL[PACE_PHYS].name, "pace_phys");
        assert_eq!(ALL[VRR].name, "vrr");
        assert_eq!(ALL[TICK_LEAD].name, "tick_lead");
        assert_eq!(ALL[LAYER_CLEARS].name, "layer_clears");
        assert_eq!(ALL[ARM_INLINE_MAX].name, "arm_inline_max");
        assert_eq!(ALL[FAST_READ].name, "fast_read");
        assert_eq!(ALL[SUBMIT_HOLD].name, "submit_hold");
        assert_eq!(ALL[IMAGE_RELOAD_GPU].name, "image_reload_gpu");
        assert_eq!(ALL[CLEAR_GPU].name, "clear_gpu");
        assert_eq!(ALL[DRAW_ARGS_GPU].name, "draw_args_gpu");
        assert_eq!(ALL[RECORD_FIRSTS].name, "record_firsts");
        assert_eq!(ALL[BASE_WORD].name, "base_word");
        assert_eq!(ALL[FIRST_CLEARS].name, "first_clears");
        assert_eq!(ALL[ONE_DEPTH].name, "one_depth");
        assert_eq!(ALL[CLEAR_EACH].name, "clear_each");
        assert_eq!(ALL[DEPTH_LAYERS].name, "depth_layers");
        assert_eq!(ALL[DEPTH_FIRST_CONTENTS].name, "depth_first_contents");
        assert_eq!(ALL[APPLIED_FILLS].name, "applied_fills");
        assert_eq!(ALL[FREE_KEEPS_POOL].name, "free_keeps_pool");
        assert_eq!(ALL[ADOPT_WRITTEN].name, "adopt_written");
        assert_eq!(ALL[FORWARD_CP].name, "forward_cp");
        assert_eq!(ALL[CLEARED_READS].name, "cleared_reads");
        assert_eq!(ALL[FILLED_WAYS].name, "filled_ways");
        assert_eq!(ALL[PUSH_ROOM].name, "push_room");
        assert_eq!(ALL[MARKS_LEAN].name, "marks_lean");
        assert_eq!(ALL[KEEP_PART_HASHES].name, "keep_part_hashes");
        assert_eq!(ALL[SHARE_CHECKS].name, "share_checks");
        assert_eq!(ALL[FORWARD_CLAIMS].name, "forward_claims");
        assert_eq!(ALL[GRANULE_SPANS].name, "granule_spans");
        assert_eq!(ALL[SHARED_PICKS].name, "shared_picks");
        assert_eq!(ALL[FORWARD_CP_COPIES].name, "forward_cp_copies");
        assert_eq!(ALL[PICKS_SPAN].name, "picks_span");
        assert_eq!(ALL[TABLE_VIEWS].name, "table_views");
        assert_eq!(ALL[LEARN_TABLES].name, "learn_tables");
        assert_eq!(ALL[SAMPLE_LOCATIONS].name, "sample_locations");
        assert_eq!(ALL[OPEN_LENGTHS].name, "open_lengths");
        assert_eq!(ALL[STILL_READS].name, "still_reads");
        assert_eq!(ALL[KEEP_READ].name, "keep_read");
        assert_eq!((ALL[SHARE_OUTSIDE].name, ALL[SHARE_OUTSIDE].default), ("share_outside", !cfg!(target_os = "macos") as u64));
        assert_eq!(ALL[GPU_CLOCK].name, "gpu_clock");
        assert_eq!(ALL[RT_HW].name, "rt_hw");
        assert_eq!(ALL[MIRROR_STILL].name, "mirror_still");
        assert_eq!(ALL[NOOP_PS].name, "noop_ps");
        assert_eq!(ALL[PAR_CHUNK].name, "par_chunk");
        assert_eq!(ALL[PAR_WAKE].name, "par_wake");
        assert_eq!(ALL[SUBMIT_HOLD_RUN].name, "submit_hold_run");
        assert_eq!(ALL[PAR_CUT].name, "par_cut");
        assert_eq!(ALL[PAUSE_DIRECT].name, "pause_direct");
        assert_eq!(ALL[GFX_HANDSHAKES].name, "gfx_handshakes");
        assert_eq!(ALL[SKIP_FREE].name, "skip_free");
        assert_eq!(ALL[EOP_MARKER].name, "eop_marker");
        assert_eq!(ALL[GROUP_PICKS].name, "group_picks");
        assert_eq!(ALL[OPEN_GROW].name, "open_grow");
        assert_eq!(ALL[SEG_RESERVE].name, "seg_reserve");
        assert_eq!(ALL[COUNT_CAP].name, "count_cap");
        assert_eq!(ALL[RAYS].name, "rays");
        assert_eq!(ALL[SUBMIT_BEHIND].name, "submit_behind");
        assert_eq!(ALL[ASYNC_BIG].name, "async_big");
        assert_eq!(ALL[READ_MARK_END].name, "read_mark_end");
        assert_eq!(ALL[EVICT_SHORT].name, "evict_short");
        assert_eq!(ALL[EVICT_BY_TIME].name, "evict_by_time");
        assert_eq!(ALL[OWN_NARROW].name, "own_narrow");
        assert_eq!(ALL[LIVE_MEMO].name, "live_memo");
        assert_eq!(ALL[BIND_SPLIT].name, "bind_split");
        assert_eq!(ALL[KEY_LISTS].name, "key_lists");
        assert_eq!(ALL[LEAN_LEARNED].name, "lean_learned");
        assert_eq!(ALL[TABLE_AHEAD].name, "table_ahead");
        assert_eq!(ALL[LIST_MEMO].name, "list_memo");
        assert_eq!(ALL[TABLE_BASE].name, "table_base");
        assert_eq!(ALL[SHOW_REGISTERED].name, "show_registered");
        assert_eq!(ALL[HTILE_MARKS].name, "htile_marks");
        assert_eq!(ALL[ORDER_STAMPS].name, "order_stamps");
        assert_eq!(ALL[WHOLE_RUNS].name, "whole_runs");
        assert_eq!(ALL[HOLE_PIECES].name, "hole_pieces");
        assert_eq!(ALL[RAY_WALK].name, "ray_walk");
        assert_eq!(ALL[RING_STOCK].name, "ring_stock");
        assert_eq!(ALL[LINEAR_MEMORY].name, "linear_memory");
        assert_eq!(ALL[SEEN_RAW].name, "seen_raw");
        assert_eq!(ALL[TABLE_MEMO].name, "table_memo");
        assert_eq!(ALL[DEPTH_LOOKS].name, "depth_looks");
        assert_eq!(ALL[KEY_LIST_ROOM].name, "key_list_room");
        assert_eq!(ALL[MOVES_BESIDE_COPIES].name, "moves_beside_copies");
        assert_eq!(ALL[MIRROR_COLD_SECS].name, "mirror_cold_secs");
        assert_eq!(ALL[FILTER_MINMAX].name, "filter_minmax");
        assert_eq!(ALL[VOLUMES_RIDE].name, "volumes_ride");
        assert_eq!(ALL[KEEP_PARTS].name, "keep_parts");
        assert_eq!(ALL[SPLIT_BY_CARD].name, "split_by_card");
        assert_eq!(ALL[CLEAR_WORDS].name, "clear_words");
        assert_eq!(ALL[LABEL_MERGES].name, "label_merges");
        assert_eq!(ALL[STENCIL_SIDES].name, "stencil_sides");
        assert_eq!(ALL[PICKED_NULL].name, "picked_null");
        assert_eq!(ALL[FIRST_FEEDS].name, "first_feeds");
        assert_eq!(ALL[QUEUE_DEPTH].name, "queue_depth");
        assert_eq!(ALL[WHOLE_ARRAYS].name, "whole_arrays");
        assert_eq!(ALL[TWO_STENCILS].name, "two_stencils");
        assert_eq!(ALL[MAP_RUN_MEMO].name, "map_run_memo");
        assert_eq!(ALL[TEXTURE_FACTS].name, "texture_facts");
        assert_eq!(ALL[SYNC_CENSUS].name, "sync_census");
        assert_eq!(ALL[SYNC_CENSUS].default, 0);
        assert_eq!(ALL[STOCK_HOLDS].name, "stock_holds");
        assert_eq!(ALL[PAGE_SUMS].name, "page_sums");
        assert_eq!(ALL[RESET_TWINS].name, "reset_twins");
        assert_eq!(ALL[351].name, "table_memo");
        assert_eq!(ALL[352].name, "depth_looks");
        assert_eq!(ALL[UNBIND_WORDS].name, "unbind_words");
        assert_eq!(ALL[MARK_BLOCKS].name, "mark_blocks");
        assert_eq!(ALL[ABS_WAIT_CLOCK].name, "abs_wait_clock");
        assert_eq!(ALL[SPIN_WAIT].name, "spin_wait");
        assert_eq!(ALL[LINEAR_KIN].name, "linear_kin");
        assert_eq!(ALL[STOCK_APART].name, "stock_apart");
        #[cfg(any(target_os = "linux", windows))]
        assert_eq!((ALL[SEARCH_REST].name, ALL[SEARCH_PLACE].name), ("search_rest", "search_place"));
        #[cfg(any(target_os = "linux", windows))]
        assert_ne!(ALL[SEARCH_REST].default, 0, "Demon's Souls' workers have no other rest");
        assert_eq!(ALL[LINEAR_GIVEBACK].name, "linear_giveback");
        assert_eq!(ALL[FILL_KIN].name, "fill_kin");
        assert_eq!(ALL[VOLUME_RELOADS].name, "volume_reloads");
        assert_eq!(ALL[ALIAS_CLEARS].name, "alias_clears");
        assert_eq!(ALL[CHUNK_SNAPS].name, "chunk_snaps");
        assert_eq!(ALL[STORE_ORDERS].name, "store_orders");
        assert_eq!(ALL[COND_NARROW].name, "cond_narrow");
        assert_eq!(ALL[ODD_COPIES].name, "odd_copies");
        assert_eq!(ALL[REWIND_MARKS].name, "rewind_marks");
        assert_eq!(ALL[TR_SET].name, "tr_set");
        assert_eq!(ALL[FEED_BY].name, "feed_by");
        assert_eq!(ALL[CHAIN_NUMBERS].name, "chain_numbers");
        assert_eq!(ALL[CHAIN_STATS].name, "chain_stats");
        assert_eq!(ALL[LEAN_CHAINS].name, "lean_chains");
        assert_eq!(ALL[LEAN_TABLES].name, "lean_tables");
        assert_eq!(ALL[STORE_ARRAYS].name, "store_arrays");
        assert_eq!(ALL[RELOAD_CHECK].name, "reload_check");
        assert_eq!(ALL[RELOAD_LOG].name, "reload_log");
        assert_eq!(ALL[RELOAD_ROWS].name, "reload_rows");
        assert_eq!(ALL[RUN_MULTI_START].name, "run_multi_start");
        assert_eq!(ALL[MULTI_SHARE].name, "multi_share");
        assert_eq!((ALL[TESS].name, ALL[GS_MESH].name), ("tess", "gs_mesh"));
        assert_eq!((ALL[TESS].default, ALL[GS_MESH].default), if cfg!(gpu_metal) { (0, 0) } else { (1, 1) });
        assert_eq!(ALL[TEXTURES_BACK].name, "textures_back");
        assert_eq!(ALL[EMPTY_SLABS].name, "empty_slabs");
        assert_eq!(ALL[OLD_DROP_L2_OVER].name, "old_drop_l2_over");
        assert_eq!(ALL[OLD_DROP_CAP_MIB].name, "old_drop_cap_mib");
        assert_eq!(ALL[SYSTEM_STOCK].name, "system_stock");
        assert_eq!(ALL[STAGING_MIB].name, "staging_mib");
        assert_eq!(ALL[COPY_BLOCKS].name, "copy_blocks");
        assert_eq!(ALL[COPY_BLOCKS_MIB].name, "copy_blocks_mib");
        assert_eq!(ALL[TITLE_ORDER].name, "title_order");
        assert_eq!(ALL[SLOTS_READ].name, "slots_read");
        assert_eq!(ALL[SLOT_CHECK_ALL].name, "slot_check_all");
        assert_eq!(ALL[COST_BY_PROGRAM].name, "cost_by_program");
        assert_eq!(ALL[PICK_BASE].name, "pick_base");
        assert_eq!(ALL[SHARED_PARTS].name, "shared_parts");
        assert_eq!(ALL[TEX_LARGE].name, "tex_large");
        assert_eq!(ALL[CLEAR_OUTSIDE].name, "clear_outside");
        assert_eq!(ALL[IMPORT_EXACT].name, "import_exact");
        assert_eq!(ALL[FLIP_RAISE].name, "flip_raise");
        assert_eq!(ALL[IMAGE_KEEP_MIB].name, "image_keep_mib");
        assert_eq!(ALL[SHARE_GROUPS].name, "share_groups");
        assert_eq!(ALL[RETIRE_MOVED].name, "retire_moved");
        assert_eq!(ALL[LEAN_WAYS].name, "lean_ways");
        assert_eq!(ALL[TEX_CENSUS].name, "tex_census");
        assert_eq!(ALL[TEX_HELPERS].name, "tex_helpers");
        assert_eq!(ALL[FIRST_TEX].name, "first_tex");
        assert_eq!(ALL[LOCKFREE_DUE].name, "lockfree_due");
        assert_eq!(ALL[FILL_INDEX].name, "fill_index");
        assert_eq!(ALL[SCRUB_STEPS].name, "scrub_steps");
        assert_eq!(ALL[EMPTY_VIEWS].name, "empty_views");
        assert_eq!(ALL[PLACE_OUT_MIB].name, "place_out_mib");
        assert_eq!(ALL[ROOM_MOVES].name, "room_moves");
        assert_eq!(ALL[ROOM_TEXTURES].name, "room_textures");
        assert_eq!(ALL[NGS2_MIX].name, "ngs2_mix");
        assert_eq!(ALL[HOLE_REBUILD].name, "hole_rebuild");
        assert_eq!(ALL[NGS2_USER_FX].name, "ngs2_user_fx");
        assert_eq!(ALL[NGS2_RAMP].name, "ngs2_ramp");
        assert_eq!(ALL[STENCIL_FEED].name, "stencil_feed");
        assert_eq!(ALL[LFE_FOLD].name, "lfe_fold");
        assert_eq!(ALL[FUSE_IN_PLACE].name, "fuse_in_place");
        assert_eq!(ALL[FUSE_IN_PLACE].default, 1);
        assert_eq!(ALL[RELAY_WAITS].name, "relay_waits");
        assert_eq!(ALL[MIRROR_SHARE].name, "mirror_share");
        assert_eq!(ALL[MIRROR_ROOM].name, "mirror_room");
        assert_eq!(ALL[FILL_FORMATS].name, "fill_formats");
        assert_eq!(ALL[SINGLE_CLEARS].name, "single_clears");
        assert_eq!(ALL[SEAM_NOTE].name, "seam_note");
        assert_eq!(ALL[ODD_FORMATS].name, "odd_formats");
        assert_eq!(ALL[RT_FIRST_CONTENTS].name, "rt_first_contents");
        assert_eq!(ALL[BUNDLE_DRAWS].name, "bundle_draws");
        assert_eq!(ALL[HTILE_BLOCK].name, "htile_block");
        assert_eq!(ALL[SINGLE_TARGETS].name, "single_targets");
        assert_eq!(ALL[OWN_IN_PLACE].name, "own_in_place");
        assert_eq!(ALL[MSAA_REAL].name, "msaa_real");
        assert_eq!(ALL[FIRST_SAMPLE].name, "first_sample");
    }

    #[cfg(test)]
    #[test]
    fn ring_range_reads_its_own_switches() {
        assert_eq!((ALL[RING_LO].name, ALL[RING_HI].name), ("ring_lo", "ring_hi"));
        assert_eq!(ring_range(), ALL[RING_LO].default..ALL[RING_HI].default);
    }

    /// Label promises (`Cp::wait`).
    #[inline]
    pub fn promises() -> bool {
        get(PROMISES) != 0
    }

    /// Dispatches ordered by the title's synchronization only.
    #[inline]
    pub fn lazy_barriers() -> bool {
        get(LAZY) != 0
    }

    /// Written buffers below this size skip VRAM shadows (unless atomic).
    #[inline]
    pub fn shadow_min() -> u64 {
        get(SHADOW_MIN)
    }

    /// Which stages read their SGPR data from video memory instead of system
    /// memory (it changes timing, not results): 0 none, 1 all (the default
    /// since 2026-11-12, in 512 KiB segments, at most 24 MiB of the
    /// CPU-visible heap for the graphics queue's executors and 16 MiB for the
    /// compute queues': `exec::RING_VRAM_SEG`), 2 the graphics queue's, 3
    /// the compute queues', 4 shaders at addresses in [`ring_lo`, `ring_hi`).
    #[inline]
    pub fn ring_vram() -> u64 {
        get(RING_VRAM)
    }

    #[inline]
    pub fn ring_range() -> std::ops::Range<u64> {
        get(RING_LO)..get(RING_HI)
    }

    /// Index buffers up to this size are snapshotted into video memory when
    /// recorded (0: off).
    #[inline]
    pub fn snap_index() -> u64 {
        get(SNAP_INDEX)
    }

    /// VRAM shadows stay resident for the rest of their batch (merged back
    /// once) instead of being merged after each dispatch.
    #[inline]
    pub fn shadow_keep() -> bool {
        get(SHADOW_KEEP) != 0
    }

    /// Structured control flow instead of the translator's dispatcher: 3 (the
    /// default since 2026-11-12 night) for every shader with each block
    /// nested in its dominator's region and joins unguarded
    /// (`rdna::translate::Spec::dom_nest`), 1 for every shader as a flat
    /// chain of guarded blocks (before), 2 for loop-free ones only, 0 never;
    /// switching translates shaders anew.
    #[inline]
    pub fn block_chain() -> u64 {
        get(BLOCK_CHAIN)
    }

    /// Read-only buffer bindings and index buffers up to this size are read
    /// from a copy in video memory that the GPU makes at the start of their
    /// batch (`Exec::pre_copy`; 0: off) instead of across PCIe (vertex data,
    /// the per-item culls' meshes): draws took ~45% less GPU time and the
    /// courtyard ran ~10% faster (in-run A/B, run 20261011-063258). 8 MiB
    /// since 2026-10-12: the foliage draws' 6.8 MB instance buffer was read in
    /// place (~9 ms of draw time per courtyard frame); GPU time per frame
    /// ~11% lower in each of three A/B cycles, rate median +3.9% (run
    /// 20261012-132127; 16 MiB was worse earlier).
    /// 0 since 2027-01-01: switched live on a card on PCIe 4 x16, three titles that made such
    /// copies were 0.7, 1.3 and 5.1 ms a frame faster without them in still views, a fourth was no
    /// slower (its view kept changing), and two that made none were unchanged. (On Metal always 0:
    /// copies within the one memory there.) Not measured on a narrower bus.
    #[inline]
    pub fn pre_max() -> u64 {
        get(PRE_MAX)
    }

    /// Diagnosis only (1; breaks rendering): written buffer bindings too large
    /// for a VRAM shadow store into a video-memory scratch buffer and their
    /// results are lost. Measures what GPU stores to imported host memory
    /// cost (the per-item culls' index output).
    #[inline]
    pub fn scratch_writes() -> bool {
        get(SCRATCH_WRITES) != 0
    }

    /// Diagnosis only (2; breaks rendering): every written buffer binding
    /// stores into the scratch buffer, none shadowed, merged or written in
    /// guest memory: the upper bound of keeping GPU-written data in video
    /// memory (residency design stage 3), its readers left as they are.
    #[inline]
    pub fn scratch_all() -> bool {
        get(SCRATCH_WRITES) == 2
    }

    /// Which textures a draw or dispatch waits for GPU writes to (their guest
    /// memory): 1 those a coarse bound finds written, then only the ones read
    /// from guest memory now, with their exact span (`Exec::sync_textures`);
    /// 0 every texture with the coarse bound of 16 bytes per texel (A/B).
    #[inline]
    pub fn tex_waits() -> u64 {
        get(TEX_WAITS)
    }

    /// Indirect dispatches whose arguments GPU work still writes read them on
    /// the GPU (else the command processor waits for that work first).
    #[inline]
    pub fn gpu_indirect() -> bool {
        get(GPU_INDIRECT) != 0
    }

    /// A label wait submits the recorded work only when it has to poll (a wait
    /// that passes at once does not end the batch).
    #[inline]
    pub fn lazy_wait_submit() -> bool {
        get(LAZY_WAIT_SUBMIT) != 0
    }

    /// Batch slots a queue cycles through (`exec::MAX_SLOTS` at most): it
    /// records one batch while the batches of the others execute. 12 as for the graphics queue
    /// since 2026-12-17: with 4, Galactic Racer's compute queue waited some 5-8 ms a frame for one
    /// while the GPU idled.
    #[inline]
    pub fn slots() -> u64 {
        get(SLOTS)
    }

    /// GetLodStats (hardware LOD statistics, the title's texture streaming
    /// feedback; `lodstats`): 0 leaves the buffer as the title wrote it (no
    /// streaming of high mips), 1 reports every counter bank as sampled at
    /// mip 0, 2 the banks of textures bound since the last report (at mip
    /// 0), 3 what the sampling instructions measured on the GPU (finest mip
    /// and lane count per bank; translations change with it).
    #[inline]
    pub fn lod_stats() -> u64 {
        get(LOD_STATS)
    }

    /// Depth-comparison sampling of color images is emulated in the
    /// translation (Vulkan compares only on depth formats); 0 compares in
    /// hardware everywhere (undefined on color formats; A/B).
    #[inline]
    pub fn cmp_emulate() -> bool {
        get(CMP_EMULATE) != 0
    }

    /// Index buffers that GPU work wrote through a binding too large for a
    /// VRAM shadow get a home in video memory that later GPU uses of the
    /// range bind (`gpu::homes`): 3.29 against 2.26 flips/s in the
    /// courtyard (in-run A/B, run 20261011-072603). 0 writes the homes back
    /// and drops them.
    #[inline]
    pub fn homes() -> bool {
        get(HOMES) != 0
    }

    /// Translations keep each register in its own variable (1) or the
    /// register files in arrays (0, the earlier form): see
    /// `rdna::translate::Spec::reg_vars`. Switching translates programs anew.
    #[inline]
    pub fn reg_vars() -> bool {
        get(REG_VARS) != 0
    }

    /// The per-thread caches of readable guest ranges (`mem::readable_span`)
    /// keep the runs a mapping change did not touch; 0 empties them at every
    /// change (the earlier behavior, for A/B).
    #[inline]
    pub fn map_ranges() -> bool {
        get(MAP_RANGES) != 0
    }

    /// Read-only buffer bindings of dispatches copied into video memory at
    /// the batch's start like those of draws (`Exec::pre_copy`); 0: compute
    /// shaders read them from guest memory in place.
    #[inline]
    pub fn pre_cs() -> bool {
        get(PRE_CS) != 0
    }

    /// Worker command processors that record chunks of long
    /// synchronization-free runs in parallel (`gpu::par`); 0: off; 1000 (the
    /// default): half the logical CPUs, 2 to 8 (`par::workers`).
    #[inline]
    pub fn par() -> u64 {
        get(PAR)
    }

    /// Batch-start copies of the graphics queue shared across its batches
    /// (`gpu::precache`); 0: each batch copies what it binds.
    #[inline]
    pub fn pre_share() -> bool {
        get(PRE_SHARE) != 0
    }

    /// Draws check pending fast clears and overwrites of their images in a
    /// published set (no image-cache lock); 0: under the lock (A/B).
    #[inline]
    pub fn pending_set() -> bool {
        get(PENDING_SET) != 0
    }

    /// Uploaded textures checked for CPU writes by a background thread
    /// (`images::scrubbing`): 2 by their write-watch marks (exact; the pages
    /// go to the write tracker, and re-uploads leave out parts whose bytes
    /// are unchanged: the title rewrites texture memory with the same data),
    /// 1 by sampled hashes (the thread's CPU 5.7-6.4 against 2.3-2.5 ms per
    /// frame, CPU per command +0.4 to +4.4%, run 20261013-083150); 0: by the
    /// first draw binding each per frame (sampled).
    #[inline]
    pub fn tex_scrub() -> bool {
        get(TEX_SCRUB) != 0
    }

    /// `tex_scrub`'s mode.
    #[inline]
    pub fn tex_scrub_mode() -> u64 {
        get(TEX_SCRUB)
    }

    /// Smallest batch-start copy kept in the shared video-memory chunks
    /// (`gpu::precache`), bytes.
    #[inline]
    pub fn pre_share_min() -> u64 {
        get(PRE_SHARE_MIN)
    }

    /// Video memory for shared batch-start copies, MiB.
    #[inline]
    pub fn pre_share_mib() -> u64 {
        get(PRE_SHARE_MIB)
    }

    /// Batches are submitted to Vulkan by a thread of their own
    /// (`exec::push_batch`) instead of by the command processors.
    #[inline]
    pub fn submit_thread() -> bool {
        get(SUBMIT_THREAD) != 0
    }

    /// Pipelines created from now on take their descriptors pushed into the
    /// command buffer (VK_KHR_push_descriptor) when their set layout fits
    /// maxPushDescriptors, instead of a descriptor set allocated, written
    /// and bound per command; pipelines are cached per setting (an in-run
    /// A/B compiles both).
    #[inline]
    pub fn push_desc() -> bool {
        get(PUSH_DESC) != 0
    }

    /// Command-processor waits for GPU work still to be traced (`tune
    /// trace_sync <n>`: the next n are logged with the read that collided,
    /// its writer and the shader).
    #[inline]
    pub fn get_trace_sync() -> bool {
        get(TRACE_SYNC) > 0
    }

    /// Takes one of the waits still to be traced.
    #[inline]
    pub fn take_trace_sync() -> bool {
        get(TRACE_SYNC) > 0 && count_down("trace_sync")
    }

    /// Register-state snapshots of parallel chunks (and replays) hold only
    /// the registers written so far (`cp::HIGH`); 0 copies whole register
    /// files (100 KiB each), for A/B.
    #[inline]
    pub fn lean_regs() -> bool {
        get(LEAN_REGS) != 0
    }

    /// The shader-input reader keeps the mappings of its last four reads and
    /// looks a miss up once; 0: the last read's mapping, two lookups per miss
    /// (the earlier behavior, for A/B).
    #[inline]
    pub fn span_cache() -> bool {
        get(SPAN_CACHE) != 0
    }

    /// The shader-input reader's cheaper reads (`Reader::read_into`, `Reader::u32`): a
    /// span hit checked inline, and forwarding consulted only for reads inside the span
    /// its entries lie in, by a memo kept for one preparation (`forward::Memo`: the same
    /// answers as asking every time). On by default since 2026-12-11; 0: as before (for A/B).
    /// `DS_FAST_READ=2` also checks every memo answer against the full path (diagnostics).
    #[inline]
    pub fn fast_read() -> u64 {
        get(FAST_READ)
    }

    /// The submission thread holds the batches it took while the main queue
    /// still has two or more unfinished submissions of its own (the GPU
    /// cannot start them before those anyway), for at most this many
    /// microseconds, taking more as they come (up to `submit_coalesce`): they
    /// then go to Vulkan fused into one submission (`exec::submitter_thread`).
    /// Each submission costs the driver a kernel call that locks and fences
    /// every memory object of the device (RADV: ~80 us with ~350 dma-buf
    /// imports), and one per batch saturated its submission thread at ~45 fps
    /// (2026-12-12, RX 9070 XT). 0: no hold (as before).
    #[inline]
    pub fn submit_hold() -> u64 {
        get(SUBMIT_HOLD)
    }

    /// Dispatches of the title's fill kernel over a whole range are buffer
    /// fills of guest memory in place (`verify::full_fill`), without the
    /// kernel and its VRAM shadow; 0: the kernel runs (for A/B).
    #[inline]
    pub fn fill_dma() -> bool {
        get(FILL_DMA) != 0
    }

    /// Per-command steps without needless work: the main command processor
    /// spins on a flag for its workers, and a compute pipeline already bound
    /// in the command buffer is not bound again; 0: as before (for A/B).
    #[inline]
    pub fn lean_cmd() -> bool {
        get(LEAN_CMD) != 0
    }

    /// Range unions keep ranges over 64 pages exactly beside their page
    /// filter (`ranges::Ranges`); 0: any such range switches the filter off
    /// (the earlier behavior, for A/B).
    #[inline]
    pub fn exact_big() -> bool {
        get(EXACT_BIG) != 0
    }

    /// A dispatch writing the same ranges as its executor's previous command
    /// skips the global write notes (image cache, write tracker, copy cache)
    /// while their generations are unchanged (`Exec::last_notes`); 0: every
    /// dispatch notes them (for A/B).
    #[inline]
    pub fn lean_notes() -> bool {
        get(LEAN_NOTES) != 0
    }

    /// The shared batch-start copies evict the oldest chunk no batch binds
    /// (not the oldest, often bound by every frame's batches), and a range
    /// another batch's unsubmitted prologue copies is copied privately
    /// instead of replacing that entry; 0: as before (for A/B).
    #[inline]
    pub fn pre_keep() -> bool {
        get(PRE_KEEP) != 0
    }

    /// The command processors' read checks skip reads in 64 KiB pages found
    /// clean (no pending or in-flight write, no stale home part) since the
    /// write generations last changed (`Exec::clean_pages`); 0: every read is
    /// checked (for A/B).
    #[inline]
    pub fn clean_pages() -> bool {
        get(CLEAN_PAGES) != 0
    }


    /// Texture re-uploads upload only the (mip, layer)s that the written
    /// ranges (mappings, file reads) or the CPU's writes since the last
    /// upload (write-watch marks, taken through the copy cache) overlap: the
    /// title streams texture arrays a layer at a time (1024x1024x64 BC7,
    /// 1024x1024x256), and every layer it mapped re-uploaded the whole array.
    /// Upload time -32% and the level load to the gate 18.2 -> 13.5 s (runs
    /// 20261013-073959 / -073718); DS_UPLOAD_CHECK=1 found no changed part
    /// left out (run -072814). 0: whole re-uploads (for A/B).
    #[inline]
    pub fn upload_parts() -> bool {
        get(UPLOAD_PARTS) != 0
    }

    /// Host priority of the GPU front end's threads (`prio`): 0 normal,
    /// 1 above normal (default since 2026-10-13: on 12 of the 5900X's 24
    /// logical CPUs 11.3-11.5 flips/s instead of 2.3, the same at 24; run
    /// 20261013-124535), 2 highest, 3 above normal for the graphics command
    /// processor only (the others at normal: busy front-end threads above
    /// the title's starve its jobs, and World 8-3 loads into a different
    /// state; FINDINGS.md 2026-10-14).
    #[inline]
    pub fn cp_priority() -> u64 {
        get(CP_PRIORITY)
    }

    /// Logical CPUs the GPU front end's threads may run on (`prio`; a
    /// decimal mask, 0 = all of the process's; default `prio::CPUS_AUTO`:
    /// one last-level-cache group when there are several, `prio::auto_cpus`).
    #[inline]
    pub fn cp_cpus() -> u64 {
        get(CP_CPUS)
    }

    /// Logical CPUs the title's threads may run on (`thread::apply_guest_cpus`;
    /// a decimal mask, 0 = all of the process's; AUTO, the default: the
    /// CPUs the front end leaves, `prio::auto_guest_cpus`).
    #[inline]
    pub fn guest_cpus() -> u64 {
        match get(GUEST_CPUS) {
            super::prio::CPUS_AUTO => super::prio::auto_guest_cpus(),
            m => m,
        }
    }

    /// A command with the same pipeline layout as the previous push and no
    /// pipeline bound since pushes only the descriptors that changed
    /// (`exec::bind_descriptors`).
    #[inline]
    pub fn push_partial() -> bool {
        get(PUSH_PARTIAL) != 0
    }

    /// The listed compute programs are translated per lane
    /// (`shaders::PER_LANE_PROGRAMS`, `Spec::per_lane`): 1 all, 2 those
    /// without subgroup-decided EXEC branches (`Spec::lane_votes`), 0 none;
    /// switching translates them anew.
    #[inline]
    pub fn per_lane() -> u64 {
        get(PER_LANE)
    }

    /// Batch-start copies of ranges no submitted batch writes run on the
    /// copy queue when there is one (`DS_COPY_QUEUE=0` at boot: none; 0
    /// here: all in the prologues on the main queue).
    #[inline]
    pub fn copy_queue() -> bool {
        get(COPY_QUEUE) != 0
    }

    /// Diagnosis (timing only, wrong results): stage preparations do not
    /// wait for GPU work writing what they read (they use memory as it is).
    #[inline]
    pub fn skip_read_waits() -> bool {
        get(SKIP_READ_WAITS) != 0
    }

    /// Chunks per recorder a parallel run is split into (`gpu::par`): the
    /// workers take them in order and submit each when its turn comes; 1:
    /// one each.
    #[inline]
    pub fn par_split() -> u64 {
        get(PAR_SPLIT)
    }

    /// The main command processor's chunk of a parallel run relative to a
    /// worker's, in 1/1000 (0: `par_balance` decides): half a worker's, as it
    /// records the cull run slower per command than they do (+1.0-1.4%,
    /// FINDINGS.md 2026-10-14).
    #[inline]
    pub fn par_weight() -> u64 {
        get(PAR_WEIGHT)
    }

    /// Diagnosis (timing only, wrong results): full barriers left out, by
    /// site: 1 after a render pass, 2 before an indirect dispatch, 4 around
    /// a CP memory write the GPU performs, 8 around a GPU timestamp store,
    /// 16 the title's synchronization (partial flushes, cache actions,
    /// end-of-pipe events) before the next command, 32 between dispatches
    /// and the draws after them, 64 a batch's opening barrier, 128 the
    /// prologue's barrier after earlier work, 256 the barrier before an
    /// end-of-pipe CP write (light end-of-pipe writes).
    #[inline]
    pub fn skip_barriers() -> u64 {
        get(SKIP_BARRIERS)
    }

    /// An indirect dispatch whose arguments the GPU reads waits behind a full
    /// barrier only when its batch wrote them since its last one (0: always).
    #[inline]
    pub fn exact_indirect() -> bool {
        get(EXACT_INDIRECT) != 0
    }

    /// A render pass ended right before a full barrier takes none of its own
    /// (0: one each).
    #[inline]
    pub fn merge_barriers() -> bool {
        get(MERGE_BARRIERS) != 0
    }

    /// A draw that samples an attachment of the current rendering instance
    /// ends it only when the instance writes that attachment (or the draw
    /// does, or stores to it); 0: whenever it samples one.
    #[inline]
    pub fn feedback_exact() -> bool {
        get(FEEDBACK_EXACT) != 0
    }

    /// The graphics command processor's time by packet class, waits apart
    /// (profile report line; costs two clock reads per packet).
    #[inline]
    pub fn cp_classes() -> bool {
        get(CP_CLASSES) != 0
    }

    /// Diagnosis: read-only data the shaders read on the GPU (4 KiB or less
    /// per binding) is compared, once its batch completed, with what guest
    /// memory held when the command was recorded (`exec::check_races`).
    #[inline]
    pub fn race_checks() -> bool {
        get(RACE_CHECKS) != 0
    }

    /// The largest range the race checks follow: `tune race_checks 1` 4 KiB
    /// (words kept), a larger value that many bytes (ranges over 4 KiB are
    /// compared by hash).
    #[inline]
    pub fn race_max() -> u64 {
        match get(RACE_CHECKS) {
            0 => 0,
            1 => 4096,
            v => v,
        }
    }

    /// Data-only loads read on the GPU (`Spec::gpu_loads`) of data no GPU work
    /// still writes are bound to a snapshot taken when the command is
    /// recorded (0: guest memory as the batch executes).
    #[inline]
    pub fn data_snapshots() -> bool {
        get(DATA_SNAPSHOTS) != 0
    }

    /// The per-view copy kernel's result forwarded to the graphics queue's
    /// later reads of its destination instead of waiting for the copy
    /// (`gpu::forward`).
    #[inline]
    pub fn forward_copies() -> bool {
        get(FORWARD_COPIES) != 0
    }

    /// Dispatches of the listed compute shaders (`exec::sync_cs`; by default
    /// two load-time kernels) are completed right after they are recorded
    /// (0: not; switchable while running).
    #[inline]
    pub fn sync_cs() -> bool {
        get(SYNC_CS) != 0
    }

    /// The fewest commands a run is split into parallel chunks at (chunks
    /// at least a third of it, at least 16 commands); 0: automatic
    /// (`par::min_run`).
    #[inline]
    pub fn par_min() -> u64 {
        get(PAR_MIN)
    }

    /// A GPU-side label write recorded while another queue blocks on that
    /// label submits its batch at the next packet (0: when another queue
    /// asks before the write is recorded, or after `label_latency`).
    #[inline]
    pub fn label_early() -> bool {
        get(LABEL_EARLY) != 0
    }

    /// `par_min` for the compute queues' runs.
    #[inline]
    pub fn par_min_compute() -> u64 {
        get(PAR_MIN_COMPUTE)
    }

    /// Stage preparations resolve each of their plan's distinct pointer
    /// chains once (`Plan::chain_ids`; 0: looked up by hash per use).
    #[inline]
    pub fn chain_memo() -> bool {
        get(CHAIN_MEMO) != 0
    }

    /// A command processor's polling wait (labels, REWIND) yields its
    /// time slice this many times after 200 spins before it sleeps 100 us
    /// between checks.
    #[inline]
    pub fn wait_yields() -> u64 {
        get(WAIT_YIELDS)
    }

    /// Short sleeps (polling waits, the title's usleep and nanosleep) on a
    /// waitable timer each thread keeps (`thread::short_sleep`; 0: std's
    /// sleep, which makes and closes a timer per call).
    #[inline]
    pub fn timer_sleep() -> bool {
        get(TIMER_SLEEP) != 0
    }

    /// The compute queue (its id, e.g. 0x50) whose command processor's time
    /// `cp_classes` also gives per packet opcode.
    #[inline]
    pub fn cp_classes_acb() -> u64 {
        get(CP_CLASSES_ACB)
    }

    /// An indirect dispatch whose arguments a resident shadow holds (an
    /// earlier dispatch of the batch wrote them in its working copy) reads
    /// them there instead of merging the shadow back first: 1 (default since
    /// 2026-10-27: +1.6% at the vista in an in-run A/B) on every executor, 2
    /// on the graphics queue's (its command processor and parallel workers)
    /// only, 0 off.
    #[inline]
    pub fn shadow_args() -> u64 {
        get(SHADOW_ARGS)
    }

    /// Diagnosis (timing only, wrong results): copies between guest memory
    /// and video memory left out, as if the data lived in video memory: 1
    /// the copies into new shadows (use only with 2: the merges would store
    /// garbage), 2 the merges of shadows back to guest memory (guest memory
    /// keeps older values), 4 the batch-start copies (read-only data), 8 the
    /// fill kernel's large zero fills stored in place (guest memory keeps
    /// older values; images they cover are still cleared), 16 / 32 / 64 the
    /// merges of windows of at least 1 MiB / 256 KiB to 1 MiB / under 256 KiB;
    /// windows under 256 KiB written back by a whole copy instead of the
    /// merge kernel (128; CPU-written words in them are lost) or merged into
    /// video memory instead of guest memory (256) or into host memory
    /// nothing reads (2048), into our own write-watched imported memory
    /// nothing reads at one place (4096) or at each window's guest address
    /// modulo 64 MiB (8192); merged into guest memory and then once more into
    /// guest memory (32768) or into the spread scratch (65536) (results
    /// correct: what the stores cost when later work reads the same data;
    /// the others leave GPU-written data in guest memory stale, which can
    /// change the title's GPU-driven work); 512 the title's timestamps stored into video
    /// memory; 1024 GPU-performed end-of-pipe label writes made twice.
    #[inline]
    pub fn skip_copies() -> u64 {
        get(SKIP_COPIES)
    }

    /// GPU-owned images whose memory the fill kernel zeroes (recognized
    /// when recorded, `verify::full_fill`) are cleared right after the fill
    /// in its batch (`Images::zero_filled`), instead of their next user
    /// waiting for the GPU and scanning their bytes.
    #[inline]
    pub fn zero_fill_clears() -> bool {
        get(ZERO_FILL_CLEARS) != 0
    }

    /// A GPU queue's FLIP packet is queued at once and shown after the GPU
    /// work before it (a deferred effect: `videoout::reserve_flip`,
    /// `commit_flip`) instead of the command processor waiting for that work
    /// (~0.7 ms per flip on the graphics command processor).
    #[inline]
    pub fn flip_async() -> bool {
        get(FLIP_ASYNC) != 0
    }

    /// A command processor blocked on a label wait prepares the stages of
    /// the commands after it meanwhile (`Cp::scan_through`,
    /// `ahead::prepare_here`; compute queue 0x50 waits ~40 ms per frame on
    /// graphics labels, then records ~800 commands the graphics command
    /// processor waits for), checked when used as any preparation made
    /// ahead (`ahead::take`): 0 none (since 2027-01-02), 1 the compute
    /// queues' command processors, 2 the graphics one too (it wakes later
    /// from its waits, ~0.3 ms). Measured by turns with 1 against 0: no
    /// difference in an open world, driving (two starts, within 0.4 ms of 73)
    /// or standing (0.0 of 56); 83 % of the stages were let go unused there as their
    /// run went to the parallel workers, which prepare their own. In a title
    /// that used 98 % of them they took 0.08 ms a frame and the scan 0.07.
    #[inline]
    pub fn wait_ahead_for(compute: bool) -> bool {
        match get(WAIT_AHEAD) {
            0 => false,
            1 => compute,
            _ => true,
        }
    }

    /// The batch-start copy cache takes write-watch marks without holding
    /// its lock during the query (`precache::take_unlocked`; 0: under the
    /// lock, as before 2026-10-15).
    #[inline]
    pub fn marks_unlocked() -> bool {
        get(MARKS_UNLOCKED) != 0
    }

    /// Bit 0: writing dispatches skip the image cache's lock when no page
    /// they write holds a GPU-owned image or fast-clear metadata
    /// (`images::may_note`); bit 1: the write logs' lookups share their lock
    /// (`exec::RangeLog`, a reader-writer lock; else taken exclusively).
    #[inline]
    pub fn note_filter() -> bool {
        get(LOCK_RELIEF) & 1 != 0
    }

    #[inline]
    pub fn shared_log_reads() -> bool {
        get(LOCK_RELIEF) & 2 != 0
    }

    /// Stage preparations take their vectors from a per-thread pool that
    /// finished preparations refill (`shaders::pool`; 0: allocate each, 1: all but the lists of
    /// image tables).
    #[inline]
    pub fn prep_pool() -> u64 {
        get(PREP_POOL)
    }


    /// Write-mark takes query first without resetting (one page at most):
    /// a range found clean needs no resetting query (a query that resets
    /// nothing costs 0.4-0.8 us, the game's takes average 3.8 us; resets
    /// interrupt the process's other threads with TLB shootdowns). Live A/B
    /// 2026-10-15 night: +1.5% flips/s, -1% CPU per command; default 1.
    #[inline]
    pub fn ww_probe() -> bool {
        get(WW_PROBE) != 0
    }

    /// The graphics command processor keeps its batch open at the end of a
    /// title command buffer when another follows at once (more buffers in
    /// the submission, or the next submission queued): ~22 of its ~75
    /// batches per frame end there, each a batch begin (~60 us with slot
    /// waits) and a costlier first command (~100 us) more. Live A/B
    /// 2026-10-15 late night: +3.8% flips/s (1.023-1.050); default 1.
    /// 2 (default): the compute queues too (+1.4% flips/s, -1.3% CPU per
    /// command against 1 in a live A/B).
    #[inline]
    pub fn cmdbuf_merge() -> u64 {
        get(CMDBUF_MERGE)
    }

    /// Spins (`pause`) of a parallel run's waits (a worker for its chunk's
    /// turn, the main command processor for a chunk) before they block on
    /// the run's condition variable (512 since 2026-10-16, 4,096 before:
    /// -5% CPU per command with the front end on one CCD).
    #[inline]
    pub fn par_spins() -> u64 {
        get(PAR_SPINS)
    }

    /// Batch slots of the graphics queue's command processor (2..=12, default 12; `slots` for
    /// the others): its batches wait for a slot when the GPU is behind. 8
    /// against 4: level until 2026-11-12 (TRIED.md); 8 since then, once the
    /// SGPR rings moved to video memory (Castlewall Front x1.008, the swamp
    /// x1.017, FINDINGS.md 2026-11-12 midday). 12 on macOS (Metal, under Rosetta): the graphics
    /// CP spent ~28% of its time waiting for a slot while the GPU idled ~20% for want of
    /// work recorded behind those labels; Outpost Passage 20.6-20.8 -> 21.8-22.2 fps. 12 on
    /// Linux too since 2026-12-13: Astro Bot's intro cinematic 49.7-51.7 -> 53.9-54.4 fps
    /// (the graphics CP waited ~7 ms a frame for a slot), Demon's Souls uncapped 86.8 -> 88.5.
    /// Metal accepts up to 24 through DS_GPU_SLOTS_GFX for measuring queue depth.
    #[inline]
    pub fn slots_gfx() -> u64 {
        get(SLOTS_GFX)
    }

    /// Diagnostics: the graphics queue's command processor ends its batch
    /// after every N commands it records serially (0: off): the marginal
    /// cost of a batch boundary (`cp::SPLITS`; the thread CPU window line).
    #[inline]
    pub fn split_every() -> u64 {
        get(SPLIT_EVERY)
    }

    /// Diagnostics: the parallel-run planner also computes each chunk's
    /// start state a register at a time (`Cp::apply_state` for every packet)
    /// and logs where it differs from the one-copy register ranges
    /// (`put_regs`).
    #[inline]
    pub fn plan_check() -> bool {
        get(PLAN_CHECK) != 0
    }

    /// Every video-memory home made from now on is write-watched like the
    /// indirect-argument homes: once per synchronization epoch the pages the
    /// CPU wrote are compared word by word with what the home last took in,
    /// and the words guest code changed are copied in before its next GPU
    /// use (logged). Without it (0; the default until 2026-10-17) a home
    /// sees only the CPU-side writes we make (CP writes, file reads): guest
    /// code writing into its range is not seen and GPU work keeps reading
    /// the home's older copy (level loads writing the new area's meshes into
    /// a homed buffer: the load-time fault class, misplaced and stretched
    /// meshes; -1.8% at the gate).
    #[inline]
    pub fn homes_watch() -> bool {
        get(HOMES_WATCH) != 0
    }


    /// A GPU-owned image overwritten through a buffer is reloaded from guest
    /// memory after the GPU-written parts of video-memory homes over it are
    /// written back (0: as before, for A/B: the reload reads older bytes
    /// where the writers bound a home).
    #[inline]
    pub fn image_homes() -> bool {
        get(IMAGE_HOMES) != 0
    }

    /// Draws with neither color nor depth attachments whose shaders write
    /// memory (buffer or image stores) are recorded in a rendering instance
    /// without attachments, its area limited by the draw's scissors (0:
    /// skipped, as before 2026-10-16: one each per recording thread in every
    /// session, `draw with only memory writes`).
    #[inline]
    pub fn attachless_draws() -> bool {
        get(ATTACHLESS_DRAWS) != 0
    }

    /// Block-compressed textures that GPU work transcodes: the mip tail the
    /// title stores through a view of the tail block alone (a single-level
    /// view one swizzle block in size at the surface's base) is copied into
    /// the tail mips (0: only the view of the whole chain is copied, as
    /// before 2026-10-16: the tail mips kept whatever that view held).
    #[inline]
    pub fn block_tails() -> bool {
        get(BLOCK_TAILS) != 0
    }

    /// Storage images whose programs select the mip level they store to or
    /// load from (image_store_mip / image_load_mip: the title's mip-chain
    /// generators, several levels per dispatch) are bound one view per
    /// level (`rdna::translate::Spec::mip_views`; 0: one view of the T#'s
    /// base level that receives every level, as before 2026-10-16: the
    /// character creator's face, generated mips over the base level).
    /// Switching translates programs anew.
    #[inline]
    pub fn mip_views() -> bool {
        get(MIP_VIEWS) != 0
    }

    /// Worker threads that compile the pipelines of the commands after a
    /// first use while its command processor compiles its own
    /// (`gpu::compile`; 0: each when execution reaches it. Its timing made
    /// World 8-2's homes race spoil the load until `homes_watch` closed
    /// it). By default (`COMPILE_AHEAD_AUTO`, since 2026-10-17 morning) a
    /// third of the logical CPUs, 2 to 12 (8 on the 24 of the development
    /// machine): first sessions reached the courtyard after 71-73 s with 8
    /// and 70 s with 12 against 77-81 s with 4 (FINDINGS.md 2026-10-17).
    #[inline]
    pub fn compile_ahead() -> u64 {
        match get(COMPILE_AHEAD) {
            COMPILE_AHEAD_AUTO => {
                static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
                *N.get_or_init(|| (crate::gpu::prio::logical_cpus().unwrap_or(6) as u64 / COMPILE_SHARE as u64).clamp(2, 12))
            }
            n => n,
        }
    }

    /// The logical CPUs for each worker of `compile_ahead`'s and `async_gfx_workers`' defaults. On
    /// macOS two: there are fewer of them than on the machines a third was measured on, none is the
    /// second thread of a core, and the compiler takes as many at once as it is given (24 large
    /// shaders in 61 s on 4 threads, 34 on 8, 30 on 12; M4 Max, 2026-12-28).
    const COMPILE_SHARE: usize = if cfg!(target_os = "macos") { 2 } else { 3 };

    /// `compile_ahead`'s default: workers by the logical CPUs.
    pub const COMPILE_AHEAD_AUTO: u64 = 99;

    /// A batch holding GPU-side label writes is submitted once it has
    /// recorded this long, us (CPU threads of the title may poll them;
    /// another queue that waits for one asks at once).
    #[inline]
    pub fn label_latency() -> std::time::Duration {
        std::time::Duration::from_micros(get(LABEL_LATENCY))
    }

    /// The words a draw's texture picks were made from are compared a run of them at a time
    /// (`Reader::picks_unchanged`); 0: each looked up by itself (for A/B).
    #[inline]
    pub fn picks_span() -> bool {
        get(PICKS_SPAN) != 0
    }

    /// Stages with tables of textures or null ones bind them from their thread's memos like
    /// other images (`exec::table_hits`); 0: under the image cache's lock (for A/B).
    #[inline]
    pub fn table_views() -> bool {
        get(TABLE_VIEWS) != 0
    }

    /// Pipelines made ahead from learned specs (`gpu::precompile`): 1 learns
    /// each compute program's specs at its first translations and each
    /// graphics pipeline's stages and state, with the programs' code (and
    /// compares the guess from a compute object, statistics); 2 (default
    /// since 2026-10-17) also makes the learned pipelines on
    /// `precompile_workers` threads at the lowest priority, from the start
    /// of a session or when the title creates the programs' objects; 3 a
    /// compute object's guess too; 0 off.
    #[inline]
    pub fn precompile() -> u64 {
        get(PRECOMPILE)
    }

    /// Threads that make pipelines from shader objects (`precompile` 2; at
    /// the lowest priority). 0: as many as `compile_ahead`'s workers.
    #[inline]
    pub fn precompile_workers() -> u64 {
        match get(PRECOMPILE_WORKERS) {
            0 => compile_ahead(),
            n => n,
        }
    }

    /// Depth attachments over memory that GPU work wrote through a color
    /// view (the half-resolution depth the title's compute shader builds
    /// and its particles test against) get that view's data copied in
    /// before their draws (`exec::sync_depth_views`; 0: they keep their own
    /// contents, as before 2026-10-18: particles showed through walls).
    #[inline]
    pub fn depth_views() -> bool {
        get(DEPTH_VIEWS) != 0
    }

    /// Diagnosis only (stale copies): a shared batch-start copy found clean
    /// by a write-mark take is used without another take for this many
    /// flips (0: checked once per synchronization epoch, as it must be).
    /// Bounds what the copy cache's checks cost the frame.
    #[inline]
    pub fn pre_trust() -> u64 {
        get(PRE_TRUST)
    }

    /// An indexed indirect draw whose arguments the CPU read, following one
    /// like it with no other packet between them (the culled clusters' draws:
    /// ~3,700 of the gate frame's ~5,600 indirect draws come in such runs),
    /// is recorded as one more draw on the state the previous draw left
    /// (pipeline, descriptors, dynamic state, index buffer, rendering
    /// instance), without preparing or binding its stages again
    /// (`Exec::draw_repeat_cpu`, with `cpu_args_base`).
    #[inline]
    pub fn draw_repeat() -> bool {
        get(DRAW_REPEAT) != 0
    }

    /// Indexed indirect draws whose arguments the CPU reads hand the start
    /// instance to the vertex stage as Vulkan's
    /// first instance, the stage taking that user-data word from
    /// `gl_BaseInstance` (`DrawArgs::base_inst`), instead of in its register
    /// (which changes the stage's SGPR data per draw). Draws like the one
    /// before can then be repeated (`draw_repeat`) without GPU-read
    /// arguments; stages that need the word on the CPU keep the register.
    #[inline]
    pub fn cpu_args_base() -> bool {
        get(CPU_ARGS_BASE) != 0
    }

    /// Stages read their SGPR data at an offset they take from a push
    /// constant (`Spec::sgpr_pc`): the data binding covers the batch's whole
    /// ring and stays the same from command to command, so a command whose
    /// resources equal the one before pushes no descriptors. Read when
    /// stages are specialized: set it at boot (`DS_SGPR_PC`; switched later,
    /// every stage is translated and its pipelines made again). Off: on
    /// the RTX 4090 driver it pushed 17% fewer descriptors per push yet
    /// cost 1.8% more CPU per command (FINDINGS.md 2026-10-19).
    #[inline]
    pub fn sgpr_pc() -> bool {
        get(SGPR_PC) != 0
    }

    /// A zero fill (the fill kernel over a whole range) of 256 KiB or more
    /// whose range is all the memory of GPU-written images it clears
    /// (`Images::fill_covered`) clears only the images: their guest memory
    /// is not kept current, and the store across PCIe cost the GPU ~0.7 ms
    /// per gate frame (an 18 MB layered render target each frame).
    #[inline]
    pub fn fill_skip() -> bool {
        get(FILL_SKIP) != 0
    }

    /// Images are evicted when video memory runs short (`images::maybe_evict`):
    /// once this process uses more than `vram_high` percent of the device-local
    /// heap's budget (VK_EXT_memory_budget), the least recently used images
    /// go until it is under `vram_low` percent. 0: images are kept for the
    /// whole session (the earlier behavior: six level loads filled a 24 GB
    /// GPU, 2026-10-19).
    #[inline]
    pub fn image_evict() -> bool {
        get(IMAGE_EVICT) != 0
    }

    #[inline]
    pub fn vram_high() -> u64 {
        get(VRAM_HIGH).clamp(10, 100)
    }

    #[inline]
    pub fn vram_low() -> u64 {
        get(VRAM_LOW).clamp(5, 100)
    }

    /// Measurement only: draws (bit 0) and dispatches (bit 1) are not
    /// recorded while the command processors still execute their packets,
    /// labels and writes: the title's own frame without our GPU work. Wrong
    /// pictures and GPU-written
    /// data the title reads stay stale.
    #[inline]
    pub fn skip_cmds() -> u64 {
        get(SKIP_CMDS)
    }

    /// Measurement only (unsafe): the graphics CP skips its waits for labels
    /// compute queue 0x50 wrote last (`Cp::wait`; 1); queue 0x50 skips its
    /// waits for labels other queues' GPU work wrote last (2).
    #[inline]
    pub fn xwait_skip() -> bool {
        get(XWAIT_SKIP) == 1
    }

    /// `xwait_skip` 2 (see there).
    #[inline]
    pub fn xwait_skip_acb() -> bool {
        get(XWAIT_SKIP) == 2
    }

    /// Consecutive direct dispatches of a program run as one dispatch
    /// (`Spec::batched`; programs seen in runs, `shaders::mark_batchable`).
    /// Needs bufferDeviceAddress (batched translations address their
    /// buffers).
    #[inline]
    pub fn batch_cs() -> bool {
        get(BATCH_CS) != 0 && super::hal::caps().device_addresses
    }

    /// The title's job workers without work (`jobidle`, macOS alone): microseconds a
    /// worker finds nothing to run before it sleeps between looks (one such
    /// worker, the watcher, keeps looking); 0: the title's own polling.
    /// Default 50: at the gate +7.8% flips/s, -8.5% CPU per command, the
    /// process ~6 logical CPUs instead of ~17; on 8 logical CPUs ~20 flips/s
    /// instead of ~6 and no audio underruns (FINDINGS.md 2026-10-21).
    #[inline]
    pub fn job_idle() -> u64 {
        get(JOB_IDLE)
    }

    /// Microseconds a thread of the title that searches for work without ever sleeping rests
    /// each time it is caught at it, in any title (`searchers`; 0: off). On since 2027-01-01.
    /// Demon's Souls' 13 job workers have no other rest: with 0 they search all the time. 500 and
    /// less rest too short.
    #[cfg(any(target_os = "linux", windows))]
    #[inline]
    pub fn search_rest() -> u64 {
        get(SEARCH_REST)
    }

    /// Bytes of the place the searching threads stand in (`searchers::SIZE`; 0: its own size).
    #[cfg(any(target_os = "linux", windows))]
    #[inline]
    pub fn search_place() -> u64 {
        get(SEARCH_PLACE)
    }

    /// Microseconds a thread waits that only asks with waits of zero, over and over.
    #[inline]
    pub fn spin_wait() -> u64 {
        get(SPIN_WAIT)
    }

    /// Whether the absolute ends of the title's waits count from its own time of day.
    #[inline]
    pub fn abs_wait_clock() -> bool {
        get(ABS_WAIT_CLOCK) != 0
    }

    /// The stock of system memory (`sysstock`) is asked for apart from the driver's common lock,
    /// so nobody waits for its thread: it fills up at once, whatever the kernel has, and the first
    /// filling goes by the memory that is free. 0: as until 2027-01-01.
    pub fn stock_apart() -> bool {
        get(STOCK_APART) != 0
    }

    /// A GPU-written volume whose memory a buffer write covers takes its contents from there at its
    /// next use, as a flat image does (`Images::note_overwrites_marked`). 0: only fills known as
    /// such reach a volume, as until 2027-01-02; any other write over it is lost. 1: loaded in the
    /// command stream where the card can detile it, 2: always by the CPU after a drain. Live.
    #[inline]
    pub fn volume_reloads() -> bool {
        get(VOLUME_RELOADS) != 0
    }

    /// (See `volume_reloads`.)
    #[inline]
    pub fn volume_reloads_by_cpu() -> bool {
        get(VOLUME_RELOADS) == 2
    }

    /// Two more builds of the fill kernels are buffer fills too: the pattern fill with its count
    /// and mask in the other order, the fill storing an inline 0 or -1 (`verify::pattern_fill`,
    /// `verify::full_fill`). 0: they stay dispatches, as until 2027-01-01. Live.
    #[inline]
    pub fn fill_kin() -> bool {
        get(FILL_KIN) != 0
    }

    /// Microseconds such a worker sleeps before each further look
    /// (`job_idle`).
    #[inline]
    pub fn job_sleep() -> u64 {
        get(JOB_SLEEP)
    }

    /// Microseconds one such worker at a time looks without sleeps (the
    /// watch rotates; 0: no watcher; `job_idle`).
    #[inline]
    pub fn job_watch() -> u64 {
        get(JOB_WATCH)
    }

    /// How translations declare their SGPR data (`Spec::sgpr_ubo`): 0 a
    /// storage buffer, 1 a uniform buffer where the binding is the command's
    /// own range (else a read-only storage buffer), 2 a read-only storage
    /// buffer, 3 as 1 and batched compute translations through a uniform
    /// window of the ring (1 where uniform buffers cannot span 64 KiB).
    /// Takes effect for translations made after a change.
    #[inline]
    pub fn sgpr_ubo() -> u8 {
        let v = get(SGPR_UBO).min(3) as u8;
        if v == 3 && super::hal::caps().max_uniform_range < 4 * rdna::translate::SGPR_WINDOW_DWORDS as u64 {
            1
        } else {
            v
        }
    }

    /// The process opts out of Windows' power throttling (execution speed
    /// and the timer-resolution rule for hidden or occluded windows) and
    /// raises the timer resolution to 1 ms (`thread::apply_power_optout`,
    /// applied at start and when `tune power_optout` changes).
    #[inline]
    pub fn power_optout() -> bool {
        get(POWER_OPTOUT) != 0
    }

    /// Flips only at the emulated vblanks (59.94 Hz: a frame that misses one
    /// waits up to 16.7 ms more). 0: a ready flip is shown at the vblank
    /// thread's next 1 ms tick once the title's flip rate allows it (as many
    /// vblank periods since the last flip as the rate asks), while the
    /// title still sees its vblanks at 59.94 Hz (`hle::libs::videoout`).
    #[inline]
    pub fn flip_grid() -> bool {
        get(FLIP_GRID) != 0
    }

    /// The presenter keeps the frame's aspect and halves a frame more than
    /// twice the window's size before its last blit (`gpu::vk::present`). 0:
    /// one blit stretched over the whole window (comparison).
    #[inline]
    pub fn present_fit() -> bool {
        get(PRESENT_FIT) != 0
    }

    /// A frame-rate cap in frames per second (0: none): flips are shown at
    /// least 1/cap apart, on the vblank grid a whole number of vblanks
    /// (`hle::libs::videoout`; 30 -> every 2nd vblank at 59.94 Hz, 20 -> 3rd).
    /// The title's game time follows real time, so its speed is kept.
    #[inline]
    pub fn frame_cap() -> u64 {
        let cap = get(FRAME_CAP);
        #[cfg(unix)]
        {
            // Relay safety ceiling survives self-play changing the live frame_cap.
            static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
            let limit = *LIMIT.get_or_init(|| std::env::var("DS_RELAY_FPS_LIMIT").ok().and_then(|s| s.parse().ok()).unwrap_or(0));
            if limit > 0 { return if cap == 0 { limit } else { cap.min(limit) }; }
        }
        cap
    }

    /// The texture scrubber's sleep between passes in write-watch mode
    /// (`tex_scrub` 2), ms: each pass takes the marks of the next 64
    /// uploaded textures (diagnosis of its queries' cost to the others).
    #[inline]
    pub fn scrub_ms() -> u64 {
        get(SCRUB_MS).clamp(1, 60_000)
    }

    /// Diagnosis (timing only, wrong results; for replay A/Bs of what a
    /// step costs): bit 0 skips draws' and dispatches' texture syncs, bit 1
    /// draws' image-hazard checks (fast clears, overwrites, block copies,
    /// depth views are not resolved).
    #[inline]
    pub fn skip_steps() -> u64 {
        get(SKIP_STEPS)
    }

    /// Draws whose pixel shader exports the stencil test value (the device
    /// has no stencil export): 0 use the register's test value as the
    /// reference, 1 use 0 (diagnosis: what the marking those draws write
    /// changes on screen).
    #[inline]
    pub fn stencil_export() -> u64 {
        get(STENCIL_EXPORT)
    }

    /// Smallest written-buffer shadow whose working copy is shared after its
    /// merge (`shadow_share`), bytes (the copy cache's own floor is
    /// `pre_share_min`).
    #[inline]
    pub fn shadow_share_min() -> u64 {
        get(SHADOW_SHARE_MIN)
    }

    /// The graphics command processor records past its parallel runs
    /// before collecting their chunks (`Cp::past_start`): its batches after
    /// a run held until a stop (at the latest its submission's end), then
    /// submitted after the chunks' or dropped and recorded again (default;
    /// +0.8% at the gate, FINDINGS.md 2026-10-23); 0 off.
    #[inline]
    pub fn past_runs() -> bool {
        get(PAST_RUNS) != 0
    }

    /// Diagnosis: what it recorded past a run is always dropped (the path
    /// that records it again, tested).
    #[inline]
    pub fn past_drop() -> bool {
        get(PAST_DROP) != 0
    }

    /// Recording past a parallel run goes on into the title's next
    /// submission when it is already queued, as past a label wait, instead
    /// of stopping at the end of the run's submission (2026-11-11: 73% of
    /// the stops past runs at the walk's Castlewall Front, the CP then
    /// waiting ~179 us for the chunks with the GPU mostly idle; in-run A/B
    /// x1.0046, five of five cycles ahead, FINDINGS.md 2026-11-11); 0 off.
    #[inline]
    pub fn past_subs() -> bool {
        get(PAST_SUBS) != 0
    }

    /// Workers each compute queue's command processor records its runs'
    /// chunks with under front end 2 (`cp::compute_workers`; live: a pool
    /// grows to it at the next run), 0 none; 1000 (the default since
    /// 2026-11-11): as many as the graphics queue's (`par::workers`: half
    /// the logical CPUs, 2 to 8; until then a fixed 4). On 24 logical CPUs
    /// 8 against 4: Castlewall Front x1.038, where queue 0x50 records the
    /// title's GPU particles in one long run a frame on the critical path,
    /// the vista x1.031; 12 level (FINDINGS.md).
    #[inline]
    pub fn par_compute() -> u64 {
        get(PAR_COMPUTE)
    }

    /// Batch fusion (`exec::submit_specs`, with `submit_coalesce` above 1):
    /// consecutive plain batches the submission thread drains together are
    /// played into the first one's command buffer (each prologue before its
    /// commands) and handed to Vulkan as one submission signalling the last
    /// one's sequence: no submission boundary between them on the GPU (~22
    /// us of idle a batch start at Castlewall Front, FINDINGS.md 2026-11-11).
    /// 2: the same, but with the main queue idle a group's first batch is
    /// submitted alone at once (the GPU does not wait for the others'
    /// replay). Live; default 2 since 2026-11-11 (fusion: Castlewall Front
    /// x1.027, the swamp x1.010 in-run; mode 2 against 1 x1.004 at
    /// Castlewall Front; the 1-1 walk x1.015-1.019 against none in
    /// alternating boots; FINDINGS.md).
    #[inline]
    pub fn submit_fuse() -> bool {
        get(SUBMIT_FUSE) != 0
    }

    /// `submit_fuse`'s mode (0, 1, 2).
    #[inline]
    pub fn submit_fuse_mode() -> u64 {
        get(SUBMIT_FUSE)
    }

    /// The armer behind the graphics CP and queue 0x50 (`fe2::behind_thread`)
    /// arms pages quiet for front end 2's quiet time shifted left by this
    /// (default 2: four times as long). Live.
    pub fn behind_quiet() -> u64 {
        get(BEHIND_QUIET).min(8)
    }

    /// The armer's time a round (2 ms apart) in us (default 300). Live.
    pub fn behind_us() -> u64 {
        get(BEHIND_US)
    }

    /// Graphics pipelines missing at a draw compiled in the background
    /// (`exec::draw` `async_gfx`): 1 a draw that may be left out meanwhile is
    /// (no memory writes, no depth or stencil clear, every target it writes
    /// drawn into in 3 of the 4 frames before); 0 (default since 2026-12-25; macOS keeps 1, and
    /// its app doesn't list the setting)
    /// every draw waits for its pipeline, and the first wait scans the draws
    /// after it so their missing pipelines are made in parallel meanwhile
    /// (`gfx_ahead`). Leaving out costs picture: #42, NBA 2K27's menu scene
    /// lost a player's jersey, shorts and shoes for two flips at a camera cut
    /// (11 and 15 draws left out; 0 left out and whole with 0). Live.
    #[inline]
    pub fn async_gfx() -> u64 {
        get(ASYNC_GFX)
    }

    /// Threads that compile `async_gfx`'s pipelines (normal priority); 0: a
    /// third of the logical CPUs, at least 2 (a sixth before 2026-11-18: a
    /// new player's first 1-1 walk at 8 against 4 left 9,326 draws out
    /// against 25,678, a pipeline made 252 ms after its queueing against
    /// 755 (at most 2.1 against 4.2 s), its frames x0.976 while it compiled).
    pub fn async_gfx_workers() -> usize {
        match get(ASYNC_GFX_WORKERS) {
            0 => (crate::gpu::prio::logical_cpus().unwrap_or(8) / COMPILE_SHARE).max(2),
            n => (n as usize).min(16),
        }
    }

    /// Parallel runs inside a stretch recorded past a label wait (`Cp::past_wait_start`): the
    /// graphics command processor plans them there as elsewhere (runs of `held_min` commands or
    /// more), its workers record the chunks held (submitted when the stretch commits, in program
    /// order: `Cp::held_collect`; a run still being collected when it settles goes on unheld,
    /// each chunk checked as the stretch was: `Cp::unheld_collect`), and the stretch's parts
    /// share front end 2's uploads from its first held run (`Exec::fe2_share`). Since
    /// 2026-11-13 (TowerL Top x1.006-1.009, the CP -0.5-0.65 ms a flip; Castlewall Front level;
    /// FINDINGS.md). 0: a stretch is recorded by the command processor alone (as before).
    #[inline]
    pub fn held_runs() -> bool {
        get(HELD_RUNS) != 0
    }

    /// Fast clears of a layered depth surface whose HTILE is laid out a layer after another clear
    /// the layers its metadata writes reach (`images::meta_layer_bytes`); 0: the whole image, as
    /// before 2026-11-19 (a fill of the shadow atlas's layer 0 cleared all 80 layers).
    #[inline]
    pub fn layer_clears() -> bool {
        get(LAYER_CLEARS) != 0
    }

    /// The checks of threads that arm as they take (all but the graphics CP's and queue
    /// 0x50's) arm runs of at most this many pages themselves and leave longer ones to the
    /// armer behind them (`fe2::behind_thread`); 0: every run themselves. 1024 the default since
    /// 2026-11-21 (the walk x1.065, arrivals' p99 -13%; its extra arrival flashes were the
    /// view-mask walks', gone with `maskwait sub`: FINDINGS.md 2026-11-21 afternoon). Live.
    #[inline]
    pub fn arm_inline_max() -> u64 {
        get(ARM_INLINE_MAX)
    }

    /// A stretch past a label wait whose check at its label (`Exec::past_current_for`) finds
    /// pages written since its own checks uploads them in a batch of their own, submitted before
    /// the stretch's (its copies run after the label, from guest memory as it is then:
    /// `Exec::past_repair`), instead of being dropped and recorded again. Since 2026-11-13 (held
    /// runs' chunks check earlier: their stale drops and the backoff they caused, ~200 waits a
    /// window not gone past at TowerL Top, went). 0: dropped (as before).
    #[inline]
    pub fn past_repair() -> bool {
        get(PAST_REPAIR) != 0
    }

    /// The fewest commands a run planned inside a stretch past a label wait is held at (`tune
    /// held_runs`): shorter ones are recorded by the command processor as before (Castlewall
    /// Front's ~96-command runs cost it a wait per chunk for no time saved).
    #[inline]
    pub fn held_min() -> usize {
        get(HELD_MIN) as usize
    }

    /// Graphics pipelines the store holds made at their first draw, up to this many ms of a
    /// frame's first uses (`exec::draw`; the rest are left out while a worker makes them, as
    /// `async_gfx` does with every pipeline); 0: every one left out.
    pub fn async_gfx_inline() -> u64 {
        get(ASYNC_GFX_INLINE)
    }

    /// Zero fills' stores into guest memory left out where guest memory holds zeros already
    /// (`gpu::zk`; with the ordered compute queue on, its batches store their fills whole and
    /// only the main queue's zero stores set bits: `Exec::fill_in_place_parts`).
    pub fn zk() -> bool {
        get(ZK) != 0
    }

    /// Ordered async compute: a compute batch's prologue (its uploads into the mirror) on the
    /// compute family's queue right before it instead of on the main queue (`Exec::begin_batch`;
    /// live at batch boundaries): no main-queue wait for an earlier compute batch whose writes
    /// its uploads would undo; its uploads count for other batches once it completed, and the
    /// main queue's later batches that write into its pages wait for it (`exec::XC_UPLOADS`).
    /// The default since 2026-11-16: Doran x1.034 at 240 Hz, TowerL Top x1.010 at 59.94 Hz, the
    /// swamp x1.005, every cycle (FINDINGS.md 2026-11-16).
    pub fn xq_pre_c() -> bool {
        get(XQ_PRE_C) != 0
    }

    /// The lean lane (ROUTE60.md "2026-11-16 midday"): stage preparations through compiled
    /// plans (`shaders::lean`), with the full path for what they leave; `DS_LEAN_CHECK=1`
    /// prepares both ways and compares. Live (each preparation reads it). The default since
    /// 2026-11-16 evening (exact by the compare mode; preparations 17.5% cheaper); `DS_LEAN=0`
    /// is the diagnosis fallback.
    #[inline]
    pub fn lean() -> bool {
        get(LEAN) != 0
    }

    /// The lean lane's run-time parts (2026-11-16 night; the preparations are `lean`): front end
    /// 2's page memo (`exec::PageMemo`: a range on pages the executor's batch placed under the
    /// same epoch, wanted state and mappings is placed without front end 2's check), its lean
    /// check of small read-only ranges (`Exec::fe2_place_quick`) and the lean shader-read sync
    /// (`Exec::sync_quick`). `DS_LANE=0` the fallback; `DS_PAGE_MEMO_CHECK=1` places every memo
    /// and lean-check answer again in full and compares.
    pub fn lane() -> bool {
        get(LANE) != 0
    }

    /// Runs of a batched program as data (2026-11-17; ROUTE60.md's first section): a later
    /// command of an open batched run whose resources are the run's but for read-only buffers
    /// binds those alone and takes the rest of its SGPR data from the run's first command
    /// (`Exec::join_try`). 1: on; 2: the check (the full path records every command, and the
    /// block the join would have written is compared with its own); 3: the form without the
    /// full preparation checked against the one after it; 4: only the form after it; 5: the
    /// lean binding of a joined command's buffers (`Exec::join_bind_lean`) checked against
    /// `bind_stage`'s general arm, whose result is used; 6: the general arm alone; 0: off.
    pub fn join() -> u64 {
        get(JOIN)
    }

    /// The copy kernel's tiny read-only inputs (its pattern and its control block, at most
    /// `exec::TINY_SNAP_BYTES`: CPU-written, as its forwarding takes them) are bound from a
    /// snapshot of guest memory taken when the dispatch is recorded, not from front end 2's
    /// mirror (a stale pattern there gave whole batches of draw records garbage counts:
    /// FINDINGS.md 2026-11-17 afternoon). 0: from the mirror like every other buffer.
    pub fn copy_snap() -> bool {
        get(COPY_SNAP) != 0
    }

    /// Whether a run without a window presents a small image a flip to a swapchain that is
    /// never shown (`vk::present::headless_present`): the driver's power management then
    /// runs the GPU as it does for a run with a window. 0: nothing is presented.
    pub fn headless_present() -> bool {
        get(HEADLESS_PRESENT) != 0
    }

    /// The game's step per frame (`gamestep`): 1 the port sets it from the frames shown (the
    /// time between the flips, smoothed over `pace_smooth` frames: the same game speed at
    /// every frame rate, the step exact while every frame is shown as long as the last); 0
    /// the title's own (1/59.94 s at least and in halves of it: fast above 60 frames a
    /// second).
    pub fn pace_step() -> bool {
        get(PACE_STEP) != 0
    }

    /// Over how many frames the game's step is the mean of the times between flips (1 to 32;
    /// 1: each frame steps by the time the frame before it was shown).
    pub fn pace_smooth() -> u64 {
        get(PACE_SMOOTH).clamp(1, 32)
    }

    /// The physics' fixed step while the port sets the game's step: 0 the title's (1/59.94
    /// s), 1 the frame limit's time a frame (one physics step a frame while the limit is
    /// held; uncapped: the game's step, at most 1/30 s), 2 the game's step every frame (at
    /// most 1/30 s).
    pub fn pace_phys() -> u64 {
        get(PACE_PHYS)
    }

    /// Whether the window's display is taken as a variable-refresh one (G-Sync, FreeSync):
    /// 2 as the driver or the display clock says (`vrr`), 1 always, 0 never.
    pub fn vrr() -> u64 {
        get(VRR)
    }

    /// On the display's grid, the title's vblank ticks this many microseconds before the
    /// display's vblank it is due at (a flip presented then can be shown at that vblank, a
    /// refresh sooner, where presents go straight to the screen; PACING.md "Open" 3); 0 (the
    /// default): 300 us after it.
    pub fn tick_lead() -> u64 {
        get(TICK_LEAD)
    }

    /// Whether translations get `rdna::translate::Spec::hw_bounds` (scalar
    /// loads of buffers only they read without a check of each dword): where
    /// robustBufferAccess2 and null descriptors are enabled (since 2026-11-12
    /// night; FINDINGS.md).
    #[inline]
    pub fn hw_bounds_on() -> bool {
        super::hal::caps().robust_null
    }

    /// The title's convolution reverb computed (`hle::libs::acm_conv`,
    /// default); 0: its jobs left undone (no reverb, the stand-in before
    /// 2026-10-23).
    #[inline]
    pub fn acm_reverb() -> bool {
        get(ACM_REVERB) != 0
    }

    /// The graphics CP's label waits of 1 ms or more still to be logged in
    /// detail (`tune trace_waits <n>`: the next n, wherever they happen;
    /// `DS_TRACE_WAITS=<queue>` logs a queue's first 200 from the start).
    pub fn take_trace_waits() -> bool {
        get(TRACE_WAITS) > 0 && count_down("trace_waits")
    }

    /// The graphics CP's planning of parallel runs without its costliest
    /// steps (2026-10-23, a vista's profile): indirect-argument ranges
    /// merged as they come instead of sorted, run costs pruned once a frame,
    /// the instance-offset slot's last answer reused; 0: as before (A/B).
    #[inline]
    pub fn plan_fast() -> bool {
        get(PLAN_FAST) != 0
    }

    /// Programs compiled in the background at their first use, their
    /// dispatches left out until then, instead of the command processor
    /// stopping for the compile (`exec::compile_in_background`): 2 the
    /// engine programs of per-frame effects named in `DS_ASYNC_ENGINE`
    /// (the particles' lighting atlas passes), 1 also the title's particle
    /// programs (`particles::in_background`), 0 none. Particle programs
    /// left out broke their effects' state in first sessions (an effect's
    /// other programs ran on it: shaders looping until the loop watchdog
    /// stopped them, 43,024 times in a walk of 1-2, and GPU work of 100-190
    /// ms a frame for minutes; FINDINGS.md 2026-10-24).
    #[inline]
    pub fn async_particles() -> u64 {
        get(ASYNC_PARTICLES)
    }

    /// A dispatch's new VRAM shadows get the guest data in the batch's
    /// prologue (before all its work) when nothing earlier in the batch
    /// writes their window, instead of by copies and two barriers before
    /// the dispatch: those barriers drained the GPU before every such
    /// dispatch, so the title's particle chain (~1,000 small dispatches a
    /// frame, each writing small buffers of its own) ran one dispatch at a
    /// time (`--dispatch-bench`: 256 dispatches overlap in 61 us, 6 ms with
    /// a barrier between). 0: as before.
    #[inline]
    pub fn shadow_pre() -> bool {
        get(SHADOW_PRE) != 0
    }

    /// The fewest bytes a read-only binding inside a range GPU work writes
    /// through large bindings needs to give that range a home (`home_reads`;
    /// default 1 MiB; 0: over `pre_max`). GPU-written buffers of 4-8 MiB that
    /// later batches bind read-only were written in place across PCIe and
    /// copied back for every reading batch (a vista: ~54 MB a frame).
    #[inline]
    pub fn home_read_min() -> u64 {
        match get(HOME_READ_MIN) {
            0 => pre_max() + 1,
            v => v,
        }
    }

    /// The largest written buffer binding given a VRAM shadow (`Exec`: a
    /// working and a pristine copy in the slot's shadow segment, merged back
    /// at its batch's end, its working copy then shared with later readers,
    /// `tune shadow_share`); larger ones are written in place across PCIe and
    /// copied back for every batch that reads them (`exec::SHADOW_MAX`, at
    /// most 12 MiB: both copies fit a segment of `SHADOW_BYTES`).
    #[inline]
    pub fn shadow_max() -> u64 {
        get(SHADOW_MAX).min(12 << 20)
    }

    /// Logical CPUs the compute queues' command processors run on (`prio`):
    /// 0 those of the front end (`cp_cpus`), 1 (default) the title's
    /// (`guest_cpus` AUTO: its last-level-cache group has cores to spare
    /// while the front end's runs the graphics command processor and its
    /// workers; +1.7% at 1-1's vista, FINDINGS.md 2026-10-26; nothing
    /// changes where there is one such group), else a decimal mask.
    #[inline]
    pub fn acb_cpus() -> u64 {
        get(ACB_CPUS)
    }

    /// Diagnostics, hosted runs (`hostcensus`): bit 1 arms shared copies
    /// clean for 30 flips read-only, bit 2 GPU-written windows of up to 4 MiB
    /// no-access once their batch completed; the host's faults on them are
    /// counted (observation only).
    #[inline]
    pub fn host_census() -> u64 {
        get(HOST_CENSUS)
    }

    /// Diagnostics (`placement`): sampled logical CPUs of the command
    /// processors and the title's job workers, by physical core.
    #[inline]
    pub fn placement() -> bool {
        get(PLACEMENT) != 0
    }

    /// Logical CPUs (a decimal mask) of queue 0x50's command processor
    /// alone; 0: as the other compute queues (`acb_cpus`).
    #[inline]
    pub fn acb50_cpus() -> u64 {
        get(ACB50_CPUS)
    }

    /// A write-watched home's check for CPU writes queries its pages with
    /// the homes' lock released (`homes::check_before_lock`; 0: under the
    /// lock, as before).
    #[inline]
    pub fn home_check_unlocked() -> bool {
        get(HOME_CHECK_UNLOCKED) != 0
    }

    /// A write-watched home's check for CPU writes covers the 2 MiB windows
    /// of the binding that needs it (`homes::CHECK_WIN`; 0: the whole home
    /// at once, as before).
    #[inline]
    pub fn home_check_win() -> bool {
        get(HOME_CHECK_WIN) != 0
    }

    /// GPU-resolved chains (RENDERER.md "GPU-resolved item passes"): 0 off,
    /// 1 the guest page table is kept and programs found eligible resolve
    /// their per-item chains in the shader (batched compute programs and draw
    /// pairs), 2 compute programs only (front end 2's stage F3: the draws'
    /// runs cost more than they save, FINDINGS.md 2026-10-28), 3 draw pairs
    /// only (since 2026-11-18: 1 hung the GPU twice under front end 2 with the
    /// item culls GPU-resolved, FINDINGS.md 2026-11-18).
    pub fn gpu_chains() -> u64 {
        get(GPU_CHAINS)
    }

    /// A forwarded copy's entry also accepts, as words memory holds before
    /// it runs, those of the earlier copies into the same destination it
    /// replaced (`forward::Entry::earlier`); 0: only the destination's words
    /// when it was recorded (a reader that met an earlier copy's word ended
    /// the entry as the title's rewrite).
    #[inline]
    pub fn forward_earlier() -> bool {
        get(FORWARD_EARLIER) != 0
    }

    /// The graphics CP forwards the per-view copies it records past a
    /// parallel run too, into a view of its own until the stretch commits
    /// (`forward::hold_begin`); 0: not forwarded there (readers after them
    /// waited for the GPU).
    #[inline]
    pub fn forward_held() -> bool {
        get(FORWARD_HELD) != 0
    }

    /// While most of a label's recent stretches past its waits were
    /// dropped (`Cp::past_wait_ok`; each outcome weighs a fourth), only every n-th
    /// wait on it is gone past (a probe); 0: every one.
    #[inline]
    pub fn past_backoff() -> u64 {
        get(PAST_BACKOFF)
    }

    /// Batches the submission thread takes at once when that many are queued
    /// (`exec::submit_specs`): fused into one submission with `submit_fuse`
    /// (the default 16 since 2026-11-11), else handed to Vulkan in one call
    /// (alone that measured x0.985-0.989, TRIED.md).
    #[inline]
    pub fn submit_coalesce() -> u64 {
        get(SUBMIT_COALESCE)
    }

    /// Front end 2: at its label a stretch past a label wait whose checks
    /// needed an older epoch than its label does (the label's writer
    /// synchronized after them) is checked again as of that epoch, and
    /// dropped and recorded again when a page it bound was written since
    /// (`Exec::past_current_for`; 0: kept unchecked, as before 2026-10-29,
    /// when 59% of the vista's stretches bound such pages).
    pub fn past_check() -> bool {
        get(PAST_CHECK) != 0
    }

    /// Front end 2: a stretch past a label wait uploads the pages of its
    /// small bindings written within their hot window as they are when it
    /// runs, whatever its checks found (`fe2::hot_pages`; 0: as checked).
    pub fn past_hot() -> bool {
        get(PAST_HOT) != 0
    }

    /// Flips a read that dropped a stretch past a label wait stops later
    /// stretches before it (doubled each time it drops one again, up to
    /// 32x); 0: for the rest of the session, as before 2026-10-29.
    pub fn past_conflict_hold() -> u64 {
        get(PAST_CONFLICT_HOLD)
    }

    /// The window (pages, whole 64-page words) a front end 2 take of at
    /// most 16 pages widens over the GPU-written pages around it
    /// (`fe2::widen`; 64: its word, as before 2026-10-29).
    pub fn fe2_wide_pages() -> u64 {
        get(FE2_WIDE_PAGES)
    }

    /// The shortest run the parallel planner splits whatever `par_min` and
    /// `par_min_compute` say (`par::floor`; 48 as before 2026-10-29).
    pub fn par_floor() -> u64 {
        get(PAR_FLOOR)
    }

    /// Timing only (a title thread that sees a label may read data older
    /// than it): front end 2 records no write-back before the CP writes the
    /// GPU performs; what the batch's work wrote reaches guest memory at its
    /// close (the upper bound of write-backs only where the CPU reads).
    pub fn fe2_cpw_close() -> bool {
        get(FE2_CPW_CLOSE) != 0
    }

    /// Front end 2 (default since 2026-10-29: +2.5% at the vista over four
    /// rounds, queue 0x50's GPU time -0.7 to -1.0 ms a frame; tour clean):
    /// no write-back before a CP
    /// write the GPU performs to a label one of our command processors waits
    /// on (`cp::cp_waited`: GPU-to-GPU synchronization; those threads read
    /// GPU-written data on the CPU only once the writer's batch is done, its
    /// close's write-back included); labels no CP waits on keep theirs (a
    /// title thread may poll them). Labels whose packet writes the L2 back keep
    /// theirs too (`Exec::label_for_cpu`): the title asks for that where its CPU
    /// reads the results, whoever else waits; so does a label behind an
    /// ACQUIRE_MEM that writes the L2 back. 2: those behind an ACQUIRE_MEM go
    /// without, 3: all do, as before 2027-01-01 (a title thread waiting on such
    /// a label can read older data). 0: no label goes without. 4: no write-back before any, but
    /// those of level 1 reach guest memory only behind the next one, with their results
    /// (`Exec::labels_behind`); our queues pass them at once as ever. Live.
    pub fn fe2_cpw_waited() -> u64 {
        get(FE2_CPW_WAITED)
    }

    /// Diagnosis: ns of spin at each draw and dispatch of the executors
    /// `ballast_at` names (`exec::ballast`; live).
    #[inline]
    pub fn ballast_ns() -> u64 {
        get(BALLAST_NS)
    }

    /// Diagnosis: the executor kinds `ballast_ns` spins in (bit 0 the
    /// graphics CP, 1 its workers, 2 queue 0x50, 3 its workers, 4 the other
    /// compute queues; the graphics CP's parts of its stream alone: 5 past
    /// a label wait, 6 past a parallel run, 7 its own chunk of a run, 8 the
    /// rest; live).
    #[inline]
    pub fn ballast_at() -> u64 {
        get(BALLAST_AT)
    }

    /// Ordered async compute (RENDERER.md "Ordered async compute"; the
    /// default from 2026-11-01 to 2026-11-14 and from 2026-11-16 to 11-18): 2, the compute
    /// queues' batches on a queue of a compute-only family (set up when the value is 2 or more
    /// at boot: `vk::async_compute_boot`; live at batch boundaries; x1.013-1.046 in-run,
    /// FINDINGS.md 2026-11-16); 0 (the default again since 2026-11-18: with 2 a boot without
    /// prepared shaders lost the device, a compute batch writing at address 0; FINDINGS.md
    /// 2026-11-18 night), every batch on the main queue; 1, one
    /// queue with a census of the waits
    /// the main queue's batches would need, by reason, counted and marked in
    /// the timeline (`after #seq (xq ...)`, `tools/schedmodel.py`).
    #[inline]
    pub fn async_compute() -> u64 {
        get(ASYNC_COMPUTE)
    }

    /// Image eviction (`images::maybe_evict`) counts other processes'
    /// dedicated video memory (`hostload`, sampled once a second): it starts
    /// once ours passes the heap's size less theirs and this many MiB, and
    /// goes to a GiB under that (or the budget's `vram_high` / `vram_low`
    /// shares, if lower); 0: the budget alone, as before 2026-11-02.
    #[inline]
    pub fn vram_others() -> u64 {
        get(VRAM_OTHERS)
    }

    /// Front end 2's mirror words no placement covered in this many flips
    /// are unbound and their memory reused (`resident::unback_cold`, every
    /// 5 s on the completion thread); 0: never. Live.
    #[inline]
    pub fn mirror_cold() -> u64 {
        get(MIRROR_COLD)
    }

    /// Buffer-delta draws (`exec::draw`, RENDERER.md): a draw right after a
    /// full draw of the same programs, images and samplers with the same
    /// context state takes over its texture sync, targets, pipeline, image
    /// hazards, rendering instance and dynamic state, and its bound images
    /// and samplers; 0: off; 2: the full path runs and the results are
    /// compared (differences counted and logged; a diagnosis). Live.
    #[inline]
    pub fn buffer_delta() -> u64 {
        get(BUFFER_DELTA)
    }

    /// LOD statistics of compute programs in rotation (as `lod_late` does
    /// for pixel programs whose depth tests stay after the shader): N >= 2,
    /// a dispatch binding a counted texture measures in one of N
    /// (`lodstats::rotate`, prepared again with them), the others are
    /// prepared without them and carry their textures' recent measurements;
    /// 0 or 1: every such dispatch measures (before 2026-11-05). Batched
    /// dispatches keep them. Default 8 (in-run A/B at the vista: +1.1%
    /// frames, FINDINGS.md 2026-11-05 night). Read when a compute stage is
    /// prepared.
    #[inline]
    pub fn lod_cs() -> u64 {
        get(LOD_CS)
    }

    /// Exact ballast in the translations (diagnosis: what a form costs live,
    /// its result unchanged): bit 0, every store's write marks done twice
    /// (`rdna::translate::Spec::mark_twice`); bit 1, two dependent loads
    /// before each stage's user SGPRs (`Spec::dep_loads`: descriptors fetched
    /// by the shaders at their start); bit 2, each store's page-touch test
    /// twice (`Spec::touch_twice`); bit 3, each store's partitioned reduction
    /// and map OR twice (`Spec::part_twice`). Read when a stage is prepared;
    /// an in-run A/B needs warm pipelines for both values.
    #[inline]
    pub fn tr_ballast() -> u64 {
        get(TR_BALLAST)
    }

    /// Stage preparations memoized by packet during replay iterations
    /// (diagnosis: the ceiling of preparation off the recording threads;
    /// exact there, where the frame's words repeat): 1 the graphics command
    /// processor's, 2 every recording thread's.
    #[inline]
    pub fn prep_memo() -> u64 {
        get(PREP_MEMO)
    }

    /// A dry run of a take per title submission (diagnosis,
    /// docs/FRONTEND3.md phase 1): a helper thread queries every run of the
    /// mirror's valid pages not armed after each title submission
    /// (coalesced), without resetting (`fe2::fe3_scan_dry`).
    #[inline]
    pub fn fe3_scan() -> u64 {
        get(FE3_SCAN)
    }

    /// The uncapped frame rate (the PC tab's Frame Rate Limit, Uncapped): the vblank thread
    /// ticks at `videoout::UNCAPPED_HZ` instead of 59.94 Hz, so the title, which flips at
    /// every vblank, shows each frame as soon as it is done (the display's refresh still
    /// paces presentation: the presenter's FIFO swapchain). `DS_VBLANK_HZ`, when set, stays
    /// the rate. Live (scripts switch it in-run).
    #[inline]
    pub fn uncapped() -> bool {
        get(UNCAPPED) != 0
    }

    /// GPU-performed CP writes (WRITE_DATA) without the full barrier after
    /// them (front end 2): a later command, fill, CP write or timestamp store
    /// of the batch whose ranges overlap one records the barrier first; and
    /// without the one before them unless the title's synchronization is
    /// pending or the batch wrote the range since its last barrier (the
    /// console's CP does not wait for earlier work at a WRITE_DATA either).
    /// 0: a full barrier on both sides (as before 2026-11-09). Live.
    #[inline]
    pub fn cpw_lazy() -> bool {
        get(CPW_LAZY) != 0
    }

    /// Diagnosis (live, exact: only GPU time and order added): after a
    /// write-back's barriers, one workgroup of a ballast kernel running
    /// this many steps of a dependent chain into a buffer of its own,
    /// between full barriers (0 off; `fe2::record_scatter`). Prices GPU
    /// time at write-backs' places in frames (FINDINGS.md 2026-10-31
    /// evening, 2026-11-09).
    pub fn wb_probe() -> u64 {
        get(WB_PROBE)
    }

    /// Where `wb_probe` adds its work: 0 after every write-back, 1 only at
    /// closes of the graphics command processor's and its workers' batches,
    /// 2 only before their GPU-performed CP writes, 3 only at the workers'
    /// chunk batches' closes (`Exec::fe2_scatter_at`).
    pub fn wb_probe_site() -> u64 {
        get(WB_PROBE_SITE)
    }

    /// Unbounded stage bindings (base pointers whose loads the translation
    /// cannot bound, placed up to 256 MiB) are bounded by the page
    /// allocator's record holding their base (`engine::record_extent`):
    /// front end 2 checks and places that. It assumes a shader reads only
    /// inside the engine allocation its pointer lies in; 0 places the 256
    /// MiB as before 2026-11-09 night. Live.
    #[inline]
    pub fn unb_bound() -> bool {
        get(UNB_BOUND) != 0
    }

    /// The GPU arena's coherence passes as a census (`gpu::kco`): a helper
    /// takes the arena's CPU-written scope after each title submission and
    /// records the age of the pages it finds written (nothing consumes them).
    pub fn kco() -> bool {
        get(KCO) != 0
    }

    /// The recording path rebuilt (R2, ROUTE60.md 2026-11-10 afternoon):
    /// per-thread program and plan records, leaner preparation, binding and
    /// synchronization, each producing what the earlier path produces. The
    /// default since 2026-11-10 evening (the 1-1 walk x1.06-1.09 in boots,
    /// the vista level; 0: the earlier path, for A/Bs).
    #[inline(always)]
    pub fn r2() -> bool {
        get(R2) != 0
    }

    /// Bumped by every switch change after boot (`set`, `set_default`):
    /// per-thread records of switch-derived state hold while it is unchanged.
    static GEN: AtomicU64 = AtomicU64::new(0);

    #[inline(always)]
    pub fn generation() -> u64 {
        GEN.load(Ordering::Acquire)
    }


    /// Pixel programs that write no memory run their depth and stencil
    /// tests before the shader where the draw's state lets them (no kill,
    /// coverage or depth export, or no depth and stencil writes:
    /// `rdna::translate::Spec::early_ok`), as the hardware does; 0: only
    /// where the title asks (DEPTH_BEFORE_SHADER), as before 2026-10-30,
    /// so the LOD statistics' atomics had every rasterized fragment shaded.
    /// Read when a pixel program is prepared.
    pub fn early_auto() -> bool {
        get(EARLY_AUTO) != 0
    }

    /// Timing only at 0 (GPU writes then never reach guest memory: the
    /// upper bound, in replays, of what the stores' write marks cost the
    /// translations, with the write-backs they feed): translations leave
    /// front end 2's write marks out. Read when a stage is prepared.
    pub fn write_marks() -> bool {
        get(WRITE_MARKS) != 0
    }

    /// The mirror's backing granule in pages of 64 KiB (a power of two; 0,
    /// the default: 16 with a device-local heap of 16 GiB or more, else 1):
    /// a binding's first use backs the aligned granule around it, in one
    /// bind with whatever other threads claimed meanwhile
    /// (`resident::back_in`).
    pub fn fe2_back_granule() -> u64 {
        get(FE2_BACK_GRANULE)
    }

    /// LOD statistics of pixel programs whose depth tests stay after the
    /// shader (a kill, coverage or export with depth or stencil writes):
    /// their atomics are side effects, so the driver shades every fragment
    /// of such draws before testing depth, hidden ones too. N >= 2 (default
    /// 8 since 2026-11-02): in rotation, one such draw in N (`lodstats`),
    /// the others prepared without them (tested early and written late, as
    /// for any program without side effects) carrying their textures'
    /// recent measurements (the same banks and finest-mip mix as every draw
    /// measuring, FINDINGS.md 2026-10-30); 1: every draw binding a counted
    /// texture measures (with `lod_skip` 0 every draw): with the camera
    /// inside 1-1's ivy one batch of alpha-tested draws then took ~30 ms
    /// instead of ~3 (frames of 67-88 ms; FINDINGS.md 2026-11-02); 0
    /// (diagnosis): none measures, so the title's texture streaming lacks
    /// those textures' statistics.
    pub fn lod_late() -> u64 {
        get(LOD_LATE)
    }

    /// With `lod_late` 1: draws binding no texture whose T# enables
    /// counting are prepared without LOD statistics (their atomics never
    /// ran: the same reports, without the side effects; ~96% of such draws
    /// at 1-3, -2.1% of a replayed frame's GPU time, FINDINGS.md
    /// 2026-10-30 midday); 0: every draw keeps them (the reference).
    pub fn lod_skip() -> bool {
        get(LOD_SKIP) != 0
    }

    /// Front end 2 stage F4's first step: uploads of 2D and array textures
    /// of at least N MiB detiled on the GPU (`images::Images::upload_gpu`):
    /// the tiled bytes copied from the guest-memory import windows into
    /// video memory, a kernel (`rdna::kernels::detile`) writing them as
    /// packed rows, then copied into the image, submitted without waiting
    /// (`images::Held`): the transfer on the copy queue when there is one
    /// (the main queue's part waits on its timeline), so it runs beside the
    /// frames' work. No CPU detiling, staging or transfer waits; parts are
    /// hashed as on the CPU path. Smaller textures stay on the CPU: the
    /// title maps each texture apart, and importing them all (4,098 live
    /// imports against 605 at Castlewall) slowed every span lookup. Default
    /// 8 since 2026-10-30 (Castlewall's arrival and the 1-1 walks, FINDINGS.md
    /// 2026-10-30 evening); 0: all detiled on the CPU.
    pub fn gpu_detile() -> u64 {
        get(GPU_DETILE)
    }

    /// Timing only at 0 (GPU writes then never reach guest memory; replays
    /// only, as `write_marks 0`): translations mark their stores' dwords
    /// but leave out the touched-page list (`Spec::marks_untouched`), so
    /// write-backs find nothing to write: with `write_marks 0` it split
    /// what the marks cost (diagnosis, 2026-10-31). Read when a stage is
    /// prepared.
    pub fn mark_touch() -> bool {
        get(MARK_TOUCH) != 0
    }

    /// Texture uploads detiled on the CPU that waited for their transfer on
    /// the main queue are recorded into one command buffer they share,
    /// submitted ahead of the next batch (`images::flush_uploads`) and not
    /// waited for (`images`; their staging freed once it completes). Read
    /// at each upload. Default 1 since 2026-10-31 (the 1-1 walk's arrivals
    /// 24% less hitch time, level loads' hitches lower, content drawn
    /// sooner; FINDINGS.md); 0 waits for each transfer as before.
    pub fn upload_batch() -> bool {
        get(UPLOAD_BATCH) != 0
    }

    /// Batches recorded into lists that the submission thread replays into
    /// their command buffers just before submitting them (`vk::defer`): 1
    /// the graphics command processor's, 2 the compute ones', 4 the graphics
    /// queue's parallel workers', 8 the compute queues' workers'. Read at
    /// each batch's begin. Default 5 since 2026-10-31 (1: the graphics CP's
    /// CPU -5.6% at the vista, its critical path -3.8%; 4: the workers' CPU
    /// -6.6%, +1% at the vista, Castlewall +2%; 2 lost 1.2% in replays:
    /// FINDINGS.md).
    pub fn record_defer() -> u64 {
        get(RECORD_DEFER)
    }

    /// A large zero fill under front end 2 stores into guest memory only
    /// where no GPU-written uncompressed image lies (`images::
    /// gpu_written_spans`; the mirror is filled over all of it): the bytes
    /// `fill_skip` already leaves out when such images cover a fill whole,
    /// left out of the render-target pools' clears too (an 18 MiB one a
    /// vista frame, in front of a label). Live; default 1 since 2026-10-31
    /// (the vista +3%, GPU busy -1.8 ms a frame; tour clean: FINDINGS.md).
    pub fn fill_partial() -> bool {
        get(FILL_PARTIAL) != 0
    }


    /// A switch's value by name; None if unknown.
    pub fn value(name: &str) -> Option<u64> {
        ALL.iter().position(|t| t.name == name).map(get)
    }

    /// Sets a switch by name; false if unknown.
    pub fn set(name: &str, v: u64) -> bool {
        match ALL.iter().find(|t| t.name == name) {
            Some(t) => {
                t.value.store(v, Ordering::Relaxed);
                GEN.fetch_add(1, Ordering::AcqRel);
                true
            }
            None => false,
        }
    }

    /// Sets switch `name` to `v` unless its environment variable is set (a
    /// mode's own defaults, which A/Bs can still override). False: no such
    /// switch.
    pub fn set_default(name: &str, v: u64) -> bool {
        match ALL.iter().find(|t| t.name == name) {
            Some(t) => {
                if std::env::var_os(t.env).is_none() {
                    t.value.store(v, Ordering::Relaxed);
                    GEN.fetch_add(1, Ordering::AcqRel);
                }
                true
            }
            None => false,
        }
    }
}

pub mod ahead;
pub mod compbench;
#[cfg(gpu_vulkan)]
pub mod dispbench;
#[cfg(gpu_vulkan)]
mod piece_race;
pub mod rundispatch;
mod rundraw;
pub mod compile;
pub mod pacing;
pub mod pagetable;
pub mod fixedva;
pub mod defer;
pub mod present;
#[cfg(gpu_metal)]
mod present_metal;
pub(crate) mod dmempool;
pub(crate) mod markers;
pub mod gpures;
pub mod holes;
pub mod ctimes;
pub mod refusals;
pub mod drawcensus;
#[cfg(target_os = "linux")]
pub mod native_gfx;
pub mod itemcensus;
pub mod particles;
pub mod forward;
mod rewinds;
pub mod hscensus;
pub mod par;
mod parstale;
pub mod prio;
pub mod precache;
pub mod snapkeep;
pub mod fe2;
#[cfg(gpu_vulkan)]
pub mod block;
pub mod mirror_probe;
pub mod zk;
pub mod kco;
pub mod fe2census;
pub mod before_play;
pub mod precompile;
pub mod pipeuse;
pub mod lockstat;
pub mod backend;
pub mod exec;

/// Whether a GPU import may cover guest [base, base+len) (`exec`).
pub(crate) fn imports_may_cover(base: u64, len: u64) -> bool {
    exec::imports_may_cover(base, len)
}

/// `imports_may_cover` for imports made through alias slot `slot` (`exec`).
pub(crate) fn imports_may_cover_in(base: u64, len: u64, slot: u8) -> bool {
    exec::imports_may_cover_in(base, len, slot)
}
#[cfg_attr(gpu_metal, path = "off/pcache.rs")]
pub mod pcache;
#[cfg_attr(gpu_metal, path = "off/reconv.rs")]
pub mod reconv;
pub mod trcache;
pub mod writehist;
pub mod treecheck;
pub mod aside;
pub mod pool;
pub mod lodstats;
pub mod tablelearn;
pub mod tableviews;
#[cfg_attr(gpu_metal, path = "off/pstats.rs")]
pub mod pstats;
pub mod ranges;
pub mod homes;
pub mod resident;
#[cfg(gpu_vulkan)]
pub mod slab;
#[cfg(gpu_vulkan)]
mod sysstock;
mod pagesums;
mod segreserve;
mod stagesupply;
mod copysupply;
mod workbufs;
pub mod timeline;
pub mod titlestamps;
pub mod replay;
mod replay_guest;
pub mod retire;
pub mod threadcpu;

pub use prism_util::fx;

mod non_guest;
pub mod images;
pub mod png;
pub mod track;
pub mod shaders;
mod still;
pub mod swizzle_tables;
pub mod tiling;
#[cfg_attr(gpu_metal, path = "hal/metal/upscale.rs")]
pub mod upscale;
#[cfg_attr(gpu_metal, path = "hal/metal/upmerge.rs")]
pub mod upmerge;
#[cfg(gpu_metal)]
#[path = "hal/metal/tsr.rs"]
pub mod tsr;
#[cfg_attr(gpu_metal, path = "hal/metal/upcomp.rs")]
pub mod upcomp;
pub mod passmap;
#[cfg_attr(gpu_metal, path = "hal/metal/uiscale.rs")]
pub mod uiscale;
pub mod verify;
#[cfg(all(unix, gpu_vulkan))]
pub mod scatter_check;
pub mod hal;
#[cfg(gpu_vulkan)]
pub mod vk;
#[cfg(gpu_vulkan)]
pub mod rtimages;
#[cfg(gpu_vulkan)]
pub mod residenttables;
/// The game window and its input (SDL on Unix, Win32 on Windows).
#[cfg_attr(unix, path = "../platform/unix/window.rs")]
#[cfg_attr(windows, path = "vk/window.rs")]
pub mod window;
pub mod xwait;
pub mod census;

use parking_lot::{Condvar, Mutex};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Flips presented so far (VideoOut).
pub static FRAMES: AtomicU64 = AtomicU64::new(0);
/// Command buffer submissions received (DCB/ACB).
pub static SUBMITS: AtomicU64 = AtomicU64::new(0);
/// Debug: dump GPU-visible images at the next flip (control `dump`).
pub static DUMP_REQUEST: AtomicBool = AtomicBool::new(false);
static SHUTDOWN: AtomicBool = AtomicBool::new(false);

pub fn shutting_down() -> bool {
    SHUTDOWN.load(Ordering::Relaxed)
}

/// Stops command-processor waits (process shutdown).
pub fn shutdown() {
    SHUTDOWN.store(true, Ordering::SeqCst);
    if labelhold::on() {
        crate::info!("label hold at exit: {}", labelhold::summary());
    }
    // (The Metal pipeline store's last pipelines, written now rather than lost.)
    #[cfg(gpu_metal)]
    hal::metal::store::flush_if_open();
}

/// Queue id of the graphics (DCB) queue; compute queues use their Agc ids.
pub const GFX: u32 = u32::MAX;

/// Submitted command buffers; with `DS_CHECK_SUBMIT=1` also their content
/// hashes and the submission time (see `worker`).
struct Submission {
    bufs: Vec<(u64, u32)>,
    hashes: Vec<u64>,
    /// Copies of the buffers at submission (DS_CHECK_SUBMIT).
    copies: Vec<Vec<u32>>,
    at: std::time::Instant,
    /// Work other than command buffers (frame replay).
    ctl: Option<Ctl>,
    /// The queue's submission count when it was queued (its number).
    index: u64,
}

/// Work for a queue's command processor besides command buffers (frame
/// replay, `gpu::replay`).
#[derive(Clone, Copy, Debug)]
pub(crate) enum Ctl {
    /// Completes the GPU work recorded so far and its deferred effects.
    Finish,
    /// Keeps the command processor's register state in slot 0 or 1.
    Save(usize),
    /// Restores the register state kept in that slot.
    Restore(usize),
}

/// Queues work for a queue's command processor outside the title's
/// submission path (no throttling, no replay hold).
pub(crate) fn enqueue(queue_id: u32, bufs: Vec<(u64, u32)>, ctl: Option<Ctl>) {
    let q = queue(queue_id);
    let mut g = q.pending.lock();
    let index = q.submitted.fetch_add(1, Ordering::SeqCst) + 1;
    g.push_back(Submission { bufs, hashes: Vec::new(), copies: Vec::new(), at: std::time::Instant::now(), ctl, index });
    drop(g);
    q.cv.notify_one();
}

/// Waits until the graphics command processor has run every title submission queued so far
/// (`cullread`'s diagnosis): None when it had, else whether it got there within `max` (false
/// also when it polls a label meanwhile: the label may come from the waiting thread's work).
/// The graphics queue's title submissions not yet run by its command processor (diagnosis).
pub(crate) fn gfx_backlog() -> u64 {
    let qs = QUEUES.lock();
    qs.iter().find(|q| q.id == GFX).map_or(0, |q| q.submitted.load(Ordering::SeqCst).saturating_sub(q.done.load(Ordering::SeqCst)))
}

pub(crate) fn wait_gfx_caught_up(max: std::time::Duration) -> Option<bool> {
    let q = {
        let qs = QUEUES.lock();
        *qs.iter().find(|q| q.id == GFX)?
    };
    let target = q.submitted.load(Ordering::SeqCst);
    if q.done.load(Ordering::SeqCst) >= target {
        return None;
    }
    let t0 = std::time::Instant::now();
    let mut g = q.pending.lock();
    while q.done.load(Ordering::SeqCst) < target {
        if q.cp_waiting.load(Ordering::SeqCst) || shutting_down() {
            return Some(false);
        }
        let left = max.saturating_sub(t0.elapsed());
        if left.is_zero() {
            return Some(false);
        }
        q.done_cv.wait_for(&mut g, left.min(std::time::Duration::from_millis(5)));
    }
    Some(true)
}

/// The queues created so far.
pub(crate) fn queue_ids() -> Vec<u32> {
    QUEUES.lock().iter().map(|q| q.id).collect()
}

/// Whether every queue has completed all the work queued to it.
pub(crate) fn queues_idle() -> bool {
    QUEUES.lock().iter().all(|q| q.done.load(Ordering::SeqCst) >= q.submitted.load(Ordering::SeqCst))
}

/// The compute queues' command processors: (queue id, host thread id).
pub(crate) fn compute_threads() -> Vec<(u32, u32)> {
    QUEUES.lock().iter().filter(|q| q.id != GFX).map(|q| (q.id, q.tid.load(Ordering::Relaxed))).filter(|x| x.1 != 0).collect()
}

/// The GPU front end's threads by kind ("gfx", "acb", "par", "prep",
/// "submit", "complete", "scrub") and host thread id.
pub(crate) fn cpu_threads() -> Vec<(&'static str, u32)> {
    let mut v: Vec<(&'static str, u32)> = QUEUES.lock().iter().map(|q| (if q.id == GFX { "gfx" } else { "acb" }, q.tid.load(Ordering::Relaxed))).filter(|x| x.1 != 0).collect();
    v.extend(PROFILE_THREADS.lock().iter().copied());
    v
}

/// Whether one of the command buffers (address, dwords) holds a flip (the
/// private FLIP packet) in its top level.
pub(crate) fn has_flip(bufs: &[(u64, u32)]) -> bool {
    use guest_gpu::opcodes::{pop, DS_MAGIC};
    bufs.iter().any(|&(addr, size)| {
        let mut i = 0u64;
        while i < size as u64 {
            let a = addr + 4 * i;
            if !cp::guest_readable(a, 12) {
                return false;
            }
            let h = unsafe { *(::platform::guestspace::host(a as u64) as *const u32) };
            if h >> 30 != 3 {
                i += 1;
                continue;
            }
            let n = ((h >> 16) & 0x3FFF) as u64 + 1;
            if (h >> 8) & 0xFF == 0x10 && n >= 2 && unsafe { *(::platform::guestspace::host(((a + 4)) as u64) as *const u32) } == DS_MAGIC && unsafe { *(::platform::guestspace::host(((a + 8)) as u64) as *const u32) } == pop::FLIP {
                return true;
            }
            i += n + 1;
        }
        false
    })
}

fn buffer_copy(addr: u64, size: u32) -> Vec<u32> {
    if !cp::guest_readable(addr, 4 * size as u64) {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(::platform::guestspace::host(addr as u64) as *const u32, size as usize) }.to_vec()
}

/// Diagnosis (`DS_SNAP_CHECK=<hex address>:<hex bytes>`): a sampled hash (every 16th dword) of a
/// CPU-written range at each graphics submission, compared when the graphics command processor
/// begins and ends recording it (`snap check: ...`): did the title rewrite what the submission
/// reads between submitting it and our recording?
fn snap_range() -> Option<(u64, u64)> {
    static R: std::sync::OnceLock<Option<(u64, u64)>> = std::sync::OnceLock::new();
    *R.get_or_init(|| {
        let v = std::env::var("DS_SNAP_CHECK").ok()?;
        let (a, n) = v.split_once(':')?;
        let p = |x: &str| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok();
        Some((p(a)?, p(n)?))
    })
}

fn snap_hash() -> u64 {
    let Some((a, n)) = snap_range() else { return 0 };
    if !cp::guest_readable(a, n) {
        return 0;
    }
    let mut h = fx::FxHasher::default();
    for k in (0..n / 4).step_by(16) {
        std::hash::Hasher::write_u32(&mut h, unsafe { std::ptr::read_volatile(::platform::guestspace::host(((a + 4 * k)) as u64) as *const u32) });
    }
    std::hash::Hasher::finish(&h)
}

/// The graphics submissions' hashes by number; [checked, changed before recording, changed
/// during recording].
static SNAP: Mutex<Option<std::collections::HashMap<u64, u64>>> = Mutex::new(None);
static SNAP_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn snap_line() -> String {
    if snap_range().is_none() {
        return String::new();
    }
    let v: Vec<u64> = SNAP_STATS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    format!("    snap check (`DS_SNAP_CHECK`): {} graphics submissions, the range changed before their recording in {}, during it in {}\n", v[0], v[1], v[2])
}

/// `DS_TRACE_SUBMIT=1`: logs submissions and their completion.
fn trace_submit() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_TRACE_SUBMIT").ok().as_deref() == Some("1"))
}

fn check_submit() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_CHECK_SUBMIT").ok().as_deref() == Some("1"))
}

fn buffer_hash(addr: u64, size: u32) -> u64 {
    if !cp::guest_readable(addr, 4 * size as u64) {
        return 0;
    }
    let w = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(addr as u64) as *const u32, size as usize) };
    w.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100_0000_01b3))
}

/// Submission backpressure (`DS_SUBMIT_THROTTLE=1`, diagnostic): a submit
/// first waits (up to `THROTTLE_MAX`) until the queue completed all earlier
/// submissions, GPU work included, to test whether a problem depends on how
/// far the command processor lags behind the submitting threads (it can lag
/// by much more than hardware, e.g. during pipeline compilation). Not while
/// the CP polls a label (it may be waiting for the submitting thread).
fn throttle() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_SUBMIT_THROTTLE").ok().as_deref() == Some("1"))
}
const THROTTLE_MAX: std::time::Duration = std::time::Duration::from_millis(250);
/// Submissions up to this many dwords wait for their completion (see `submit`).
const SMALL_SUBMIT: u64 = 512;

/// The packets of a command buffer copy, one token each (diagnostics).
fn pm4_summary(w: &[u32]) -> String {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < w.len() {
        let h = w[i];
        if h >> 30 != 3 {
            out.push(format!("{i}:t{}", h >> 30));
            i += 1;
            continue;
        }
        let n = ((h >> 16) & 0x3FFF) as usize + 1;
        let p = |k: usize| w.get(i + 1 + k).copied().unwrap_or(0);
        let a64 = |k: usize| p(k) as u64 | (p(k + 1) as u64) << 32;
        let s = match (h >> 8) & 0xFF {
            0x10 if p(0) == guest_gpu::opcodes::DS_MAGIC => format!("mk{}", p(1)),
            0x93 => format!("wait64[{:#x}]>={:#x}", a64(1), a64(3)),
            0x3C => format!("wait[{:#x}]={:#x}", a64(1), p(3)),
            0x37 => format!("wd[{:#x}]={:#x}", a64(1), p(3)),
            0x49 => format!("rel[{:#x}]={:#x}", a64(2), a64(4)),
            0x15 => format!("disp{}x{}x{}", p(0), p(1), p(2)),
            // (COMPUTE_PGM_LO: the program's address, bits 8..40.)
            0x76 if p(0) == 0x20c => format!("cs~{:#x}", (p(1) as u64) << 8),
            0x76 => format!("sh{:#x}+{}", p(0), n - 1),
            0x46 => format!("ev{:#x}", p(0) & 0x3F),
            0x58 => "acq".to_string(),
            o => format!("op{o:#x}/{n}"),
        };
        out.push(format!("{i}:{s}"));
        i += n + 1;
    }
    out.join(" ")
}

/// (dispatches, draws, other packets) of a command buffer's top level.
fn packet_mix(addr: u64, size: u32) -> (u32, u32, u32) {
    let (mut d, mut w, mut o) = (0, 0, 0);
    let mut i = 0u64;
    while i < size as u64 {
        let a = addr + 4 * i;
        if !cp::guest_readable(a, 4) {
            break;
        }
        let h = unsafe { *(::platform::guestspace::host(a as u64) as *const u32) };
        if h >> 30 != 3 {
            i += 1;
            continue;
        }
        let n = ((h >> 16) & 0x3FFF) as u64 + 1;
        match (h >> 8) & 0xFF {
            0x15 | 0x16 => d += 1,
            0x24 | 0x25 | 0x27 | 0x2C | 0x2D | 0x30 | 0x35 | 0x38 => w += 1,
            0x76 | 0x69 | 0x79 | 0x10 => {}
            _ => o += 1,
        }
        i += n + 1;
    }
    (d, w, o)
}

/// `DS_PM4_CENSUS=1` (diagnosis): how often the title submits command
/// buffers whose packets repeat byte for byte (a recorded submission could
/// then be replayed instead of recorded again). Per title submission, each
/// buffer's dwords are hashed with the buffers its INDIRECT_BUFFER packets
/// call (two levels) and compared with earlier submissions of a buffer at
/// the same address on the same queue (the last four kept); its draws and
/// dispatches are counted by what matched. The status report has the line;
/// `profile reset` starts the counts again.
fn pm4_census_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_PM4_CENSUS").ok().as_deref() == Some("1"))
}

/// (queue, buffer address) -> its last submissions: (flip, hash, dwords).
static PM4_SEEN: Mutex<Option<std::collections::HashMap<(u32, u64), std::collections::VecDeque<(u64, u64, u32)>>>> = Mutex::new(None);

/// [buffers, of them first seen at their address, the same as the last
/// submission there, the same as an earlier one of the last four (not the
/// last), different; then the same five classes' draws and dispatches;
/// then their dwords; the age in flips of the matched submission summed,
/// matches 0, 1, 2, 3+ flips old].
static PM4_STATS: [AtomicU64; 20] = [const { AtomicU64::new(0) }; 20];

/// A buffer's dwords hashed with the buffers its INDIRECT_BUFFER packets call
/// (`depth` levels), and its (dispatches, draws).
fn pm4_hash(addr: u64, size: u32, depth: u32, h: &mut u64, mix: &mut (u32, u32)) {
    if !cp::guest_readable(addr, 4 * size as u64) {
        *h ^= 0x9e37_79b9_7f4a_7c15;
        return;
    }
    let w = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(addr as u64) as *const u32, size as usize) };
    for &x in w {
        *h = (*h ^ x as u64).wrapping_mul(0x100_0000_01b3);
    }
    let mut i = 0usize;
    while i < w.len() {
        let hd = w[i];
        if hd >> 30 != 3 {
            i += 1;
            continue;
        }
        let n = ((hd >> 16) & 0x3FFF) as usize + 1;
        match (hd >> 8) & 0xFF {
            0x15 | 0x16 => mix.0 += 1,
            0x24 | 0x25 | 0x27 | 0x2C | 0x2D | 0x30 | 0x35 | 0x38 => mix.1 += 1,
            0x3F if depth > 0 && i + 3 < w.len() => {
                let target = (w[i + 1] & !3) as u64 | ((w[i + 2] as u64 & 0xFFFF) << 32);
                let dw = w[i + 3] & 0xF_FFFF;
                if target != 0 && dw != 0 {
                    pm4_hash(target, dw, depth - 1, h, mix);
                }
            }
            _ => {}
        }
        i += n + 1;
    }
}

/// (queue, address) -> the last submission's dwords there (`pm4_census`).
static PM4_LAST: Mutex<Option<std::collections::HashMap<(u32, u64), Vec<u32>>>> = Mutex::new(None);
/// [buffers compared (same size), dwords compared, dwords differing, buffers
/// of another size], then differing dwords by the opcode of their packet.
static PM4_DIFF: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static PM4_DIFF_OPS: Mutex<Option<std::collections::HashMap<u32, u64>>> = Mutex::new(None);

fn pm4_diff(queue_id: u32, addr: u64, size: u32) {
    if !cp::guest_readable(addr, 4 * size as u64) {
        return;
    }
    let w = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(addr as u64) as *const u32, size as usize) };
    let mut g = PM4_LAST.lock();
    let m = g.get_or_insert_with(std::collections::HashMap::new);
    if let Some(prev) = m.get(&(queue_id, addr)) {
        if prev.len() == w.len() {
            PM4_DIFF[0].fetch_add(1, Ordering::Relaxed);
            PM4_DIFF[1].fetch_add(w.len() as u64, Ordering::Relaxed);
            let mut ops = PM4_DIFF_OPS.lock();
            let o = ops.get_or_insert_with(std::collections::HashMap::new);
            let mut i = 0usize;
            let mut nd = 0u64;
            while i < w.len() {
                let hd = w[i];
                let n = if hd >> 30 == 3 { ((hd >> 16) & 0x3FFF) as usize + 2 } else { 1 };
                let op = if hd >> 30 == 3 { (hd >> 8) & 0xFF } else { 0x100 };
                let end = (i + n).min(w.len());
                let d = (i..end).filter(|&k| w[k] != prev[k]).count() as u64;
                if d != 0 {
                    *o.entry(op).or_default() += d;
                    nd += d;
                }
                i = end;
            }
            PM4_DIFF[2].fetch_add(nd, Ordering::Relaxed);
        } else {
            PM4_DIFF[3].fetch_add(1, Ordering::Relaxed);
        }
    }
    m.insert((queue_id, addr), w.to_vec());
    if m.len() > 4096 {
        m.clear();
    }
}

fn pm4_census(queue_id: u32, buffers: &[(u64, u32)]) {
    for &(addr, size) in buffers {
        pm4_diff(queue_id, addr, size);
    }
    let flip = FRAMES.load(Ordering::Relaxed);
    let mut g = PM4_SEEN.lock();
    let m = g.get_or_insert_with(std::collections::HashMap::new);
    for &(addr, size) in buffers {
        let mut h = 0xcbf2_9ce4_8422_2325u64 ^ size as u64;
        let mut mix = (0u32, 0u32);
        pm4_hash(addr, size, 2, &mut h, &mut mix);
        let cmds = (mix.0 + mix.1) as u64;
        let e = m.entry((queue_id, addr)).or_default();
        let class = if e.is_empty() {
            1
        } else if e.back().is_some_and(|l| l.1 == h && l.2 == size) {
            2
        } else if e.iter().any(|l| l.1 == h && l.2 == size) {
            3
        } else {
            4
        };
        if class == 2 || class == 3 {
            let age = e.iter().rev().find(|l| l.1 == h && l.2 == size).map_or(0, |l| flip.saturating_sub(l.0));
            PM4_STATS[15].fetch_add(age, Ordering::Relaxed);
            PM4_STATS[16 + (age.min(3) as usize)].fetch_add(1, Ordering::Relaxed);
        }
        PM4_STATS[0].fetch_add(1, Ordering::Relaxed);
        PM4_STATS[class].fetch_add(1, Ordering::Relaxed);
        PM4_STATS[5 + class - 1].fetch_add(cmds, Ordering::Relaxed);
        PM4_STATS[10 + class - 1].fetch_add(size as u64, Ordering::Relaxed);
        if e.len() >= 4 {
            e.pop_front();
        }
        e.push_back((flip, h, size));
    }
    if m.len() > 1 << 16 {
        m.clear();
    }
}

/// The census's status line ("" when off).
pub fn pm4_census_line() -> String {
    if !pm4_census_on() {
        return String::new();
    }
    let s: Vec<u64> = PM4_STATS.iter().map(|x| x.load(Ordering::Relaxed)).collect();
    let dd: Vec<u64> = PM4_DIFF.iter().map(|x| x.load(Ordering::Relaxed)).collect();
    let mut ops: Vec<(u32, u64)> = PM4_DIFF_OPS.lock().as_ref().map(|m| m.iter().map(|(&k, &v)| (k, v)).collect()).unwrap_or_default();
    ops.sort_by(|a, b| b.1.cmp(&a.1));
    let diff_line = format!(
        "    PM4 census, against the last submission at the same address: {} buffers of the same size ({} of another), {} of {} dwords differ ({:.2}%); by the packet holding them: {}\n",
        dd[0],
        dd[3],
        dd[2],
        dd[1],
        100.0 * dd[2] as f64 / dd[1].max(1) as f64,
        ops.iter().take(12).map(|&(op, n)| if op == 0x100 { format!("not a type-3 header {n}") } else { format!("{op:#x} {n}") }).collect::<Vec<_>>().join(", ")
    );
    let cmds: u64 = s[5..9].iter().sum::<u64>().max(1);
    let pct = |x: u64| 100.0 * x as f64 / cmds as f64;
    let matched = (s[2] + s[3]).max(1);
    format!(
        "    PM4 census: {} title command buffers (first at their address {}, as the last there {}, as an earlier one {}, new {}); their draws and dispatches {}: in repeated buffers {:.1}% (as the last {:.1}%, as an earlier one {:.1}%), first seen {:.1}%, new {:.1}%; dwords {} / {} / {} / {}; matched submissions {:.1} flips old on average (0: {}, 1: {}, 2: {}, 3+: {})\n",
        s[0],
        s[1],
        s[2],
        s[3],
        s[4],
        cmds,
        pct(s[6] + s[7]),
        pct(s[6]),
        pct(s[7]),
        pct(s[5]),
        pct(s[8]),
        s[10],
        s[11],
        s[12],
        s[13],
        s[15] as f64 / matched as f64,
        s[16],
        s[17],
        s[18],
        s[19]
    ) + &diff_line
}

fn pm4_census_reset() {
    for x in PM4_STATS.iter().chain(PM4_DIFF.iter()) {
        x.store(0, Ordering::Relaxed);
    }
    if let Some(m) = PM4_DIFF_OPS.lock().as_mut() {
        m.clear();
    }
}

/// Whether a submission returns only once its work completed (see `submit`).
fn waits_for_completion(bufs: &[(u64, u32)]) -> bool {
    static SYNC: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    let mode = *SYNC.get_or_init(|| match std::env::var("DS_SUBMIT_SYNC").ok().as_deref() {
        Some("1") => 2,
        Some("small") => 1,
        _ => 0,
    });
    mode == 2 || (mode == 1 && bufs.iter().map(|x| x.1 as u64).sum::<u64>() <= SMALL_SUBMIT)
}
static THROTTLE_WAITS: AtomicU64 = AtomicU64::new(0);
static THROTTLE_NS: AtomicU64 = AtomicU64::new(0);
static THROTTLE_TIMEOUTS: AtomicU64 = AtomicU64::new(0);

/// Submission backpressure statistics.
pub fn throttle_status() -> String {
    format!(
        "submit throttle: {} waits, {} ms total, {} timeouts",
        THROTTLE_WAITS.load(Ordering::Relaxed),
        THROTTLE_NS.load(Ordering::Relaxed) / 1_000_000,
        THROTTLE_TIMEOUTS.load(Ordering::Relaxed)
    )
}

struct Queue {
    id: u32,
    pending: Mutex<VecDeque<Submission>>,
    cv: Condvar,
    /// Submissions completed (diagnostics, backpressure).
    done: AtomicU64,
    /// Submissions queued so far.
    submitted: AtomicU64,
    /// Signalled when a submission completes.
    done_cv: Condvar,
    /// The command processor is polling a label.
    cp_waiting: std::sync::atomic::AtomicBool,
    /// Host thread id of the queue's command processor (stack samples).
    tid: std::sync::atomic::AtomicU32,
}

static QUEUES: Mutex<Vec<&'static Queue>> = Mutex::new(Vec::new());

fn queue(id: u32) -> &'static Queue {
    let mut qs = QUEUES.lock();
    if let Some(q) = qs.iter().find(|q| q.id == id) {
        return q;
    }
    let q: &'static Queue = Box::leak(Box::new(Queue {
        id,
        pending: Mutex::new(VecDeque::new()),
        cv: Condvar::new(),
        done: AtomicU64::new(0),
        submitted: AtomicU64::new(0),
        done_cv: Condvar::new(),
        cp_waiting: std::sync::atomic::AtomicBool::new(false),
        tid: std::sync::atomic::AtomicU32::new(0),
    }));
    qs.push(q);
    let name = if id == GFX { "gpu-gfx".to_string() } else { format!("gpu-acb{id:#x}") };
    crate::info!("gpu: {name} command processor started");
    crate::thread::spawn_host(&name.clone(), 8 << 20, Box::new(move || worker(q, &name))).expect("gpu queue thread");
    q
}

fn worker(q: &'static Queue, name: &str) {
    crate::log::set_thread_name(name);
    q.tid.store(unsafe { crate::platform::os::Win32::System::Threading::GetCurrentThreadId() }, Ordering::Relaxed);
    crate::exception::arm_watch_current_thread(false);
    if front::on() {
        return walk_worker(q, name);
    }
    backend::immediate::run(q, name);
}

/// The queue's thread on the front end's own path (`front`).
fn walk_worker(q: &'static Queue, name: &str) {
    // (The Vulkan consumer records on this thread: what its immediate path sets for it.)
    if q.id == GFX || forward::compute_reads() {
        forward::enable_here();
    }
    shaders::set_compute_queue(q.id != GFX);
    if q.id == GFX {
        prio::set_main();
    } else {
        prio::set_compute(q.id);
    }
    let mut front = front::Front::new(name, &q.cp_waiting);
    loop {
        prio::apply();
        let batch = {
            let mut g = q.pending.lock();
            loop {
                match g.pop_front() {
                    Some(b) => break b,
                    None => q.cv.wait(&mut g),
                }
            }
        };
        match batch.ctl {
            Some(Ctl::Finish) => front.finish(),
            Some(c) => crate::error!("gpu[{name}]: {c:?}: frame replay needs the immediate path (DS_WORK_LISTS=0)"),
            None => {
                if q.id == GFX {
                    pace::started(batch.at.elapsed());
                }
                front.begin_submission(batch.index, batch.at);
                let finished = batch.bufs.iter().all(|&(address, words)| front.run(address, words));
                #[cfg(all(target_os = "macos", feature = "metal-native"))]
                labelhold::sub_done(&name, batch.index);
                if !finished {
                    return;
                }
                if throttle() || waits_for_completion(&batch.bufs) {
                    front.finish();
                }
            }
        }
        let _g = q.pending.lock();
        q.done.fetch_add(1, Ordering::SeqCst);
        q.done_cv.notify_all();
    }
}

/// Queues command buffers (address, size in dwords) for execution on `queue_id`.
/// The graphics queue at each flip it reaches (`profile report`, since
/// `profile reset`): title submissions queued behind the flip and how long
/// the oldest has waited, ms (how far the title runs ahead of recording).
static RUN_AHEAD: parking_lot::Mutex<Vec<(u32, f32)>> = parking_lot::Mutex::new(Vec::new());

pub(crate) fn note_run_ahead() {
    let q = queue(GFX);
    let (n, age) = {
        let g = q.pending.lock();
        (g.len() as u32, g.front().map_or(0.0, |s| s.at.elapsed().as_secs_f32() * 1000.0))
    };
    let mut r = RUN_AHEAD.lock();
    if r.len() < 1 << 16 {
        r.push((n, age));
    }
}

fn run_ahead_line() -> String {
    let mut r = RUN_AHEAD.lock().clone();
    if r.is_empty() {
        return String::new();
    }
    let pct = |v: &mut Vec<f32>, q: f32| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[((v.len() - 1) as f32 * q) as usize]
    };
    let mut n: Vec<f32> = r.iter().map(|x| x.0 as f32).collect();
    let mut a: Vec<f32> = r.iter().map(|x| x.1).collect();
    let line = format!(
        "    graphics queue at its flips ({}): title submissions queued behind p10 {:.0}, p50 {:.0}, p90 {:.0}; the oldest waited p10 {:.1}, p50 {:.1}, p90 {:.1} ms\n",
        r.len(),
        pct(&mut n, 0.1),
        pct(&mut n, 0.5),
        pct(&mut n, 0.9),
        pct(&mut a, 0.1),
        pct(&mut a, 0.5),
        pct(&mut a, 0.9)
    );
    r.clear();
    line
}

/// The take-per-submission dry run (`tune fe3_scan`): a helper thread scans
/// after title submissions, those that come meanwhile coalesced; [scans,
/// submissions, runs, pages queried, pages written, failed queries, ns].
mod fe3_probe {
    use parking_lot::{Condvar, Mutex};
    use std::sync::atomic::{AtomicU64, Ordering};
    static PENDING: Mutex<u64> = Mutex::new(0);
    static CV: Condvar = Condvar::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    static STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
    /// `tune fe3_scan 2`: scans, then `fe2::fe3_scan_dry2`'s sums.
    static STATS2: [AtomicU64; 23] = [const { AtomicU64::new(0) }; 23];

    pub fn note_submission() {
        STARTED.call_once(|| {
            let _ = crate::thread::spawn_host("gpu-fe3-probe", 1 << 20, Box::new(run));
        });
        *PENDING.lock() += 1;
        CV.notify_one();
    }

    fn run() {
        crate::log::set_thread_name("gpu-fe3-probe");
        loop {
            let n = {
                let mut g = PENDING.lock();
                while *g == 0 {
                    CV.wait(&mut g);
                }
                std::mem::take(&mut *g)
            };
            if super::tune::fe3_scan() == 2 {
                let v = super::fe2::fe3_scan_dry2();
                STATS2[0].fetch_add(1, Ordering::Relaxed);
                for (k, x) in v.into_iter().enumerate() {
                    STATS2[k + 1].fetch_add(x, Ordering::Relaxed);
                }
                STATS[1].fetch_add(n, Ordering::Relaxed);
                continue;
            }
            let (runs, queried, written, failed, ns) = super::fe2::fe3_scan_dry();
            for (k, v) in [1, n, runs, queried, written, failed, ns].into_iter().enumerate() {
                STATS[k].fetch_add(v, Ordering::Relaxed);
            }
        }
    }

    pub fn reset() {
        for c in STATS.iter().chain(STATS2.iter()) {
            c.store(0, Ordering::Relaxed);
        }
    }

    pub fn line(flips: u64) -> String {
        let v: Vec<u64> = STATS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
        let w: Vec<u64> = STATS2.iter().map(|c| c.load(Ordering::Relaxed)).collect();
        if w[0] != 0 {
            let s = w[0] as f64;
            let mib = |pages: u64| pages as f64 * 4096.0 / 1048576.0 / s;
            return format!(
                "    take-per-submission dry run, cheapest calls (`tune fe3_scan 2`): {} scans for {} title submissions; per scan {:.0} calls over {:.1} MiB, {:.0} pages written since their last take, {:.1} failed, {:.1} us; {:.2} ms of scans a flip; valid pages not armed per scan {:.1} MiB: last CPU write found < 2 flips ago {:.1}, < 16 {:.1}, < 128 {:.1}, longer {:.1}, never {:.1}; GPU-written {:.1}; in runs the title's CPU cannot write {:.1}, outside settled imports {:.1}; written within 16 flips in the title's 'batch' mappings {:.1}, elsewhere {:.1}; the rings' spans of pages written within 16 flips {:.1} MiB, a query-only scan of them (one call a ring) {:.1} us; pages written within 2 flips in rings {:.2} MiB over spans of {:.1} MiB in {:.1} rings (by 64 MiB window: spans of {:.1} MiB)\n",
                w[0],
                v[1],
                w[1] as f64 / s,
                mib(w[2]),
                w[3] as f64 / s,
                w[4] as f64 / s,
                w[5] as f64 / s / 1000.0,
                w[5] as f64 / 1e6 / flips.max(1) as f64,
                mib(w[6]),
                mib(w[7]),
                mib(w[8]),
                mib(w[9]),
                mib(w[10]),
                mib(w[11]),
                mib(w[12]),
                mib(w[13]),
                mib(w[14]),
                mib(w[15]),
                mib(w[16]),
                mib(w[17]),
                w[18] as f64 / s / 1000.0,
                mib(w[20]),
                mib(w[19]),
                w[21] as f64 / s,
                mib(w[22])
            );
        }
        if v[0] == 0 {
            return String::new();
        }
        let s = v[0] as f64;
        format!(
            "    take-per-submission dry run (`tune fe3_scan`): {} scans for {} title submissions; per scan {:.0} runs of valid pages not armed, {:.1} MiB queried, {:.0} pages written since their last take, {:.1} failed queries, {:.1} us; {:.2} ms of scans a flip
",
            v[0],
            v[1],
            v[2] as f64 / s,
            v[3] as f64 * 4096.0 / 1048576.0 / s,
            v[4] as f64 / s,
            v[5] as f64 / s,
            v[6] as f64 / s / 1000.0,
            v[6] as f64 / 1e6 / flips.max(1) as f64
        )
    }
}

pub fn submit(queue_id: u32, buffers: Vec<(u64, u32)>) {
    crate::engine::on_submit();
    if buffers.is_empty() {
        return;
    }
    if tune::fe3_scan() != 0 && fe2::on() {
        fe3_probe::note_submission();
    }
    if pm4_census_on() {
        pm4_census(queue_id, &buffers);
    }
    kco::trigger();
    // A frame replay holds the title at the start and end of the frame it
    // records.
    replay::hold();
    SUBMITS.fetch_add(1, Ordering::Relaxed);
    let q = queue(queue_id);
    let hashes = if check_submit() { buffers.iter().map(|&(a, n)| buffer_hash(a, n)).collect() } else { Vec::new() };
    let copies = if check_submit() || trace_submit() { buffers.iter().map(|&(a, n)| buffer_copy(a, n)).collect() } else { Vec::new() };
    let mut g = q.pending.lock();
    if throttle() {
        let t0 = std::time::Instant::now();
        let mut waited = false;
        while q.done.load(Ordering::SeqCst) < q.submitted.load(Ordering::SeqCst) && !q.cp_waiting.load(Ordering::SeqCst) {
            waited = true;
            let left = THROTTLE_MAX.saturating_sub(t0.elapsed());
            if left.is_zero() {
                THROTTLE_TIMEOUTS.fetch_add(1, Ordering::Relaxed);
                break;
            }
            q.done_cv.wait_for(&mut g, left.min(std::time::Duration::from_millis(5)));
        }
        if waited {
            THROTTLE_WAITS.fetch_add(1, Ordering::Relaxed);
            THROTTLE_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
    let index = q.submitted.fetch_add(1, Ordering::SeqCst) + 1;
    if labelhold::on() {
        let name = if queue_id == GFX { "gpu-gfx".to_string() } else { format!("gpu-acb{queue_id:#x}") };
        labelhold::submitted(&name, index, &buffers);
    }
    if trace_submit() {
        let (d, w, o) = buffers.iter().map(|&(a, n)| packet_mix(a, n)).fold((0, 0, 0), |x, y| (x.0 + y.0, x.1 + y.1, x.2 + y.2));
        crate::info!("submit trace: queue {queue_id:#x} #{index} {:#x}+{} (done {}) dispatches {d} draws {w} other {o}", buffers[0].0, buffers[0].1, q.done.load(Ordering::SeqCst));
        // Bink decodes (they start with a "BinkGPU" marker): list the
        // packets of the first one and of ones with other sizes.
        static LISTED: AtomicU64 = AtomicU64::new(0);
        if let Some(w) = copies.first() {
            let bink = w.len() > 3 && w[1] == guest_gpu::opcodes::DS_MAGIC && w[2] == guest_gpu::opcodes::pop::PUSH_MARKER && w.get(4) == Some(&u32::from_le_bytes(*b"Bink"));
            if bink && (w.len() != 277 || LISTED.load(Ordering::Relaxed) == 0) && LISTED.fetch_add(1, Ordering::Relaxed) < 10 {
                crate::info!("submit trace: #{index} packets: {}", pm4_summary(w));
            }
            // Every Bink decode: its waits and label writes (the frame order it is submitted in).
            if bink {
                let sum = pm4_summary(w);
                let sync: Vec<&str> = sum.split(' ').filter(|p| p.contains("wait") || p.contains("wd[")).collect();
                crate::info!("bink submit #{index} {} dw: {}", w.len(), sync.join(" "));
            }
        }
    }
    if queue_id == GFX && snap_range().is_some() {
        let h = snap_hash();
        SNAP.lock().get_or_insert_with(std::collections::HashMap::new).insert(index, h);
    }
    // In queue order (under the queue's lock): the replay keeps each queue's.
    replay::note_submitted(queue_id, &buffers);
    g.push_back(Submission { bufs: buffers, hashes, copies, at: std::time::Instant::now(), ctl: None, index });
    q.cv.notify_one();
    // DS_SUBMIT_SYNC=small (up to SMALL_SUBMIT dwords) or =1 (all),
    // diagnostic: the submit returns once its work completed (no CPU/GPU
    // overlap for those submissions; about halves the frame rate). Bounded,
    // and not while the CP polls a label that may come from the submitter.
    if waits_for_completion(&g.back().map(|b| b.bufs.clone()).unwrap_or_default()) {
        let t0 = std::time::Instant::now();
        while q.done.load(Ordering::SeqCst) < index && !q.cp_waiting.load(Ordering::SeqCst) && t0.elapsed() < THROTTLE_MAX {
            q.done_cv.wait_for(&mut g, std::time::Duration::from_millis(5));
        }
    }
    drop(g);
    q.cv.notify_one();
}

/// `DS_PROFILE_GPU=1`: samples the GPU queue threads every 10 ms; the most
/// frequent host stacks (top 3 frames) are listed in hang reports.
static PROFILE: Mutex<Option<std::collections::HashMap<String, u64>>> = Mutex::new(None);

/// Inclusive samples per (queue kind, host function) and samples per queue
/// kind ("gfx" / "acb"): the share of time a function was on the stack.
static PROFILE_FN: Mutex<Option<(std::collections::HashMap<(&'static str, String), u64>, std::collections::HashMap<&'static str, u64>)>> = Mutex::new(None);

/// Samples of a queue kind not waiting or sleeping, by the innermost function
/// of ours on the stack: where command processing spends its CPU time.
static PROFILE_BUSY: Mutex<Option<std::collections::HashMap<(&'static str, String), u64>>> = Mutex::new(None);

/// Samples of a queue kind blocked on a mutex (parking_lot `lock_slow` or an
/// SRW lock), by the innermost function of ours on the stack: who waits for
/// which lock.
static PROFILE_LOCKS: Mutex<Option<std::collections::HashMap<(&'static str, String), u64>>> = Mutex::new(None);

/// Busy samples by the function our innermost function was calling (another
/// crate's, the runtime library's, the driver's: "module!name") and by the
/// innermost frame of all: where per-command time goes below our code.
static PROFILE_CALLS: Mutex<Option<std::collections::HashMap<(&'static str, String), u64>>> = Mutex::new(None);
/// Busy samples by the source line our innermost function was at (its own
/// work or the call it was making): where per-command time goes within a
/// function.
static PROFILE_LINES: Mutex<Option<std::collections::HashMap<(&'static str, String), u64>>> = Mutex::new(None);
static PROFILE_LEAF: Mutex<Option<std::collections::HashMap<(&'static str, String), u64>>> = Mutex::new(None);
/// Busy samples by the instruction at the sampled address: [busy, at a locked read-modify-write
/// or an exchange with memory, right after one (the sample taken once it retired), at a
/// spin-wait pause]. What the cross-core traffic of shared counters, reference counts and lock
/// words costs the recording threads (2026-11-16).
static PROFILE_ATOMIC: Mutex<Option<std::collections::HashMap<&'static str, [u64; 4]>>> = Mutex::new(None);
/// Busy samples at or right after a locked instruction, by its function and source line.
static PROFILE_ATOMIC_SITES: Mutex<Option<std::collections::HashMap<(&'static str, String), u64>>> = Mutex::new(None);

/// The instruction at a sampled address: 1 a locked read-modify-write or an exchange with
/// memory, 2 right after one (with its address), 3 a spin-wait pause, 0 anything else.
fn sampled_instruction(rip: u64) -> (u8, u64) {
    use iced_x86::{Decoder, DecoderOptions, Mnemonic, OpKind};
    use crate::platform::os::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use crate::platform::os::Win32::System::Threading::GetCurrentProcess;
    let mut buf = [0u8; 32];
    let mut n = 0usize;
    let ok = rip > 16 && unsafe { ReadProcessMemory(GetCurrentProcess(), ::platform::guestspace::host(((rip - 16)) as u64) as *const core::ffi::c_void, buf.as_mut_ptr() as *mut core::ffi::c_void, 32, &mut n) } != 0 && n == 32;
    if !ok {
        return (0, 0);
    }
    let locked = |i: &iced_x86::Instruction| i.has_lock_prefix() || (i.mnemonic() == Mnemonic::Xchg && (i.op0_kind() == OpKind::Memory || i.op1_kind() == OpKind::Memory));
    let at = Decoder::with_ip(64, &buf[16..], rip, DecoderOptions::NONE).decode();
    if !at.is_invalid() {
        if locked(&at) {
            return (1, rip);
        }
        if at.mnemonic() == Mnemonic::Pause {
            return (3, rip);
        }
    }
    for k in 1..=15usize {
        let start = rip - k as u64;
        let i = Decoder::with_ip(64, &buf[16 - k..16], start, DecoderOptions::NONE).decode();
        if !i.is_invalid() && i.len() == k && locked(&i) {
            return (2, start);
        }
    }
    (0, 0)
}

/// Threads sampled besides the queues' command processors: (kind, host tid)
/// ("par": parallel recording workers, "prep": stage preparation workers).
static PROFILE_THREADS: Mutex<Vec<(&'static str, u32)>> = Mutex::new(Vec::new());

/// Samples the calling thread as `kind` while profiling (`DS_PROFILE_GPU`).
pub fn profile_this_thread(kind: &'static str) {
    let tid = unsafe { crate::platform::os::Win32::System::Threading::GetCurrentThreadId() };
    PROFILE_THREADS.lock().push((kind, tid));
}

/// The thread sampler's period in ms (`DS_PROFILE_MS`).
static PROFILE_MS: AtomicU64 = AtomicU64::new(10);

/// Kinds of sampled threads, in report order.
const PROFILE_KINDS: [&str; 6] = ["gfx", "acb", "par", "cpar", "prep", "submit"];

/// Starts the 10 ms thread sampler: `DS_PROFILE_GPU=1` (with the per-command
/// timers and statistics) or `DS_PROFILE_GPU=2` (the sampler alone: function
/// profiles of an otherwise unprofiled run, whose timers and statistics
/// would show up in them).
pub fn start_profiler() {
    if !matches!(std::env::var("DS_PROFILE_GPU").ok().as_deref(), Some("1" | "2")) {
        return;
    }
    // `DS_PROFILE_MS=<ms>`: the sampling period (default 10).
    PROFILE_MS.store(std::env::var("DS_PROFILE_MS").ok().and_then(|v| v.parse::<u64>().ok()).filter(|&ms| ms > 0).unwrap_or(10), Ordering::Relaxed);
    *PROFILE.lock() = Some(std::collections::HashMap::new());
    *PROFILE_FN.lock() = Some(Default::default());
    *PROFILE_BUSY.lock() = Some(Default::default());
    *PROFILE_LOCKS.lock() = Some(Default::default());
    *PROFILE_CALLS.lock() = Some(Default::default());
    *PROFILE_LINES.lock() = Some(Default::default());
    *PROFILE_LEAF.lock() = Some(Default::default());
    *PROFILE_ATOMIC.lock() = Some(Default::default());
    *PROFILE_ATOMIC_SITES.lock() = Some(Default::default());
    // (Nothing to sample with: the report says so, `profile_summary`.)
    if !crate::exception::SAMPLES_THREADS {
        return;
    }
    let _ = crate::thread::spawn_host(
        "gpu-profiler",
        1 << 20,
        Box::new(|| {
            crate::log::set_thread_name("gpu-profiler");
            crate::thread::sampler_priority();
            let period = PROFILE_MS.load(Ordering::Relaxed);
            loop {
                std::thread::sleep(std::time::Duration::from_millis(period));
                // `DS_PROFILE_ACB=<text>`: only the compute queues whose name
                // (`acb0x50`) holds the text are sampled.
                static ACB_ONLY: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
                let only = ACB_ONLY.get_or_init(|| std::env::var("DS_PROFILE_ACB").ok());
                let mut targets: Vec<(&'static str, String, u32)> = QUEUES
                    .lock()
                    .iter()
                    .map(|q| if q.id == GFX { ("gfx", "gfx".to_string(), q.tid.load(Ordering::Relaxed)) } else { ("acb", format!("acb{:#x}", q.id), q.tid.load(Ordering::Relaxed)) })
                    .filter(|t| t.0 != "acb" || only.as_ref().is_none_or(|o| t.1.contains(o.as_str())))
                    .collect();
                targets.extend(PROFILE_THREADS.lock().iter().map(|&(kind, tid)| (kind, kind.to_string(), tid)));
                for (kind, name, tid) in targets {
                    let Some((frames, _)) = crate::exception::sample_frames(tid, 0) else { continue };
                    let key: Vec<String> = frames.iter().take(4).map(|&a| crate::exception::host_symbol(a)).collect();
                    let k = format!("{name}: {}", key.join(" <- "));
                    if let Some(m) = PROFILE.lock().as_mut() {
                        *m.entry(k).or_default() += 1;
                    }
                    let labels: Vec<String> = frames.iter().map(|&a| crate::exception::frame_label(a)).collect();
                    let mut fns: Vec<&str> = labels.iter().map(|s| s.as_str()).collect();
                    let waiting = fns.iter().any(|f| f.contains("Wait") || f.contains("Sleep") || f.contains("DelayExecution") || f.contains("SetTimer") || f.contains("CreateWaitableTimer"));
                    let is_ours = |f: &str| (f.starts_with("prism5::") || f.starts_with("rdna::")) && !f.contains("parking_lot");
                    let at = fns.iter().position(|f| is_ours(f));
                    let ours = at.map_or("(none)", |i| fns[i]);
                    // (A thread whose innermost function of ours is its entry
                    // runs none of our work: a worker idle in an unnamed
                    // system wait, ~92% of the workers' samples counted as
                    // busy before.)
                    let waiting = waiting || ours == "prism5::thread::spawn_host::proc_";
                    if !waiting {
                        if let Some(m) = PROFILE_BUSY.lock().as_mut() {
                            *m.entry((kind, ours.to_string())).or_default() += 1;
                        }
                        // What our innermost function was calling (itself when
                        // it was running its own code).
                        let callee = match at {
                            Some(i) if i > 0 => fns[i - 1],
                            Some(i) => fns[i],
                            None => fns.last().copied().unwrap_or("(none)"),
                        };
                        if let Some(m) = PROFILE_CALLS.lock().as_mut() {
                            *m.entry((kind, format!("{callee} <- {ours}"))).or_default() += 1;
                        }
                        // The line our innermost function was at (a return
                        // address less one: the call's line).
                        if let Some(i) = at {
                            if let Some(line) = crate::exception::host_line(frames[i].saturating_sub((i > 0) as u64)) {
                                if let Some(m) = PROFILE_LINES.lock().as_mut() {
                                    *m.entry((kind, format!("{line} {}", ours.rsplit("::").next().unwrap_or(ours)))).or_default() += 1;
                                }
                            }
                        }
                        if let Some(m) = PROFILE_LEAF.lock().as_mut() {
                            *m.entry((kind, fns.first().copied().unwrap_or("(none)").to_string())).or_default() += 1;
                        }
                        if let Some(&rip) = frames.first() {
                            let (class, site) = sampled_instruction(rip);
                            if let Some(m) = PROFILE_ATOMIC.lock().as_mut() {
                                let e = m.entry(kind).or_default();
                                e[0] += 1;
                                if class > 0 {
                                    e[class as usize] += 1;
                                }
                            }
                            if matches!(class, 1 | 2) {
                                let line = crate::exception::host_line(site).unwrap_or_default();
                                let key = format!("{} @ {line} (in {ours})", crate::exception::frame_label(site));
                                if let Some(m) = PROFILE_ATOMIC_SITES.lock().as_mut() {
                                    *m.entry((kind, key)).or_default() += 1;
                                }
                            }
                        }
                    } else if fns.iter().any(|f| f.contains("lock_slow") || f.contains("AcquireSRWLock")) {
                        if let Some(m) = PROFILE_LOCKS.lock().as_mut() {
                            *m.entry((kind, ours.to_string())).or_default() += 1;
                        }
                    }
                    fns.sort_unstable();
                    fns.dedup();
                    if let Some((m, n)) = PROFILE_FN.lock().as_mut() {
                        *n.entry(kind).or_default() += 1;
                        for f in fns {
                            *m.entry((kind, f.to_string())).or_default() += 1;
                        }
                    }
                }
            }
        }),
    );
}

/// Clears the samples and dispatch timings (`profile reset` control command).
pub fn reset_profile() {
    shaders::chain_stats_reset();
    #[cfg(gpu_metal)]
    exec::draw::reset_draw_cache_stats();
    crate::displayclock::reset_cadence();
    present::reset_stats();
    slotcensus::reset();
    cp::reset_classes();
    exec::wb_census_reset();
    exec::replay_census_reset();
    exec::cpw_census_reset();
    pm4_census_reset();
    fe3_probe::reset();
    kco::reset();
    if let Some(m) = PROFILE.lock().as_mut() {
        m.clear();
    }
    if let Some((m, n)) = PROFILE_FN.lock().as_mut() {
        m.clear();
        n.clear();
    }
    if let Some(m) = PROFILE_BUSY.lock().as_mut() {
        m.clear();
    }
    if let Some(m) = PROFILE_LOCKS.lock().as_mut() {
        m.clear();
    }
    for p in [&PROFILE_CALLS, &PROFILE_LEAF, &PROFILE_LINES, &PROFILE_ATOMIC_SITES] {
        if let Some(m) = p.lock().as_mut() {
            m.clear();
        }
    }
    if let Some(m) = PROFILE_ATOMIC.lock().as_mut() {
        m.clear();
    }
    exec::reset_shader_profile();
    exec::reset_batch_misses();
    cp::reset_wait_stats();
    par::reset_stats();
    cp::past_wait_reset();
    lockstat::reset_stats();
    images::reset_memo_stats();
    exec::reset_pre_window();
    exec::reset_import_window();
    xwait::reset();
    xwait::critpath_reset();
    census::reset();
    smalltrack::reset();
    RUN_AHEAD.lock().clear();
    frameprobe::reset();
    runprobe::reset();
    crate::mem::reset_host_calls();
    threadcpu::reset_window();
    crate::audio::reset_window();
    crate::guestprof::reset();
    fe2::reset_callers();
    resident::reset_backing();
    fe2census::reset();
    exec::reset_f3_regions();
}

/// The profile so far (`profile report` control command).
pub fn profile_report() -> String {
    let mut s = profile_summary();
    #[cfg(gpu_metal)]
    s.push_str(&exec::draw::draw_cache_line());
    s.push_str(&exec::shader_profile());
    s.push_str(&drawcensus::lines(exec::profile_flips()));
    s.push_str(&exec::laps_report());
    s.push_str(&images::tsharp_diff_line());
    s.push_str(&shaders::prep_memo_line());
    s.push_str(&shaders::chain_numbers_line());
    s.push_str(&fe3_probe::line(exec::profile_flips()));
    s.push_str(&cp::wait_stats());
    s.push_str(&cp::classes_line());
    s.push_str(&cp::op_census_line());
    s.push_str(&cp::cb_census_line());
    s.push_str(&exec::write_logs_line());
    s.push_str(&exec::f3_regions_line());
    s.push_str(&exec::race_line());
    s.push_str(&exec::unordered_mirror_line());
    s.push_str(&forward::status_line());
    s.push_str(&fe2::callers_line());
    s.push_str(&resident::backing_line());
    s.push_str(&fe2census::report());
    s.push_str(&crate::hle::kernel::timeouts_line());
    s.push_str(&cp::long_waits_line());
    s.push_str(&cp::past_wait_status());
    s.push_str(&par::status());
    s.push_str(&images::memo_stats_line());
    s.push_str(&exec::locked_binds_line());
    s.push('\n');
    s.push_str(&exec::bind_split_line());
    s.push('\n');
    s.push_str(&images::key_lists_line());
    s.push_str(&exec::pre_window_line());
    if !exec::profiling_on() {
        // (With DS_PROFILE_GPU=1 the shader profile has them.)
        s.push_str(&crate::mem::ww_lines());
    }
    s.push_str(&exec::push_line());
    s.push_str(&slotcensus::line());
    if shaders::r2_check() {
        let c: Vec<u64> = shaders::R2_CHECKS.iter().map(|x| x.load(Ordering::Relaxed)).collect();
        s.push_str(&format!("    R2 checks (`DS_R2_CHECK`): {} template hits checked, {} mismatches
", c[0], c[1]));
    }
    if shaders::armed_census_on() {
        let pct = |a: u64, b: u64| a as f64 * 100.0 / b.max(1) as f64;
        let parts: Vec<String> = ["vertex", "pixel", "compute"]
            .iter()
            .zip(shaders::ARMED_CENSUS.iter())
            .map(|(name, st)| {
                let c: Vec<Vec<u64>> = st.iter().map(|k| k.iter().map(|x| x.load(Ordering::Relaxed)).collect()).collect();
                format!(
                    "{name}: descriptors {} ranges, {:.1}% armed ({:.1}% of {} KiB), scalar loads {} ranges, {:.1}% armed ({:.1}% of {} KiB)",
                    c[0][0],
                    pct(c[0][1], c[0][0]),
                    pct(c[0][3], c[0][2]),
                    c[0][2] >> 10,
                    c[1][0],
                    pct(c[1][1], c[1][0]),
                    pct(c[1][3], c[1][2]),
                    c[1][2] >> 10
                )
            })
            .collect();
        s.push_str(&format!("    preparations' reads in armed pages (`DS_R2_ARMED_CENSUS`): {}
", parts.join("; ")));
    }
    s.push_str(&exec::async_line());
    s.push_str(&shaders::fmt_line());
    s.push_str(&shaders::call_sites_status());
    s.push_str(&present::watch_line());
    s.push_str(&exec::worker_progs_line());
    s.push_str(&crate::displayclock::status_line());
    s.push_str(&present::stats_line());
    s.push_str(&exec::import_window_line());
    s.push_str(&crate::mem::host_calls_line());
    s.push_str(&xwait::status());
    s.push_str(&xwait::critpath_status());
    if census::on() {
        s.push_str(&census::status());
    }
    if smalltrack::on() {
        s.push_str(&smalltrack::report());
    }
    s.push_str(&crate::audio::window_line());
    s.push_str(&crate::hle::libs::acm_conv::status());
    s.push_str(&crate::guestprof::report());
    s.push_str(&threadcpu::window_line());
    s.push_str(&run_ahead_line());
    if frameprobe::on() {
        s.push_str(&frameprobe::report());
    }
    if runprobe::on() {
        s.push_str(&runprobe::report());
    }
    s
}

/// What the report says in place of the function tables where threads cannot be sampled. (Until
/// 2026-12-30 it printed them empty on Linux, each with "1 samples", and they were read as results.)
fn no_samples_line(samples_threads: bool) -> Option<&'static str> {
    (!samples_threads).then_some("    gpu profile: no samples on this system (threads are not sampled here; use perf for time by function)\n")
}

#[cfg(test)]
#[test]
fn the_profile_says_when_threads_cannot_be_sampled() {
    assert_eq!(no_samples_line(true), None);
    assert!(no_samples_line(false).is_some_and(|l| l.contains("no samples on this system") && l.ends_with('\n')));
}

fn profile_summary() -> String {
    let g = PROFILE.lock();
    let Some(m) = g.as_ref() else { return String::new() };
    if let Some(line) = no_samples_line(crate::exception::SAMPLES_THREADS) {
        return line.into();
    }
    let mut v: Vec<(&String, &u64)> = m.iter().collect();
    v.sort_by(|a, b| b.1.cmp(a.1));
    let mut s = format!("    gpu profile ({} ms samples):\n", PROFILE_MS.load(Ordering::Relaxed));
    for (k, n) in v.iter().take(20) {
        s.push_str(&format!("      {n:6}  {k}\n"));
    }
    drop(g);
    // Inclusive time per function of our crate (and the waits), per queue kind.
    if let Some((m, totals)) = PROFILE_FN.lock().as_ref() {
        let top = std::env::var("DS_PROFILE_FN_TOP").ok().and_then(|x| x.parse().ok()).unwrap_or(40);
        for kind in PROFILE_KINDS {
            let total = totals.get(kind).copied().unwrap_or(0).max(1);
            let mut v: Vec<(&String, &u64)> = m.iter().filter(|((k, f), _)| *k == kind && (f.starts_with("prism5::") || f.contains("Wait") || f.contains("Sleep") || f.contains("Submit"))).map(|((_, f), n)| (f, n)).collect();
            v.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
            s.push_str(&format!("    gpu profile {kind}: {total} samples, inclusive share per function:\n"));
            for (f, n) in v.iter().take(top) {
                s.push_str(&format!("      {:5.1}%  {f}\n", **n as f64 * 100.0 / total as f64));
            }
        }
    }
    if let Some(m) = PROFILE_BUSY.lock().as_ref() {
        for kind in PROFILE_KINDS {
            let mut v: Vec<(&String, &u64)> = m.iter().filter(|((k, _), _)| *k == kind).map(|((_, f), n)| (f, n)).collect();
            let busy: u64 = v.iter().map(|x| *x.1).sum();
            v.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
            s.push_str(&format!("    gpu profile {kind} busy (not waiting): {busy} samples, by innermost function of ours:\n"));
            // (`DS_PROFILE_BUSY_TOP`: how many functions, default 30.)
            let busy_top = std::env::var("DS_PROFILE_BUSY_TOP").ok().and_then(|x| x.parse().ok()).unwrap_or(30);
            for (f, n) in v.iter().take(busy_top) {
                s.push_str(&format!("      {:6.2}%  {f}\n", **n as f64 * 100.0 / busy.max(1) as f64));
            }
        }
    }
    // (`DS_PROFILE_LINES_TOP`: how many source lines, default 50.)
    let lines_top = std::env::var("DS_PROFILE_LINES_TOP").ok().and_then(|x| x.parse().ok()).unwrap_or(50);
    for (table, what, n) in [(&PROFILE_CALLS, "by callee of our innermost function", 40), (&PROFILE_LEAF, "by innermost frame", 25), (&PROFILE_LINES, "by source line of our innermost function", lines_top)] {
        if let Some(m) = table.lock().as_ref() {
            for kind in PROFILE_KINDS {
                let mut v: Vec<(&String, &u64)> = m.iter().filter(|((k, _), _)| *k == kind).map(|((_, f), n)| (f, n)).collect();
                let busy: u64 = v.iter().map(|x| *x.1).sum();
                if busy == 0 {
                    continue;
                }
                v.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
                s.push_str(&format!("    gpu profile {kind} busy (not waiting): {busy} samples, {what}:\n"));
                for (f, c) in v.iter().take(n) {
                    s.push_str(&format!("      {:5.1}%  {f}\n", **c as f64 * 100.0 / busy as f64));
                }
            }
        }
    }
    if let Some(m) = PROFILE_ATOMIC.lock().as_ref() {
        let sites = PROFILE_ATOMIC_SITES.lock();
        for kind in PROFILE_KINDS {
            let Some(e) = m.get(kind) else { continue };
            let pct = |x: u64| x as f64 * 100.0 / e[0].max(1) as f64;
            s.push_str(&format!(
                "    gpu profile {kind} busy samples by instruction: {} busy, at a locked instruction {} ({:.1}%), right after one {} ({:.1}%), at a spin-wait pause {} ({:.1}%)
",
                e[0], e[1], pct(e[1]), e[2], pct(e[2]), e[3], pct(e[3])
            ));
            if let Some(sm) = sites.as_ref() {
                let mut v: Vec<(&String, &u64)> = sm.iter().filter(|((k, _), _)| *k == kind).map(|((_, f), n)| (f, n)).collect();
                v.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
                for (f, n) in v.iter().take(30) {
                    s.push_str(&format!("      {:5.2}%  {f}
", pct(**n)));
                }
            }
        }
    }
    if let Some(m) = PROFILE_LOCKS.lock().as_ref() {
        for kind in PROFILE_KINDS {
            let mut v: Vec<(&String, &u64)> = m.iter().filter(|((k, _), _)| *k == kind).map(|((_, f), n)| (f, n)).collect();
            let total: u64 = v.iter().map(|x| *x.1).sum();
            v.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
            s.push_str(&format!("    gpu profile {kind} lock waits: {total} samples, by innermost function of ours:\n"));
            for (f, n) in v.iter().take(15) {
                s.push_str(&format!("      {n:6}  {f}\n"));
            }
        }
    }
    s
}

/// The command processors' states in a few words (`overdue`).
pub fn queues_line() -> String {
    let qs: Vec<&'static Queue> = QUEUES.try_lock().map(|g| g.clone()).unwrap_or_default();
    let said = cp::STATE.try_lock().map(|g| g.iter().cloned().collect::<Vec<_>>()).unwrap_or_default();
    let of = |q: &&'static Queue| {
        let name = if q.id == GFX { "gpu-gfx".to_string() } else { format!("gpu-acb{:#x}", q.id) };
        let state = said.iter().find(|(n, _)| *n == name).map_or("idle", |(_, s)| s.as_str());
        format!("{name} {} pending, {state}", q.pending.try_lock().map_or(-1, |g| g.len() as i64))
    };
    qs.iter().map(of).collect::<Vec<_>>().join("; ")
}

/// One line per queue for hang reports.
pub fn status() -> String {
    status_ex(false)
}

/// Queue lines, with host stack samples of the command processors.
pub fn status_ex(with_stacks: bool) -> String {
    let mut s = String::new();
    let qs: Vec<&'static Queue> = match QUEUES.try_lock() {
        Some(g) => g.clone(),
        None => return s,
    };
    for q in qs {
        let pending = q.pending.try_lock().map(|g| g.len().to_string()).unwrap_or_else(|| "?".into());
        let name = if q.id == GFX { "gpu-gfx".to_string() } else { format!("gpu-acb{:#x}", q.id) };
        let state = cp::STATE.try_lock().and_then(|g| g.iter().find(|(n, _)| *n == name).map(|(_, s)| s.clone())).unwrap_or_else(|| "idle".into());
        s.push_str(&format!("    {name}: {} submission(s) done, {pending} pending; {state}\n", q.done.load(Ordering::Relaxed)));
        if with_stacks {
            if let Some(st) = crate::exception::sample_thread(q.tid.load(Ordering::Relaxed), 16) {
                s.push_str(&format!("        {st}\n"));
            }
        }
    }
    let hidden = present::hidden_line();
    if !hidden.is_empty() {
        s.push_str(&format!("    {hidden}
"));
    }
    s.push_str(&format!(
        "    gpu totals: {} submits, {} packets, {} draws ({} from {} multi-draw packets, {} of them with a GPU-written count; {} indexed indirect draws dropped, their arguments past the index buffer, {} drawn as they read later, {} empty ones dropped at once, {} of those drawing at the flip's end (DS_DROP_EMPTY_ARGS=check: read again, unmapped, over the cap {:?})), {} dispatches ({} indirect skipped, their sizes absurd after their writers completed), {} EOP interrupts, {} flips, {} label waits latched (and {} by the label sampler, which saw {} values no CP wrote), {} passed on writes made after their submission, {} on counters past their value, {} passed on promises, {} CP reads waited for another queue{}\n",
        SUBMITS.load(Ordering::Relaxed),
        cp::PACKETS.load(Ordering::Relaxed),
        cp::DRAWS.load(Ordering::Relaxed),
        cp::MDI_DRAWS.load(Ordering::Relaxed),
        cp::MDI_PACKETS.load(Ordering::Relaxed),
        cp::MDI_COUNT_FROM_MEMORY.load(Ordering::Relaxed),
        cp::ARGS_BEYOND[0].load(Ordering::Relaxed),
        cp::ARGS_BEYOND[1].load(Ordering::Relaxed),
        cp::ARGS_BEYOND[2].load(Ordering::Relaxed),
        cp::ARGS_BEYOND[3].load(Ordering::Relaxed),
        cp::DROP_CHECKS.each_ref().map(|c| c.load(Ordering::Relaxed)),
        cp::DISPATCHES.load(Ordering::Relaxed),
        cp::ABSURD_SKIPPED.load(Ordering::Relaxed),
        retire::INTERRUPTS.load(Ordering::Relaxed),
        FRAMES.load(Ordering::Relaxed),
        cp::LATCHED.load(Ordering::Relaxed),
        cp::SAMPLER_LATCHED.load(Ordering::Relaxed),
        cp::SAMPLER_CHANGES.load(Ordering::Relaxed),
        cp::MISSED.load(Ordering::Relaxed),
        cp::COUNTER_PASSED.load(Ordering::Relaxed),
        cp::PROMISED.load(Ordering::Relaxed),
        exec::FOREIGN_WAITS.load(Ordering::Relaxed),
        format!(
            "; {} read-only buffers bound as snapshots of guest memory taken anew ({} of them tiny ones: the copy kernel's inputs, and others nothing else placed){}",
            exec::TINY_SNAPS.load(Ordering::Relaxed),
            exec::TINY_BOUND.load(Ordering::Relaxed),
            if exec::UPLOAD_HAZARDS[2].load(Ordering::Relaxed) > 0 || exec::SUBMIT_HAZARDS[0].load(Ordering::Relaxed) > 0 {
                format!(
                    "; {} uploads into the mirror over pages an unfinished batch writes ({} of them the other device queue's); at closed batches' submission {} ({} over pages front end 4 holds)",
                    exec::UPLOAD_HAZARDS[2].load(Ordering::Relaxed),
                    exec::UPLOAD_HAZARDS[0].load(Ordering::Relaxed),
                    exec::SUBMIT_HAZARDS[0].load(Ordering::Relaxed),
                    exec::SUBMIT_HAZARDS[1].load(Ordering::Relaxed)
                )
            } else {
                String::new()
            }
        )
    ));
    s.push_str(&cp::shared_line());
    #[cfg(gpu_vulkan)]
    s.push_str(&vk::alive::status());
    s.push_str(&format!(
        "    stops at multi-draw packets: {:?} [all, after some of its draws were recorded, those draws (not drawn again), of the stops and of the draws with blending]\n",
        cp::MDI_STOPS.each_ref().map(|c| c.load(Ordering::Relaxed))
    ));
    #[cfg(target_os = "linux")]
    {
        let native = backend_amd::queue::native_submits();
        if native != 0 {
            let gl2 = backend_amd::queue::gl2_invalidates();
            let flips = FRAMES.load(Ordering::Relaxed);
            s.push_str(&format!("    native cache: {gl2} GL2 invalidates in {native} IBs, {:.2} GL2 invalidates a flip\n",
                gl2 as f64 / flips.max(1) as f64));
        }
    }
    s.push_str(&format!("    {}\n", throttle_status()));
    if front::on() {
        s.push_str(&format!("    {}\n", front::status()));
    }
    s.push_str(&snap_line());
    s.push_str(&pm4_census_line());
    backend::active().describe(&mut s);
    backend::active().status(&mut s);
    s.push_str(&exec::pool_chain_line());
    s.push_str(&pagetable::status());
    s.push_str(&pagetable::look_age_line());
    s.push_str(&rewinds::line());
    s.push_str(&dmempool::line());
    // (Start values: their pushes, with the bases and heads alone, `exec::push_translated`;
    // scalar reads by program, `rdna::translate::scalar_reads_line`.)
    {
        let (b, h) = (exec::BASE_PUSHES[0].load(Ordering::Relaxed), exec::BASE_PUSHES[1].load(Ordering::Relaxed));
        if b + h > 0 {
            #[cfg(gpu_vulkan)]
            let r = vk::pushkeep::REPLAYED.load(Ordering::Relaxed);
            #[cfg(not(gpu_vulkan))]
            let r = 0;
            s.push_str(&format!("    start values: pushed {b} times with the bases, {h} times heads alone; {r} times again at replay (list starts, cuts, external steps)\n"));
        }
        let sr = rdna::translate::scalar_reads_line();
        if !sr.is_empty() {
            s.push_str(&format!("    {sr}\n"));
        }
    }
    // (A leak shows here before the limit stops the title.)
    #[cfg(target_os = "linux")]
    if let Ok(fds) = std::fs::read_dir("/proc/self/fd") {
        s.push_str(&format!("    open files of this process: {}\n", fds.count()));
    }
    s.push_str(&segreserve::line());
    s.push_str(&still::line());
    let odd = shaders::ODD_NULLS.load(std::sync::atomic::Ordering::Relaxed);
    let open = exec::OPEN_WRITTEN.each_ref().map(|c| c.load(Ordering::Relaxed));
    if open != [0; 2] {
        s.push_str(&format!("    buffers whose length the GPU reads, written: {} counted up to their length, {} as bound (GPU work still writing the length) (`tune open_lengths`)\n", open[0], open[1]));
    }
    let grown = shaders::OPEN_GROWN.each_ref().map(|c| c.load(Ordering::Relaxed));
    if grown != [0; 2] {
        s.push_str(&format!("    buffers whose length the GPU reads, longer than they are bound: {} bound up to their length (`tune open_grow`), {} of a length past belief left as they were\n", grown[0], grown[1]));
    }
    let merged = exec::ADDRESS_MERGES.load(Ordering::Relaxed);
    if merged != 0 {
        s.push_str(&format!("    shadows merged before a program that reads memory at addresses of its own: {merged} times\n"));
    }
    let own = exec::OWN_IN_PLACE.load(Ordering::Relaxed);
    if own != 0 {
        s.push_str(&format!("    written buffers without a shadow, as their program may read them back through the page table: {own} (`tune own_in_place`)\n"));
    }
    s.push_str(&exec::title_order_line());
    let capped = shaders::COUNT_CAPPED.load(Ordering::Relaxed);
    if capped != 0 {
        s.push_str(&format!("    buffers whose count from memory was past belief, bound with 64 MiB (`tune count_cap`): {capped}\n"));
    }
    s.push_str(&exec::own_narrow_line()); s.push_str(&exec::labels_open_line()); s.push_str(&exec::draw_args_line()); s.push_str(&cp::bundles_line()); s.push_str(&exec::draw::strips_line());
    s.push_str(&cp::cond_narrow_line());
    s.push_str(&cp::pred_line());
    s.push_str(&shaders::r128_line());
    if odd != 0 {
        s.push_str(&format!("    textures bound as none, of a shape or format their instructions cannot mean (`DS_ODD_NULL`): {odd}\n"));
    }
    s.push_str(&markers::line());
    s.push_str(&gpures::status());
    s.push_str(&holes::line());
    s.push_str(&ctimes::line());
    s.push_str(&refusals::status());
    s.push_str(&precompile::hole_rebuild_line());
    s.push_str(&exec::table_windows_line());
    s.push_str(&profile_summary());
    s.push_str(&exec::shader_profile());
    s.push_str(&zk::status_line());
    {
        let k = images::Images::keyed_views();
        if k[0] + k[1] > 0 {
            s.push_str(&format!("    compute images bound in their instructions' dimension (`shaders::d2_resources`): 2D textures as 1-layer arrays {}, arrays' base slices as 2D {}
", k[0], k[1]));
        }
    }
    s
}

/// A title program's address as the port's notes record it (with the guest's mappings
/// without an address starting at 0x10_0000_0000) at this host's: on Linux and Windows they
/// now start at `mem::SYSTEM_MAP_BASE`, on macOS from 0x70_0000_0000 (the lower range is the
/// host's; `resident::MIRROR_BASE`). Every address-keyed title fix and hook goes through this.
pub const fn title_va(noted: u64) -> u64 {
    if cfg!(target_os = "macos") { noted - 0x10_0000_0000 + 0x70_0000_0000 } else { noted - 0x10_0000_0000 + crate::mem::SYSTEM_MAP_BASE }
}

#[cfg(all(unix, gpu_vulkan))]
#[path = "../platform/unix/framegen.rs"]
pub mod framegen;
#[cfg(gpu_metal)]
#[path = "hal/metal/framegen.rs"]
pub mod framegen;

#[cfg(all(test, gpu_vulkan))]
mod indirect_buffer_tests;
#[cfg(all(test, gpu_vulkan))]
mod write_order_tests;

#[cfg(all(test, gpu_vulkan))]
mod label_race;

#[cfg(all(test, gpu_vulkan))]
mod relative_register_tests;

#[cfg(all(test, gpu_vulkan, target_os = "linux"))]
mod relative_corpus_tests;

#[cfg(all(test, gpu_vulkan, target_os = "linux"))]
mod admission_tests;

#[cfg(gpu_vulkan)]
pub(crate) mod sample_locs;
