//! How translated programs reach the zero page, the guest page table and the mirror. Where Vulkan
//! runs they are handed one address, the block's (`block`), as a start value with every dispatch and draw
//! (push constants, `rdna::translate::set_base_push`): no address stands in a program or its key,
//! whatever addresses the driver gives the buffers in a session. Long programs read them anew from
//! their data's header on RADV, whose compiler may spill a start value and can't make it anew (the
//! fault `rdna`'s `FRESH_HEADER_INSTS` avoids), until they have a way of their own.
//!
//! (Until 2026-12-23 the buffers were also asked for at the addresses of earlier sessions, by
//! Vulkan's capture and replay of device addresses, so that programs could hold them as
//! constants; `DS_FIXED_ADDRS` chose that and `DS_BASE_PUSH=0` the header instead. Both are gone:
//! one way, the handed-in one, Andrew 2026-12-23.)
//!
//! Metal, which has no start values yet, reads the bases from the header as it always has.
//! (The module keeps its name for its callers.)

/// The removed switches still set in `fixed` (`DS_FIXED_ADDRS`) and `push` (`DS_BASE_PUSH`), for a
/// line in the log: a launch asking for a way that no longer exists runs the handed-in one.
fn removed_switches(fixed: Option<&str>, push: Option<&str>) -> Vec<&'static str> {
    let mut out = Vec::new();
    if fixed.is_some() {
        out.push("DS_FIXED_ADDRS");
    }
    if push == Some("0") {
        out.push("DS_BASE_PUSH=0");
    }
    out
}

/// Tells the translator how programs reach the bases: after the device and the mirror are made,
/// before the first translation.
pub fn init() {
    let gone = removed_switches(std::env::var("DS_FIXED_ADDRS").ok().as_deref(), std::env::var("DS_BASE_PUSH").ok().as_deref());
    if !gone.is_empty() {
        crate::warn!("gpu: {} no longer exist{}: ignored (programs are handed the base addresses)", gone.join(" and "), if gone.len() == 1 { "s" } else { "" });
    }
    // (Not on Metal until someone has run it there.)
    #[cfg(not(gpu_vulkan))]
    if std::env::var("DS_BASE_PUSH").is_ok_and(|v| v == "1") {
        crate::warn!("gpu: DS_BASE_PUSH=1 is for Vulkan alone so far: not taken");
    }
    #[cfg(gpu_vulkan)]
    {
        let b = base_push_for(super::vk::driver_radv());
        crate::info!("gpu: programs take the base addresses as start values{}", if b.long_from_header { "; long programs read them anew from their header (RADV)" } else { "" });
        rdna::translate::set_base_push(b);
    }
    // (One line names the session's form, so that no launch is counted for the wrong one.)
    if rdna::translate::base_push().is_none() {
        crate::info!("gpu: programs load the base addresses from their data's header");
    }
    SETTLED.store(true, std::sync::atomic::Ordering::Release);
}

/// How the bases are pushed on a driver: long programs keep their header reads anew on RADV, whose
/// compiler may spill a start value and can't make it anew (the fault `FRESH_HEADER_INSTS` avoids).
fn base_push_for(radv: bool) -> rdna::translate::BasePush {
    rdna::translate::BasePush { long_from_header: radv && long_header_wanted() }
}

/// `DS_LONG_HEADER=0`: long programs take the start values too on RADV (a test of whether the
/// fault `FRESH_HEADER_INSTS` avoids is still there, ARCH-IR 2026-12-23; part of every key).
fn long_header_wanted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_LONG_HEADER").ok().as_deref() != Some("0"))
}

/// Whether [`init`] has run: from then on a spec's key is what it stays (how programs reach the
/// bases is part of it, `rdna::translate::Spec`'s hash). `precompile`'s workers wait for it
/// (sw3 / sw4, 2026-12-20: the pipelines ahead listed 0 jobs, their keys made 0.9 s before the
/// form was set).
pub fn settled() -> bool {
    SETTLED.load(std::sync::atomic::Ordering::Acquire)
}

static SETTLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_programs_read_the_bases_from_their_header_on_radv_alone() {
        assert!(base_push_for(true).long_from_header);
        assert!(!base_push_for(false).long_from_header);
    }

    /// The removed ways are named in the log when a launch still asks for them, and nothing else.
    #[test]
    fn the_removed_switches_are_named_and_nothing_else() {
        assert!(removed_switches(None, None).is_empty());
        assert!(removed_switches(None, Some("1")).is_empty());
        assert_eq!(removed_switches(Some("1"), None), ["DS_FIXED_ADDRS"]);
        assert_eq!(removed_switches(Some("bench"), Some("0")), ["DS_FIXED_ADDRS", "DS_BASE_PUSH=0"]);
    }
}
