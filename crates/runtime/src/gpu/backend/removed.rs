//! The switches of the native/Vulkan mixed mode, which is gone. A script that still sets one
//! would test something other than it says, so the run says so or doesn't start.

/// Asked for part of the GPU work natively beside Vulkan; `DS_BACKEND=native` with it would now
/// make the whole process native.
const STAGES: &str = "DS_NATIVE_STAGES";

/// Read by nothing now: the run is the same as without them.
const IGNORED: &[&str] = &[
    "DS_COMPOSITE_EDGES",
    "DS_E2_NATIVE",
    "DS_E2_NATIVE_PREPARE",
    "DS_IMAGE_EXPORT",
    "DS_NATIVE_GFX",
    "DS_NATIVE_GFX_GFX12_OPTIMAL",
    "DS_NATIVE_GFX_GFX12_PROGRAM_CERT",
    "DS_NATIVE_GFX_GFX12_REPLACE",
    "DS_NATIVE_GFX_REPLACE_MAX",
    "DS_NATIVE_GFX_REVERIFY_EVERY",
    "DS_NATIVE_GFX_SHADOW_MAX",
    "DS_NATIVE_GFX_VERIFY",
    "DS_NATIVE_GFX_VERIFY_DUMPS",
    "DS_NATIVE_GFX_VERIFY_EVERY",
    "DS_NATIVE_GFX_VERIFY_FILL",
    "DS_NATIVE_PROGRAMS",
    "DS_NATIVE_VK_RESIDENCY",
    "DS_NATIVE_VM",
    "DS_NATIVE_VM_CHECK",
    "DS_NATIVE_WRITES",
];

/// The ignored switches set to something (`get`: a variable's value), or why the run must not
/// start. Unset and empty are the same, and an ignored switch set to 0 asked for nothing.
fn check(get: impl Fn(&str) -> Option<String>) -> Result<Vec<&'static str>, String> {
    if let Some(v) = get(STAGES).filter(|v| !v.is_empty()) {
        return Err(format!("{STAGES}={v}: native stages beside Vulkan were removed; unset it (DS_BACKEND=native runs the whole process natively)"));
    }
    Ok(IGNORED.iter().copied().filter(|name| get(name).is_some_and(|v| !v.is_empty() && v != "0")).collect())
}

/// Exits when a removed switch would change what the run tests, and logs an error for each one
/// that does nothing. Called once, as soon as the log is open: the prebuild modes end early.
pub fn check_environment() {
    match check(|name| std::env::var(name).ok()) {
        Ok(set) => {
            for name in set {
                crate::error!("{name} is set but was removed with the native/Vulkan mixed mode: it does nothing");
            }
        }
        Err(why) => {
            crate::error!("{why}");
            eprintln!("{why}");
            std::process::exit(3);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with(set: &'static [(&'static str, &'static str)]) -> Result<Vec<&'static str>, String> {
        check(|name| set.iter().find(|(n, _)| *n == name).map(|(_, v)| v.to_string()))
    }

    #[test]
    fn a_mixed_mode_run_is_refused() {
        for v in ["compute", "none", "0"] {
            assert!(check(|n| (n == STAGES).then(|| v.to_string())).is_err());
        }
        assert_eq!(with(&[(STAGES, "")]), Ok(vec![]));
        assert_eq!(with(&[]), Ok(vec![]));
    }

    #[test]
    fn removed_switches_that_ask_for_something_are_named() {
        assert_eq!(with(&[("DS_NATIVE_VM", "1"), ("DS_NATIVE_GFX", "0"), ("DS_IMAGE_EXPORT", "")]), Ok(vec!["DS_NATIVE_VM"]));
    }
}
