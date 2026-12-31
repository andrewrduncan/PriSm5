//! Optional block-local reuse of immutable dispatch-header words. The first read in each block
//! keeps the existing volatile access, and address validation is unchanged.

pub(super) fn wanted() -> bool {
    #[cfg(test)]
    if let Some(value) = TEST_MODE.with(|c| c.get()) {
        return value;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_HEADER_BLOCKS").ok().as_deref() == Some("1"))
}

#[cfg(test)]
thread_local! {
    static TEST_MODE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) fn with_mode<R>(on: bool, work: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_MODE.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(TEST_MODE.with(|c| c.replace(Some(on))));
    work()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_the_requested_mode_changes_the_translation_key() {
        use std::hash::{Hash, Hasher};
        let spec = crate::translate::Spec::compute([64, 1, 1]);
        let key = |on| {
            with_mode(on, || {
                let mut h = std::collections::hash_map::DefaultHasher::new();
                spec.hash(&mut h);
                h.finish()
            })
        };
        let old = key(false);
        assert_ne!(old, key(true));
        assert_eq!(old, key(false));
    }
}
