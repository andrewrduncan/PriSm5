//! The system's file manager and browser: a folder opened, a file shown in its folder, a web page.

use std::path::Path;
use std::process::Command;

/// Opens `p` (a folder in the file manager, a file with its program, or a URL in the browser).
pub fn open(p: impl AsRef<std::ffi::OsStr>) -> std::io::Result<()> {
    #[cfg(windows)]
    let mut c = {
        let mut c = Command::new("explorer.exe");
        c.arg(p.as_ref());
        c
    };
    #[cfg(target_os = "macos")]
    let mut c = {
        let mut c = Command::new("/usr/bin/open");
        c.arg(p.as_ref());
        c
    };
    #[cfg(all(unix, not(target_os = "macos")))]
    let mut c = {
        let mut c = Command::new("xdg-open");
        c.arg(p.as_ref());
        c
    };
    c.spawn().map(|_| ())
}

/// Shows `item` selected in its folder (where the file manager can; else opens the folder).
pub fn reveal(item: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        return Command::new("explorer.exe").raw_arg(format!("/select,\"{}\"", item.display())).spawn().map(|_| ());
    }
    #[cfg(target_os = "macos")]
    {
        return Command::new("/usr/bin/open").arg("-R").arg(item).spawn().map(|_| ());
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        open(item.parent().unwrap_or(item))
    }
}
