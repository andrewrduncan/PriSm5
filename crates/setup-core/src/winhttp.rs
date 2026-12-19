//! HTTPS requests through Windows' own WinHTTP (no HTTP library of our own): a GET whose body
//! comes in pieces, and a download into a file that goes on from where an earlier try stopped
//! (`download`). Only https, or http to this computer's own address for tests. The address checks
//! are plain text and built everywhere; the requests are Windows only.

use std::path::Path;
use std::sync::atomic::AtomicU64;

/// The user agent the requests name.
pub const USER_AGENT: &str = concat!("PriSm5-OS/", env!("CARGO_PKG_VERSION"));

/// The answer's status, and for a range the first byte it holds.
pub struct Answer {
    pub status: u32,
    pub range_start: Option<u64>,
}

/// Where a GET's body goes, in pieces, with the answer.
pub type Sink<'a> = dyn FnMut(&Answer, &[u8]) -> Result<(), String> + 'a;

/// Whether `url` names this computer itself (tests only).
pub fn local(url: &str) -> bool {
    let rest = url.strip_prefix("http://").or_else(|| url.strip_prefix("https://")).unwrap_or("");
    let host = rest.split(['/', '?']).next().unwrap_or("");
    let host = host.rsplit_once(':').filter(|(h, p)| !h.is_empty() && p.chars().all(|c| c.is_ascii_digit())).map_or(host, |(h, _)| h);
    matches!(host.to_ascii_lowercase().as_str(), "127.0.0.1" | "localhost" | "[::1]")
}

/// The first byte of a `Content-Range: bytes <first>-<last>/<size>` header.
pub fn content_range_start(v: &str) -> Option<u64> {
    v.trim().strip_prefix("bytes ")?.split('-').next()?.trim().parse().ok()
}

/// Downloads `url` (`size` bytes) into `part`, going on from what an earlier try left there when
/// the server sends that range (and starting again when it sends the whole); `done` counts the
/// bytes in `part`.
#[cfg(windows)]
pub fn download(url: &str, part: &Path, size: u64, done: &AtomicU64) -> Result<(), String> {
    use std::io::{Seek, SeekFrom, Write};
    use std::sync::atomic::Ordering::Relaxed;
    let io = |e: std::io::Error| format!("the download: {e}");
    for _ in 0..2 {
        let mut f = std::fs::OpenOptions::new().create(true).write(true).truncate(false).open(part).map_err(io)?;
        let mut have = f.seek(SeekFrom::End(0)).map_err(io)?;
        if have >= size {
            f.set_len(0).map_err(io)?;
            have = f.seek(SeekFrom::Start(0)).map_err(io)?;
        }
        let from = have;
        let mut first = true;
        let status = get(url, from, "application/octet-stream", &mut |a, b| {
            if first {
                first = false;
                if a.status == 200 && have > 0 {
                    f.set_len(0).map_err(io)?;
                    have = f.seek(SeekFrom::Start(0)).map_err(io)?;
                }
                if a.status == 206 && a.range_start != Some(from) {
                    return Err(format!("the server sent another part of the file ({:?} for {from})", a.range_start));
                }
            }
            if a.status != 200 && a.status != 206 {
                return Ok(());
            }
            have += b.len() as u64;
            if have > size {
                return Err("the download is larger than announced".into());
            }
            f.write_all(b).map_err(io)?;
            done.store(have, Relaxed);
            Ok(())
        })?;
        f.sync_all().map_err(io)?;
        drop(f);
        match status {
            200 | 206 if have == size => return Ok(()),
            200 | 206 => return Err(format!("the download stopped at {} of {} MB", have >> 20, size >> 20)),
            // (What is there no longer fits the file on the server: once more from the start.)
            416 => {
                let _ = std::fs::remove_file(part);
            }
            s => return Err(format!("the download answered {s}")),
        }
    }
    Err("the download could not be resumed".into())
}

/// Not on this system: WinHTTP is Windows'.
#[cfg(not(windows))]
pub fn download(_url: &str, _part: &Path, _size: u64, _done: &AtomicU64) -> Result<(), String> {
    Err("downloads are made on Windows only".into())
}

#[cfg(windows)]
fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

#[cfg(windows)]
struct H(*mut core::ffi::c_void);

#[cfg(windows)]
impl Drop for H {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { windows_sys::Win32::Networking::WinHttp::WinHttpCloseHandle(self.0) };
        }
    }
}

#[cfg(windows)]
fn failed(what: &str) -> String {
    format!("{what} failed ({})", std::io::Error::last_os_error())
}

/// GET `url` (https, or http to this computer's own address for tests), from byte `from` on (a
/// range) when not 0: its status code; its body goes to `sink` in pieces, with the answer.
#[cfg(windows)]
pub fn get(url: &str, from: u64, accept: &str, sink: &mut Sink) -> Result<u32, String> {
    use windows_sys::Win32::Networking::WinHttp::*;
    let w = wide(url);
    let mut host = vec![0u16; 256];
    let mut path = vec![0u16; 4096];
    let mut extra = vec![0u16; 4096];
    let mut uc = URL_COMPONENTS {
        dwStructSize: std::mem::size_of::<URL_COMPONENTS>() as u32,
        lpszHostName: host.as_mut_ptr(),
        dwHostNameLength: host.len() as u32,
        lpszUrlPath: path.as_mut_ptr(),
        dwUrlPathLength: path.len() as u32,
        lpszExtraInfo: extra.as_mut_ptr(),
        dwExtraInfoLength: extra.len() as u32,
        ..Default::default()
    };
    if unsafe { WinHttpCrackUrl(w.as_ptr(), 0, 0, &mut uc) } == 0 {
        return Err(format!("not an address: {url}"));
    }
    let host_s = String::from_utf16_lossy(&host[..uc.dwHostNameLength as usize]);
    let secure = uc.nScheme == WINHTTP_INTERNET_SCHEME_HTTPS;
    let is_local = matches!(host_s.to_ascii_lowercase().as_str(), "127.0.0.1" | "localhost" | "::1" | "[::1]");
    if !secure && !(uc.nScheme == WINHTTP_INTERNET_SCHEME_HTTP && is_local) {
        return Err(format!("not a secure address: {url}"));
    }
    let mut object: Vec<u16> = path[..uc.dwUrlPathLength as usize].to_vec();
    object.extend_from_slice(&extra[..uc.dwExtraInfoLength as usize]);
    object.push(0);
    let host_w = wide(&host_s);
    unsafe {
        let agent = wide(USER_AGENT);
        let s = H(WinHttpOpen(agent.as_ptr(), WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, std::ptr::null(), std::ptr::null(), 0));
        if s.0.is_null() {
            return Err(failed("WinHttpOpen"));
        }
        WinHttpSetTimeouts(s.0, 15_000, 15_000, 30_000, 60_000);
        let c = H(WinHttpConnect(s.0, host_w.as_ptr(), uc.nPort, 0));
        if c.0.is_null() {
            return Err(failed("connecting"));
        }
        let verb = wide("GET");
        let r = H(WinHttpOpenRequest(c.0, verb.as_ptr(), object.as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), if secure { WINHTTP_FLAG_SECURE } else { 0 }));
        if r.0.is_null() {
            return Err(failed("the request"));
        }
        if !secure {
            // (A test server's answer is not followed anywhere else.)
            let never = WINHTTP_OPTION_REDIRECT_POLICY_NEVER;
            WinHttpSetOption(r.0, WINHTTP_OPTION_REDIRECT_POLICY, &never as *const u32 as *const _, 4);
        }
        let mut headers = format!("Accept: {accept}\r\n");
        if from > 0 {
            headers += &format!("Range: bytes={from}-\r\n");
        }
        let hw = wide(&headers);
        WinHttpAddRequestHeaders(r.0, hw.as_ptr(), u32::MAX, WINHTTP_ADDREQ_FLAG_ADD);
        if WinHttpSendRequest(r.0, std::ptr::null(), 0, std::ptr::null(), 0, 0, 0) == 0 {
            return Err(failed("sending the request"));
        }
        if WinHttpReceiveResponse(r.0, std::ptr::null_mut()) == 0 {
            return Err(failed("the answer"));
        }
        let mut status = 0u32;
        let mut len = 4u32;
        if WinHttpQueryHeaders(r.0, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, std::ptr::null(), &mut status as *mut u32 as *mut _, &mut len, std::ptr::null_mut()) == 0 {
            return Err(failed("the answer's status"));
        }
        let mut range_start = None;
        if status == 206 {
            let mut buf = vec![0u16; 128];
            let mut len = (buf.len() * 2) as u32;
            if WinHttpQueryHeaders(r.0, WINHTTP_QUERY_CONTENT_RANGE, std::ptr::null(), buf.as_mut_ptr() as *mut _, &mut len, std::ptr::null_mut()) != 0 {
                range_start = content_range_start(&String::from_utf16_lossy(&buf[..(len / 2) as usize]));
            }
        }
        let answer = Answer { status, range_start };
        let mut buf = vec![0u8; 1 << 16];
        loop {
            let mut n = 0u32;
            if WinHttpReadData(r.0, buf.as_mut_ptr() as *mut _, buf.len() as u32, &mut n) == 0 {
                return Err(failed("reading the answer"));
            }
            if n == 0 {
                break;
            }
            sink(&answer, &buf[..n as usize])?;
        }
        Ok(status)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_addresses_and_ranges() {
        assert!(local("http://127.0.0.1:8765/latest.json"));
        assert!(local("https://localhost/x"));
        assert!(local("http://[::1]:80/x"));
        assert!(!local("https://api.github.com/repos/x"));
        assert!(!local("https://127.0.0.1.example.com/x"));
        assert!(!local("http://evil.com/127.0.0.1"));
        assert_eq!(content_range_start("bytes 1000-1999/5000"), Some(1000));
        assert_eq!(content_range_start("bytes */5000"), None);
        assert!(USER_AGENT.starts_with("PriSm5-OS/"));
    }
}
