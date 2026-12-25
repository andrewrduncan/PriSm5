//! `sceHttpUriParse` (libSceHttp): a web address split into its parts. No connection is needed for
//! it; titles split the addresses of their services before they find the console offline. The
//! results follow what a console returns for each address in the tests.

use crate::hle::Registry;
use crate::{reg, sysv};

const OUT_OF_MEMORY: u32 = 0x8043_1022;
const INVALID_VALUE: u32 = 0x8043_11FE;
const INVALID_URL: u32 = 0x8043_3060;

/// The caller's structure (0x50 bytes): each part a string in the caller's pool.
#[repr(C)]
struct UriElement {
    opaque: i32,
    parts: [*const u8; 7],
    port: u16,
    reserved: [u8; 10],
}

/// An address split: scheme, user, password, host, path, query (from its '?'), fragment (from
/// its '#').
#[derive(Debug, PartialEq)]
struct Split<'a> {
    /// No "//" before the host.
    opaque: bool,
    port: u16,
    parts: [&'a [u8]; 7],
}

/// The first `f` bytes of `s`, and the rest.
fn run(s: &[u8], f: impl Fn(u8) -> bool) -> (&[u8], &[u8]) {
    s.split_at(s.iter().position(|&c| !f(c)).unwrap_or(s.len()))
}

/// None: refused (`INVALID_URL`): a bracketed host or a port that is none.
fn split(url: &[u8]) -> Option<Split<'_>> {
    const NONE: &[u8] = &[];
    // (A digit begins no scheme.)
    let (scheme, rest) = match run(url, |c| c.is_ascii_alphanumeric() || b"+-.".contains(&c)) {
        (s, [b':', rest @ ..]) if s.first().is_some_and(|c| !c.is_ascii_digit()) => (s, rest),
        _ => (NONE, url),
    };
    let (opaque, rest) = rest.strip_prefix(b"//").map_or((true, rest), |r| (false, r));
    // The user and password end at the first '@', if only their own characters come before it.
    let (user, password, rest) = match run(rest, |c| c.is_ascii_alphanumeric() || b"-._~%!$&'()*+,;=:".contains(&c)) {
        (info, [b'@', rest @ ..]) => {
            let (user, password) = run(info, |c| c != b':');
            (user, password.get(1..).unwrap_or_default(), rest)
        }
        _ => (NONE, NONE, rest),
    };
    // The host ends at the first character it cannot hold; the path begins there.
    let named = |c: u8| c.is_ascii_alphanumeric() || b"-_.".contains(&c);
    let (host, rest) = match rest {
        [b'[', inside @ ..] => match run(inside, |c| named(c) || c == b':') {
            (host, [b']', rest @ ..]) => (host, rest),
            _ => return None,
        },
        [b'.', ..] => (NONE, rest),
        _ => run(rest, named),
    };
    let begins = |with: &[u8]| scheme.get(..with.len()).is_some_and(|s| s.eq_ignore_ascii_case(with));
    let usual = if begins(b"https") { 443 } else if begins(b"http") { 80 } else { 0 };
    let (port, rest) = match rest {
        [b':', rest @ ..] => {
            let (digits, rest) = run(rest, |c| c.is_ascii_digit());
            let port = digits.iter().take(6).fold(0u32, |p, c| p * 10 + (c - b'0') as u32);
            if digits.len() > 5 || port > 0x1_0000 || !matches!(rest, [] | [b'/', ..]) {
                return None;
            }
            // (65536 is taken, and reads 0.)
            (if digits.is_empty() { usual } else { port as u16 }, rest)
        }
        _ => (usual, rest),
    };
    let (path, rest) = run(rest, |c| c != b'?' && c != b'#');
    let (query, fragment) = run(rest, |c| c != b'#');
    Some(Split { opaque, port, parts: [scheme, user, password, host, path, query, fragment] })
}

/// A path without its "." and ".." segments; one at the very end, and all of a path that does not
/// begin with '/', stay.
fn sweep(path: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(path.len());
    let mut rest = path;
    if !path.starts_with(b"/") {
        return path.to_vec();
    }
    while !rest.is_empty() {
        if rest.starts_with(b"/./") {
            rest = &rest[2..];
        } else if rest.starts_with(b"/../") {
            out.truncate(out.iter().rposition(|&c| c == b'/').unwrap_or(0));
            rest = &rest[3..];
        } else {
            let n = 1 + run(&rest[1..], |c| c != b'/').0.len();
            out.extend_from_slice(&rest[..n]);
            rest = &rest[n..];
        }
    }
    out
}

sysv! {
    /// `need`: the bytes of pool all parts take with their ends (the path as it came). Without
    /// `out` or `pool` only that is answered. A pool too small gets the first parts that fit.
    fn sceHttpUriParse(out: *mut UriElement, url: *const u8, pool: *mut u8, need: *mut u64, size: u64) -> i32 {
        if url.is_null() { return INVALID_URL as i32; }
        if (out.is_null() || pool.is_null()) && need.is_null() { return INVALID_VALUE as i32; }
        // (A copy: the pool may hold the address itself.)
        let url = std::ffi::CStr::from_ptr(url.cast()).to_bytes().to_vec();
        let Some(s) = split(&url) else { return INVALID_URL as i32 };
        let total: u64 = s.parts.iter().map(|p| p.len() as u64 + 1).sum();
        if !out.is_null() && !pool.is_null() {
            let path = sweep(s.parts[4]);
            let mut e = UriElement { opaque: s.opaque as i32, parts: [std::ptr::null(); 7], port: s.port, reserved: [0; 10] };
            let mut at = 0u64;
            for (i, part) in s.parts.iter().enumerate() {
                let room = part.len() as u64 + 1;
                if at + room > size { return OUT_OF_MEMORY as i32; }
                let part = if i == 4 { &path[..] } else { part };
                let to = pool.add(at as usize);
                std::ptr::copy_nonoverlapping(part.as_ptr(), to, part.len());
                *to.add(part.len()) = 0;
                e.parts[i] = to;
                at += room;
            }
            out.write_unaligned(e);
        }
        if !need.is_null() { *need = total; }
        0
    }
}

pub fn register(r: &mut Registry) {
    reg!(r, "libSceHttp", [sceHttpUriParse]);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a title gets: result, needed bytes, and the element with its parts as text.
    fn parse(url: &str, size: u64) -> (u32, u64, Option<(i32, u16, [String; 7])>) {
        let url = std::ffi::CString::new(url).unwrap();
        let (mut pool, mut need) = ([0xA5u8; 256], 77u64);
        let mut e = UriElement { opaque: -1, parts: [std::ptr::null(); 7], port: 7, reserved: [0; 10] };
        let r = unsafe { sceHttpUriParse(&mut e, url.as_ptr().cast(), pool.as_mut_ptr(), &mut need, size) } as u32;
        let parts = || e.parts.map(|p| unsafe { std::ffi::CStr::from_ptr(p.cast()) }.to_str().unwrap().to_owned());
        (r, need, (r == 0).then(|| (e.opaque, e.port, parts())))
    }

    #[test]
    fn addresses_split_as_on_the_console() {
        assert_eq!(std::mem::size_of::<UriElement>(), 0x50);
        // (Address, opaque, port, scheme, user, password, host, path, query, fragment.)
        let rows: &[(&str, i32, u16, [&str; 7])] = &[
            ("http://user:pw@host:81/p?q#f", 0, 81, ["http", "user", "pw", "host", "/p", "?q", "#f"]),
            ("http://bad host/", 0, 80, ["http", "", "", "bad", " host/", "", ""]),
            ("not a url", 1, 0, ["", "", "", "not", " a url", "", ""]),
            ("mailto:x", 1, 0, ["mailto", "", "", "x", "", "", ""]),
            ("http:", 1, 80, ["http", "", "", "", "", "", ""]),
            ("//host/x", 0, 0, ["", "", "", "host", "/x", "", ""]),
            ("", 1, 0, ["", "", "", "", "", "", ""]),
            ("?q", 1, 0, ["", "", "", "", "", "?q", ""]),
            ("http://host:65536/", 0, 0, ["http", "", "", "host", "/", "", ""]),
            ("http://h:0080/", 0, 80, ["http", "", "", "h", "/", "", ""]),
            ("http://host:/", 0, 80, ["http", "", "", "host", "/", "", ""]),
            ("http://[::1]x/", 0, 80, ["http", "", "", "::1", "x/", "", ""]),
            ("http://u@[::1]:8/", 0, 8, ["http", "u", "", "::1", "/", "", ""]),
            ("http://u@h@i/", 0, 80, ["http", "u", "", "h", "@i/", "", ""]),
            ("http://u s@h/", 0, 80, ["http", "", "", "u", " s@h/", "", ""]),
            ("http://u:p:q@h/", 0, 80, ["http", "u", "p:q", "h", "/", "", ""]),
            ("http://.a/", 0, 80, ["http", "", "", "", ".a/", "", ""]),
            ("1x://h/", 1, 0, ["", "", "", "1x", "//h/", "", ""]),
            ("s:x://h/p", 1, 0, ["s", "", "", "x", "//h/p", "", ""]),
            ("HTTPSx://h/", 0, 443, ["HTTPSx", "", "", "h", "/", "", ""]),
            ("http://h/p?q#f#g", 0, 80, ["http", "", "", "h", "/p", "?q", "#f#g"]),
            ("http://h/p#f?q", 0, 80, ["http", "", "", "h", "/p", "", "#f?q"]),
        ];
        for (url, opaque, port, parts) in rows {
            let need = parts.iter().map(|p| p.len() as u64 + 1).sum();
            assert_eq!(parse(url, 256), (0, need, Some((*opaque, *port, parts.map(str::to_owned)))), "{url}");
            assert_eq!(parse(url, need - 1), (OUT_OF_MEMORY, 77, None), "{url}: a byte short");
        }
        for url in ["http://[::1/", "http://[a b]/", "http://host:80a/", "http://h:65537/", "http://h:000080/", "http://h:80?q", "http://h: 80/", "http://h:80:81/", "http://[::1]:8a/"] {
            assert_eq!(parse(url, 256), (INVALID_URL, 77, None), "{url}");
        }
    }

    #[test]
    fn paths_are_swept_and_a_short_pool_gets_what_fits() {
        for (path, swept) in [("/a/..", "/a/.."), ("/a/.", "/a/."), ("/a/b/../../..", "/.."), ("/../../a", "/a"), ("/a//b/../c", "/a//c"), ("/a/.../../b", "/a/b"), ("/./a/../b/", "/b/"), ("./a/../b", "./a/../b")] {
            assert_eq!(sweep(path.as_bytes()), swept.as_bytes(), "{path}");
        }
        for (size, written) in [(16usize, 16), (8, 5), (1, 0), (0, 0)] {
            let mut pool = [0xA5u8; 64];
            let mut e = UriElement { opaque: 0, parts: [std::ptr::null(); 7], port: 0, reserved: [0; 10] };
            let r = unsafe { sceHttpUriParse(&mut e, c"http://user@host:81/p?q#f".as_ptr().cast(), pool.as_mut_ptr(), std::ptr::null_mut(), size as u64) };
            assert_eq!((r as u32, pool.iter().filter(|&&b| b != 0xA5).count()), (OUT_OF_MEMORY, written), "{size}");
        }
        // Only the size asked for; and nothing to answer into.
        let mut need = 0;
        let ask = |need: *mut u64| unsafe { sceHttpUriParse(std::ptr::null_mut(), c"http://h/".as_ptr().cast(), std::ptr::null_mut(), need, 0) } as u32;
        assert_eq!((ask(&mut need), need, ask(std::ptr::null_mut())), (0, 13, INVALID_VALUE));
    }
}
