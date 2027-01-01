//! Network, PSN (Np*) and system dialogs, emulating an offline console:
//! the user is signed out of PSN, the network is disconnected, and dialogs
//! complete immediately (their text is logged).

use crate::hle::{Registry, cstr};
use super::local_net;
use crate::{fixed, reg, sysv};
use std::sync::atomic::{AtomicI32, Ordering};

pub const NP_ERROR_SIGNED_OUT: u32 = 0x8055_0006;
const NET_ERROR_ENETDOWN: u32 = 0x8041_0132;
const NET_ERROR_EBADF: u32 = 0x8041_0109;
const NETCTL_ERROR_NOT_CONNECTED: u32 = 0x8041_2108;
/// SCE_NET_CTL_ERROR_NOT_AVAIL (name from memory, not from a Sony header): the asked information
/// does not exist now. A title (2026-12-25) takes exactly this answer for the IP address when it
/// plays locally and goes on with 127.0.0.1; any other error there ends it ('DEV ERROR').
const NETCTL_ERROR_NOT_AVAIL: u32 = 0x8041_2109;

/// `sceNetCtlGetInfo`'s answer offline for information code `code`: what only a connection gives
/// (IP address 14, netmask 15, default route 16, primary and secondary DNS 17, 18) is not
/// available; the rest stays "not connected", as before.
fn netctl_info_answer(code: i32) -> u32 {
    if (14..=18).contains(&code) { NETCTL_ERROR_NOT_AVAIL } else { NETCTL_ERROR_NOT_CONNECTED }
}
const HTTP_ERROR_NETWORK: u32 = 0x8043_1063;
const DIALOG_FINISHED: i32 = 3;

static NEXT_ID: AtomicI32 = AtomicI32::new(1);
fn next_id() -> i32 {
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

static NET_ERRNO: AtomicI32 = AtomicI32::new(0);
/// The console's Ethernet address (`sceNetGetMacAddress`): locally administered (bit 1 of the
/// first byte), so it can be no real adapter's.
const CONSOLE_MAC: [u8; 6] = [0x02, 0x50, 0x53, 0x35, 0x00, 0x01];
/// SCE_NET_ERROR_EINVAL and _ENOSPC (0x804101xx + the BSD errno).
const NET_ERROR_EINVAL: i32 = 0x8041_0116u32 as i32;
const NET_ERROR_ENOSPC: i32 = 0x8041_011Cu32 as i32;

sysv! {
    // ---- libSceNpManager
    fn sceNpGetState(user: i32, state: *mut i32) -> i32 {
        if !state.is_null() { *state = 1; } // SIGNED_OUT
        0
    }
    fn sceNpGetGamePresenceStatus(user: i32, status: *mut i32) -> i32 {
        if !status.is_null() { *status = 0; }
        0
    }
    fn sceNpCreateAsyncRequest(param: *const u8) -> i32 { next_id() }
    fn sceNpPollAsync(req: i32, result: *mut i32) -> i32 {
        if !result.is_null() { *result = NP_ERROR_SIGNED_OUT as i32; }
        0 // finished
    }
    fn sceNpCheckPlus(req: i32, param: *const u8, result: *mut u8) -> i32 {
        if !result.is_null() { *result = 0; } // authorized = false
        0
    }
    fn sceNpRegisterStateCallback(cb: u64, arg: u64) -> i32 { 1 }
    fn sceNpRegisterGamePresenceCallback(cb: u64, arg: u64) -> i32 { 1 }
    fn sceNpRegisterPlusEventCallback(cb: u64, arg: u64) -> i32 { 0 }

    // ---- libSceNpCommon
    fn sceNpCmpNpId(a: *const u8, b: *const u8) -> i32 {
        if a.is_null() || b.is_null() { return 0x8055_0003u32 as i32; }
        let x = std::slice::from_raw_parts(a, 16);
        let y = std::slice::from_raw_parts(b, 16);
        if x == y { 0 } else { 0x8055_0009u32 as i32 }
    }
    fn sceNpCmpOnlineId(a: *const u8, b: *const u8) -> i32 {
        if a.is_null() || b.is_null() { return 0x8055_0003u32 as i32; }
        let x = std::slice::from_raw_parts(a, 16);
        let y = std::slice::from_raw_parts(b, 16);
        if x == y { 0 } else { 0x8055_0009u32 as i32 }
    }

    // ---- libSceNpTrophy
    fn sceNpTrophyCreateContext(ctx: *mut i32, user: i32, label: u32, opts: u64) -> i32 {
        if !ctx.is_null() { *ctx = 1; }
        0
    }
    fn sceNpTrophyCreateHandle(h: *mut i32) -> i32 {
        if !h.is_null() { *h = next_id(); }
        0
    }
    fn sceNpTrophyUnlockTrophy(ctx: i32, h: i32, trophy: i32, platinum: *mut i32) -> i32 {
        crate::info!("trophy {trophy} unlocked (recorded locally only)");
        if !platinum.is_null() { *platinum = -1; }
        0
    }
    fn sceNpTrophyGetGameInfo(ctx: i32, h: i32, details: *mut u8, data: *mut u8) -> i32 {
        if !details.is_null() { let size = *(::platform::guestspace::host(details as u64) as *const u64); std::ptr::write_bytes(details.add(8), 0, (size as usize).saturating_sub(8).min(0x1000)); }
        if !data.is_null() { let size = *(::platform::guestspace::host(data as u64) as *const u64); std::ptr::write_bytes(data.add(8), 0, (size as usize).saturating_sub(8).min(0x1000)); }
        0
    }
    fn sceNpTrophyGetTrophyInfo(ctx: i32, h: i32, trophy: i32, details: *mut u8, data: *mut u8) -> i32 {
        if !details.is_null() { let size = *(::platform::guestspace::host(details as u64) as *const u64); std::ptr::write_bytes(details.add(8), 0, (size as usize).saturating_sub(8).min(0x1000)); }
        if !data.is_null() { let size = *(::platform::guestspace::host(data as u64) as *const u64); std::ptr::write_bytes(data.add(8), 0, (size as usize).saturating_sub(8).min(0x1000)); }
        0
    }

    fn ds_np_trophy2_destroy(id: i32) -> i32 { 0 }
    /// Unlock notifications: no trophy unlocks offline, so the callback is never called.
    fn sceNpTrophy2RegisterUnlockCallback(callback: u64, userdata: u64) -> i32 { 0 }
    /// No trophy list is read offline: no entries.
    fn sceNpTrophy2GetTrophyInfoArray(ctx: i32, handle: i32, offset: u32, limit: u32, details: u64, data: u64, count: *mut u32) -> i32 {
        if count.is_null() { return 0x8055_1604u32 as i32; } // SCE_NP_TROPHY_ERROR_INVALID_ARGUMENT
        *count = 0;
        0
    }
    /// A trophy's details and the player's state of it, from the game's own trophy set and the
    /// unlocks kept here (`achievements`); nothing is unlocked by asking.
    fn sceNpTrophy2GetTrophyInfo(ctx: i32, handle: i32, trophy: i32, details: *mut u8, data: *mut u8) -> i32 {
        if details.is_null() && data.is_null() { return 0x8055_1604u32 as i32; } // INVALID_ARGUMENT
        let Some((t, unlocked)) = u32::try_from(trophy).ok().and_then(crate::achievements::get) else {
            return 0x8055_160Au32 as i32; // INVALID_TROPHY_ID
        };
        if !details.is_null() {
            let d = trophy_details(&t);
            std::ptr::copy_nonoverlapping(d.as_ptr(), ::platform::guestspace::host(details as u64) as *mut u8, d.len());
        }
        if !data.is_null() {
            let d = trophy_data(&t, unlocked);
            std::ptr::copy_nonoverlapping(d.as_ptr(), ::platform::guestspace::host(data as u64) as *mut u8, d.len());
        }
        0
    }
    /// The game's trophy totals and unlocks by grade, from the trophies kept here
    /// (`achievements`): GameDetails {u32 groups, trophies, platinum, gold, silver, bronze,
    /// char title[128]}, GameData {u32 unlocked, platinum, gold, silver, bronze, percent}.
    fn sceNpTrophy2GetGameInfo(ctx: i32, handle: i32, details: *mut u32, data: *mut u32) -> i32 {
        if details.is_null() && data.is_null() { return 0x8055_1604u32 as i32; } // INVALID_ARGUMENT
        let c: Vec<(u32, u32)> = ['P', 'G', 'S', 'B'].iter().map(|&g| crate::achievements::count(g)).collect();
        let (unlocked, all) = c.iter().fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        if !details.is_null() {
            std::ptr::write_bytes(::platform::guestspace::host(details as u64) as *mut u8, 0, 24 + 128);
            *details.add(1) = all;
            for (k, v) in c.iter().enumerate() { *details.add(2 + k) = v.1; }
        }
        if !data.is_null() {
            *data = unlocked;
            for (k, v) in c.iter().enumerate() { *data.add(1 + k) = v.0; }
            *data.add(5) = if all == 0 { 0 } else { unlocked * 100 / all };
        }
        0
    }
    /// The library's timeout tick: no request is pending offline.
    fn sceNpWebApi2CheckTimeout() {}
    /// No authorization code for a signed-out user (as sceNpAuthGetAuthorizationCode); the
    /// outputs (code 136 bytes, issuer id) cleared.
    fn sceNpAuthGetAuthorizationCodeV3(req: i32, param: *const u8, code: *mut u8, issuer: *mut i32) -> i32 {
        if !code.is_null() { std::ptr::write_bytes(code, 0, 136); }
        if !issuer.is_null() { *issuer = 0; }
        NP_ERROR_SIGNED_OUT as i32
    }
    /// The console's user has no PSN account (the same answer as sceNpGetState's signed out).
    fn sceNpHasSignedUp(user: i32, out: *mut u8) -> i32 {
        if out.is_null() { return 0x8055_0003u32 as i32; } // SCE_NP_ERROR_INVALID_ARGUMENT
        *out = 0;
        0
    }

    // ---- libSceNpWebApi / Auth
    fn sceNpWebApiInitialize(http_ctx: i32, pool: u64) -> i32 { next_id() }
    fn sceNpAuthCreateAsyncRequest(param: *const u8) -> i32 { next_id() }
    fn sceNpAuthPollAsync(req: i32, result: *mut i32) -> i32 {
        if !result.is_null() { *result = NP_ERROR_SIGNED_OUT as i32; }
        0
    }

    // ---- libSceNet
    fn sceNetErrnoLoc() -> *mut i32 { NET_ERRNO.as_ptr() }
    fn sceNetHtons(v: u16) -> u16 { v.swap_bytes() }
    fn sceNetNtohs(v: u16) -> u16 { v.swap_bytes() }
    fn sceNetHtonl(v: u32) -> u32 { v.swap_bytes() }
    fn sceNetNtohl(v: u32) -> u32 { v.swap_bytes() }
    fn sceNetInetPton(af: i32, src: *const u8, dst: *mut u8) -> i32 {
        if af != 2 { return 0; }
        match cstr(src).parse::<std::net::Ipv4Addr>() {
            Ok(a) => { std::ptr::copy_nonoverlapping(a.octets().as_ptr(), dst, 4); 1 }
            Err(_) => 0,
        }
    }
    fn sceNetInetNtop(af: i32, src: *const u8, dst: *mut u8, size: u32) -> *mut u8 {
        if af != 2 || src.is_null() { return std::ptr::null_mut(); }
        let o = std::slice::from_raw_parts(src, 4);
        crate::hle::write_cstr(dst, size as usize, &format!("{}.{}.{}.{}", o[0], o[1], o[2], o[3]));
        dst
    }
    /// The console's Ethernet address: a fixed, locally administered one (no adapter is the
    /// title's to see; it only names the console with it).
    fn sceNetGetMacAddress(mac: *mut u8, flags: i32) -> i32 {
        if mac.is_null() { return NET_ERROR_EINVAL; }
        std::ptr::copy_nonoverlapping(CONSOLE_MAC.as_ptr(), mac, 6);
        0
    }
    /// An Ethernet address as text, "xx:xx:xx:xx:xx:xx" (18 bytes with its NUL).
    fn sceNetEtherNtostr(mac: *const u8, buf: *mut u8, size: u64) -> i32 {
        if mac.is_null() || buf.is_null() { return NET_ERROR_EINVAL; }
        let m = std::slice::from_raw_parts(mac, 6);
        let s = format!("{:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}\0", m[0], m[1], m[2], m[3], m[4], m[5]);
        if (size as usize) < s.len() { return NET_ERROR_ENOSPC; }
        std::ptr::copy_nonoverlapping(s.as_ptr(), buf, s.len());
        0
    }
    fn sceNetEpollWait(eid: i32, events: *mut u8, max: i32, timeout_us: i32) -> i32 {
        if local_net::on() {
            return match local_net::epoll_wait(eid, max.max(0) as usize, timeout_us as i64) {
                Ok(ready) => {
                    // SceNetEpollEvent: u32 events, u32 reserved, u64 ident, u64 data.
                    for (k, &(id, ev, data)) in ready.iter().enumerate() {
                        let e = events.add(24 * k);
                        (e as *mut u32).write_unaligned(ev);
                        (e.add(4) as *mut u32).write_unaligned(0);
                        (e.add(8) as *mut u64).write_unaligned(id as u64);
                        (e.add(16) as *mut u64).write_unaligned(data);
                    }
                    ready.len() as i32
                }
                Err(e) => net_err(e),
            };
        }
        if timeout_us > 0 { std::thread::sleep(std::time::Duration::from_micros(timeout_us.min(100_000) as u64)); }
        0
    }
    // ---- sockets: the local network (`DS_LOCAL_NET=1`, local_net.rs), else refused as before.
    fn sceNetEpollCreate(name: *const u8, flags: i32) -> i32 {
        if local_net::on() { local_net::epoll_create() } else { 1 }
    }
    fn sceNetEpollControl(eid: i32, op: i32, id: i32, ev: *const u8) -> i32 {
        if !local_net::on() { return 0; }
        let (events, data) = if ev.is_null() { (0, 0) } else { ((ev as *const u32).read_unaligned(), (ev.add(16) as *const u64).read_unaligned()) };
        net_result(local_net::epoll_control(eid, op, id as u32, events, data).map(|_| 0))
    }
    fn sceNetEpollDestroy(eid: i32) -> i32 {
        if !local_net::on() { return 0; }
        net_result(local_net::epoll_destroy(eid).map(|_| 0))
    }
    fn sceNetEpollAbort(eid: i32, flags: i32) -> i32 {
        if !local_net::on() { return 0; }
        net_result(local_net::epoll_abort(eid).map(|_| 0))
    }
    fn sceNetSocket(name: *const u8, family: i32, ty: i32, protocol: i32) -> i32 {
        if !local_net::on() { return NET_ERROR_ENETDOWN as i32; }
        let r = local_net::with(|n| n.socket(family, ty));
        crate::info!("local net: socket '{}' family {family} type {ty} protocol {protocol} -> {r:?}", if name.is_null() { String::new() } else { cstr(name).to_string() });
        net_result(r.map(|id| id as i32))
    }
    fn sceNetSocketClose(id: i32) -> i32 {
        if !local_net::on() { return NET_ERROR_EBADF as i32; }
        net_result(local_net::with(|n| n.close(id as u32)).map(|_| 0))
    }
    fn sceNetSocketAbort(id: i32, flags: i32) -> i32 {
        if !local_net::on() { return NET_ERROR_EBADF as i32; }
        net_result(local_net::with(|n| n.abort(id as u32)).map(|_| 0))
    }
    fn sceNetBind(id: i32, addr: *const u8, len: u32) -> i32 {
        if !local_net::on() { return NET_ERROR_EBADF as i32; }
        let Some(a) = sockaddr_in(addr, len) else { return net_err(local_net::EINVAL) };
        let r = local_net::with(|n| n.bind(id as u32, a));
        crate::info!("local net: bind {id} to {}.{}.{}.{}:{} -> {r:?}", a.ip[0], a.ip[1], a.ip[2], a.ip[3], a.port);
        net_result(r.map(|_| 0))
    }
    fn sceNetListen(id: i32, backlog: i32) -> i32 {
        if !local_net::on() { return NET_ERROR_EBADF as i32; }
        net_result(local_net::with(|n| n.listen(id as u32)).map(|_| 0))
    }
    fn sceNetConnect(id: i32, addr: *const u8, len: u32) -> i32 {
        if !local_net::on() { return NET_ERROR_EBADF as i32; }
        let Some(a) = sockaddr_in(addr, len) else { return net_err(local_net::EINVAL) };
        let r = local_net::with(|n| n.connect(id as u32, a));
        crate::info!("local net: connect {id} to {}.{}.{}.{}:{} -> {r:?}", a.ip[0], a.ip[1], a.ip[2], a.ip[3], a.port);
        net_result(r.map(|_| 0))
    }
    fn sceNetAccept(id: i32, addr: *mut u8, len: *mut u32) -> i32 {
        if !local_net::on() { return NET_ERROR_EBADF as i32; }
        match local_net::accept(id as u32) {
            Ok((s, peer)) => { put_sockaddr(addr, len, peer); s as i32 }
            Err(e) => net_err(e),
        }
    }
    fn sceNetSend(id: i32, buf: *const u8, n: u64, flags: i32) -> i32 {
        if !local_net::on() { return NET_ERROR_EBADF as i32; }
        let data = if buf.is_null() { &[][..] } else { std::slice::from_raw_parts(buf, n as usize) };
        net_result(local_net::with(|net| net.send(id as u32, data, None)).map(|k| k as i32))
    }
    fn sceNetSendto(id: i32, buf: *const u8, n: u64, flags: i32, to: *const u8, tolen: u32) -> i32 {
        if !local_net::on() { return NET_ERROR_EBADF as i32; }
        let data = if buf.is_null() { &[][..] } else { std::slice::from_raw_parts(buf, n as usize) };
        let dest = if to.is_null() { None } else { match sockaddr_in(to, tolen) { Some(a) => Some(a), None => return net_err(local_net::EINVAL) } };
        net_result(local_net::with(|net| net.send(id as u32, data, dest)).map(|k| k as i32))
    }
    fn sceNetRecv(id: i32, buf: *mut u8, n: u64, flags: i32) -> i32 {
        if !local_net::on() { return NET_ERROR_EBADF as i32; }
        let b = if buf.is_null() { &mut [][..] } else { std::slice::from_raw_parts_mut(buf, n as usize) };
        net_result(local_net::recv(id as u32, b, flags & 0x80 != 0).map(|(k, _)| k as i32))
    }
    fn sceNetRecvfrom(id: i32, buf: *mut u8, n: u64, flags: i32, from: *mut u8, fromlen: *mut u32) -> i32 {
        if !local_net::on() { return NET_ERROR_EBADF as i32; }
        let b = if buf.is_null() { &mut [][..] } else { std::slice::from_raw_parts_mut(buf, n as usize) };
        match local_net::recv(id as u32, b, flags & 0x80 != 0) {
            Ok((k, src)) => { put_sockaddr(from, fromlen, src); k as i32 }
            Err(e) => net_err(e),
        }
    }
    fn sceNetSetsockopt(id: i32, level: i32, name: i32, val: *const u8, len: u32) -> i32 {
        if !local_net::on() { return NET_ERROR_EBADF as i32; }
        let v = if val.is_null() { &[][..] } else { std::slice::from_raw_parts(val, len as usize) };
        net_result(local_net::with(|n| n.set_option(id as u32, level, name, v)).map(|_| 0))
    }
    fn sceNetGetsockopt(id: i32, level: i32, name: i32, val: *mut u8, len: *mut u32) -> i32 {
        if !local_net::on() { return NET_ERROR_EBADF as i32; }
        match local_net::with(|n| n.get_option(id as u32, level, name)) {
            Ok(v) => {
                if !val.is_null() && !len.is_null() {
                    let k = v.len().min(*len as usize);
                    std::ptr::copy_nonoverlapping(v.as_ptr(), val, k);
                    *len = k as u32;
                }
                0
            }
            Err(e) => net_err(e),
        }
    }
    fn sceNetGetsockname(id: i32, addr: *mut u8, len: *mut u32) -> i32 {
        if !local_net::on() { return NET_ERROR_EBADF as i32; }
        match local_net::with(|n| n.local_name(id as u32)) {
            Ok(a) => { put_sockaddr(addr, len, a); 0 }
            Err(e) => net_err(e),
        }
    }
    fn sceNetGetpeername(id: i32, addr: *mut u8, len: *mut u32) -> i32 {
        if !local_net::on() { return NET_ERROR_EBADF as i32; }
        match local_net::with(|n| n.peer_name(id as u32)) {
            Ok(a) => { put_sockaddr(addr, len, a); 0 }
            Err(e) => net_err(e),
        }
    }
    fn sceNetShutdown(id: i32, how: i32) -> i32 {
        if !local_net::on() { return NET_ERROR_EBADF as i32; }
        net_result(local_net::with(|n| n.shutdown(id as u32, how)).map(|_| 0))
    }
    fn sceNetCtlGetState(state: *mut i32) -> i32 {
        if !state.is_null() { *state = 0; } // DISCONNECTED
        0
    }
    fn sceNetCtlGetInfo(code: i32, info: *mut u8) -> i32 {
        let r = netctl_info_answer(code);
        static SAID: std::sync::Mutex<u64> = std::sync::Mutex::new(0);
        let mut g = SAID.lock().unwrap();
        if (0..64).contains(&code) && *g >> code & 1 == 0 {
            *g |= 1 << code;
            crate::info!("sceNetCtlGetInfo({code}) -> {r:#x} (offline)");
        }
        r as i32
    }
    fn sceNetCtlRegisterCallback(f: u64, arg: u64, cid: *mut i32) -> i32 {
        if !cid.is_null() { *cid = next_id(); }
        0
    }

    // ---- libSceHttp
    fn sceHttpCreateEpoll(ctx: i32, eh: *mut u64) -> i32 {
        if !eh.is_null() { *eh = next_id() as u64; }
        0
    }
    fn sceHttpWaitRequest(eh: u64, ev: *mut u8, max: i32, timeout_us: i32) -> i32 {
        if timeout_us > 0 { std::thread::sleep(std::time::Duration::from_micros(timeout_us.min(100_000) as u64)); }
        0
    }
    fn sceHttpCreateConnectionWithURL(tmpl: i32, url: *const u8, keep: i32) -> i32 {
        crate::info!("sceHttpCreateConnectionWithURL({}) (network is offline)", cstr(url));
        next_id()
    }
    fn sceHttpCreateRequestWithURL(conn: i32, method: i32, url: *const u8, len: u64) -> i32 {
        crate::info!("sceHttpCreateRequestWithURL(method {method}, {}) (network is offline)", cstr(url));
        next_id()
    }
    /// The method by its name.
    fn sceHttpCreateRequestWithURL2(conn: i32, method: *const u8, url: *const u8, len: u64) -> i32 {
        crate::info!("sceHttpCreateRequestWithURL2({}, {}) (network is offline)", cstr(method), cstr(url));
        next_id()
    }

    /// As the WithURL calls, from a server name, scheme and port, and a path.
    fn sceHttpCreateConnection(tmpl: i32, server: *const u8, scheme: *const u8, port: u32, keep: i32) -> i32 {
        crate::info!("sceHttpCreateConnection({}://{}:{port}) (network is offline)", cstr(scheme), cstr(server));
        next_id()
    }
    fn sceHttpCreateRequest(conn: i32, method: i32, path: *const u8, len: u64) -> i32 {
        crate::info!("sceHttpCreateRequest(method {method}, {}) (network is offline)", cstr(path));
        next_id()
    }

    // ---- Dialogs
    fn sceMsgDialogOpen(param: *const u8) -> i32 {
        if !param.is_null() {
            let mode = *(param.add(0x38) as *const i32);
            let user = ::platform::guestspace::host(*(param.add(0x40) as *const u64));
            let sys = *(param.add(0x50) as *const u64);
            if mode == 1 && user != 0 {
                let msg = ::platform::guestspace::host(*((user + 8) as *const u64)) as *const u8;
                crate::info!("MsgDialog (user message): {}", cstr(msg));
            } else if mode == 3 && sys != 0 {
                crate::info!("MsgDialog (system message type {})", *(::platform::guestspace::host(sys as u64) as *const i32));
            } else {
                crate::info!("MsgDialog mode {mode}");
            }
        }
        crate::hle::libs::absent::MSG_DIALOG.set(DIALOG_FINISHED)
    }
    fn sceNpProfileDialogGetResult(result: *mut u8) -> i32 {
        if !result.is_null() { std::ptr::write_bytes(result, 0, 4); }
        0
    }
}

fixed! {
    // Rudp (reliable UDP for peer-to-peer play): the library itself starts and ends on an
    // offline console; a connection (a context) is what would need the network.
    sceRudpInit => 0,
    sceRudpEnd => 0,
    sceRudpEnableInternalIOThread => 0,
    sceRudpSetEventHandler => 0,
    sceRudpTerminate => 0,
    // NpManager
    sceNpSetContentRestriction => 0,
    sceNpSetNpTitleId => 0,
    sceNpNotifyPlusFeature => 0,
    sceNpCheckCallback => 0,
    sceNpAbortRequest => 0,
    sceNpDeleteRequest => 0,
    sceNpUnregisterStateCallback => 0,
    sceNpUnregisterPlusEventCallback => 0,
    sceNpGetOnlineId => NP_ERROR_SIGNED_OUT,
    sceNpGetNpId => NP_ERROR_SIGNED_OUT,
    sceNpCheckNpAvailability => NP_ERROR_SIGNED_OUT,
    sceNpGetParentalControlInfo => NP_ERROR_SIGNED_OUT,
    // NpTrophy
    sceNpTrophyRegisterContext => 0,
    // Nothing waits on a trophy handle, and no unlock callback is kept.
    sceNpTrophy2AbortHandle => 0,
    sceNpTrophy2UnregisterUnlockCallback => 0,
    // NpScore
    sceNpScoreCreateNpTitleCtx => NP_ERROR_SIGNED_OUT,
    sceNpScoreDeleteNpTitleCtx => 0,
    sceNpScoreCreateRequest => NP_ERROR_SIGNED_OUT,
    sceNpScoreDeleteRequest => 0,
    sceNpScoreAbortRequest => 0,
    sceNpScoreGetRankingByRange => NP_ERROR_SIGNED_OUT,
    sceNpScoreSetPlayerCharacterId => 0,
    sceNpScoreGetGameData => NP_ERROR_SIGNED_OUT,
    sceNpScoreRecordScore => NP_ERROR_SIGNED_OUT,
    sceNpScoreRecordGameData => NP_ERROR_SIGNED_OUT,
    sceNpScoreCensorComment => NP_ERROR_SIGNED_OUT,
    sceNpScoreSanitizeComment => NP_ERROR_SIGNED_OUT,
    // NpMatching2
    sceNpMatching2Initialize => 0,
    sceNpMatching2Terminate => 0,
    sceNpMatching2RegisterContextCallback => 0,
    sceNpMatching2RegisterRoomEventCallback => 0,
    sceNpMatching2RegisterSignalingCallback => 0,
    sceNpMatching2RegisterLobbyEventCallback => 0,
    sceNpMatching2CreateContext => NP_ERROR_SIGNED_OUT,
    sceNpMatching2ContextStart => NP_ERROR_SIGNED_OUT,
    sceNpMatching2ContextStop => 0,
    sceNpMatching2DestroyContext => 0,
    sceNpMatching2GetServerId => NP_ERROR_SIGNED_OUT,
    sceNpMatching2SetDefaultRequestOptParam => 0,
    sceNpMatching2SearchRoom => NP_ERROR_SIGNED_OUT,
    sceNpMatching2GetWorldInfoList => NP_ERROR_SIGNED_OUT,
    sceNpMatching2SignalingGetPingInfo => NP_ERROR_SIGNED_OUT,
    sceNpMatching2CreateJoinRoom => NP_ERROR_SIGNED_OUT,
    sceNpMatching2JoinRoom => NP_ERROR_SIGNED_OUT,
    sceNpMatching2LeaveRoom => NP_ERROR_SIGNED_OUT,
    sceNpMatching2KickoutRoomMember => NP_ERROR_SIGNED_OUT,
    sceNpMatching2GrantRoomOwner => NP_ERROR_SIGNED_OUT,
    sceNpMatching2SetRoomDataInternal => NP_ERROR_SIGNED_OUT,
    sceNpMatching2SetRoomDataExternal => NP_ERROR_SIGNED_OUT,
    sceNpMatching2SetRoomMemberDataInternal => NP_ERROR_SIGNED_OUT,
    sceNpMatching2SignalingGetConnectionStatus => NP_ERROR_SIGNED_OUT,
    // NpSignaling
    sceNpSignalingInitialize => 0,
    sceNpSignalingTerminate => 0,
    sceNpSignalingCreateContext => NP_ERROR_SIGNED_OUT,
    sceNpSignalingDeleteContext => 0,
    sceNpSignalingActivateConnection => NP_ERROR_SIGNED_OUT,
    sceNpSignalingDeactivateConnection => 0,
    sceNpSignalingGetConnectionStatus => NP_ERROR_SIGNED_OUT,
    // NpUtility
    sceNpLookupCreateTitleCtx => NP_ERROR_SIGNED_OUT,
    sceNpLookupDeleteTitleCtx => 0,
    sceNpLookupAbortRequest => 0,
    sceNpLookupDeleteRequest => 0,
    sceNpLookupNpId => NP_ERROR_SIGNED_OUT,
    // NpWebApi
    sceNpWebApiTerminate => 0,
    sceNpWebApiCreateContext => NP_ERROR_SIGNED_OUT,
    sceNpWebApiDeleteContext => 0,
    sceNpWebApiCreatePushEventFilter => NP_ERROR_SIGNED_OUT,
    sceNpWebApiDeletePushEventFilter => 0,
    sceNpWebApiRegisterPushEventCallback => NP_ERROR_SIGNED_OUT,
    sceNpWebApiUnregisterPushEventCallback => 0,
    sceNpWebApiCreateRequest => NP_ERROR_SIGNED_OUT,
    sceNpWebApiDeleteRequest => 0,
    sceNpWebApiAbortRequest => 0,
    sceNpWebApiSendRequest => NP_ERROR_SIGNED_OUT,
    sceNpWebApiReadData => NP_ERROR_SIGNED_OUT,
    sceNpWebApiGetHttpStatusCode => NP_ERROR_SIGNED_OUT,
    sceNpWebApiUtilityParseNpId => NP_ERROR_SIGNED_OUT,
    sceNpWebApiGetHttpResponseHeaderValueLength => NP_ERROR_SIGNED_OUT,
    sceNpWebApiGetHttpResponseHeaderValue => NP_ERROR_SIGNED_OUT,
    // NpAuth
    sceNpAuthGetAuthorizationCode => NP_ERROR_SIGNED_OUT,
    sceNpAuthDeleteRequest => 0,
    // Net
    sceNetInit => 0,
    sceNetTerm => 0,
    sceNetPoolCreate => 1,
    sceNetPoolDestroy => 0,
    sceNetResolverCreate => 1,
    sceNetResolverDestroy => 0,
    sceNetResolverStartNtoa => NET_ERROR_ENETDOWN,
    sceNetResolverStartNtoaMultipleRecords => NET_ERROR_ENETDOWN,
    sceNetResolverStartAton => NET_ERROR_ENETDOWN,
    sceNetSendmsg => NET_ERROR_EBADF,
    // NetCtl
    sceNetCtlInit => 0,
    sceNetCtlTerm => 0,
    sceNetCtlGetNatInfo => NETCTL_ERROR_NOT_CONNECTED,
    sceNetCtlCheckCallback => 0,
    sceNetCtlUnregisterCallback => 0,
    // Http / Ssl
    sceHttpInit => 1,
    sceHttpTerm => 0,
    sceHttpCreateTemplate => 1,
    sceHttpDeleteTemplate => 0,
    sceHttpSetNonblock => 0,
    sceHttpDestroyEpoll => 0,
    sceHttpsEnableOption => 0,
    sceHttpsDisableOption => 0,
    // No connection succeeds here, so the certificate callback is never called.
    sceHttpsSetSslCallback => 0,
    sceHttpAddRequestHeader => 0,
    sceHttpSetRequestContentLength => 0,
    sceHttpSetConnectTimeOut => 0,
    sceHttpSetSendTimeOut => 0,
    sceHttpSetRecvTimeOut => 0,
    // (Certificates for HTTPS: no connection is made offline.)
    sceHttpsLoadCert => 0,
    // Live streaming of gameplay by the system: never started here.
    sceGameLiveStreamingInitialize => 0,
    // Reachability of the PSN servers: no state change is ever reported (signed out).
    sceNpRegisterNpReachabilityStateCallback => 0,
    sceHttpSetEpoll => 0,
    sceHttpUnsetEpoll => 0,
    sceHttpDeleteRequest => 0,
    sceHttpDeleteConnection => 0,
    sceHttpSendRequest => HTTP_ERROR_NETWORK,
    sceHttpGetStatusCode => HTTP_ERROR_NETWORK,
    sceHttpGetResponseContentLength => HTTP_ERROR_NETWORK,
    sceHttpReadData => HTTP_ERROR_NETWORK,
    sceHttpGetAllResponseHeaders => HTTP_ERROR_NETWORK,
    sceSslInit => 1,
    sceSslTerm => 0,
    // Dialogs
    sceCommonDialogInitialize => 0,
    sceMsgDialogInitialize => crate::hle::libs::absent::MSG_DIALOG.set(1),
    sceMsgDialogUpdateStatus => DIALOG_FINISHED,
    sceMsgDialogTerminate => crate::hle::libs::absent::MSG_DIALOG.set(0),
    sceNpProfileDialogInitialize => 0,
    sceNpProfileDialogOpen => 0,
    sceNpProfileDialogUpdateStatus => DIALOG_FINISHED,
    sceNpProfileDialogTerminate => 0,
    sceNpCommerceDialogInitialize => 0,
    sceNpCommerceDialogOpen => 0,
    sceNpCommerceDialogUpdateStatus => DIALOG_FINISHED,
    sceNpCommerceDialogTerminate => 0,
}

/// `sceNpTrophy2GetTrophyInfo`'s details, 0x520 bytes: {i32 trophy, grade (1 platinum .. 4 bronze),
/// group (-1: none), u8 hidden, has a reward, 2 unused, i32 kind (0 gained at once, 1 by progress),
/// 4 unused, u64 target, char name[128], description[1024], reward[128]}. Shown by a title: the
/// size (it clears 0x520 bytes) and the kind at 0x10 (it posts an unlock for 0, a progress for 1).
/// The rest is the older console's order, which fills the size exactly; no title showed it yet.
/// The reward's text is not read from the set: empty.
fn trophy_details(t: &crate::achievements::Trophy) -> [u8; 0x520] {
    let mut d = [0u8; 0x520];
    let grade = match t.grade { 'P' => 1, 'G' => 2, 'S' => 3, _ => 4i32 };
    d[..4].copy_from_slice(&t.id.to_le_bytes());
    d[4..8].copy_from_slice(&grade.to_le_bytes());
    d[8..12].copy_from_slice(&(-1i32).to_le_bytes());
    d[12] = t.hidden as u8;
    d[13] = t.reward as u8;
    if let (true, Some((_, _, target))) = (t.progressive, &t.cond) {
        d[0x10..0x14].copy_from_slice(&1i32.to_le_bytes());
        d[0x18..0x20].copy_from_slice(&target.to_le_bytes());
    }
    text_field(&mut d[0x20..0xA0], &t.name);
    text_field(&mut d[0xA0..0x4A0], &t.detail);
    d
}

/// `sceNpTrophy2GetTrophyInfo`'s data, 32 bytes: {i32 trophy, u8 unlocked, ...}. Where the time of
/// the unlock and the progress stand is not shown by a title yet: they stay zero.
fn trophy_data(t: &crate::achievements::Trophy, unlocked: bool) -> [u8; 32] {
    let mut d = [0u8; 32];
    d[..4].copy_from_slice(&t.id.to_le_bytes());
    d[4] = unlocked as u8;
    d
}

/// UTF-8 text into a zeroed field, cut at a character's start so that a zero ends it.
fn text_field(to: &mut [u8], s: &str) {
    let mut n = s.len().min(to.len() - 1);
    while !s.is_char_boundary(n) { n -= 1; }
    to[..n].copy_from_slice(&s.as_bytes()[..n]);
}

pub fn register(r: &mut Registry) {
    reg!(r, "libSceRudp", [sceRudpInit, sceRudpEnd, sceRudpEnableInternalIOThread, sceRudpSetEventHandler, sceRudpTerminate]);
    reg!(r, "libSceNpManager", [
        sceNpGetState, sceNpGetGamePresenceStatus, sceNpCreateAsyncRequest, sceNpPollAsync, sceNpCheckPlus,
        sceNpRegisterStateCallback, sceNpRegisterGamePresenceCallback, sceNpRegisterPlusEventCallback,
        sceNpSetContentRestriction, sceNpSetNpTitleId, sceNpNotifyPlusFeature, sceNpCheckCallback, sceNpAbortRequest,
        sceNpDeleteRequest, sceNpUnregisterStateCallback, sceNpUnregisterPlusEventCallback, sceNpGetOnlineId,
        sceNpGetNpId, sceNpCheckNpAvailability, sceNpGetParentalControlInfo,
    ]);
    reg!(r, "libSceNpCommon", [sceNpCmpNpId, sceNpCmpOnlineId]);
    // NpTrophy2 (PS5): the same calls as NpTrophy for an offline console.
    for (name, f) in [
        ("sceNpTrophy2CreateContext", sceNpTrophyCreateContext as *const ()),
        ("sceNpTrophy2CreateHandle", sceNpTrophyCreateHandle as _),
        ("sceNpTrophy2RegisterContext", sceNpTrophyRegisterContext as _),
        ("sceNpTrophy2DestroyHandle", ds_np_trophy2_destroy as _),
        ("sceNpTrophy2DestroyContext", ds_np_trophy2_destroy as _),
        ("sceNpTrophy2UnlockTrophy", sceNpTrophyUnlockTrophy as _),
    ] {
        r.func("libSceNpTrophy2", name, f as u64);
    }
    reg!(r, "libSceNpTrophy2", [sceNpTrophy2RegisterUnlockCallback, sceNpTrophy2GetTrophyInfoArray, sceNpTrophy2GetGameInfo, sceNpTrophy2GetTrophyInfo, sceNpTrophy2AbortHandle, sceNpTrophy2UnregisterUnlockCallback]);
    reg!(r, "libSceNpWebApi2", [sceNpWebApi2CheckTimeout]);
    reg!(r, "libSceNpManager", [sceNpHasSignedUp]);
    reg!(r, "libSceNpTrophy", [
        sceNpTrophyCreateContext, sceNpTrophyCreateHandle, sceNpTrophyUnlockTrophy, sceNpTrophyGetGameInfo,
        sceNpTrophyGetTrophyInfo, sceNpTrophyRegisterContext,
    ]);
    reg!(r, "libSceNpScore", [
        sceNpScoreCreateNpTitleCtx, sceNpScoreDeleteNpTitleCtx, sceNpScoreCreateRequest, sceNpScoreDeleteRequest,
        sceNpScoreAbortRequest, sceNpScoreGetRankingByRange, sceNpScoreSetPlayerCharacterId, sceNpScoreGetGameData,
        sceNpScoreRecordScore, sceNpScoreRecordGameData, sceNpScoreCensorComment, sceNpScoreSanitizeComment,
    ]);
    reg!(r, "libSceNpMatching2", [
        sceNpMatching2Initialize, sceNpMatching2Terminate, sceNpMatching2RegisterContextCallback,
        sceNpMatching2RegisterRoomEventCallback, sceNpMatching2RegisterSignalingCallback,
        sceNpMatching2RegisterLobbyEventCallback, sceNpMatching2CreateContext, sceNpMatching2ContextStart,
        sceNpMatching2ContextStop, sceNpMatching2DestroyContext, sceNpMatching2GetServerId,
        sceNpMatching2SetDefaultRequestOptParam, sceNpMatching2SearchRoom, sceNpMatching2GetWorldInfoList,
        sceNpMatching2SignalingGetPingInfo, sceNpMatching2CreateJoinRoom, sceNpMatching2JoinRoom,
        sceNpMatching2LeaveRoom, sceNpMatching2KickoutRoomMember, sceNpMatching2GrantRoomOwner,
        sceNpMatching2SetRoomDataInternal, sceNpMatching2SetRoomDataExternal, sceNpMatching2SetRoomMemberDataInternal,
        sceNpMatching2SignalingGetConnectionStatus,
    ]);
    reg!(r, "libSceNpSignaling", [
        sceNpSignalingInitialize, sceNpSignalingTerminate, sceNpSignalingCreateContext, sceNpSignalingDeleteContext,
        sceNpSignalingActivateConnection, sceNpSignalingDeactivateConnection, sceNpSignalingGetConnectionStatus,
    ]);
    reg!(r, "libSceNpUtility", [
        sceNpLookupCreateTitleCtx, sceNpLookupDeleteTitleCtx, sceNpLookupAbortRequest, sceNpLookupDeleteRequest,
        sceNpLookupNpId,
    ]);
    reg!(r, "libSceNpWebApi", [
        sceNpWebApiInitialize, sceNpWebApiTerminate, sceNpWebApiCreateContext, sceNpWebApiDeleteContext,
        sceNpWebApiCreatePushEventFilter, sceNpWebApiDeletePushEventFilter, sceNpWebApiRegisterPushEventCallback,
        sceNpWebApiUnregisterPushEventCallback, sceNpWebApiCreateRequest, sceNpWebApiDeleteRequest,
        sceNpWebApiAbortRequest, sceNpWebApiSendRequest, sceNpWebApiReadData, sceNpWebApiGetHttpStatusCode,
        sceNpWebApiUtilityParseNpId, sceNpWebApiGetHttpResponseHeaderValueLength, sceNpWebApiGetHttpResponseHeaderValue,
    ]);
    reg!(r, "libSceNpAuth", [sceNpAuthCreateAsyncRequest, sceNpAuthPollAsync, sceNpAuthGetAuthorizationCode, sceNpAuthGetAuthorizationCodeV3, sceNpAuthDeleteRequest]);
    reg!(r, "libSceNet", [
        sceNetErrnoLoc, sceNetHtons, sceNetNtohs, sceNetHtonl, sceNetNtohl, sceNetInetPton, sceNetInetNtop,
        sceNetEpollWait, sceNetInit, sceNetTerm, sceNetPoolCreate, sceNetPoolDestroy, sceNetResolverCreate,
        sceNetResolverDestroy, sceNetResolverStartNtoa, sceNetResolverStartNtoaMultipleRecords, sceNetResolverStartAton, sceNetEpollCreate,
        sceNetEpollControl, sceNetEpollDestroy, sceNetEpollAbort, sceNetSocket, sceNetSocketClose,
        sceNetSocketAbort, sceNetRecv, sceNetRecvfrom, sceNetSend, sceNetSendto, sceNetSendmsg, sceNetConnect, sceNetBind,
        sceNetListen, sceNetAccept, sceNetSetsockopt, sceNetGetsockopt, sceNetGetsockname, sceNetShutdown,
        sceNetGetMacAddress, sceNetEtherNtostr, sceNetGetpeername,
    ]);
    reg!(r, "libSceGameLiveStreaming", [sceGameLiveStreamingInitialize]);
    reg!(r, "libSceNpManager", [sceNpRegisterNpReachabilityStateCallback]);
    reg!(r, "libSceNetCtl", [
        sceNetCtlGetState, sceNetCtlRegisterCallback, sceNetCtlInit, sceNetCtlTerm, sceNetCtlGetInfo,
        sceNetCtlGetNatInfo, sceNetCtlCheckCallback, sceNetCtlUnregisterCallback,
    ]);
    reg!(r, "libSceHttp", [
        sceHttpCreateEpoll, sceHttpWaitRequest, sceHttpCreateConnectionWithURL, sceHttpCreateRequestWithURL, sceHttpCreateRequestWithURL2,
        sceHttpCreateConnection, sceHttpCreateRequest, sceHttpGetAllResponseHeaders,
        sceHttpInit, sceHttpTerm, sceHttpCreateTemplate, sceHttpDeleteTemplate, sceHttpSetNonblock,
        sceHttpDestroyEpoll, sceHttpsEnableOption, sceHttpsDisableOption, sceHttpsSetSslCallback, sceHttpAddRequestHeader,
        sceHttpSetRequestContentLength, sceHttpSetConnectTimeOut, sceHttpSetEpoll, sceHttpUnsetEpoll,
        sceHttpDeleteRequest, sceHttpDeleteConnection, sceHttpSendRequest, sceHttpGetStatusCode,
        sceHttpGetResponseContentLength, sceHttpReadData, sceHttpSetSendTimeOut, sceHttpSetRecvTimeOut,
        sceHttpsLoadCert,
    ]);
    reg!(r, "libSceSsl", [sceSslInit, sceSslTerm, sceSslGetCaCerts, sceSslFreeCaCerts]);
    reg!(r, "libScePosix", [
        socket, bind, listen, accept, connect, getsockname, getpeername, recv, recvfrom, send, sendto, setsockopt, getsockopt, shutdown, select, fcntl, inet_ntop,
    ]);
    reg!(r, "libSceNpManager", [sceNpGetSandboxInfo]);
    reg!(r, "libSceCommonDialog", [sceCommonDialogInitialize]);
    reg!(r, "libSceMsgDialog", [sceMsgDialogInitialize, sceMsgDialogOpen, sceMsgDialogUpdateStatus, sceMsgDialogTerminate]);
    reg!(r, "libSceNpProfileDialog", [
        sceNpProfileDialogInitialize, sceNpProfileDialogOpen, sceNpProfileDialogUpdateStatus,
        sceNpProfileDialogGetResult, sceNpProfileDialogTerminate,
    ]);
    reg!(r, "libSceNpCommerce", [
        sceNpCommerceDialogInitialize, sceNpCommerceDialogOpen, sceNpCommerceDialogUpdateStatus,
        sceNpCommerceDialogTerminate,
    ]);
}

// ---- POSIX sockets and the certificate store of an offline console
/// FreeBSD errno ENETDOWN.
const POSIX_ENETDOWN: i32 = 50;
/// FreeBSD errno EBADF.
const POSIX_EBADF: i32 = 9;
const POSIX_EINVAL: i32 = 22;
const POSIX_ENOSPC: i32 = 28;
const POSIX_ENOTSOCK: i32 = 38;
const POSIX_EAFNOSUPPORT: i32 = 47;
/// FreeBSD's FD_SETSIZE.
const FD_SETSIZE: i32 = 1024;

/// What a socket call on `fd` fails with: no descriptor is a socket (`socket`), so an open one is
/// a file.
fn no_socket(fd: i32) -> i32 {
    crate::hle::kernel::set_errno(if crate::hle::kernel::fs::is_open(fd) { POSIX_ENOTSOCK } else { POSIX_EBADF });
    -1
}

/// The descriptors below `nfds` in a set, counted, or None where one is not open.
unsafe fn set_ready(set: *const u64, nfds: i32, open: &dyn Fn(i32) -> bool) -> Option<i32> {
    let named = (0..nfds).filter(|&fd| !set.is_null() && unsafe { *set.add(fd as usize / 64) } >> (fd % 64) & 1 != 0);
    let mut n = 0;
    for fd in named {
        if !open(fd) {
            return None;
        }
        n += 1;
    }
    Some(n)
}

/// A sceNet error (0x80410100 | errno), also left in sceNetErrnoLoc's errno.
fn net_err(errno: i32) -> i32 {
    NET_ERRNO.store(errno, Ordering::Relaxed);
    (0x8041_0100u32 | errno as u32) as i32
}

fn net_result(r: Result<i32, i32>) -> i32 {
    r.unwrap_or_else(net_err)
}

/// A SceNetSockaddrIn (u8 length, u8 family 2, big-endian port, the address, 8 zero bytes).
unsafe fn sockaddr_in(p: *const u8, len: u32) -> Option<local_net::Addr> {
    if p.is_null() || len < 8 {
        return None;
    }
    let b = unsafe { std::slice::from_raw_parts(p, 8) };
    if b[1] != 2 {
        crate::info!("local net: an address of family {} (only 2 is reached)", b[1]);
        return None;
    }
    Some(local_net::Addr { ip: [b[4], b[5], b[6], b[7]], port: u16::from_be_bytes([b[2], b[3]]) })
}

/// Writes `a` as a SceNetSockaddrIn where the caller gave room (its length then 16).
unsafe fn put_sockaddr(p: *mut u8, len: *mut u32, a: local_net::Addr) {
    if p.is_null() || len.is_null() || unsafe { *len } < 16 {
        return;
    }
    let mut b = [0u8; 16];
    b[0] = 16;
    b[1] = 2;
    b[2..4].copy_from_slice(&a.port.to_be_bytes());
    b[4..8].copy_from_slice(&a.ip);
    unsafe {
        std::ptr::copy_nonoverlapping(b.as_ptr(), p, 16);
        *len = 16;
    }
}

/// An address as text: AF_INET (2) or FreeBSD's AF_INET6 (28).
fn address_text(af: i32, src: &[u8; 16]) -> Option<String> {
    match af {
        2 => Some(std::net::Ipv4Addr::new(src[0], src[1], src[2], src[3]).to_string()),
        28 => Some(std::net::Ipv6Addr::from(*src).to_string()),
        _ => None,
    }
}

sysv! {
    /// No socket is made: the network is down (as `sceNetSocket`). STAR WARS Galactic Racer's
    /// EOS SDK asks for two (AF_INET stream: a loopback pair).
    fn socket(domain: i32, kind: i32, protocol: i32) -> i32 {
        crate::hle::kernel::set_errno(POSIX_ENETDOWN);
        -1
    }
    fn bind(fd: i32, addr: *const u8, len: u32) -> i32 { crate::hle::kernel::set_errno(POSIX_EBADF); -1 }
    fn listen(fd: i32, backlog: i32) -> i32 { crate::hle::kernel::set_errno(POSIX_EBADF); -1 }
    fn accept(fd: i32, addr: *mut u8, len: *mut u32) -> i32 { crate::hle::kernel::set_errno(POSIX_EBADF); -1 }
    fn connect(fd: i32, addr: *const u8, len: u32) -> i32 { crate::hle::kernel::set_errno(POSIX_EBADF); -1 }
    fn recv(fd: i32, buf: *mut u8, n: u64, flags: i32) -> i64 { no_socket(fd) as i64 }
    fn recvfrom(fd: i32, buf: *mut u8, n: u64, flags: i32, from: *mut u8, len: *mut u32) -> i64 { no_socket(fd) as i64 }
    fn send(fd: i32, buf: *const u8, n: u64, flags: i32) -> i64 { no_socket(fd) as i64 }
    fn sendto(fd: i32, buf: *const u8, n: u64, flags: i32, to: *const u8, len: u32) -> i64 { no_socket(fd) as i64 }
    fn setsockopt(fd: i32, level: i32, name: i32, val: *const u8, len: u32) -> i32 { no_socket(fd) }
    fn getsockopt(fd: i32, level: i32, name: i32, val: *mut u8, len: *mut u32) -> i32 { no_socket(fd) }
    fn shutdown(fd: i32, how: i32) -> i32 { no_socket(fd) }
    /// `select(nfds, read, write, except, timeval*)`: files are always ready to read and write and
    /// have no exceptions, a descriptor that is not open is EBADF. With none named it is a sleep:
    /// for the timeout, or for good without one.
    fn select(nfds: i32, read: *mut u64, write: *mut u64, except: *mut u64, timeout: *const i64) -> i32 {
        use crate::hle::kernel::{fs::is_open, set_errno, guest_exception};
        if nfds < 0 { set_errno(POSIX_EINVAL); return -1; }
        let nfds = nfds.min(FD_SETSIZE);
        let wait = if timeout.is_null() { None } else {
            let (s, us) = (*timeout, *timeout.add(1));
            if s < 0 || !(0..1_000_000).contains(&us) { set_errno(POSIX_EINVAL); return -1; }
            Some(std::time::Duration::new(s as u64, us as u32 * 1000))
        };
        let (Some(r), Some(w), Some(_)) = (set_ready(read, nfds, &is_open), set_ready(write, nfds, &is_open), set_ready(except, nfds, &is_open)) else {
            set_errno(POSIX_EBADF);
            return -1;
        };
        if r + w == 0 {
            match wait {
                Some(d) => guest_exception::sleep(d, crate::thread::short_sleep),
                None => loop { guest_exception::sleep(std::time::Duration::from_secs(3600), std::thread::sleep) },
            }
        }
        if !except.is_null() { std::ptr::write_bytes(except, 0, (nfds as usize).div_ceil(64)); }
        r + w
    }
    /// `fcntl` on an open file: the close-on-exec flag (F_GETFD 1, F_SETFD 2) means nothing without
    /// exec, and the status flags to set (F_SETFL 4: O_NONBLOCK) do not change a file's reads.
    fn fcntl(fd: i32, cmd: i32, arg: u64) -> i32 {
        if !crate::hle::kernel::fs::is_open(fd) { crate::hle::kernel::set_errno(POSIX_EBADF); return -1; }
        match cmd {
            1 | 2 | 4 => 0,
            _ => {
                crate::warn!("fcntl: command {cmd} on file {fd} is not implemented (EINVAL)");
                crate::hle::kernel::set_errno(POSIX_EINVAL);
                -1
            }
        }
    }
    fn inet_ntop(af: i32, src: *const u8, dst: *mut u8, size: u32) -> *mut u8 {
        let mut a = [0u8; 16];
        if matches!(af, 2 | 28) { std::ptr::copy_nonoverlapping(src, a.as_mut_ptr(), if af == 2 { 4 } else { 16 }); }
        let Some(s) = address_text(af, &a) else { crate::hle::kernel::set_errno(POSIX_EAFNOSUPPORT); return std::ptr::null_mut() };
        if s.len() >= size as usize { crate::hle::kernel::set_errno(POSIX_ENOSPC); return std::ptr::null_mut(); }
        crate::hle::write_cstr(dst, size as usize, &s);
        dst
    }
    /// The console: the other end's address. Here no socket exists, so as for any wrong one: -1.
    fn getpeername(fd: i32, addr: *mut u8, len: *mut u32) -> i32 { no_socket(fd) }
    /// 1: written; 0: not an address of that family.
    fn inet_pton(af: i32, src: *const u8, dst: *mut u8) -> i32 {
        let s = cstr(src);
        match af {
            2 => match s.parse::<std::net::Ipv4Addr>() { Ok(a) => { std::ptr::copy_nonoverlapping(a.octets().as_ptr(), dst, 4); 1 } Err(_) => 0 },
            28 => match s.parse::<std::net::Ipv6Addr>() { Ok(a) => { std::ptr::copy_nonoverlapping(a.octets().as_ptr(), dst, 16); 1 } Err(_) => 0 },
            _ => { crate::hle::kernel::set_errno(POSIX_EAFNOSUPPORT); -1 }
        }
    }
    fn getsockname(fd: i32, addr: *mut u8, len: *mut u32) -> i32 { crate::hle::kernel::set_errno(POSIX_EBADF); -1 }
    /// The CA certificates (SceSslCaCerts {certs*, u64 count, pool*}): none, as no TLS
    /// connection is made.
    fn sceSslGetCaCerts(ctx: i32, certs: *mut u64) -> i32 {
        if !certs.is_null() { std::ptr::write_bytes(certs, 0, 3); }
        0
    }
    fn sceSslFreeCaCerts(ctx: i32, certs: *mut u64) -> i32 { 0 }
    /// ZVZ++68nNI8 (the name hashes to it): the PSN sandbox the console is in, a string in the
    /// caller's 0x50-byte buffer: the retail one, "NP".
    fn sceNpGetSandboxInfo(out: *mut u8) -> i32 {
        if out.is_null() { return 0x8055_0003u32 as i32; } // INVALID_ARGUMENT
        crate::hle::write_cstr(out, 0x50, "NP");
        0
    }
}

#[cfg(test)]
#[test]
fn offline_the_address_is_not_available_and_the_rest_not_connected() {
    assert_eq!((netctl_info_answer(14), netctl_info_answer(16), netctl_info_answer(18)), (0x8041_2109, 0x8041_2109, 0x8041_2109));
    assert_eq!((netctl_info_answer(2), netctl_info_answer(4), netctl_info_answer(19)), (0x8041_2108, 0x8041_2108, 0x8041_2108));
}

#[cfg(test)]
#[test]
fn posix_socket_helpers() {
    let mut a = [0u8; 16];
    a[..4].copy_from_slice(&[127, 0, 0, 1]);
    assert_eq!((address_text(2, &a).as_deref(), address_text(1, &a)), (Some("127.0.0.1"), None));
    let mut six = [0u8; 16];
    six[15] = 1;
    assert_eq!(address_text(28, &six).as_deref(), Some("::1"));
    // Descriptors 3 and 70 named; only those below nfds count, and one that is not open fails.
    let set = [1u64 << 3, 1 << 6];
    let ready = |nfds, open: &dyn Fn(i32) -> bool| unsafe { set_ready(set.as_ptr(), nfds, open) };
    assert_eq!((ready(71, &|_| true), ready(70, &|_| true), ready(3, &|_| false)), (Some(2), Some(1), Some(0)));
    assert_eq!((ready(71, &|fd| fd == 3), unsafe { set_ready(std::ptr::null(), 71, &|_| false) }), (None, Some(0)));
}

#[cfg(test)]
mod address_tests {
    use super::*;

    #[test]
    fn inet_pton_reads_what_inet_ntop_writes() {
        unsafe {
            for (af, text) in [(2, c"192.168.0.1"), (28, c"fe80::1")] {
                let (mut a, mut s) = ([0u8; 16], [0u8; 64]);
                assert_eq!(inet_pton(af, text.as_ptr() as _, a.as_mut_ptr()), 1);
                assert!(!inet_ntop(af, a.as_ptr(), s.as_mut_ptr(), 64).is_null());
                assert_eq!(cstr(s.as_ptr()), text.to_str().unwrap());
            }
            assert_eq!(inet_pton(2, c"300.1.1.1".as_ptr() as _, [0u8; 16].as_mut_ptr()), 0);
            assert_eq!(inet_pton(9, c"x".as_ptr() as _, [0u8; 16].as_mut_ptr()), -1);
        }
    }
}

#[cfg(test)]
mod trophy_tests {
    use super::*;

    #[test]
    fn a_trophy_is_laid_out_as_the_title_reads_it() {
        let mut t = crate::achievements::Trophy { id: 13, name: "é".repeat(100), detail: "Read all the pages".into(), grade: 'S', hidden: true, reward: false, progressive: false, cond: Some((32, "ge".into(), 5)) };
        let (d, w) = (trophy_details(&t), |d: &[u8], o: usize| i32::from_le_bytes(d[o..o + 4].try_into().unwrap()));
        assert_eq!((w(&d, 0), w(&d, 4), w(&d, 8), d[12], d[13]), (13, 3, -1, 1, 0));
        assert_eq!((w(&d, 0x10), w(&d, 0x18)), (0, 0), "gained at once: no target");
        assert_eq!(unsafe { cstr(d[0x20..].as_ptr()) }, "é".repeat(63), "cut at a character, a zero after it");
        assert_eq!(unsafe { cstr(d[0xA0..].as_ptr()) }, "Read all the pages");
        t.progressive = true;
        let d = trophy_details(&t);
        assert_eq!((w(&d, 0x10), w(&d, 0x18)), (1, 5));
        assert_eq!((w(&trophy_data(&t, true), 0), trophy_data(&t, true)[4], trophy_data(&t, false)[4]), (13, 1, 0));
    }

    #[test]
    fn a_trophy_the_set_does_not_have_is_refused_and_nothing_is_written() {
        let (mut d, mut s) = ([0xFFu8; 0x520], [0xFFu8; 32]);
        unsafe {
            assert_eq!(sceNpTrophy2GetTrophyInfo(1, 2, -1, d.as_mut_ptr(), s.as_mut_ptr()), 0x8055_160Au32 as i32);
            assert_eq!(sceNpTrophy2GetTrophyInfo(1, 2, 13, std::ptr::null_mut(), std::ptr::null_mut()), 0x8055_1604u32 as i32);
        }
        assert!(d.iter().chain(&s).all(|&b| b == 0xFF));
    }
}
