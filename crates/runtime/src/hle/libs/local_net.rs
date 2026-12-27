//! A local network inside the process (`DS_LOCAL_NET`, default on; `0` refuses every socket):
//! sockets of the title reach each other on 127.0.0.0/8, as on a console that is offline but still
//! has its loopback;
//! everything else is unreachable. No socket of the host is made, nothing leaves the process.
//!
//! A title's session (2026-12-25) binds 127.0.0.1:3074 when it plays locally; refusing the socket
//! left its session object half made and its teardown read a null member.
//!
//! Sockets have ids of their own (not file descriptors). Errors are FreeBSD errno values; the
//! callers turn them into the library's form.

use parking_lot::{Condvar, Mutex};
use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

pub const EBADF: i32 = 9;
pub const EINVAL: i32 = 22;
pub const EPIPE: i32 = 32;
pub const EWOULDBLOCK: i32 = 35;
pub const EAFNOSUPPORT: i32 = 47;
pub const EADDRINUSE: i32 = 48;
pub const EADDRNOTAVAIL: i32 = 49;
pub const ENETUNREACH: i32 = 51;
pub const EISCONN: i32 = 56;
pub const ENOTCONN: i32 = 57;
pub const ECONNREFUSED: i32 = 61;
pub const EINTR: i32 = 4;
pub const EOPNOTSUPP: i32 = 45;

/// Socket kinds (SCE_NET_SOCK_*): stream 1, datagram 2; the P2P ones (6 datagram, 10 stream) act
/// as their plain kinds here.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Stream,
    Dgram,
}

impl Kind {
    pub fn from_type(t: i32) -> Option<Kind> {
        match t {
            1 | 10 => Some(Kind::Stream),
            2 | 6 => Some(Kind::Dgram),
            _ => None,
        }
    }
}

/// An IPv4 address and port (host order).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Addr {
    pub ip: [u8; 4],
    pub port: u16,
}

impl Addr {
    pub fn loopback(self) -> bool {
        self.ip[0] == 127
    }
    pub fn any(self) -> bool {
        self.ip == [0; 4]
    }
    fn broadcast(self) -> bool {
        self.ip == [255; 4] || self.ip[3] == 255
    }
}

/// The default receive queue bound (SO_RCVBUF).
pub const RCVBUF_DEFAULT: usize = 64 << 10;

#[derive(Default)]
struct Socket {
    kind: Option<Kind>,
    /// Where it is bound (`bound_any`: to INADDR_ANY, reported as 0.0.0.0).
    local: Option<Addr>,
    bound_any: bool,
    peer: Option<Addr>,
    /// The connected stream peer's id.
    pair: Option<u32>,
    listening: bool,
    backlog: VecDeque<u32>,
    nbio: bool,
    rcvbuf: usize,
    rcvtimeo_us: u64,
    /// Datagrams with their senders, or stream bytes (one entry per send).
    queue: VecDeque<(Addr, Vec<u8>)>,
    queued: usize,
    /// The stream peer closed or shut its sending side: reads end with 0.
    eof: bool,
    closed: bool,
    aborted: bool,
    reuse: bool,
    options: HashMap<(i32, i32), Vec<u8>>,
}

#[derive(Default)]
pub struct Net {
    socks: HashMap<u32, Socket>,
    next: u32,
    next_port: u16,
    broadcast_said: bool,
}

/// What a read waits for: the queue, the listener's backlog, or nothing (an answer now).
enum Ready<T> {
    Now(Result<T, i32>),
    Wait { nbio: bool, timeout_us: u64 },
}

impl Net {
    pub fn socket(&mut self, family: i32, ty: i32) -> Result<u32, i32> {
        if family != 2 {
            return Err(EAFNOSUPPORT);
        }
        let kind = Kind::from_type(ty).ok_or(EOPNOTSUPP)?;
        self.next += 1;
        let id = self.next;
        self.socks.insert(id, Socket { kind: Some(kind), rcvbuf: RCVBUF_DEFAULT, ..Default::default() });
        Ok(id)
    }

    fn sock(&mut self, id: u32) -> Result<&mut Socket, i32> {
        self.socks.get_mut(&id).filter(|s| !s.closed).ok_or(EBADF)
    }

    fn taken(&self, kind: Kind, port: u16, me: u32) -> bool {
        self.socks.iter().any(|(&i, s)| i != me && !s.closed && s.kind == Some(kind) && s.local.is_some_and(|a| a.port == port))
    }

    fn free_port(&mut self, kind: Kind, me: u32) -> u16 {
        if self.next_port < 49152 {
            self.next_port = 49152;
        }
        loop {
            let p = self.next_port;
            self.next_port = if p == u16::MAX { 49152 } else { p + 1 };
            if !self.taken(kind, p, me) {
                return p;
            }
        }
    }

    pub fn bind(&mut self, id: u32, a: Addr) -> Result<(), i32> {
        let kind = self.sock(id)?.kind.unwrap();
        if self.sock(id)?.local.is_some() {
            return Err(EINVAL);
        }
        if !a.loopback() && !a.any() {
            return Err(EADDRNOTAVAIL);
        }
        let port = if a.port == 0 { self.free_port(kind, id) } else { a.port };
        let reuse = self.sock(id)?.reuse;
        if a.port != 0 && !reuse && self.taken(kind, port, id) {
            return Err(EADDRINUSE);
        }
        let s = self.sock(id)?;
        s.bound_any = a.any();
        s.local = Some(Addr { ip: if a.any() { [127, 0, 0, 1] } else { a.ip }, port });
        Ok(())
    }

    fn auto_bind(&mut self, id: u32) -> Result<Addr, i32> {
        if let Some(a) = self.sock(id)?.local {
            return Ok(a);
        }
        self.bind(id, Addr { ip: [127, 0, 0, 1], port: 0 })?;
        Ok(self.sock(id)?.local.unwrap())
    }

    /// getsockname: 0.0.0.0 after a bind to any (delivery still loopback).
    pub fn local_name(&mut self, id: u32) -> Result<Addr, i32> {
        let s = self.sock(id)?;
        Ok(match s.local {
            Some(a) if s.bound_any => Addr { ip: [0; 4], port: a.port },
            Some(a) => a,
            None => Addr::default(),
        })
    }

    pub fn peer_name(&mut self, id: u32) -> Result<Addr, i32> {
        self.sock(id)?.peer.ok_or(ENOTCONN)
    }

    fn reach(&mut self, to: Addr) -> Result<(), i32> {
        if to.broadcast() {
            if !std::mem::replace(&mut self.broadcast_said, true) {
                crate::info!("local net: a broadcast to {}.{}.{}.{}:{} (unreachable; logged once)", to.ip[0], to.ip[1], to.ip[2], to.ip[3], to.port);
            }
            return Err(ENETUNREACH);
        }
        if to.loopback() { Ok(()) } else { Err(ENETUNREACH) }
    }

    /// The bound socket of `kind` a datagram to `to` lands on.
    fn holder(&self, kind: Kind, to: Addr) -> Option<u32> {
        self.socks.iter().find(|(_, s)| !s.closed && s.kind == Some(kind) && !s.listening && s.local.is_some_and(|a| a.port == to.port && (s.bound_any || a.ip == to.ip))).map(|(&i, _)| i)
    }

    pub fn listen(&mut self, id: u32) -> Result<(), i32> {
        let s = self.sock(id)?;
        if s.kind != Some(Kind::Stream) {
            return Err(EOPNOTSUPP);
        }
        if s.local.is_none() {
            return Err(EINVAL);
        }
        s.listening = true;
        Ok(())
    }

    pub fn connect(&mut self, id: u32, to: Addr) -> Result<(), i32> {
        self.reach(to)?;
        let kind = self.sock(id)?.kind.unwrap();
        let me = self.auto_bind(id)?;
        if kind == Kind::Dgram {
            self.sock(id)?.peer = Some(to);
            return Ok(());
        }
        if self.sock(id)?.pair.is_some() {
            return Err(EISCONN);
        }
        let listener = self.socks.iter().find(|(_, s)| !s.closed && s.listening && s.local.is_some_and(|a| a.port == to.port && (s.bound_any || a.ip == to.ip))).map(|(&i, _)| i).ok_or(ECONNREFUSED)?;
        // The accepted end: bound where the listener is, peer the connecting one.
        self.next += 1;
        let other = self.next;
        let local = self.socks[&listener].local;
        let rcvbuf = self.socks[&listener].rcvbuf;
        self.socks.insert(other, Socket { kind: Some(Kind::Stream), local, peer: Some(me), pair: Some(id), rcvbuf, ..Default::default() });
        let s = self.sock(id)?;
        s.pair = Some(other);
        s.peer = Some(to);
        self.sock(listener)?.backlog.push_back(other);
        Ok(())
    }

    fn accept_now(&mut self, id: u32) -> Ready<(u32, Addr)> {
        let s = match self.sock(id) {
            Ok(s) => s,
            Err(e) => return Ready::Now(Err(e)),
        };
        if !s.listening {
            return Ready::Now(Err(EINVAL));
        }
        if s.aborted {
            s.aborted = false;
            return Ready::Now(Err(EINTR));
        }
        match s.backlog.pop_front() {
            Some(n) => {
                let peer = self.socks[&n].peer.unwrap_or_default();
                Ready::Now(Ok((n, peer)))
            }
            None => Ready::Wait { nbio: s.nbio, timeout_us: s.rcvtimeo_us },
        }
    }

    /// Sends `data` (to `to`, or to the connected peer); the bytes taken. A datagram to a loopback
    /// port nobody holds is dropped, as UDP does; one that does not fit the receiver's queue too.
    pub fn send(&mut self, id: u32, data: &[u8], to: Option<Addr>) -> Result<usize, i32> {
        let kind = self.sock(id)?.kind.unwrap();
        match kind {
            Kind::Dgram => {
                let to = match to.or(self.sock(id)?.peer) {
                    Some(t) => t,
                    None => return Err(ENOTCONN),
                };
                self.reach(to)?;
                let from = self.auto_bind(id)?;
                if let Some(h) = self.holder(Kind::Dgram, to) {
                    let r = self.socks.get_mut(&h).unwrap();
                    if r.queued == 0 || r.queued + data.len() <= r.rcvbuf {
                        r.queued += data.len();
                        r.queue.push_back((from, data.to_vec()));
                    }
                }
                Ok(data.len())
            }
            Kind::Stream => {
                let s = self.sock(id)?;
                let other = s.pair.ok_or(ENOTCONN)?;
                let from = s.local.unwrap_or_default();
                let nbio = s.nbio;
                let r = self.socks.get_mut(&other).filter(|r| !r.closed).ok_or(EPIPE)?;
                let room = r.rcvbuf.saturating_sub(r.queued);
                if room == 0 {
                    // (A full peer: a non-blocking sender is told to wait; a blocking one too,
                    // rather than block the title's thread on its own reader.)
                    let _ = nbio;
                    return Err(EWOULDBLOCK);
                }
                let n = data.len().min(room);
                r.queued += n;
                r.queue.push_back((from, data[..n].to_vec()));
                Ok(n)
            }
        }
    }

    fn recv_now(&mut self, id: u32, buf: &mut [u8], dontwait: bool) -> Ready<(usize, Addr)> {
        let s = match self.sock(id) {
            Ok(s) => s,
            Err(e) => return Ready::Now(Err(e)),
        };
        if s.aborted {
            s.aborted = false;
            return Ready::Now(Err(EINTR));
        }
        match s.kind.unwrap() {
            Kind::Dgram => match s.queue.pop_front() {
                Some((from, d)) => {
                    s.queued -= d.len();
                    let n = d.len().min(buf.len());
                    buf[..n].copy_from_slice(&d[..n]);
                    Ready::Now(Ok((n, from)))
                }
                None => Ready::Wait { nbio: s.nbio || dontwait, timeout_us: s.rcvtimeo_us },
            },
            Kind::Stream => {
                if s.pair.is_none() {
                    return Ready::Now(Err(ENOTCONN));
                }
                if s.queue.is_empty() {
                    return if s.eof { Ready::Now(Ok((0, s.peer.unwrap_or_default()))) } else { Ready::Wait { nbio: s.nbio || dontwait, timeout_us: s.rcvtimeo_us } };
                }
                let mut n = 0;
                while n < buf.len() {
                    let Some((_, d)) = s.queue.front_mut() else { break };
                    let k = d.len().min(buf.len() - n);
                    buf[n..n + k].copy_from_slice(&d[..k]);
                    d.drain(..k);
                    if d.is_empty() {
                        s.queue.pop_front();
                    }
                    n += k;
                }
                s.queued -= n;
                Ready::Now(Ok((n, s.peer.unwrap_or_default())))
            }
        }
    }

    pub fn close(&mut self, id: u32) -> Result<(), i32> {
        let s = self.sock(id)?;
        s.closed = true;
        let pair = s.pair;
        if let Some(p) = pair.and_then(|p| self.socks.get_mut(&p)) {
            p.eof = true;
        }
        self.socks.remove(&id);
        Ok(())
    }

    /// shutdown(how): 0 reads, 1 writes (the peer sees the end), 2 both.
    pub fn shutdown(&mut self, id: u32, how: i32) -> Result<(), i32> {
        let s = self.sock(id)?;
        let pair = s.pair;
        if how == 0 || how == 2 {
            s.eof = true;
        }
        if how == 1 || how == 2 {
            if let Some(p) = pair.and_then(|p| self.socks.get_mut(&p)) {
                p.eof = true;
            }
        }
        Ok(())
    }

    /// Wakes its blocked calls with EINTR (sceNetSocketAbort).
    pub fn abort(&mut self, id: u32) -> Result<(), i32> {
        self.sock(id)?.aborted = true;
        Ok(())
    }

    /// Options at SOL_SOCKET (0xffff): NBIO 0x1200, REUSEADDR 4, RCVBUF 0x1002, RCVTIMEO 0x1006
    /// act; the rest are kept and given back.
    pub fn set_option(&mut self, id: u32, level: i32, name: i32, val: &[u8]) -> Result<(), i32> {
        let s = self.sock(id)?;
        let v = val.get(..4).map_or(0, |b| i32::from_le_bytes(b.try_into().unwrap()));
        if level == 0xffff {
            match name {
                0x1200 => s.nbio = v != 0,
                4 | 0x200 => s.reuse = v != 0,
                0x1002 => s.rcvbuf = (v.max(1)) as usize,
                0x1006 => s.rcvtimeo_us = v.max(0) as u64,
                _ => {}
            }
        }
        s.options.insert((level, name), val.to_vec());
        Ok(())
    }

    pub fn get_option(&mut self, id: u32, level: i32, name: i32) -> Result<Vec<u8>, i32> {
        let s = self.sock(id)?;
        let v = |x: i32| x.to_le_bytes().to_vec();
        Ok(match (level, name) {
            (0xffff, 0x1200) => v(s.nbio as i32),
            (0xffff, 0x1002) => v(s.rcvbuf as i32),
            (0xffff, 0x1008) => v(match s.kind { Some(Kind::Stream) => 1, _ => 2 }),
            (0xffff, 0x1007) => v(0), // SO_ERROR
            _ => s.options.get(&(level, name)).cloned().unwrap_or_else(|| v(0)),
        })
    }

    /// Readiness for an epoll: IN (1), OUT (2), HUP (0x10).
    pub fn ready(&self, id: u32) -> u32 {
        let Some(s) = self.socks.get(&id).filter(|s| !s.closed) else { return 0x10 };
        let mut e = 0;
        if !s.queue.is_empty() || !s.backlog.is_empty() || s.eof {
            e |= 1;
        }
        let out = match s.kind {
            Some(Kind::Dgram) => true,
            _ => s.pair.is_some_and(|p| self.socks.get(&p).is_some_and(|r| r.queued < r.rcvbuf)),
        };
        if out {
            e |= 2;
        }
        if s.eof && s.kind == Some(Kind::Stream) && s.pair.is_some() {
            e |= 0x10;
        }
        e
    }

    pub fn exists(&self, id: u32) -> bool {
        self.socks.get(&id).is_some_and(|s| !s.closed)
    }
}

/// The process's local network and the condition its blocked calls wait on.
pub static NET: Mutex<Option<Net>> = Mutex::new(None);
pub static WAKE: Condvar = Condvar::new();

/// The local network is on unless `DS_LOCAL_NET=0` (which refuses every socket, as a console with
/// no network never does: making a socket and binding the loopback or any address does not need a
/// link there). A session that wants its game port and is refused is left half made, and its
/// teardown read a null member (a title, 2026-12-25 and 2026-12-27, started as a player starts it).
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = on_by(std::env::var("DS_LOCAL_NET").ok().as_deref());
        crate::info!("local net: {} (DS_LOCAL_NET): loopback sockets inside the process, nothing outside", if on { "on" } else { "off, every socket refused" });
        on
    })
}

fn on_by(set: Option<&str>) -> bool {
    set != Some("0")
}

/// Runs `f` on the network (made at first use) and wakes the waiters.
pub fn with<T>(f: impl FnOnce(&mut Net) -> T) -> T {
    let mut g = NET.lock();
    let r = f(g.get_or_insert_with(Net::default));
    WAKE.notify_all();
    r
}

/// Blocks on `step` until it answers: for good, for `timeout_us` (EWOULDBLOCK after), or not at
/// all when non-blocking. A wait ends when the socket is closed (EBADF from `step`), aborted
/// (EINTR), or the process quits (EINTR).
fn wait_for<T>(mut step: impl FnMut(&mut Net) -> Ready<T>) -> Result<T, i32> {
    let mut g = NET.lock();
    let t0 = Instant::now();
    loop {
        match step(g.get_or_insert_with(Net::default)) {
            Ready::Now(r) => {
                WAKE.notify_all();
                return r;
            }
            Ready::Wait { nbio: true, .. } => return Err(EWOULDBLOCK),
            Ready::Wait { timeout_us, .. } => {
                if timeout_us > 0 && t0.elapsed() >= Duration::from_micros(timeout_us) {
                    return Err(EWOULDBLOCK);
                }
                if crate::gpu::shutting_down() {
                    return Err(EINTR);
                }
                WAKE.wait_for(&mut g, Duration::from_millis(50));
            }
        }
    }
}

pub fn recv(id: u32, buf: &mut [u8], dontwait: bool) -> Result<(usize, Addr), i32> {
    wait_for(|n| n.recv_now(id, buf, dontwait))
}

pub fn accept(id: u32) -> Result<(u32, Addr), i32> {
    wait_for(|n| n.accept_now(id))
}

/// Epoll sets: their sockets with the events and user data asked for.
#[derive(Default)]
pub struct Epolls {
    sets: HashMap<i32, (HashMap<u32, (u32, u64)>, bool)>,
    next: i32,
}

pub static EPOLLS: Mutex<Option<Epolls>> = Mutex::new(None);

pub fn epoll_create() -> i32 {
    let mut g = EPOLLS.lock();
    let e = g.get_or_insert_with(Epolls::default);
    e.next += 1;
    e.sets.insert(e.next, (HashMap::new(), false));
    e.next
}

/// op: ADD 1, MOD 2, DEL 3.
pub fn epoll_control(eid: i32, op: i32, id: u32, events: u32, data: u64) -> Result<(), i32> {
    let mut g = EPOLLS.lock();
    let set = g.get_or_insert_with(Epolls::default).sets.get_mut(&eid).ok_or(EBADF)?;
    match op {
        1 | 2 => {
            set.0.insert(id, (events, data));
        }
        3 => {
            set.0.remove(&id);
        }
        _ => return Err(EINVAL),
    }
    Ok(())
}

pub fn epoll_destroy(eid: i32) -> Result<(), i32> {
    EPOLLS.lock().get_or_insert_with(Epolls::default).sets.remove(&eid).map(|_| ()).ok_or(EBADF)
}

pub fn epoll_abort(eid: i32) -> Result<(), i32> {
    if let Some(s) = EPOLLS.lock().get_or_insert_with(Epolls::default).sets.get_mut(&eid) {
        s.1 = true;
    }
    WAKE.notify_all();
    Ok(())
}

/// The ready members (socket id, events, data), at most `max`; waits up to `timeout_us` (<0:
/// for good). 0 ready after the timeout, an abort or quitting.
pub fn epoll_wait(eid: i32, max: usize, timeout_us: i64) -> Result<Vec<(u32, u32, u64)>, i32> {
    let t0 = Instant::now();
    loop {
        let members: Vec<(u32, (u32, u64))> = {
            let mut g = EPOLLS.lock();
            let set = g.get_or_insert_with(Epolls::default).sets.get_mut(&eid).ok_or(EBADF)?;
            if std::mem::replace(&mut set.1, false) {
                return Ok(Vec::new());
            }
            set.0.iter().map(|(&k, &v)| (k, v)).collect()
        };
        let mut g = NET.lock();
        let net = g.get_or_insert_with(Net::default);
        let ready: Vec<(u32, u32, u64)> = members.iter().filter_map(|&(id, (want, data))| {
            let r = net.ready(id) & (want | 0x18);
            (r != 0).then_some((id, r, data))
        }).take(max).collect();
        if !ready.is_empty() || timeout_us == 0 || crate::gpu::shutting_down() {
            return Ok(ready);
        }
        if timeout_us > 0 && t0.elapsed() >= Duration::from_micros(timeout_us as u64) {
            return Ok(Vec::new());
        }
        WAKE.wait_for(&mut g, Duration::from_millis(20));
    }
}

#[cfg(test)]
mod tests {
    /// On by default and with any value but 0; `DS_LOCAL_NET=0` refuses sockets as before.
    #[test]
    fn the_local_network_is_on_unless_switched_off() {
        assert!(super::on_by(None) && super::on_by(Some("1")) && super::on_by(Some("")));
        assert!(!super::on_by(Some("0")));
    }

    use super::*;
    const LO: [u8; 4] = [127, 0, 0, 1];

    fn net() -> Net {
        Net::default()
    }

    #[test]
    fn a_datagram_reaches_the_loopback_socket_with_its_sender() {
        let mut n = net();
        let (a, b) = (n.socket(2, 2).unwrap(), n.socket(2, 2).unwrap());
        n.bind(b, Addr { ip: [0; 4], port: 3074 }).unwrap();
        assert_eq!(n.local_name(b).unwrap(), Addr { ip: [0; 4], port: 3074 }, "bound to any: 0.0.0.0");
        assert_eq!(n.send(a, b"hello", Some(Addr { ip: LO, port: 3074 })), Ok(5));
        let from = n.local_name(a).unwrap();
        assert!(from.loopback() && from.port >= 49152, "the sender got a port of its own");
        let mut buf = [0u8; 16];
        match n.recv_now(b, &mut buf, true) {
            Ready::Now(Ok((5, f))) => assert_eq!((&buf[..5], f), (&b"hello"[..], from)),
            _ => panic!("no datagram"),
        }
        // To a port nobody holds: taken, dropped.
        assert_eq!(n.send(a, b"x", Some(Addr { ip: LO, port: 9 })), Ok(1));
    }

    #[test]
    fn a_stream_connects_carries_bytes_both_ways_and_ends_with_zero() {
        let mut n = net();
        let (l, c) = (n.socket(2, 1).unwrap(), n.socket(2, 1).unwrap());
        n.bind(l, Addr { ip: LO, port: 7000 }).unwrap();
        n.listen(l).unwrap();
        n.connect(c, Addr { ip: LO, port: 7000 }).unwrap();
        let s = match n.accept_now(l) { Ready::Now(Ok((s, _))) => s, _ => panic!("nothing to accept") };
        assert_eq!(n.send(c, b"ping", None), Ok(4));
        assert_eq!(n.send(s, b"pong!", None), Ok(5));
        let mut buf = [0u8; 8];
        assert!(matches!(n.recv_now(s, &mut buf, true), Ready::Now(Ok((4, _)))) && &buf[..4] == b"ping");
        assert!(matches!(n.recv_now(c, &mut buf, true), Ready::Now(Ok((5, _)))) && &buf[..5] == b"pong!");
        n.close(c).unwrap();
        assert!(matches!(n.recv_now(s, &mut buf, true), Ready::Now(Ok((0, _)))), "end of stream");
        let mut m = net();
        let d = m.socket(2, 1).unwrap();
        assert_eq!(m.connect(d, Addr { ip: LO, port: 7001 }), Err(ECONNREFUSED));
    }

    #[test]
    fn nothing_outside_the_loopback_is_reached() {
        let mut n = net();
        let (u, t) = (n.socket(2, 2).unwrap(), n.socket(2, 1).unwrap());
        assert_eq!(n.send(u, b"x", Some(Addr { ip: [8, 8, 8, 8], port: 53 })), Err(ENETUNREACH));
        assert_eq!(n.connect(t, Addr { ip: [10, 0, 0, 1], port: 80 }), Err(ENETUNREACH));
        assert_eq!(n.send(u, b"x", Some(Addr { ip: [255; 4], port: 3074 })), Err(ENETUNREACH));
        assert_eq!(n.bind(u, Addr { ip: [192, 168, 1, 2], port: 3074 }), Err(EADDRNOTAVAIL));
        assert_eq!(n.socket(28, 2), Err(EAFNOSUPPORT));
    }

    #[test]
    fn an_empty_read_would_block_and_readiness_follows_the_queue() {
        let mut n = net();
        let (a, b) = (n.socket(2, 2).unwrap(), n.socket(2, 2).unwrap());
        n.bind(b, Addr { ip: LO, port: 0 }).unwrap();
        let to = n.local_name(b).unwrap();
        assert!(to.port >= 49152);
        let mut buf = [0u8; 4];
        assert!(matches!(n.recv_now(b, &mut buf, true), Ready::Wait { nbio: true, .. }));
        assert_eq!(n.ready(b) & 1, 0);
        n.send(a, b"1", Some(to)).unwrap();
        assert_eq!(n.ready(b) & 1, 1);
        // A full queue drops what does not fit (SO_RCVBUF).
        n.set_option(b, 0xffff, 0x1002, &4i32.to_le_bytes()).unwrap();
        n.send(a, b"2345", Some(to)).unwrap();
        assert_eq!(n.socks[&b].queue.len(), 1, "the second datagram did not fit");
        assert_eq!(n.bind(a, Addr { ip: LO, port: to.port }), Err(EINVAL), "already bound by its send");
        let c = n.socket(2, 2).unwrap();
        assert_eq!(n.bind(c, Addr { ip: LO, port: to.port }), Err(EADDRINUSE));
    }

    #[test]
    fn a_blocked_read_ends_when_its_socket_closes() {
        let id = with(|n| n.socket(2, 2).unwrap());
        with(|n| n.bind(id, Addr { ip: LO, port: 0 }).unwrap());
        let t = std::thread::spawn(move || {
            let mut buf = [0u8; 4];
            recv(id, &mut buf, false)
        });
        std::thread::sleep(Duration::from_millis(60));
        with(|n| n.close(id).unwrap());
        assert_eq!(t.join().unwrap(), Err(EBADF));
    }
}
