//! `split` where there is no split mode (Windows): never on; its hooks compile to nothing.

#[inline(always)]
pub fn is_game() -> bool {
    false
}
#[inline(always)]
pub fn is_gpu() -> bool {
    false
}
#[inline(always)]
pub fn on() -> bool {
    false
}

pub mod call {
    pub const RESERVE_FLIP: u32 = 1;
    pub const SUBMIT_FLIP: u32 = 2;
    pub const BUFFER_BUSY: u32 = 3;
    pub const COMMIT_FLIP: u32 = 4;
    pub const DISPLAY_ADDRS: u32 = 5;
}

#[derive(Default)]
pub struct W(pub Vec<u8>);
impl W {
    pub fn u8(&mut self, _: u8) -> &mut Self { self }
    pub fn u32(&mut self, _: u32) -> &mut Self { self }
    pub fn u64(&mut self, _: u64) -> &mut Self { self }
    pub fn i64(&mut self, _: i64) -> &mut Self { self }
    pub fn bytes(&mut self, _: &[u8]) -> &mut Self { self }
    pub fn str(&mut self, _: &str) -> &mut Self { self }
}
pub struct R<'a>(std::marker::PhantomData<&'a ()>);
impl R<'_> {
    pub fn u8(&mut self) -> u8 { 0 }
    pub fn u32(&mut self) -> u32 { 0 }
    pub fn u64(&mut self) -> u64 { 0 }
    pub fn i64(&mut self) -> i64 { 0 }
    pub fn str(&mut self) -> String { String::new() }
}

pub fn table_changed(_: u64, _: u64) {}
pub fn dmem_changed() {}
pub fn submit(_: u32, _: &[(u64, u32)]) {}
pub fn present(_: &crate::hle::libs::videoout::PresentReq) {}
pub fn shot(_: &crate::hle::libs::videoout::ShotReq) {}
pub fn tune(_: &str, _: u64) {}
pub fn control(_: &str) {}
pub fn done(_: u32, _: u64) {}
pub fn eop(_: u32, _: u32) {}
pub fn created(_: u64, _: Option<(u32, [u32; 3], u32)>) {}
pub fn program(_: u64, _: u8, _: usize, _: Option<u8>) {}
pub fn custom_inputs(_: u64, _: u32) {}
pub fn call(_: u32, _: i64, _: i64, _: i64) -> Vec<u8> { vec![0; 16] }
pub fn call2(_: u32, _: i64, _: i64, _: i64) -> (i64, i64) { (0, 0) }
#[inline(always)]
pub fn host_addr(addr: u64) -> u64 {
    addr
}
