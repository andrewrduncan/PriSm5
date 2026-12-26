//! libSceJson2: Sony's C++ JSON library (`sce::Json`) for titles that import it (network,
//! activities, UDS and title data; Astro Bot calls it from boot on).
//!
//! The values live in a host tree (`json2_tree`). A guest object holds only a handle to a tree node:
//! - `Value` (32 bytes): the handle at +0, a scalar slot at +8 (the getters return references, so
//!   `getBoolean`, `getInteger`, `getUInteger` and `getReal` write the value there and return its
//!   address), the rest zero.
//! - `String`, `Array`, `Object` (8 bytes each): the handle.
//! - `Array::iterator`, `Object::iterator` (8 bytes): no handle but (node slot << 32 | position).
//!   Their copy constructor is not exported, so the guest copies them by memcpy, and a stateless
//!   iterator cannot be freed twice.
//!
//! What the API returns by reference (`operator[]`, `getString`, `getArray`, an iterator's `*`,
//! `referValue`, ...) is a node's reference block in guest memory (0x30 bytes, from a pool here):
//! - +0: the key `String`, for an object member (the `std::pair<const String, Value>` that
//!   `Object::iterator::operator*` returns);
//! - +8: a `Value`;
//! - +0x28: a `String`, `Array` or `Object` view of the node.
//!
//! A block lives as long as its node. A node belongs to the guest object that constructed it and
//! goes with its destructor, its children with it. Copies are deep.
//!
//! These sizes and conventions come from Astro Bot's code (stack layouts, `sret` iterators,
//! dereferenced getter results, the type codes its checks use). Nothing in it reads the objects'
//! fields itself: every access goes through these functions.
//!
//! A missing member, an index out of range, or a value of the wrong type gives a shared null
//! (empty string, array or object) value, reset on each use. This is the library's "null access",
//! for which a title may register a callback. The callback is recorded but not called: it would
//! only supply its own null value.

use super::json2_tree::{Id, Tree, Val, ty};
use super::guest_pool::Pool;
use crate::hle::Registry;
use crate::sysv;
use parking_lot::Mutex;

/// Handle tag (bits 48..63): "JS".
const TAG: u64 = 0x4A53;
/// A reference block: key String, Value, view.
const BLOCK: u64 = 0x30;
const BLOCK_VALUE: u64 = 0x08;
const BLOCK_VIEW: u64 = 0x28;
const VALUE_SIZE: usize = 0x20;
/// A negative SCE error for text that does not parse (the exact code is unconfirmed; callers
/// test the sign).
const ERROR_PARSE: i32 = 0x8092_0101u32 as i32;

fn handle(id: Id) -> u64 {
    TAG << 48 | (id.generation as u64) << 32 | id.index as u64
}

fn unhandle(h: u64) -> Option<Id> {
    (h >> 48 == TAG).then(|| Id { index: h as u32, generation: (h >> 32) as u16 })
}

struct State {
    tree: Tree,
    pool: Pool,
    /// The shared null value, empty string, array and object of null access.
    null: Id,
    empty: [Id; 3],
    /// "" for `c_str` of something that is not a string.
    empty_cstr: u64,
    /// Registered null-access callback and its argument (recorded only).
    null_callback: (u64, u64),
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static BAD_HANDLES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
    let mut g = STATE.lock();
    let st = g.get_or_insert_with(|| {
        let mut tree = Tree::default();
        let null = tree.alloc(Val::Null, false);
        let empty = [
            tree.alloc(Val::Str(Vec::new()), false),
            tree.alloc(Val::Array(Vec::new()), false),
            tree.alloc(Val::Object(Vec::new()), false),
        ];
        let mut pool = Pool::default();
        let empty_cstr = pool.alloc(1);
        State { tree, pool, null, empty, empty_cstr, null_callback: (0, 0) }
    });
    let r = f(st);
    for p in std::mem::take(&mut st.tree.released) {
        st.pool.release(p);
    }
    r
}

unsafe fn rd(p: u64) -> u64 {
    if p == 0 { 0 } else { unsafe { *(::platform::guestspace::host(p as u64) as *const u64) } }
}

unsafe fn cstr<'a>(p: *const u8) -> &'a [u8] {
    if p.is_null() { b"" } else { unsafe { std::ffi::CStr::from_ptr(::platform::guestspace::host(p as u64) as *const std::ffi::c_char).to_bytes() } }
}

impl State {
    /// The node of a guest object.
    fn id(&self, obj: u64) -> Option<Id> {
        let id = unhandle(unsafe { rd(obj) }).filter(|&id| self.tree.get(id).is_some());
        if id.is_none() && BAD_HANDLES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
            crate::warn!("json2: an object at {obj:#x} holds no live value ({:#x})", unsafe { rd(obj) });
        }
        id
    }

    /// Makes a guest object the owner of a new node.
    fn construct(&mut self, obj: u64, val: Val, value: bool) {
        let id = self.tree.alloc(val, true);
        unsafe {
            if value { std::ptr::write_bytes(::platform::guestspace::host(obj as u64) as *mut u8, 0, VALUE_SIZE) }
            *(::platform::guestspace::host(obj as u64) as *mut u64) = handle(id);
        }
    }

    fn destroy(&mut self, obj: u64) {
        let Some(id) = unhandle(unsafe { rd(obj) }) else { return };
        if self.tree.get(id).is_some_and(|n| n.owned) {
            self.tree.free(id);
        }
        unsafe { *(::platform::guestspace::host(obj as u64) as *mut u64) = 0 };
    }

    fn block(&mut self, id: Id) -> u64 {
        if let Some(b) = self.tree.get(id).map(|n| n.block).filter(|&b| b != 0) {
            return b;
        }
        let b = self.pool.alloc(BLOCK);
        if let Some(n) = self.tree.get_mut(id) { n.block = b; }
        b
    }

    /// A `Value&` for a node.
    fn value_ref(&mut self, id: Id) -> u64 {
        let v = self.block(id) + BLOCK_VALUE;
        unsafe {
            std::ptr::write_bytes(::platform::guestspace::host(v as u64) as *mut u8, 0, VALUE_SIZE);
            *(::platform::guestspace::host(v as u64) as *mut u64) = handle(id);
        }
        v
    }

    /// A `String&`, `Array&` or `Object&` for a node.
    fn view_ref(&mut self, id: Id) -> u64 {
        let v = self.block(id) + BLOCK_VIEW;
        unsafe { *(::platform::guestspace::host(v as u64) as *mut u64) = handle(id) };
        v
    }

    /// The `std::pair<const String, Value>&` of an object member.
    fn pair_ref(&mut self, key: Id, val: Id) -> u64 {
        let v = self.value_ref(val);
        let pair = v - BLOCK_VALUE;
        unsafe { *(::platform::guestspace::host(pair as u64) as *mut u64) = handle(key) };
        pair
    }

    /// Null access: the shared null value (reset).
    fn null_ref(&mut self) -> u64 {
        let n = self.null;
        self.tree.set(n, Val::Null);
        self.value_ref(n)
    }

    /// Null access for a view of type `t` (string, array or object): the shared empty one (reset).
    fn empty_view(&mut self, t: u32) -> u64 {
        let i = match t { ty::STRING => 0, ty::ARRAY => 1, _ => 2 };
        let id = self.empty[i];
        self.tree.set(id, Val::of_type(t));
        self.view_ref(id)
    }

    /// A node's view as a string, array or object, or null access.
    fn typed_view(&mut self, obj: u64, t: u32) -> u64 {
        match self.id(obj) {
            Some(id) if self.tree.val(id).map(|v| v.type_code()) == Some(t) => self.view_ref(id),
            _ => self.empty_view(t),
        }
    }

    fn val(&self, obj: u64) -> Val {
        // (Scalars only: containers are not cloned here.)
        match self.id(obj).and_then(|id| self.tree.val(id)) {
            Some(Val::Array(_) | Val::Object(_)) | None => Val::Null,
            Some(v) => v.clone(),
        }
    }

    fn set(&mut self, obj: u64, v: Val) -> i32 {
        if let Some(id) = self.id(obj) { self.tree.set(id, v); }
        0
    }

    fn assign(&mut self, dst: u64, src: u64) {
        if let (Some(d), Some(s)) = (self.id(dst), self.id(src)) { self.tree.assign(d, s); }
    }

    fn copy_from(&mut self, src: u64) -> Val {
        match self.id(src) { Some(s) => self.tree.copy_val(s), None => Val::Null }
    }

    /// Writes a scalar into a Value's slot and returns its address.
    fn scalar(&mut self, obj: u64, bits: u64) -> u64 {
        unsafe { *(::platform::guestspace::host(((obj + 8)) as u64) as *mut u64) = bits };
        obj + 8
    }

    fn bytes(&self, obj: u64) -> Vec<u8> {
        match self.id(obj).and_then(|id| self.tree.val(id)) {
            Some(Val::Str(s)) => s.clone(),
            _ => Vec::new(),
        }
    }

    /// An iterator over an array or object node.
    fn iter(&self, obj: u64, end: bool) -> u64 {
        match self.id(obj) {
            Some(id) => (id.index as u64) << 32 | if end { self.tree.count(id) as u64 } else { 0 },
            None => u64::MAX,
        }
    }

    /// The (key, value) at an iterator, for an array (no key) or object.
    fn at(&self, it: u64) -> Option<(Option<Id>, Id)> {
        let id = self.tree.id_at((it >> 32) as u32)?;
        let i = it as u32 as usize;
        match self.tree.val(id)? {
            Val::Array(a) => a.get(i).map(|&v| (None, v)),
            Val::Object(o) => o.get(i).map(|&(k, v)| (Some(k), v)),
            _ => None,
        }
    }
}

fn numeric(v: &Val) -> (i64, u64, f64) {
    match *v {
        Val::Bool(b) => (b as i64, b as u64, b as u8 as f64),
        Val::Int(i) => (i, i as u64, i as f64),
        Val::UInt(u) => (u as i64, u, u as f64),
        Val::Real(r) => (r as i64, r as u64, r),
        _ => (0, 0, 0.0),
    }
}

sysv! {
    // ---- Value
    fn json_value_ctor(this: u64) { with(|s| s.construct(this, Val::Null, true)) }
    /// `Value(ValueType)`: an empty value of the type (null, false, 0, "", [], {}).
    fn json_value_ctor_type(this: u64, t: u32) { with(|s| s.construct(this, Val::of_type(t), true)) }
    fn json_value_ctor_bool(this: u64, b: u32) { with(|s| s.construct(this, Val::Bool(b as u8 != 0), true)) }
    fn json_value_ctor_long(this: u64, v: i64) { with(|s| s.construct(this, Val::Int(v), true)) }
    fn json_value_ctor_ulong(this: u64, v: u64) { with(|s| s.construct(this, Val::UInt(v), true)) }
    fn json_value_ctor_double(this: u64, v: f64) { with(|s| s.construct(this, Val::Real(v), true)) }
    fn json_value_ctor_cstr(this: u64, p: *const u8) { let b = cstr(p).to_vec(); with(|s| s.construct(this, Val::Str(b), true)) }
    /// From a Value, String, Array or Object: all are a node (deep copy).
    fn json_value_ctor_copy(this: u64, src: u64) { with(|s| { let v = s.copy_from(src); s.construct(this, v, true) }) }
    fn json_value_dtor(this: u64) { with(|s| s.destroy(this)) }
    fn json_value_assign(this: u64, src: u64) -> u64 { with(|s| s.assign(this, src)); this }
    fn json_value_set_copy(this: u64, src: u64) -> i32 { with(|s| s.assign(this, src)); 0 }
    fn json_value_set_bool(this: u64, b: u32) -> i32 { with(|s| s.set(this, Val::Bool(b as u8 != 0))) }
    fn json_value_set_long(this: u64, v: i64) -> i32 { with(|s| s.set(this, Val::Int(v))) }
    fn json_value_set_ulong(this: u64, v: u64) -> i32 { with(|s| s.set(this, Val::UInt(v))) }
    fn json_value_set_double(this: u64, v: f64) -> i32 { with(|s| s.set(this, Val::Real(v))) }
    fn json_value_set_cstr(this: u64, p: *const u8) -> i32 { let b = cstr(p).to_vec(); with(|s| s.set(this, Val::Str(b))) }
    fn json_value_set_type(this: u64, t: u32) -> i32 { with(|s| s.set(this, Val::of_type(t))) }
    fn json_value_get_type(this: u64) -> u32 {
        with(|s| s.id(this).and_then(|id| s.tree.val(id)).map_or(ty::NULL, |v| v.type_code()))
    }
    fn json_value_get_boolean(this: u64) -> u64 {
        with(|s| { let b = matches!(s.val(this), Val::Bool(true)); s.scalar(this, b as u64) })
    }
    fn json_value_get_integer(this: u64) -> u64 { with(|s| { let n = numeric(&s.val(this)).0; s.scalar(this, n as u64) }) }
    fn json_value_get_uinteger(this: u64) -> u64 { with(|s| { let n = numeric(&s.val(this)).1; s.scalar(this, n) }) }
    fn json_value_get_real(this: u64) -> u64 { with(|s| { let n = numeric(&s.val(this)).2; s.scalar(this, n.to_bits()) }) }
    fn json_value_get_string(this: u64) -> u64 { with(|s| s.typed_view(this, ty::STRING)) }
    fn json_value_get_array(this: u64) -> u64 { with(|s| s.typed_view(this, ty::ARRAY)) }
    fn json_value_get_object(this: u64) -> u64 { with(|s| s.typed_view(this, ty::OBJECT)) }
    fn json_value_index_key(this: u64, key: *const u8) -> u64 {
        let k = cstr(key).to_vec();
        with(|s| match s.id(this).and_then(|id| s.tree.member(id, &k, false)) {
            Some(m) => s.value_ref(m),
            None => s.null_ref(),
        })
    }
    fn json_value_index_num(this: u64, i: u64) -> u64 {
        with(|s| {
            let it = s.iter(this, false) | (i & 0xffff_ffff);
            match s.at(it) { Some((_, v)) if i <= u32::MAX as u64 => s.value_ref(v), _ => s.null_ref() }
        })
    }
    /// `const Value& getValue(size_t) const`: as `operator[](size_t)`, the shared null past the end.
    fn json_value_get_value_num(this: u64, i: u64) -> u64 { json_value_index_num(this, i) }
    /// `const Value& getValue(const String& key) const`: the member, or the shared null.
    fn json_value_get_value_key(this: u64, key: u64) -> u64 {
        with(|s| {
            let k = s.bytes(key);
            match s.id(this).and_then(|id| s.tree.member(id, &k, false)) { Some(m) => s.value_ref(m), None => s.null_ref() }
        })
    }
    /// `Value* referValue(size_t)`: the element at an index, or null when the value is not an
    /// array or the index is past its end (as `referValue(const String&)`: nothing is added).
    fn json_value_refer_value_num(this: u64, i: u64) -> u64 {
        with(|s| {
            let Some(id) = s.id(this) else { return 0 };
            if !matches!(s.tree.val(id), Some(Val::Array(_))) || i > u32::MAX as u64 { return 0; }
            let it = s.iter(this, false) | (i & 0xffff_ffff);
            match s.at(it) { Some((_, v)) => s.value_ref(v), None => 0 }
        })
    }
    fn json_value_count(this: u64) -> u64 { with(|s| s.id(this).map_or(0, |id| s.tree.count(id) as u64)) }
    /// Makes the value an array if it is not one, and returns it as one.
    fn json_value_refer_array(this: u64) -> u64 {
        with(|s| {
            let Some(id) = s.id(this) else { return s.empty_view(ty::ARRAY) };
            if !matches!(s.tree.val(id), Some(Val::Array(_))) { s.tree.set(id, Val::Array(Vec::new())); }
            s.view_ref(id)
        })
    }
    fn json_value_refer_object(this: u64) -> u64 {
        with(|s| {
            let Some(id) = s.id(this) else { return s.empty_view(ty::OBJECT) };
            if !matches!(s.tree.val(id), Some(Val::Object(_))) { s.tree.set(id, Val::Object(Vec::new())); }
            s.view_ref(id)
        })
    }
    /// `Value* referValue(const String& key)`: the member under a key, or null when the value is
    /// not an object or has no such member (a lookup: nothing is added). Titles test the pointer
    /// before reading an optional member (Astro Bot: `if (v.referValue("applyToAll"))
    /// assert(v["applyToAll"].getType() == kValueTypeBoolean)`).
    fn json_value_refer_value(this: u64, key: u64) -> u64 {
        with(|s| {
            let k = s.bytes(key);
            let Some(id) = s.id(this) else { return 0 };
            if !matches!(s.tree.val(id), Some(Val::Object(_))) { return 0; }
            match s.tree.member(id, &k, false) { Some(m) => s.value_ref(m), None => 0 }
        })
    }
    /// JSON text into a String.
    fn json_value_serialize(this: u64, out: u64) -> i32 {
        with(|s| {
            let mut t = Vec::new();
            if let Some(id) = s.id(this) { s.tree.serialize(id, &mut t); }
            s.set(out, Val::Str(t))
        })
    }
    /// A string's own text, or any other value's JSON text, into a String.
    fn json_value_to_string(this: u64, out: u64) -> i32 {
        with(|s| {
            let mut t = Vec::new();
            if let Some(id) = s.id(this) { s.tree.to_text(id, &mut t); }
            s.set(out, Val::Str(t))
        })
    }

    // ---- Parser
    /// Parses `len` bytes of text (or up to a NUL) into a Value: 0, or a negative error with the
    /// Value left as it was.
    fn json_parser_parse(value: u64, text: *const u8, len: u64) -> i32 {
        if text.is_null() { return ERROR_PARSE; }
        let t = std::slice::from_raw_parts(text, len as usize);
        with(|s| {
            let Some(dst) = s.id(value) else { return ERROR_PARSE };
            match s.tree.parse(t) {
                Ok(root) => {
                    let v = std::mem::replace(&mut s.tree.get_mut(root).unwrap().val, Val::Null);
                    s.tree.free(root);
                    s.tree.set(dst, v);
                    0
                }
                Err(e) => {
                    crate::debug!("json2: parse error at byte {} of {len}: {}", e.at, e.what);
                    ERROR_PARSE
                }
            }
        })
    }

    // ---- String
    fn json_string_ctor(this: u64) { with(|s| s.construct(this, Val::Str(Vec::new()), false)) }
    fn json_string_ctor_cstr(this: u64, p: *const u8) { let b = cstr(p).to_vec(); with(|s| s.construct(this, Val::Str(b), false)) }
    fn json_string_ctor_copy(this: u64, src: u64) { with(|s| { let b = s.bytes(src); s.construct(this, Val::Str(b), false) }) }
    fn json_string_dtor(this: u64) { with(|s| s.destroy(this)) }
    fn json_string_assign(this: u64, src: u64) -> u64 { with(|s| { let b = s.bytes(src); s.set(this, Val::Str(b)) }); this }
    fn json_string_c_str(this: u64) -> u64 {
        with(|s| {
            let Some(id) = s.id(this) else { return s.empty_cstr };
            let n = s.tree.get(id).unwrap();
            if n.cstr != 0 { return n.cstr; }
            let Val::Str(b) = &n.val else { return s.empty_cstr };
            let b = b.clone();
            let p = s.pool.alloc(b.len() as u64 + 1);
            std::ptr::copy_nonoverlapping(b.as_ptr(), ::platform::guestspace::host(p as u64) as *mut u8, b.len());
            s.tree.get_mut(id).unwrap().cstr = p;
            p
        })
    }
    fn json_string_empty(this: u64) -> u32 { with(|s| s.bytes(this).is_empty() as u32) }
    fn json_string_length(this: u64) -> u64 { with(|s| s.bytes(this).len() as u64) }
    fn json_string_eq_cstr(this: u64, p: *const u8) -> u32 { let b = cstr(p).to_vec(); with(|s| (s.bytes(this) == b) as u32) }

    // ---- Array
    fn json_array_ctor(this: u64) { with(|s| s.construct(this, Val::Array(Vec::new()), false)) }
    fn json_array_dtor(this: u64) { with(|s| s.destroy(this)) }
    fn json_array_push_back(this: u64, v: u64) -> i32 {
        with(|s| { if let (Some(a), Some(v)) = (s.id(this), s.id(v)) { s.tree.push(a, v); } 0 })
    }
    fn json_object_size(this: u64) -> u64 { with(|s| s.id(this).map_or(0, |id| s.tree.count(id) as u64)) }
    fn json_array_size(this: u64) -> u64 { with(|s| s.id(this).map_or(0, |id| s.tree.count(id) as u64)) }
    fn json_array_empty(this: u64) -> u32 { with(|s| s.id(this).is_none_or(|id| s.tree.count(id) == 0) as u32) }
    fn json_array_back(this: u64) -> u64 {
        with(|s| match s.id(this).and_then(|id| match s.tree.val(id) { Some(Val::Array(a)) => a.last().copied(), _ => None }) {
            Some(v) => s.value_ref(v),
            None => s.null_ref(),
        })
    }
    /// `begin`/`end` of an array or object (returned through the hidden result pointer).
    fn json_container_begin(ret: u64, this: u64) -> u64 { *(::platform::guestspace::host(ret as u64) as *mut u64) = with(|s| s.iter(this, false)); ret }
    fn json_container_end(ret: u64, this: u64) -> u64 { *(::platform::guestspace::host(ret as u64) as *mut u64) = with(|s| s.iter(this, true)); ret }
    fn json_iter_dtor(this: u64) {}
    fn json_iter_ne(this: u64, other: u64) -> u32 { (rd(this) != rd(other)) as u32 }
    fn json_iter_inc(this: u64) -> u64 { *(::platform::guestspace::host(this as u64) as *mut u64) = rd(this).wrapping_add(1); this }
    fn json_array_iter_deref(this: u64) -> u64 {
        with(|s| match s.at(rd(this)) { Some((_, v)) => s.value_ref(v), None => s.null_ref() })
    }

    // ---- Object
    fn json_object_ctor(this: u64) { with(|s| s.construct(this, Val::Object(Vec::new()), false)) }
    fn json_object_ctor_copy(this: u64, src: u64) { with(|s| { let v = s.copy_from(src); s.construct(this, v, false) }) }
    fn json_object_dtor(this: u64) { with(|s| s.destroy(this)) }
    fn json_object_assign(this: u64, src: u64) -> u64 { with(|s| s.assign(this, src)); this }
    fn json_object_index(this: u64, key: u64) -> u64 {
        with(|s| {
            let k = s.bytes(key);
            match s.id(this).and_then(|id| s.tree.member(id, &k, true)) { Some(m) => s.value_ref(m), None => s.null_ref() }
        })
    }
    fn json_object_clear(this: u64) { with(|s| { s.set(this, Val::Object(Vec::new())); }) }
    fn json_object_iter_deref(this: u64) -> u64 {
        with(|s| match s.at(rd(this)) {
            Some((Some(k), v)) => s.pair_ref(k, v),
            _ => { let e = s.empty[0]; let n = s.null; s.tree.set(n, Val::Null); s.pair_ref(e, n) }
        })
    }

    // ---- Initializer, MemAllocator
    fn json_nop(this: u64) {}
    /// `{MemAllocator* allocator, void* user, size_t buffer}`: this library keeps its own
    /// memory, so the allocator is not called.
    fn json_initializer_initialize(this: u64, param: *const u64) -> i32 {
        let a = if param.is_null() { 0 } else { *param };
        crate::info!("json2: initialized (the title's allocator {a:#x} is not used: values live in host memory)");
        0
    }
    fn json_initializer_terminate(this: u64) -> i32 { 0 }
    /// Four more global callback setters of the same shape, `(this, callback, user) -> int`, whose
    /// names no hash gave (Resident Evil Requiem sets them one after another at its start and
    /// accepts 0 or 0x80848104 from each). Recorded nowhere: like the null-access callback, the
    /// library would only call them on a failed access or a parse error.
    fn json_initializer_set_callback(this: u64, callback: u64, user: u64) -> i32 {
        crate::debug!("json2: global callback {callback:#x} ({user:#x}) accepted, not called");
        0
    }
    /// 00oCq0RwSAY, inferred: `Initializer::setGlobalNullAccessCallback(callback, user)`; the
    /// callback `(ValueType, const Value*, void*) -> const Value&` gives the value null access returns.
    fn json_initializer_set_null_callback(this: u64, callback: u64, user: u64) -> i32 {
        with(|s| s.null_callback = (callback, user));
        crate::debug!("json2: null-access callback {callback:#x} ({user:#x}) recorded, not called");
        0
    }
    /// InitParameter2 {allocator*, user data*, u64 file buffer size, u32 special float format,
    /// reserved [3]}: the constructor clears it; the setters fill their fields (kept for the
    /// title to read back: values live in host memory, the allocator is not called).
    fn json_init_param2_ctor(this: *mut u64) -> *mut u64 {
        if !this.is_null() { std::ptr::write_bytes(::platform::guestspace::host(this as u64) as *mut u8, 0, 40); }
        this
    }
    fn json_init_param2_set_allocator(this: *mut u64, allocator: u64, user: u64) {
        if !this.is_null() { *this = allocator; *this.add(1) = user; }
    }
    fn json_init_param2_set_file_buffer_size(this: *mut u64, size: u64) {
        if !this.is_null() { *this.add(2) = size; }
    }
    fn json_init_param2_set_special_float_format(this: *mut u64, format: u32) {
        if !this.is_null() { *(this.add(3) as *mut u32) = format; }
    }
    /// The base constructor: the derived class sets its own vtable after it.
    fn json_mem_allocator_ctor(this: u64) { *(::platform::guestspace::host(this as u64) as *mut u64) = 0; }
}

pub fn register(r: &mut Registry) {
    const L: &str = "libSceJson2";
    // Constructors and destructors under both the complete- and base-object names.
    let mut cd = |name: &str, addr: *const ()| {
        r.func(L, name, addr as u64);
        for (a, b) in [("C1E", "C2E"), ("D1E", "D2E"), ("C2E", "C1E"), ("D2E", "D1E")] {
            if name.contains(a) { r.func(L, &name.replacen(a, b, 1), addr as u64); }
        }
    };
    cd("_ZN3sce4Json5ValueC1Ev", json_value_ctor as _);
    cd("_ZN3sce4Json5ValueC1ENS0_9ValueTypeE", json_value_ctor_type as _);
    cd("_ZN3sce4Json5ValueC1Eb", json_value_ctor_bool as _);
    cd("_ZN3sce4Json5ValueC1El", json_value_ctor_long as _);
    cd("_ZN3sce4Json5ValueC1Em", json_value_ctor_ulong as _);
    cd("_ZN3sce4Json5ValueC1Ed", json_value_ctor_double as _);
    cd("_ZN3sce4Json5ValueC1EPKc", json_value_ctor_cstr as _);
    cd("_ZN3sce4Json5ValueC1ERKS1_", json_value_ctor_copy as _);
    cd("_ZN3sce4Json5ValueC1ERKNS0_6StringE", json_value_ctor_copy as _);
    cd("_ZN3sce4Json5ValueC1ERKNS0_5ArrayE", json_value_ctor_copy as _);
    cd("_ZN3sce4Json5ValueC1ERKNS0_6ObjectE", json_value_ctor_copy as _);
    cd("_ZN3sce4Json5ValueD1Ev", json_value_dtor as _);
    cd("_ZN3sce4Json6StringC1Ev", json_string_ctor as _);
    cd("_ZN3sce4Json6StringC1EPKc", json_string_ctor_cstr as _);
    cd("_ZN3sce4Json6StringC1ERKS1_", json_string_ctor_copy as _);
    cd("_ZN3sce4Json6StringD1Ev", json_string_dtor as _);
    cd("_ZN3sce4Json5ArrayC1Ev", json_array_ctor as _);
    cd("_ZN3sce4Json5ArrayD1Ev", json_array_dtor as _);
    cd("_ZN3sce4Json6ObjectC1Ev", json_object_ctor as _);
    cd("_ZN3sce4Json6ObjectC1ERKS1_", json_object_ctor_copy as _);
    cd("_ZN3sce4Json6ObjectD1Ev", json_object_dtor as _);
    cd("_ZN3sce4Json5Array8iteratorD1Ev", json_iter_dtor as _);
    cd("_ZN3sce4Json6Object8iteratorD1Ev", json_iter_dtor as _);
    cd("_ZN3sce4Json11InitializerC1Ev", json_nop as _);
    cd("_ZN3sce4Json11InitializerD1Ev", json_nop as _);
    cd("_ZN3sce4Json12MemAllocatorC2Ev", json_mem_allocator_ctor as _);
    cd("_ZN3sce4Json14InitParameter2C1Ev", json_init_param2_ctor as _);
    cd("_ZN3sce4Json12MemAllocatorD2Ev", json_nop as _);
    drop(cd);
    for (name, addr) in [
        ("_ZN3sce4Json5ValueaSERKS1_", ::platform::guestspace::host(json_value_assign as u64) as *const ()),
        ("_ZN3sce4Json5Value3setERKS1_", json_value_set_copy as _),
        ("_ZN3sce4Json5Value3setERKNS0_6StringE", json_value_set_copy as _),
        ("_ZN3sce4Json5Value3setERKNS0_5ArrayE", json_value_set_copy as _),
        ("_ZN3sce4Json5Value3setERKNS0_6ObjectE", json_value_set_copy as _),
        ("_ZN3sce4Json5Value3setEb", json_value_set_bool as _),
        ("_ZN3sce4Json5Value3setEl", json_value_set_long as _),
        ("_ZN3sce4Json5Value3setEm", json_value_set_ulong as _),
        ("_ZN3sce4Json5Value3setEd", json_value_set_double as _),
        ("_ZN3sce4Json5Value3setEPKc", json_value_set_cstr as _),
        ("_ZN3sce4Json5Value3setENS0_9ValueTypeE", json_value_set_type as _),
        ("_ZNK3sce4Json5Value7getTypeEv", json_value_get_type as _),
        ("_ZNK3sce4Json5Value10getBooleanEv", json_value_get_boolean as _),
        ("_ZNK3sce4Json5Value10getIntegerEv", json_value_get_integer as _),
        ("_ZNK3sce4Json5Value11getUIntegerEv", json_value_get_uinteger as _),
        ("_ZNK3sce4Json5Value7getRealEv", json_value_get_real as _),
        ("_ZNK3sce4Json5Value9getStringEv", json_value_get_string as _),
        ("_ZNK3sce4Json5Value8getArrayEv", json_value_get_array as _),
        ("_ZNK3sce4Json5Value9getObjectEv", json_value_get_object as _),
        ("_ZNK3sce4Json5ValueixEPKc", json_value_index_key as _),
        ("_ZNK3sce4Json5ValueixEm", json_value_index_num as _),
        ("_ZNK3sce4Json5Value5countEv", json_value_count as _),
        ("_ZNK3sce4Json5Value8getValueEm", json_value_get_value_num as _),
        ("_ZNK3sce4Json5Value8getValueERKNS0_6StringE", json_value_get_value_key as _),
        ("_ZN3sce4Json5Value10referValueEm", json_value_refer_value_num as _),
        ("_ZNK3sce4Json6Object4sizeEv", json_object_size as _),
        ("_ZN3sce4Json5Value10referArrayEv", json_value_refer_array as _),
        ("_ZN3sce4Json5Value11referObjectEv", json_value_refer_object as _),
        ("_ZN3sce4Json5Value10referValueERKNS0_6StringE", json_value_refer_value as _),
        ("_ZN3sce4Json5Value9serializeERNS0_6StringE", json_value_serialize as _),
        ("_ZNK3sce4Json5Value8toStringERNS0_6StringE", json_value_to_string as _),
        ("_ZN3sce4Json6Parser5parseERNS0_5ValueEPKcm", json_parser_parse as _),
        ("_ZN3sce4Json6StringaSERKS1_", json_string_assign as _),
        ("_ZNK3sce4Json6String5c_strEv", json_string_c_str as _),
        ("_ZNK3sce4Json6String5emptyEv", json_string_empty as _),
        ("_ZNK3sce4Json6String6lengthEv", json_string_length as _),
        ("_ZNK3sce4Json6StringeqEPKc", json_string_eq_cstr as _),
        ("_ZN3sce4Json5Array9push_backERKNS0_5ValueE", json_array_push_back as _),
        ("_ZNK3sce4Json5Array4sizeEv", json_array_size as _),
        ("_ZNK3sce4Json5Array5emptyEv", json_array_empty as _),
        ("_ZNK3sce4Json5Array4backEv", json_array_back as _),
        ("_ZNK3sce4Json5Array5beginEv", json_container_begin as _),
        ("_ZNK3sce4Json5Array3endEv", json_container_end as _),
        ("_ZNK3sce4Json5Array8iteratorneERKS2_", json_iter_ne as _),
        ("_ZN3sce4Json5Array8iteratorppEv", json_iter_inc as _),
        ("_ZNK3sce4Json5Array8iteratordeEv", json_array_iter_deref as _),
        ("_ZN3sce4Json6ObjectaSERKS1_", json_object_assign as _),
        ("_ZN3sce4Json6ObjectixERKNS0_6StringE", json_object_index as _),
        ("_ZN3sce4Json6Object5clearEv", json_object_clear as _),
        ("_ZNK3sce4Json6Object5beginEv", json_container_begin as _),
        ("_ZNK3sce4Json6Object3endEv", json_container_end as _),
        ("_ZNK3sce4Json6Object8iteratorneERKS2_", json_iter_ne as _),
        ("_ZN3sce4Json6Object8iteratorppEv", json_iter_inc as _),
        ("_ZNK3sce4Json6Object8iteratordeEv", json_object_iter_deref as _),
        ("_ZN3sce4Json11Initializer10initializeEPKNS0_13InitParameterE", json_initializer_initialize as _),
        ("_ZN3sce4Json11Initializer10initializeEPKNS0_14InitParameter2E", json_initializer_initialize as _),
        ("_ZN3sce4Json14InitParameter212setAllocatorEPNS0_12MemAllocatorEPv", json_init_param2_set_allocator as _),
        ("_ZN3sce4Json14InitParameter217setFileBufferSizeEm", json_init_param2_set_file_buffer_size as _),
        ("_ZN3sce4Json14InitParameter225setSpecialFloatFormatTypeENS0_22SpecialFloatFormatTypeE", json_init_param2_set_special_float_format as _),
        ("_ZN3sce4Json11Initializer9terminateEv", json_initializer_terminate as _),
    ] {
        r.func(L, name, addr as u64);
    }
    for nid in ["Xbl-LYVFNEE", "ukQodCmg99s", "bJWBpvGCIJU", "6tTbrt1O1SY"] {
        r.func_nid(L, nid, &format!("sce::Json global callback setter ({nid}, inferred)"), ::platform::guestspace::host(json_initializer_set_callback as u64) as *const () as u64);
    }
    r.func_nid(L, "00oCq0RwSAY", "sce::Json::Initializer::setGlobalNullAccessCallback (00oCq0RwSAY, inferred)", ::platform::guestspace::host(json_initializer_set_null_callback as u64) as *const () as u64);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tests share the title's one store of values, and count what lives in it.
    static ALONE: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

    /// A guest object's storage (a Value's 32 bytes covers the 8-byte kinds too).
    fn obj() -> u64 {
        Box::leak(Box::new([0u64; 4])).as_mut_ptr() as u64
    }
    fn c(s: &str) -> std::ffi::CString {
        std::ffi::CString::new(s).unwrap()
    }
    unsafe fn text(st: u64) -> String {
        let p = unsafe { json_string_c_str(st) } as *const std::ffi::c_char;
        unsafe { std::ffi::CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }

    /// Resident Evil Requiem's imports: a typed constructor, getValue by index and key,
    /// referValue by index (null past the end or off an array), Object::size.
    #[test]
    fn typed_ctor_get_value_refer_by_index_object_size() {
        let _alone = ALONE.lock();
        unsafe {
            let t = obj();
            json_value_ctor_type(t, ty::OBJECT);
            assert_eq!(json_value_get_type(t), ty::OBJECT);
            json_value_dtor(t);

            let v = obj();
            json_value_ctor(v);
            let src = r#"{"a":[10,20],"k":"x"}"#;
            assert_eq!(json_parser_parse(v, src.as_ptr(), src.len() as u64), 0);
            assert_eq!(json_object_size(json_value_get_object(v)), 2);
            let key = obj();
            json_string_ctor_cstr(key, c("a").as_ptr() as _);
            let a = json_value_get_value_key(v, key);
            assert_eq!(json_value_get_type(a), ty::ARRAY);
            assert_eq!(*(json_value_get_uinteger(json_value_get_value_num(a, 1)) as *const u64), 20);
            assert_eq!(json_value_get_type(json_value_get_value_num(a, 5)), ty::NULL);
            let e = json_value_refer_value_num(a, 0);
            assert_ne!(e, 0);
            assert_eq!(*(json_value_get_uinteger(e) as *const u64), 10);
            assert_eq!(json_value_refer_value_num(a, 2), 0);
            assert_eq!(json_value_refer_value_num(v, 0), 0);
            json_string_dtor(key);
            json_value_dtor(v);
        }
    }

    #[test]
    fn guest_api_end_to_end() {
        let _alone = ALONE.lock();
        unsafe {
            let base = with(|s| s.tree.live());
            let v = obj();
            json_value_ctor(v);
            let src = r#"{"a":[1,2,{"b":"x"}],"n":-3,"r":2.5,"t":true}"#;
            assert_eq!(json_parser_parse(v, src.as_ptr(), src.len() as u64), 0);
            assert_eq!(json_value_get_type(v), ty::OBJECT);
            // A failed parse leaves the value.
            assert!(json_parser_parse(v, b"{".as_ptr(), 1) < 0);
            assert_eq!(json_value_count(v), 4);

            let a = json_value_index_key(v, c("a").as_ptr() as _);
            assert_eq!(json_value_get_type(a), ty::ARRAY);
            assert_eq!(json_value_count(a), 3);
            assert_eq!(*(json_value_get_uinteger(json_value_index_num(a, 1)) as *const u64), 2);
            let b = json_value_index_key(json_value_index_num(a, 2), c("b").as_ptr() as _);
            let st = obj();
            json_string_ctor(st);
            json_value_to_string(b, st);
            assert_eq!(text(st), "x");
            assert_eq!(*(json_value_get_integer(json_value_index_key(v, c("n").as_ptr() as _)) as *const i64), -3);
            assert_eq!(*(json_value_get_real(json_value_index_key(v, c("r").as_ptr() as _)) as *const f64), 2.5);
            assert_eq!(*(json_value_get_boolean(json_value_index_key(v, c("t").as_ptr() as _)) as *const u8), 1);
            // Missing members, wrong types and out-of-range indices are null access.
            assert_eq!(json_value_get_type(json_value_index_key(v, c("zz").as_ptr() as _)), ty::NULL);
            assert_eq!(json_value_get_type(json_value_index_num(a, 9)), ty::NULL);
            assert_eq!(json_array_size(json_value_get_array(b)), 0);

            // Array iteration (iterators are plain words, copied freely).
            let arr = json_value_get_array(a);
            let (it, end) = (obj(), obj());
            json_container_begin(it, arr);
            json_container_end(end, arr);
            let mut n = 0;
            while json_iter_ne(it, end) != 0 {
                let e = json_array_iter_deref(it);
                if n < 2 { assert_eq!(json_value_get_type(e), ty::UINTEGER); }
                json_iter_inc(it);
                n += 1;
            }
            assert_eq!(n, 3);

            // Object iteration yields (key String, Value) pairs.
            let o = json_value_get_object(v);
            json_container_begin(it, o);
            json_container_end(end, o);
            let mut keys = Vec::new();
            while json_iter_ne(it, end) != 0 {
                let pair = json_object_iter_deref(it);
                keys.push(text(pair));
                assert!(json_value_get_type(pair + 8) != ty::NULL);
                json_iter_inc(it);
            }
            assert_eq!(keys, ["a", "n", "r", "t"]);

            // Building: Object o; o[k] = Value(5u); Value w(o); arrays by push_back.
            let ob = obj();
            json_object_ctor(ob);
            let k = obj();
            json_string_ctor_cstr(k, c("z").as_ptr() as _);
            let five = obj();
            json_value_ctor_ulong(five, 5);
            json_value_assign(json_object_index(ob, k), five);
            let ar = obj();
            json_array_ctor(ar);
            json_array_push_back(ar, five);
            json_array_push_back(ar, v);
            let av = obj();
            json_value_ctor_copy(av, ar);
            json_value_assign(json_value_refer_value(ob, k), av);
            // A missing member, or a value that is not an object, refers to nothing.
            let k2 = obj();
            json_string_ctor_cstr(k2, c("missing").as_ptr() as _);
            assert_eq!(json_value_refer_value(ob, k2), 0);
            assert_eq!(json_value_refer_value(five, k), 0);
            json_string_dtor(k2);
            let w = obj();
            json_value_ctor_copy(w, ob);
            json_value_serialize(w, st);
            assert_eq!(text(st), r#"{"z":[5,{"a":[1,2,{"b":"x"}],"n":-3,"r":2.5,"t":true}]}"#);
            json_value_set_cstr(w, c("s").as_ptr() as _);
            json_value_serialize(w, st);
            assert_eq!(text(st), r#""s""#);
            assert_eq!(json_string_length(st), 3);
            assert_eq!(json_string_eq_cstr(st, c("\"s\"").as_ptr() as _), 1);

            for (o, d) in [(v, json_value_dtor as guest_ty!(unsafe fn(u64))), (st, json_string_dtor), (ob, json_object_dtor),
                (k, json_string_dtor), (five, json_value_dtor), (ar, json_array_dtor), (av, json_value_dtor), (w, json_value_dtor)] {
                d(o);
            }
            // Everything the guest made is gone; destroying twice is harmless.
            json_value_dtor(v);
            assert_eq!(with(|s| s.tree.live()), base);
        }
    }
}
