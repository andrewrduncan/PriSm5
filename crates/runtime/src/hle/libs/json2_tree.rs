//! The value tree behind `libSceJson2` (`sce::Json`), in host memory: nodes in a slab with
//! generation-checked ids, JSON parsing and serialization. Pure Rust (no guest memory): the guest
//! glue in `json2.rs` keeps an id in each guest object and asks this tree for everything else.

/// `sce::Json::ValueType`, as Astro Bot's checks pin it: 0 null, 1 boolean, 2 integer (signed),
/// 3 unsigned integer, 4 real, 5 string, 6 array, 7 object.
pub mod ty {
    pub const NULL: u32 = 0;
    pub const BOOLEAN: u32 = 1;
    pub const INTEGER: u32 = 2;
    pub const UINTEGER: u32 = 3;
    pub const REAL: u32 = 4;
    pub const STRING: u32 = 5;
    pub const ARRAY: u32 = 6;
    pub const OBJECT: u32 = 7;
}

/// A node id: slot index and the slot's generation, so a stale id is caught.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct Id {
    pub index: u32,
    pub generation: u16,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Val {
    Null,
    Bool(bool),
    Int(i64),
    UInt(u64),
    Real(f64),
    /// Bytes, not UTF-8: a guest string may hold any bytes but NUL.
    Str(Vec<u8>),
    Array(Vec<Id>),
    /// Members in insertion order: (key node, a `Str`; value node).
    Object(Vec<(Id, Id)>),
}

impl Val {
    pub fn type_code(&self) -> u32 {
        match self {
            Val::Null => ty::NULL,
            Val::Bool(_) => ty::BOOLEAN,
            Val::Int(_) => ty::INTEGER,
            Val::UInt(_) => ty::UINTEGER,
            Val::Real(_) => ty::REAL,
            Val::Str(_) => ty::STRING,
            Val::Array(_) => ty::ARRAY,
            Val::Object(_) => ty::OBJECT,
        }
    }
    /// The empty value of a type (`Value::set(ValueType)`); an unknown code gives null.
    pub fn of_type(t: u32) -> Val {
        match t {
            ty::BOOLEAN => Val::Bool(false),
            ty::INTEGER => Val::Int(0),
            ty::UINTEGER => Val::UInt(0),
            ty::REAL => Val::Real(0.0),
            ty::STRING => Val::Str(Vec::new()),
            ty::ARRAY => Val::Array(Vec::new()),
            ty::OBJECT => Val::Object(Vec::new()),
            _ => Val::Null,
        }
    }
}

pub struct Node {
    pub val: Val,
    /// A root the guest constructed (and will destroy); children and shared nodes are not.
    pub owned: bool,
    /// Guest memory this node holds (the glue's reference block, a C-string copy): handed back
    /// through `Tree::released` when the node goes or its string changes.
    pub block: u64,
    pub cstr: u64,
}

struct Slot {
    generation: u16,
    node: Option<Node>,
}

#[derive(Default)]
pub struct Tree {
    slots: Vec<Slot>,
    free: Vec<u32>,
    /// Guest allocations to return to the pool (drained by the glue after each call).
    pub released: Vec<u64>,
    live: usize,
}

#[derive(Debug, PartialEq)]
pub struct ParseError {
    pub at: usize,
    pub what: &'static str,
}

impl Tree {
    /// Live nodes (tests check that nothing leaks).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn live(&self) -> usize {
        self.live
    }

    pub fn alloc(&mut self, val: Val, owned: bool) -> Id {
        let node = Node { val, owned, block: 0, cstr: 0 };
        self.live += 1;
        if let Some(index) = self.free.pop() {
            let s = &mut self.slots[index as usize];
            s.node = Some(node);
            return Id { index, generation: s.generation };
        }
        self.slots.push(Slot { generation: 1, node: Some(node) });
        Id { index: self.slots.len() as u32 - 1, generation: 1 }
    }

    pub fn get(&self, id: Id) -> Option<&Node> {
        let s = self.slots.get(id.index as usize)?;
        if s.generation != id.generation { return None; }
        s.node.as_ref()
    }

    pub fn get_mut(&mut self, id: Id) -> Option<&mut Node> {
        let s = self.slots.get_mut(id.index as usize)?;
        if s.generation != id.generation { return None; }
        s.node.as_mut()
    }

    /// The live id at a slot (iterators keep only the slot index).
    pub fn id_at(&self, index: u32) -> Option<Id> {
        let s = self.slots.get(index as usize)?;
        s.node.as_ref().map(|_| Id { index, generation: s.generation })
    }

    pub fn val(&self, id: Id) -> Option<&Val> {
        self.get(id).map(|n| &n.val)
    }

    /// Frees a node and everything under it.
    pub fn free(&mut self, id: Id) {
        let mut stack = vec![id];
        while let Some(id) = stack.pop() {
            let Some(s) = self.slots.get_mut(id.index as usize) else { continue };
            if s.generation != id.generation { continue; }
            let Some(node) = s.node.take() else { continue };
            s.generation = s.generation.wrapping_add(1).max(1);
            self.free.push(id.index);
            self.live -= 1;
            if node.block != 0 { self.released.push(node.block); }
            if node.cstr != 0 { self.released.push(node.cstr); }
            Self::children(&node.val, &mut stack);
        }
    }

    fn children(v: &Val, out: &mut Vec<Id>) {
        match v {
            Val::Array(a) => out.extend(a.iter().copied()),
            Val::Object(o) => o.iter().for_each(|&(k, v)| { out.push(k); out.push(v); }),
            _ => {}
        }
    }

    /// A deep copy of a node's value (new child nodes).
    pub fn copy_val(&mut self, id: Id) -> Val {
        let Some(v) = self.val(id).cloned() else { return Val::Null };
        match v {
            Val::Array(a) => Val::Array(a.into_iter().map(|c| self.copy_node(c)).collect()),
            Val::Object(o) => Val::Object(o.into_iter().map(|(k, c)| (self.copy_node(k), self.copy_node(c))).collect()),
            v => v,
        }
    }

    /// A deep copy as a new node (not owned).
    pub fn copy_node(&mut self, id: Id) -> Id {
        let v = self.copy_val(id);
        self.alloc(v, false)
    }

    /// Replaces a node's value, freeing what it held (and its C-string copy).
    pub fn set(&mut self, id: Id, val: Val) {
        let Some(n) = self.get_mut(id) else { return };
        let old = std::mem::replace(&mut n.val, val);
        let cstr = std::mem::take(&mut n.cstr);
        if cstr != 0 { self.released.push(cstr); }
        let mut gone = Vec::new();
        Self::children(&old, &mut gone);
        for c in gone { self.free(c); }
    }

    /// `dst = src` (deep). The copy is taken first, so `src` may lie under `dst`.
    pub fn assign(&mut self, dst: Id, src: Id) {
        if dst == src { return; }
        let v = self.copy_val(src);
        self.set(dst, v);
    }

    pub fn str_node(&mut self, s: &[u8]) -> Id {
        self.alloc(Val::Str(s.to_vec()), false)
    }

    /// An object member's value node, inserted as null when missing if `insert`.
    pub fn member(&mut self, obj: Id, key: &[u8], insert: bool) -> Option<Id> {
        let found = match self.val(obj)? {
            Val::Object(o) => o.iter().find(|&&(k, _)| matches!(self.val(k), Some(Val::Str(s)) if s == key)).map(|&(_, v)| v),
            _ => return None,
        };
        if found.is_some() || !insert { return found; }
        let k = self.str_node(key);
        let v = self.alloc(Val::Null, false);
        if let Some(Node { val: Val::Object(o), .. }) = self.get_mut(obj) { o.push((k, v)); }
        Some(v)
    }

    /// Appends a deep copy of `src` to an array node.
    pub fn push(&mut self, arr: Id, src: Id) -> bool {
        if !matches!(self.val(arr), Some(Val::Array(_))) { return false; }
        let c = self.copy_node(src);
        if let Some(Node { val: Val::Array(a), .. }) = self.get_mut(arr) { a.push(c); }
        true
    }

    /// Element count of an array or object (0 for anything else).
    pub fn count(&self, id: Id) -> usize {
        match self.val(id) {
            Some(Val::Array(a)) => a.len(),
            Some(Val::Object(o)) => o.len(),
            _ => 0,
        }
    }

    // ---- JSON text

    /// Parses JSON text into a new node (not owned).
    pub fn parse(&mut self, text: &[u8]) -> Result<Id, ParseError> {
        let mut p = Parser { s: text, i: 0 };
        p.ws();
        let mut made = Vec::new();
        let r = p.value(self, &mut made, 0).and_then(|id| {
            p.ws();
            if p.i < p.s.len() && p.s[p.i] != 0 { Err(p.err("text after the value")) } else { Ok(id) }
        });
        if r.is_err() {
            // (Nodes made so far are children of each other or loose: free the loose roots.)
            for id in made { self.free(id); }
        }
        r
    }

    /// JSON text of a node (compact).
    pub fn serialize(&self, id: Id, out: &mut Vec<u8>) {
        match self.val(id) {
            None | Some(Val::Null) => out.extend_from_slice(b"null"),
            Some(Val::Bool(b)) => out.extend_from_slice(if *b { b"true" } else { b"false" }),
            Some(Val::Int(v)) => out.extend_from_slice(v.to_string().as_bytes()),
            Some(Val::UInt(v)) => out.extend_from_slice(v.to_string().as_bytes()),
            Some(Val::Real(v)) => out.extend_from_slice(real_text(*v).as_bytes()),
            Some(Val::Str(s)) => quote(s, out),
            Some(Val::Array(a)) => {
                out.push(b'[');
                for (i, &c) in a.iter().enumerate() {
                    if i > 0 { out.push(b','); }
                    self.serialize(c, out);
                }
                out.push(b']');
            }
            Some(Val::Object(o)) => {
                out.push(b'{');
                for (i, &(k, c)) in o.iter().enumerate() {
                    if i > 0 { out.push(b','); }
                    match self.val(k) { Some(Val::Str(s)) => quote(s, out), _ => out.extend_from_slice(b"\"\"") }
                    out.push(b':');
                    self.serialize(c, out);
                }
                out.push(b'}');
            }
        }
    }

    /// `Value::toString`: a string's own bytes (no quotes), anything else as its JSON text.
    pub fn to_text(&self, id: Id, out: &mut Vec<u8>) {
        match self.val(id) {
            Some(Val::Str(s)) => out.extend_from_slice(s),
            _ => self.serialize(id, out),
        }
    }
}

/// A real as JSON that parses back as a real (it keeps a '.' or an exponent); NaN and the
/// infinities have no JSON form and are written as null.
pub fn real_text(v: f64) -> String {
    if v.is_finite() { format!("{v:?}") } else { "null".into() }
}

fn quote(s: &[u8], out: &mut Vec<u8>) {
    out.push(b'"');
    for &c in s {
        match c {
            b'"' => out.extend_from_slice(b"\\\""),
            b'\\' => out.extend_from_slice(b"\\\\"),
            b'\n' => out.extend_from_slice(b"\\n"),
            b'\r' => out.extend_from_slice(b"\\r"),
            b'\t' => out.extend_from_slice(b"\\t"),
            0x08 => out.extend_from_slice(b"\\b"),
            0x0c => out.extend_from_slice(b"\\f"),
            c if c < 0x20 => out.extend_from_slice(format!("\\u{c:04x}").as_bytes()),
            c => out.push(c),
        }
    }
    out.push(b'"');
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
}

/// Nesting deeper than this is refused (a guest's text cannot exhaust the host stack).
const MAX_DEPTH: usize = 512;

impl Parser<'_> {
    fn err(&self, what: &'static str) -> ParseError {
        ParseError { at: self.i, what }
    }
    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied().filter(|&c| c != 0)
    }
    fn ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) { self.i += 1; }
    }
    fn lit(&mut self, w: &[u8]) -> bool {
        if self.s[self.i..].starts_with(w) { self.i += w.len(); true } else { false }
    }

    fn value(&mut self, t: &mut Tree, made: &mut Vec<Id>, depth: usize) -> Result<Id, ParseError> {
        if depth > MAX_DEPTH { return Err(self.err("nested too deeply")); }
        let v = match self.peek() {
            None => return Err(self.err("unexpected end")),
            Some(b'n') if self.lit(b"null") => Val::Null,
            Some(b't') if self.lit(b"true") => Val::Bool(true),
            Some(b'f') if self.lit(b"false") => Val::Bool(false),
            Some(b'"') => Val::Str(self.string()?),
            Some(b'-' | b'0'..=b'9') => self.number()?,
            Some(b'[') => {
                self.i += 1;
                let arr = t.alloc(Val::Array(Vec::new()), false);
                made.push(arr);
                self.ws();
                if self.peek() == Some(b']') { self.i += 1; return Ok(arr); }
                loop {
                    self.ws();
                    let c = self.value(t, made, depth + 1)?;
                    made.retain(|&m| m != c);
                    if let Some(Node { val: Val::Array(a), .. }) = t.get_mut(arr) { a.push(c); }
                    self.ws();
                    match self.peek() {
                        Some(b',') => self.i += 1,
                        Some(b']') => { self.i += 1; break; }
                        _ => return Err(self.err("expected ',' or ']'")),
                    }
                }
                return Ok(arr);
            }
            Some(b'{') => {
                self.i += 1;
                let obj = t.alloc(Val::Object(Vec::new()), false);
                made.push(obj);
                self.ws();
                if self.peek() == Some(b'}') { self.i += 1; return Ok(obj); }
                loop {
                    self.ws();
                    if self.peek() != Some(b'"') { return Err(self.err("expected a key")); }
                    let key = self.string()?;
                    self.ws();
                    if self.peek() != Some(b':') { return Err(self.err("expected ':'")); }
                    self.i += 1;
                    self.ws();
                    let c = self.value(t, made, depth + 1)?;
                    made.retain(|&m| m != c);
                    // A repeated key keeps its place and takes the later value.
                    match t.member(obj, &key, false) {
                        Some(old) => {
                            let v = std::mem::replace(&mut t.get_mut(c).unwrap().val, Val::Null);
                            t.set(old, v);
                            t.free(c);
                        }
                        None => {
                            let k = t.str_node(&key);
                            if let Some(Node { val: Val::Object(o), .. }) = t.get_mut(obj) { o.push((k, c)); }
                        }
                    }
                    self.ws();
                    match self.peek() {
                        Some(b',') => self.i += 1,
                        Some(b'}') => { self.i += 1; break; }
                        _ => return Err(self.err("expected ',' or '}'")),
                    }
                }
                return Ok(obj);
            }
            _ => return Err(self.err("unexpected character")),
        };
        let id = t.alloc(v, false);
        made.push(id);
        Ok(id)
    }

    fn hex4(&mut self) -> Result<u32, ParseError> {
        let h = self.s.get(self.i..self.i + 4).ok_or_else(|| self.err("short \\u escape"))?;
        let v = std::str::from_utf8(h).ok().and_then(|h| u32::from_str_radix(h, 16).ok()).ok_or_else(|| self.err("bad \\u escape"))?;
        self.i += 4;
        Ok(v)
    }

    fn string(&mut self) -> Result<Vec<u8>, ParseError> {
        self.i += 1;
        let mut out = Vec::new();
        loop {
            let c = self.peek().ok_or_else(|| self.err("unterminated string"))?;
            self.i += 1;
            match c {
                b'"' => return Ok(out),
                b'\\' => {
                    let e = self.peek().ok_or_else(|| self.err("unterminated escape"))?;
                    self.i += 1;
                    match e {
                        b'"' | b'\\' | b'/' => out.push(e),
                        b'b' => out.push(8),
                        b'f' => out.push(12),
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'u' => {
                            let mut cp = self.hex4()?;
                            if (0xd800..0xdc00).contains(&cp) && self.lit(b"\\u") {
                                let lo = self.hex4()?;
                                if (0xdc00..0xe000).contains(&lo) {
                                    cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
                                }
                            }
                            let ch = char::from_u32(cp).unwrap_or('\u{fffd}');
                            out.extend_from_slice(ch.encode_utf8(&mut [0; 4]).as_bytes());
                        }
                        _ => return Err(self.err("bad escape")),
                    }
                }
                c => out.push(c),
            }
        }
    }

    /// A number: a non-negative integer is unsigned (Astro Bot asserts type 3 on such fields),
    /// a negative one signed, one with a fraction or exponent (or out of 64-bit range) real.
    fn number(&mut self) -> Result<Val, ParseError> {
        let start = self.i;
        let mut real = false;
        if self.peek() == Some(b'-') { self.i += 1; }
        if !matches!(self.peek(), Some(b'0'..=b'9')) { return Err(self.err("bad number")); }
        while let Some(c) = self.peek() {
            match c {
                b'0'..=b'9' => {}
                b'.' | b'e' | b'E' | b'+' => real = true,
                b'-' if real => {}
                _ => break,
            }
            self.i += 1;
        }
        let text = std::str::from_utf8(&self.s[start..self.i]).map_err(|_| self.err("bad number"))?;
        if !real {
            if text.starts_with('-') {
                if let Ok(v) = text.parse::<i64>() { return Ok(Val::Int(v)); }
            } else if let Ok(v) = text.parse::<u64>() {
                return Ok(Val::UInt(v));
            }
        }
        text.parse::<f64>().map(Val::Real).map_err(|_| self.err("bad number"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round(t: &mut Tree, text: &str) -> String {
        let id = t.parse(text.as_bytes()).expect("parses");
        let mut out = Vec::new();
        t.serialize(id, &mut out);
        t.free(id);
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn parse_serialize_round_trip() {
        let mut t = Tree::default();
        let text = r#"{"a":1,"b":-2,"c":1.5,"d":[true,false,null],"e":{"x":"y\n\"z\""},"f":1e20,"g":[]}"#;
        assert_eq!(round(&mut t, text), r#"{"a":1,"b":-2,"c":1.5,"d":[true,false,null],"e":{"x":"y\n\"z\""},"f":1e20,"g":[]}"#);
        assert_eq!(round(&mut t, " [ 1 , 2 ]\n"), "[1,2]");
        assert_eq!(round(&mut t, r#""é😀\/""#), "\"\u{e9}\u{1f600}/\"");
        assert_eq!(t.live(), 0);
    }

    #[test]
    fn number_types() {
        let mut t = Tree::default();
        for (s, want) in [("5", ty::UINTEGER), ("-5", ty::INTEGER), ("5.0", ty::REAL), ("18446744073709551615", ty::UINTEGER),
            ("18446744073709551616", ty::REAL), ("-9223372036854775809", ty::REAL), ("1e3", ty::REAL)] {
            let id = t.parse(s.as_bytes()).unwrap();
            assert_eq!(t.val(id).unwrap().type_code(), want, "{s}");
            t.free(id);
        }
        // A real keeps its type through text.
        assert_eq!(round(&mut t, "2.0"), "2.0");
    }

    #[test]
    fn parse_errors_leave_nothing() {
        let mut t = Tree::default();
        for s in ["", "[1,", "{\"a\" 1}", "[1 2]", "tru", "\"abc", "{\"a\":[1,{\"b\":}]}", "1 2", "-", "[1]x"] {
            assert!(t.parse(s.as_bytes()).is_err(), "{s:?}");
        }
        assert_eq!(t.live(), 0);
        // Text ends at a NUL, as a C string would.
        let id = t.parse(b"[1]\0garbage").unwrap();
        t.free(id);
        let deep = "[".repeat(MAX_DEPTH + 2);
        assert!(t.parse(deep.as_bytes()).is_err());
        assert_eq!(t.live(), 0);
    }

    #[test]
    fn duplicate_keys_keep_place_take_last() {
        let mut t = Tree::default();
        assert_eq!(round(&mut t, r#"{"a":1,"b":2,"a":[3]}"#), r#"{"a":[3],"b":2}"#);
        assert_eq!(t.live(), 0);
    }

    #[test]
    fn tree_ops_copy_assign_free() {
        let mut t = Tree::default();
        let root = t.alloc(Val::Object(Vec::new()), true);
        let a = t.member(root, b"list", true).unwrap();
        t.set(a, Val::Array(Vec::new()));
        let one = t.alloc(Val::UInt(1), false);
        assert!(t.push(a, one));
        assert!(t.push(a, one));
        t.free(one);
        assert_eq!(t.count(a), 2);
        assert_eq!(t.member(root, b"missing", false), None);
        // Copies are deep: changing the copy leaves the original.
        let c = t.copy_node(root);
        let ca = t.member(c, b"list", false).unwrap();
        t.set(ca, Val::Null);
        assert_eq!(t.count(a), 2);
        // Assigning a node its own child works (the copy is taken first).
        t.assign(root, a);
        assert_eq!(t.val(root).unwrap().type_code(), ty::ARRAY);
        assert_eq!(t.count(root), 2);
        let mut out = Vec::new();
        t.serialize(root, &mut out);
        assert_eq!(out, b"[1,1]");
        t.free(root);
        t.free(c);
        assert_eq!(t.live(), 0);
        // A stale id finds nothing.
        assert!(t.get(root).is_none());
    }

    #[test]
    fn released_guest_memory() {
        let mut t = Tree::default();
        let s = t.str_node(b"abc");
        t.get_mut(s).unwrap().cstr = 0x1000;
        t.get_mut(s).unwrap().block = 0x2000;
        t.set(s, Val::Str(b"abcd".to_vec()));
        assert_eq!(t.released, vec![0x1000]);
        t.free(s);
        assert_eq!(t.released, vec![0x1000, 0x2000]);
    }

    #[test]
    fn to_text_and_reals() {
        let mut t = Tree::default();
        let s = t.str_node(b"plain \"text\"");
        let mut out = Vec::new();
        t.to_text(s, &mut out);
        assert_eq!(out, b"plain \"text\"");
        assert_eq!(real_text(1.0), "1.0");
        assert_eq!(real_text(f64::NAN), "null");
        t.free(s);
    }
}
