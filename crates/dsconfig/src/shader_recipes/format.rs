use super::*;
use serde::de::{Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Value, json};
use std::{
    fmt,
    io::{self, BufRead, Write},
};

// serde_json::Value alone silently replaces duplicate keys. Lists may later come
// from contributors, so reject them at every nesting level before field admission.
struct Unique(Value);
impl<'de> Deserialize<'de> for Unique {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Unique;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a bounded recipe value")
            }
            fn visit_bool<E: serde::de::Error>(self, v: bool) -> Result<Unique, E> {
                Ok(Unique(Value::Bool(v)))
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_f64<E: serde::de::Error>(self, _: f64) -> Result<Unique, E> {
                Err(E::custom("nonintegral number"))
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_unit<E: serde::de::Error>(self) -> Result<Unique, E> {
                Ok(Unique(Value::Null))
            }
            fn visit_none<E: serde::de::Error>(self) -> Result<Unique, E> {
                Ok(Unique(Value::Null))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> Result<Unique, A::Error> {
                let mut out = Vec::new();
                while let Some(Unique(v)) = a.next_element()? {
                    if out.len() >= MAX_SITES * 4 {
                        return Err(serde::de::Error::custom("array limit"));
                    }
                    out.push(v);
                }
                Ok(Unique(Value::Array(out)))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> Result<Unique, A::Error> {
                let mut out = Map::new();
                while let Some(k) = a.next_key::<String>()? {
                    if out.len() >= 64 || out.contains_key(&k) {
                        return Err(serde::de::Error::custom("object limit or duplicate key"));
                    }
                    let Unique(v) = a.next_value()?;
                    out.insert(k, v);
                }
                Ok(Unique(Value::Object(out)))
            }
        }
        d.deserialize_any(V)
    }
}
fn obj<'a>(v: &'a Value, keys: &[&str]) -> Option<&'a Map<String, Value>> {
    let m = v.as_object()?;
    m.keys().all(|k| keys.contains(&k.as_str())).then_some(m)
}
fn n(v: &Value, max: u64) -> Option<u64> {
    v.as_u64().filter(|&n| n <= max)
}
fn u(v: &Value) -> Option<u32> {
    Some(n(v, u32::MAX as u64)? as u32)
}
fn b(v: &Value) -> Option<bool> {
    v.as_bool()
}
/// Absent: unknown, as in lists from before it.
fn learned(v: Option<&Value>) -> Option<Option<Learned>> {
    let Some(v) = v else { return Some(None) };
    let m = obj(v, &["kind", "growth"])?;
    let growth = n(m.get("growth")?, Learned::MOST as u64)? as u8;
    Some(Some(match (m.get("kind")?.as_str()?, growth) {
        ("no", 0) => Learned::No,
        ("tables", g) => Learned::Tables(g),
        ("pools", g) => Learned::Pools(g),
        _ => return None,
    }))
}
fn put_learned(v: &mut Value, l: Option<Learned>) {
    let (kind, growth) = match l {
        None => return,
        Some(Learned::No) => ("no", 0),
        Some(Learned::Tables(g)) => ("tables", g),
        Some(Learned::Pools(g)) => ("pools", g),
    };
    v["learned"] = json!({"kind":kind,"growth":growth});
}
fn fp(v: &Value) -> Option<Fingerprint> {
    Fingerprint::from_hex(v.as_str()?)
}

fn fixed<T, const N: usize>(v: &Value, mut f: impl FnMut(&Value) -> Option<T>) -> Option<[T; N]> {
    let a = v.as_array()?;
    if a.len() != N {
        return None;
    }
    a.iter()
        .map(&mut f)
        .collect::<Option<Vec<_>>>()?
        .try_into()
        .ok()
}
fn opt8(v: &Value, max: u64) -> Option<Option<u8>> {
    if v.is_null() {
        Some(None)
    } else {
        Some(Some(n(v, max)? as u8))
    }
}
fn selectors(v: &Value) -> Option<u16> {
    // This is a packed descriptor field, not an enum. Preserve every bounded
    // bit, including selectors ordinary raw/typed instructions may ignore.
    Some(n(v, 4095)? as u16)
}

fn bindings(v: &Value) -> Option<Vec<Binding>> {
    let a = v.as_array()?;
    if a.len() > MAX_BINDINGS {
        return None;
    }
    let mut out = Vec::new();
    let mut total = 0;
    for v in a {
        let kind = v.get("kind")?.as_str()?;
        let keys: &[&str] = match kind {
            "buffer" if v.get("paged").is_some() => &["kind", "sites", "format", "selectors", "paged"],
            "buffer" => &["kind", "sites", "format", "selectors"],
            "image" => &["kind", "sites", "dimension", "class", "depth", "order"],
            "sampler" => &["kind", "sites", "unnormalized"],
            "global" => &["kind", "sites"],
            _ => return None,
        };
        let m = obj(v, keys)?;
        let resource = match kind {
            "buffer" => Resource::Buffer {
                format: if m.get("format")?.as_str() == Some("runtime") {
                    BufferFormat::Runtime
                } else {
                    BufferFormat::Fixed(n(m.get("format")?, 254)? as u8)
                },
                selectors: selectors(m.get("selectors")?)?,
                // (Written only where it is so: lists from before it read and write the same.)
                paged: match m.get("paged") {
                    None => false,
                    Some(v) if b(v)? => true,
                    Some(_) => return None,
                },
            },
            "image" => Resource::Image {
                dimension: n(m.get("dimension")?, 9)? as u8,
                class: n(m.get("class")?, 2)? as u8,
                depth: b(m.get("depth")?)?,
                order: selectors(m.get("order")?)?,
            },
            "sampler" => Resource::Sampler {
                unnormalized: b(m.get("unnormalized")?)?,
            },
            _ => Resource::Global,
        };
        let at = m.get("sites")?.as_array()?;
        if at.is_empty() {
            return None;
        }
        total += at.len();
        if total > MAX_SITES {
            return None;
        }
        let mut sites = Vec::new();
        for x in at {
            let pair = fixed::<u32, 2>(x, u)?;
            if pair[0] & 3 != 0 || pair[0] >= 1 << 20 || pair[1] > 1 {
                return None;
            }
            let sampler = pair[1] == 1;
            if sampler != matches!(resource, Resource::Sampler { .. }) {
                return None;
            }
            sites.push(Site {
                pc: pair[0],
                sampler,
            });
        }
        out.push(Binding { sites, resource });
    }
    canonical_bindings(out)
}
pub fn canonical_bindings(rows: Vec<Binding>) -> Option<Vec<Binding>> {
    let mut sites = BTreeMap::new();
    let mut kinds = BTreeMap::<Resource, Vec<Site>>::new();
    for row in rows {
        for site in row.sites {
            if sites.get(&site).is_some_and(|old| old != &row.resource) {
                return None;
            }
            sites.insert(site, row.resource.clone());
            kinds.entry(row.resource.clone()).or_default().push(site);
        }
    }
    Some(
        kinds
            .into_iter()
            .map(|(resource, mut sites)| {
                sites.sort_unstable();
                sites.dedup();
                Binding { resource, sites }
            })
            .collect(),
    )
}
fn input(v: &Value) -> Option<Input> {
    let m = obj(v, &["parameter", "flat", "default", "custom"])?;
    Some(Input {
        parameter: n(m.get("parameter")?, 31)? as u8,
        flat: b(m.get("flat")?)?,
        default: opt8(m.get("default")?, 3)?,
        custom: b(m.get("custom")?)?,
    })
}
fn target(v: &Value) -> Option<Target> {
    let m = obj(v, &["export", "class", "target", "permutation"])?;
    Some(Target {
        export: n(m.get("export")?, 9)? as u8,
        class: n(m.get("class")?, 2)? as u8,
        target: opt8(m.get("target")?, 7)?,
        permutation: fixed(m.get("permutation")?, |v| Some(n(v, 3)? as u8))?,
    })
}

fn stage(v: &Value) -> Option<Stage> {
    let m = obj(
        v,
        &[
            "code",
            "users",
            "wave64",
            "batched",
            "base_instance",
            "position",
            "input_mask",
            "inputs",
            "targets",
            "early_tests",
            "early_ok",
            "depth_side",
            "tessellation",
            "fused",
            "bindings",
            "primitive",
            "learned",
        ],
    )?;
    let ins = m.get("inputs")?.as_array()?;
    if ins.len() > 32 {
        return None;
    }
    let fused = match m.get("fused")? {
        Value::Null => None,
        x => {
            let f = obj(x, &["front", "back", "offset"])?;
            let offset = u(f.get("offset")?)?;
            if offset & 3 != 0 || offset >= MAX_FUSED_OFFSET {
                return None;
            }
            Some(Fused {
                front: fp(f.get("front")?)?,
                back: fp(f.get("back")?)?,
                offset,
            })
        }
    };
    Some(Stage {
        code: fp(m.get("code")?)?,
        users: n(m.get("users")?, 32)? as u8,
        wave64: b(m.get("wave64")?)?,
        batched: b(m.get("batched")?)?,
        base_instance: opt8(m.get("base_instance")?, 127)?,
        position: u(m.get("position")?)?,
        ps_input_addr: u(m.get("input_mask")?)?,
        inputs: ins.iter().map(input).collect::<Option<_>>()?,
        targets: fixed(m.get("targets")?, target)?,
        early_tests: b(m.get("early_tests")?)?,
        early_ok: b(m.get("early_ok")?)?,
        depth_side: n(m.get("depth_side")?, 2)? as u8,
        tessellation: u(m.get("tessellation")?)?,
        fused,
        learned: learned(m.get("learned"))?,
        primitive: match m.get("primitive") {
            None | Some(Value::Null) => None,
            Some(v) => {
                let p = obj(v, &["lds_bytes", "triangles"])?;
                let lds = n(p.get("lds_bytes")?, 255 * 512)? as u32;
                if lds % 512 != 0 {
                    return None;
                }
                Some(Primitive {
                    lds_bytes: lds,
                    triangles: b(p.get("triangles")?)?,
                })
            }
        },
        bindings: bindings(m.get("bindings")?)?,
    })
}
/// The fill mode (0 to 2), the draw's samples as a power of two in bits 4 and 5, and whether it
/// shades each of them in bit 7. (Older readers skip a multisampled draw's line.)
fn fill(v: &Value) -> Option<u8> {
    let f = n(v, 0xFF)? as u8;
    (f & 0xF <= 2 && f & 0x40 == 0 && (f & 0x80 == 0 || f & 0x30 != 0)).then_some(f)
}
fn state(v: &Value) -> Option<GraphicsState> {
    let m = obj(
        v,
        &[
            "rectangle",
            "colors",
            "blend",
            "masks",
            "depth",
            "topology",
            "depth_clamp",
            "fill",
            "places",
        ],
    )?;
    let fill = fill(m.get("fill")?)?;
    let places = match m.get("places") {
        // (Said only of a multisampled draw, and only when the title sets them.)
        Some(v) => fixed(v, u).filter(|p| fill & 0x30 != 0 && *p != [0; 16])?,
        None => [0; 16],
    };
    Some(GraphicsState {
        rectangle: b(m.get("rectangle")?)?,
        colors: fixed(m.get("colors")?, |v| Some(n(v, i32::MAX as u64)? as u32))?,
        blend: fixed(m.get("blend")?, u)?,
        masks: fixed(m.get("masks")?, |v| Some(n(v, 15)? as u8))?,
        depth: n(m.get("depth")?, i32::MAX as u64)? as u32,
        topology: n(m.get("topology")?, 3)? as u8,
        depth_clamp: n(m.get("depth_clamp")?, 3)? as u8,
        fill,
        places,
    })
}

pub fn decode_line(line: &[u8]) -> Option<Record> {
    if line.len() > MAX_LINE_BYTES {
        return None;
    }
    let mut d = serde_json::Deserializer::from_slice(line);
    let Unique(v) = Unique::deserialize(&mut d).ok()?;
    d.end().ok()?;
    let m = obj(
        &v,
        &[
            "version",
            "compute",
            "graphics",
            "runs",
            "runs_exact",
            "first_use",
            "source_count",
        ],
    )?;
    if u(m.get("version")?)? != VERSION {
        return None;
    }
    let recipe = match (m.get("compute"), m.get("graphics")) {
        (Some(c), None) => {
            let c = obj(
                c,
                &[
                    "code", "rsrc2", "local", "wave64", "batched", "partial", "learned", "waits", "bindings",
                ],
            )?;
            let local = fixed::<u32, 3>(c.get("local")?, |v| {
                u(v).filter(|n| (1..=1024).contains(n))
            })?;
            let product = local
                .iter()
                .try_fold(1u64, |a, &b| a.checked_mul(b as u64))?;
            if product > 1024 {
                return None;
            }
            Recipe::Compute(Compute {
                code: fp(c.get("code")?)?,
                rsrc2: u(c.get("rsrc2")?)?,
                local,
                wave64: b(c.get("wave64")?)?,
                batched: b(c.get("batched")?)?,
                partial: match c.get("partial") {
                    None | Some(Value::Null) => None,
                    Some(v) => Some(b(v)?),
                },
                learned: learned(c.get("learned"))?,
                // (Absent: not; the only form lists held before.)
                waits: c.get("waits").map_or(Some(false), b)?,
                bindings: bindings(c.get("bindings")?)?,
            })
        }
        (None, Some(g)) => {
            let g = obj(g, &["vertex", "pixel", "state"])?;
            Recipe::Graphics {
                vertex: stage(g.get("vertex")?)?,
                pixel: if g.get("pixel")?.is_null() {
                    None
                } else {
                    let p = stage(g.get("pixel")?)?;
                    if p.primitive.is_some() {
                        return None;
                    }
                    Some(p)
                },
                state: state(g.get("state")?)?,
            }
        }
        _ => return None,
    };
    Some(Record {
        recipe,
        runs: n(m.get("runs")?, 1_000_000_000)? as u32,
        runs_exact: b(m.get("runs_exact")?)?,
        first_use: u(m.get("first_use")?)?,
        source_count: m
            .get("source_count")
            .map(|v| n(v, 1_000_000_000).map(|n| n as u32))
            .unwrap_or(Some(1))?,
    })
}

/// The reader bounds a line while consuming it; an oversized line never grows
/// a temporary allocation until the next newline. No rejected payload is logged.
pub fn read(mut input: impl BufRead) -> io::Result<(Book, ReadReport)> {
    let (mut book, mut report, mut line, mut bytes, mut over) = (
        Book::default(),
        ReadReport::default(),
        Vec::new(),
        0usize,
        false,
    );
    loop {
        let buf = input.fill_buf()?;
        if buf.is_empty() {
            break;
        }
        let take = buf
            .iter()
            .position(|&b| b == b'\n')
            .map_or(buf.len(), |i| i + 1);
        bytes = bytes.saturating_add(take);
        if bytes > MAX_FILE_BYTES {
            report.limited = true;
            break;
        }
        let ended = buf[take - 1] == b'\n';
        if !over {
            if line.len().saturating_add(take) > MAX_LINE_BYTES {
                over = true;
                line.clear();
            } else {
                line.extend_from_slice(&buf[..take]);
            }
        }
        input.consume(take);
        if ended {
            if report.accepted + report.skipped >= MAX_RECORDS {
                report.limited = true;
                break;
            }
            if !over {
                if let Some(row) = decode_line(&line) {
                    report.accepted += 1;
                    match book.insert(row) {
                        Insertion::Added => {}
                        Insertion::Duplicate => report.duplicates += 1,
                        Insertion::ShaderFull => { report.accepted-=1; report.skipped+=1; }
                        Insertion::Full => {
                            report.accepted -= 1;
                            report.limited = true;
                        }
                    }
                } else {
                    report.skipped += 1;
                }
            } else {
                report.skipped += 1;
            }
            line.clear();
            over = false;
        }
    }
    if !report.limited && (!line.is_empty() || over) {
        if report.accepted + report.skipped >= MAX_RECORDS {
            report.limited = true;
        } else if over {
            report.skipped += 1;
        } else if let Some(row) = decode_line(&line) {
            report.accepted += 1;
            match book.insert(row) {
                Insertion::Added => {}
                Insertion::Duplicate => report.duplicates += 1,
                        Insertion::ShaderFull => { report.accepted-=1; report.skipped+=1; }
                Insertion::Full => {
                    report.accepted -= 1;
                    report.limited = true;
                }
            }
        } else {
            report.skipped += 1;
        }
    }
    Ok((book, report))
}

fn fingerprint(f: Fingerprint) -> Value {
    json!(f.hex())
}
fn binding_value(row: &Binding) -> Value {
    let mut v = match &row.resource {
        Resource::Buffer { format, selectors, paged } => {
            let mut v = json!({"kind":"buffer","format":match format{BufferFormat::Fixed(f)=>json!(f),BufferFormat::Runtime=>json!("runtime")},"selectors":selectors});
            if *paged {
                v["paged"] = json!(true);
            }
            v
        }
        Resource::Image {
            dimension,
            class,
            depth,
            order,
        } => {
            json!({"kind":"image","dimension":dimension,"class":class,"depth":depth,"order":order})
        }
        Resource::Sampler { unnormalized } => json!({"kind":"sampler","unnormalized":unnormalized}),
        Resource::Global => json!({"kind":"global"}),
    };
    v["sites"] = json!(
        row.sites
            .iter()
            .map(|s| [s.pc, s.sampler as u32])
            .collect::<Vec<_>>()
    );
    v
}
fn stage_value(s: &Stage) -> Value {
    let mut v = json!({"code":fingerprint(s.code),"users":s.users,"wave64":s.wave64,"batched":s.batched,"base_instance":s.base_instance,"position":s.position,"input_mask":s.ps_input_addr,
        "inputs":s.inputs.iter().map(|p|json!({"parameter":p.parameter,"flat":p.flat,"default":p.default,"custom":p.custom})).collect::<Vec<_>>(),
        "targets":s.targets.iter().map(|m|json!({"export":m.export,"class":m.class,"target":m.target,"permutation":m.permutation})).collect::<Vec<_>>(),
        "early_tests":s.early_tests,"early_ok":s.early_ok,"depth_side":s.depth_side,"tessellation":s.tessellation,
        "fused":s.fused.map(|f|json!({"front":fingerprint(f.front),"back":fingerprint(f.back),"offset":f.offset})),"primitive":s.primitive.map(|p|json!({"lds_bytes":p.lds_bytes,"triangles":p.triangles})),"bindings":s.bindings.iter().map(binding_value).collect::<Vec<_>>()});
    put_learned(&mut v, s.learned);
    v
}
fn record_value(r: &Record) -> Value {
    let mut v = json!({"version":VERSION,"runs":r.runs,"runs_exact":r.runs_exact,"first_use":r.first_use,"source_count":r.source_count});
    match &r.recipe {
        Recipe::Compute(c) => {
            v["compute"] = json!({"code":fingerprint(c.code),"rsrc2":c.rsrc2,"local":c.local,"wave64":c.wave64,"batched":c.batched,"partial":c.partial,"bindings":c.bindings.iter().map(binding_value).collect::<Vec<_>>()});
            put_learned(&mut v["compute"], c.learned);
            if c.waits {
                v["compute"]["waits"] = json!(true);
            }
        }
        Recipe::Graphics {
            vertex,
            pixel,
            state: s,
        } => {
            v["graphics"] = json!({"vertex":stage_value(vertex),"pixel":pixel.as_ref().map(stage_value),"state":{"rectangle":s.rectangle,"colors":s.colors,"blend":s.blend,"masks":s.masks,"depth":s.depth,"topology":s.topology,"depth_clamp":s.depth_clamp,"fill":s.fill}});
            if s.places != [0; 16] {
                v["graphics"]["state"]["places"] = json!(s.places);
            }
        }
    }
    v
}

pub fn encode_line(r: &Record) -> Option<Vec<u8>> {
    // Export and import share admission, including numeric domains and the absence
    // of arbitrary strings. Re-encoding gives canonical binding/site order.
    let bytes = serde_json::to_vec(&record_value(r)).ok()?;
    let admitted = decode_line(&bytes)?;
    serde_json::to_vec(&record_value(&admitted)).ok()
}
pub fn write(book: &Book, mut output: impl Write) -> io::Result<usize> {
    let mut bytes = 0;
    for r in book.records() {
        let line = encode_line(r).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "recipe exceeds the portable schema",
            )
        })?;
        if bytes + line.len() + 1 > MAX_FILE_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "recipe file limit",
            ));
        }
        output.write_all(&line)?;
        output.write_all(b"\n")?;
        bytes += line.len() + 1;
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn compute() -> Record {
        Record {
            recipe: Recipe::Compute(Compute {
                code: Fingerprint([1; 32]),
                rsrc2: 4,
                local: [64, 1, 1],
                wave64: true,
                batched: false,
                partial: Some(false),
                learned: Some(Learned::No),
                waits: false,
                bindings: vec![Binding {
                    sites: vec![Site {
                        pc: 8,
                        sampler: false,
                    }],
                    resource: Resource::Buffer {
                        format: BufferFormat::Runtime,
                        selectors: 0,
                        paged: false,
                    },
                }],
            }),
            runs: 3,
            runs_exact: true,
            first_use: 2,
            source_count: 1,
        }
    }
    fn value() -> Value {
        record_value(&compute())
    }
    fn row(v: &Value) -> Option<Record> {
        decode_line(&serde_json::to_vec(v).unwrap())
    }
    #[test]
    fn observed_partial_variants_and_source_counts_survive() {
        let mut r = compute();
        r.source_count = 2;
        let Recipe::Compute(ref mut c) = r.recipe else {
            unreachable!()
        };
        c.partial = Some(true);
        let bytes = encode_line(&r).unwrap();
        assert_eq!(decode_line(&bytes), Some(r.clone()));
        let mut old = record_value(&r);
        old.as_object_mut().unwrap().remove("source_count");
        old["compute"].as_object_mut().unwrap().remove("partial");
        let old = decode_line(&serde_json::to_vec(&old).unwrap()).unwrap();
        assert_eq!(old.source_count, 1);
        let Recipe::Compute(c) = old.recipe else {
            unreachable!()
        };
        assert_eq!(c.partial, None);
    }

    #[test]
    fn how_a_version_bound_its_tables_survives_and_is_a_version_of_its_own() {
        let mut book = Book::default();
        for l in [None, Some(Learned::No), Some(Learned::Tables(0)), Some(Learned::Pools(0)), Some(Learned::Pools(2))] {
            let mut r = compute();
            let Recipe::Compute(ref mut c) = r.recipe else { unreachable!() };
            c.learned = l;
            assert_eq!(decode_line(&encode_line(&r).unwrap()), Some(r.clone()));
            let expected=if l==Some(Learned::No) {Insertion::Duplicate}else{Insertion::Added};
            assert_eq!(book.insert(r),expected,"known No replaces the earlier unknown");
        }
        assert_eq!(book.len(),4,"only four actually known learning modes, no legacy duplicate");
        let mut old = value();
        old["compute"].as_object_mut().unwrap().remove("learned");
        let Recipe::Compute(old) = row(&old).unwrap().recipe else { unreachable!() };
        assert_eq!(old.learned, None, "a list from before it says nothing, not `No`");
        for bad in [json!({"kind":"pools","growth":3}), json!({"kind":"no","growth":1}), json!({"kind":"x","growth":0}), json!({"kind":"pools"}), json!(true)] {
            let mut v = value();
            v["compute"]["learned"] = bad;
            assert!(row(&v).is_none());
        }
    }

    #[test]
    fn a_waiting_programs_version_is_told_apart_and_older_lists_have_none() {
        let mut r = compute();
        assert!(value()["compute"].get("waits").is_none());
        let mut book = Book::default();
        assert_eq!(book.insert(r.clone()), Insertion::Added);
        let Recipe::Compute(ref mut c) = r.recipe else { unreachable!() };
        c.waits = true;
        assert_eq!(decode_line(&encode_line(&r).unwrap()), Some(r.clone()));
        assert_eq!(book.insert(r), Insertion::Added);
    }

    #[test]
    fn declarative_compute_round_trips_without_local_profile() {
        let r = compute();
        let bytes = encode_line(&r).unwrap();
        assert_eq!(decode_line(&bytes), Some(r));
        for forbidden in [
            "code_base",
            "driver",
            "translation",
            "probe",
            "path",
            "address",
        ] {
            assert!(!std::str::from_utf8(&bytes).unwrap().contains(forbidden));
        }
    }
    #[test]
    fn unknown_fields_skip_the_line_and_following_rows_still_load() {
        let good = encode_line(&compute()).unwrap();
        let mut bad = value();
        bad["compute"]["path"] = json!("unused");
        let mut text = serde_json::to_vec(&bad).unwrap();
        text.push(b'\n');
        text.extend(&good);
        text.push(b'\n');
        let (book, r) = read(text.as_slice()).unwrap();
        assert_eq!(book.records().len(), 1);
        assert_eq!((r.accepted, r.skipped), (1, 1));
    }
    #[test]
    fn code_payloads_cannot_enter_a_declarative_recipe() {
        let good=encode_line(&compute()).unwrap();
        for key in ["words","code_words","binary","spirv","source"] {
            let mut bad=value();bad["compute"][key]=json!([0xbf810000u32]);
            let mut text=serde_json::to_vec(&bad).unwrap();text.push(b'\n');text.extend(&good);
            let (book,report)=read(text.as_slice()).unwrap();
            assert_eq!((book.records().len(),report.skipped),(1,1),"{key}");
        }
        let mut bad=value();bad["compute"]["code"]=json!([0xbf810000u32]);
        assert!(row(&bad).is_none(),"the code field is a fingerprint, never words");
    }
    #[test]
    fn nested_unknown_fields_and_unknown_versions_are_not_ignored() {
        let mut v = value();
        v["compute"]["bindings"][0]["binary"] = json!([1, 2]);
        assert!(row(&v).is_none());
        let mut v = value();
        v["version"] = json!(2);
        assert!(row(&v).is_none());
    }
    #[test]
    fn duplicate_keys_are_rejected_instead_of_hiding_fields() {
        assert!(decode_line(br#"{"version":2,"version":1}"#).is_none());
        let s = String::from_utf8(encode_line(&compute()).unwrap()).unwrap();
        let duplicate = s.replace("\"rsrc2\":4", "\"rsrc2\":4,\"rsrc2\":4");
        assert_ne!(s, duplicate);
        assert!(decode_line(duplicate.as_bytes()).is_none());
    }
    #[test]
    fn a_buffer_read_page_by_page_is_another_version_and_older_lists_keep_their_bytes() {
        let plain = value();
        assert!(plain["compute"]["bindings"][0].get("paged").is_none(), "said only where it is so");
        let mut v = plain.clone();
        v["compute"]["bindings"][0]["paged"] = json!(true);
        let paged = row(&v).unwrap();
        assert_ne!(paged.recipe, compute().recipe);
        assert_eq!(record_value(&paged), v, "it comes back as it went out");
        let mut book = Book::default();
        assert_eq!((book.insert(compute()), book.insert(paged)), (Insertion::Added, Insertion::Added));
        for bad in [json!(false), json!(1), json!(null)] {
            v["compute"]["bindings"][0]["paged"] = bad;
            assert!(row(&v).is_none());
        }
        // One place can't be read both ways, and only a buffer can be read so.
        v = plain.clone();
        let mut other = v["compute"]["bindings"][0].clone();
        other["paged"] = json!(true);
        v["compute"]["bindings"].as_array_mut().unwrap().push(other);
        assert!(row(&v).is_none());
        v = plain;
        v["compute"]["bindings"][0] = json!({"kind":"global","sites":[[8,0]],"paged":true});
        assert!(row(&v).is_none());
    }
    #[test]
    fn binding_order_and_repeated_equal_sites_have_one_canonical_form() {
        let mut v = value();
        let b = v["compute"]["bindings"][0].clone();
        v["compute"]["bindings"].as_array_mut().unwrap().push(b);
        assert_eq!(row(&v), Some(compute()));
        let mut bad = v;
        bad["compute"]["bindings"][1]["format"] = json!(1);
        assert!(row(&bad).is_none());
    }
    #[test]
    fn counts_are_not_allocations_and_numeric_domains_are_checked() {
        for (field, v) in [
            ("runs", json!(-1)),
            ("runs", json!(1_000_000_001u64)),
            ("first_use", json!(u64::MAX)),
        ] {
            let mut r = value();
            r[field] = v;
            assert!(row(&r).is_none());
        }
        let mut r = value();
        r["compute"]["local"] = json!([65535, 65535, 65535]);
        assert!(row(&r).is_none());
        let mut r = value();
        r["compute"]["bindings"][0]["sites"] = json!([[7, 0]]);
        assert!(row(&r).is_none());
        let mut r = value();
        r["compute"]["bindings"][0]["selectors"] = json!(4096);
        assert!(row(&r).is_none());
    }
    #[test]
    fn packed_selector_bits_preserve_the_ordinary_key() {
        // Packed descriptor bits remain part of the ordinary Spec even where
        // the instruction ignores a lane's selector or uses its pass-through.
        for bits in [2, 3, 16, 251, 1028] {
            let mut v=value();
            v["compute"]["bindings"][0]["selectors"]=json!(bits);
            let r=row(&v).expect("bounded packed selector bits are recorded facts");
            assert_eq!(decode_line(&encode_line(&r).unwrap()),Some(r));
        }
    }
    #[test]
    fn known_partial_supersedes_unknown_only_for_identical_other_settings() {
        let known=compute();
        let mut unknown=known.clone();unknown.runs=777;unknown.source_count=8;
        let Recipe::Compute(c)=&mut unknown.recipe else {unreachable!()};c.partial=None;
        for input in [vec![unknown.clone(),known.clone()],vec![known.clone(),unknown.clone()]] {
            let mut book=Book::default();
            for row in input {book.insert(row);}
            assert_eq!(book.len(),1,"unknown is not another used version");
            let rows=book.records();
            assert_eq!(rows[0].recipe,known.recipe);
            assert_eq!(rows[0].source_count,known.source_count,"unknown tail cannot prove exact-version source counts");
            assert_eq!(rows[0].runs,known.runs);
        }
        let mut partial=known.clone();
        let Recipe::Compute(c)=&mut partial.recipe else {unreachable!()};c.partial=Some(true);
        let mut other=unknown.clone();
        let Recipe::Compute(c)=&mut other.recipe else {unreachable!()};c.local=[32,1,1];
        let mut book=Book::default();
        for r in [unknown,known,partial,other] {book.insert(r);}
        assert_eq!(book.len(),3,"two known used tails and a genuinely different unknown setting remain distinct");
    }
    #[test]
    fn known_learning_refines_legacy_rows_without_inventing_evidence() {
        for learned in [Learned::No, Learned::Tables(1), Learned::Pools(2)] {
            let mut known=compute();
            let Recipe::Compute(c)=&mut known.recipe else {unreachable!()};c.learned=Some(learned);
            let mut unknown=known.clone();unknown.runs=777;unknown.source_count=8;unknown.first_use=0;
            let Recipe::Compute(c)=&mut unknown.recipe else {unreachable!()};c.learned=None;
            for input in [vec![unknown.clone(),known.clone()],vec![known.clone(),unknown.clone()]] {
                let mut book=Book::default();for row in input {book.insert(row);}
                assert_eq!(book.len(),1,"missing learned is not an observed No or an additional version");
                assert_eq!(book.records()[0],&known,"unknown evidence cannot inflate a known version");
            }
        }
    }
    #[test]
    fn learning_and_partial_refine_only_observed_combinations() {
        let known=compute();
        let mut pools=known.clone();
        let Recipe::Compute(c)=&mut pools.recipe else {unreachable!()};c.learned=Some(Learned::Pools(1));
        let mut unknown=known.clone();
        let Recipe::Compute(c)=&mut unknown.recipe else {unreachable!()};c.learned=None;c.partial=None;
        for input in [vec![unknown.clone(),known.clone(),pools.clone()],vec![pools.clone(),known.clone(),unknown]] {
            let mut book=Book::default();for row in input {book.insert(row);}
            assert_eq!(book.len(),2,"both proven No and Pools survive, legacy unknown does not");
        }
        let mut only_partial=known.clone();
        let Recipe::Compute(c)=&mut only_partial.recipe else {unreachable!()};c.learned=None;
        let mut only_learning=pools.clone();
        let Recipe::Compute(c)=&mut only_learning.recipe else {unreachable!()};c.partial=None;
        let mut book=Book::default();for row in [only_partial,only_learning] {book.insert(row);}
        assert_eq!(book.len(),2,"incomparable observations must not manufacture a fully known version");
        assert!(book.records().iter().all(|r|r.recipe!=pools.recipe));
        book.insert(pools.clone());
        assert_eq!(book.len(),1,"one fully observed version supersedes both incomplete descriptions");
        assert_eq!(book.records()[0],&pools);
    }
    #[test]
    fn per_shader_version_limit_skips_only_the_excess_and_continues() {
        let mut text=Vec::new();
        for n in 0..MAX_VARIANTS_PER_SHADER+1 {
            let mut r=compute();
            let Recipe::Compute(c)=&mut r.recipe else {unreachable!()};
            c.rsrc2=n as u32;
            text.extend(encode_line(&r).unwrap());text.push(b'\n');
        }
        let mut other=compute();
        let Recipe::Compute(c)=&mut other.recipe else {unreachable!()};
        c.code=Fingerprint::of_words(&[7]).unwrap();
        text.extend(encode_line(&other).unwrap());
        let (book,report)=read(text.as_slice()).unwrap();
        assert_eq!(book.len(),MAX_VARIANTS_PER_SHADER+1);
        assert_eq!(report.skipped,1);
        assert!(!report.limited);
        let mut bad=record_value(&compute());
        bad["compute"]["local"]=json!([1025,1,1]);
        assert!(decode_line(&serde_json::to_vec(&bad).unwrap()).is_none());
    }
    #[test]
    fn oversized_lines_do_not_swallow_a_following_valid_line() {
        let mut text = vec![b'x'; MAX_LINE_BYTES + 4096];
        text.push(b'\n');
        text.extend(encode_line(&compute()).unwrap());
        let (book, r) = read(text.as_slice()).unwrap();
        assert_eq!(book.records().len(), 1);
        assert_eq!((r.accepted, r.skipped), (1, 1));
    }
    #[test]
    fn anonymous_duplicate_counts_are_not_added() {
        let mut b = Book::default();
        let r = compute();
        assert_eq!(b.insert(r.clone()), Insertion::Added);
        assert_eq!(b.insert(r), Insertion::Duplicate);
        let rows = b.records();
        assert_eq!(rows[0].runs, 3);
        assert!(!rows[0].runs_exact);
    }
    #[test]
    fn stable_code_fingerprints_do_not_use_the_runtime_hasher() {
        let f = Fingerprint::of_words(&[1, 2, 3]).unwrap();
        assert_eq!(
            f.hex(),
            "db7e0a19e7acdaf0a1a79f96b68916947445280156105668edbadb82b025f581"
        );
        assert_eq!(Fingerprint::from_hex(&f.hex()), Some(f));
        assert_ne!(Fingerprint::fused(f, f, 4).unwrap(), f);
    }
    #[test]
    fn graphics_round_trips_logical_target_mapping_and_fused_fingerprints() {
        let front = Fingerprint::of_words(&[1]).unwrap();
        let back = Fingerprint::of_words(&[2]).unwrap();
        let code = Fingerprint::fused(front, back, 16).unwrap();
        let mut targets = [Target::default(); 8];
        targets[0] = Target {
            export: 9,
            class: 2,
            target: Some(1),
            permutation: [1, 0, 2, 3],
        };
        let vertex = Stage {
            code,
            users: 8,
            wave64: false,
            batched: false,
            base_instance: Some(9),
            position: 0,
            ps_input_addr: 0,
            inputs: Vec::new(),
            targets: [Target::default(); 8],
            early_tests: false,
            early_ok: false,
            depth_side: 0,
            tessellation: 0,
            learned: Some(Learned::No),
            fused: Some(Fused {
                front,
                back,
                offset: 16,
            }),
            primitive: None,
            bindings: Vec::new(),
        };
        let pixel = Stage {
            code: front,
            users: 2,
            wave64: true,
            batched: false,
            base_instance: None,
            position: 0,
            ps_input_addr: 3,
            inputs: vec![Input {
                parameter: 1,
                flat: true,
                default: None,
                custom: false,
            }],
            targets,
            early_tests: true,
            early_ok: false,
            depth_side: 1,
            tessellation: 0,
            learned: Some(Learned::No),
            fused: None,
            primitive: None,
            bindings: Vec::new(),
        };
        let state = GraphicsState {
            rectangle: false,
            colors: [37, 0, 0, 0, 0, 0, 0, 0],
            blend: [0; 8],
            masks: [15; 8],
            depth: 126,
            topology: 2,
            depth_clamp: 1,
            fill: 0,
            places: [0; 16],
        };
        let row = Record {
            recipe: Recipe::Graphics {
                vertex,
                pixel: Some(pixel),
                state,
            },
            runs: 1,
            runs_exact: false,
            first_use: 0,
            source_count: 1,
        };
        let bytes = encode_line(&row).unwrap();
        assert_eq!(decode_line(&bytes), Some(row.clone()));
        assert!(!String::from_utf8(bytes).unwrap().contains("address"));
        // (A multisampled draw's line comes back with its samples; bits no draw has are refused.)
        let filled = |fill: u8| {
            let mut r = row.clone();
            let Recipe::Graphics { state, .. } = &mut r.recipe else { unreachable!() };
            state.fill = fill;
            r
        };
        for fill in [0, 2, 0x10, 0x20, 0xA0, 0xA2, 0x30] {
            assert_eq!(decode_line(&encode_line(&filled(fill)).unwrap()), Some(filled(fill)), "{fill:#x}");
        }
        let placed = |fill: u8| {
            let mut r = filled(fill);
            let Recipe::Graphics { state, .. } = &mut r.recipe else { unreachable!() };
            state.places = std::array::from_fn(|i| if i % 4 == 0 { 0x444c_c4cc } else { 0 });
            r
        };
        let line = encode_line(&placed(0xA0)).unwrap();
        assert_eq!(decode_line(&line), Some(placed(0xA0)));
        assert!(encode_line(&placed(0)).is_none(), "one sample has no place");
        assert!(!encode_line(&filled(0xA0)).unwrap().windows(6).any(|w| w == b"places"));
        for fill in [3, 0x23, 0x40, 0x60, 0x80] {
            assert!(encode_line(&filled(fill)).is_none(), "{fill:#x}");
        }
        let mut unknown=row.clone();
        let Recipe::Graphics{vertex,pixel,..}=&mut unknown.recipe else {unreachable!()};
        vertex.learned=None;pixel.as_mut().unwrap().learned=None;
        for input in [vec![unknown.clone(),row.clone()],vec![row.clone(),unknown]] {
            let mut book=Book::default();for r in input {book.insert(r);}
            assert_eq!(book.len(),1,"both graphics stages refine missing learning independently");
            assert_eq!(book.records()[0],&row);
        }
    }
}
