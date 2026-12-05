//! Wide screens (the PC tab's Aspect Ratio): the title's UI files adapted as they load when the
//! output is wider than 16:9. The UI lays itself out on a canvas of the output's size (2160
//! high, so its 4K sprites keep their size; 1080 units high, 2 pixels a unit): elements anchored
//! to an edge of a screen-sized parent (the HUD, the start menu's panels) reach the screen's
//! edges, but elements of a fixed 1920x1080 (the 16:9 frame: movies, logos, the title screen,
//! dialogs and messages, the crosshair) sit at the canvas's left. The outermost such element of
//! each branch is moved right by half the extra width (its `X`: the frame centred; what is inside
//! moves with it), and a fill of that size is made as wide as the canvas and moved back to its
//! left edge, so it covers the screen: a `Quad` without a texture (black backings, dims, fades)
//! or showing a render target (a texture named without a path: the loading screen's fog,
//! drawn by particles into 'loading_fog'). The render target's own element stays where it is.
//! (The title's `AlignRelativeToParent` cannot centre them: their parents are scene roots of no
//! size at the canvas's origin.)

use super::cgpr;
use super::value::{Body, Node, Payload, h};

/// The Element's position field X (FNV-1a of "X"), relative to the parent.
const X: u32 = 0xdd0c_1e27;

fn raw_f32(n: &Node) -> Option<f32> {
    match n {
        Node::Raw(b) if b.len() == 4 => Some(f32::from_le_bytes(b[..4].try_into().ok()?)),
        _ => None,
    }
}

fn get_f32(p: &Payload, field: u32) -> Option<f32> {
    let Body::Fields(fields) = &p.value.body else { return None };
    fields.iter().find(|(k, _)| *k == field).and_then(|(_, v)| raw_f32(v))
}

/// Sets (or adds) a raw float field.
fn set_f32(p: &mut Payload, field: u32, v: f32) -> bool {
    let Body::Fields(fields) = &mut p.value.body else { return false };
    match fields.iter_mut().find(|(k, _)| *k == field) {
        Some((_, n)) => *n = Node::Raw(v.to_le_bytes().to_vec()),
        None => fields.push((field, Node::Raw(v.to_le_bytes().to_vec()))),
    }
    true
}

/// The non-empty strings of a node (a texture's path, a render target's or movie's name).
fn strings(n: &Node, out: &mut Vec<Vec<u8>>) {
    match n {
        Node::Str(s) if !s.is_empty() => out.push(s.clone()),
        Node::Obj { fields, .. } => fields.iter().for_each(|(_, v)| strings(v, out)),
        Node::List(items) => items.iter().for_each(|t| {
            if let Body::Fields(f) = &t.body {
                f.iter().for_each(|(_, v)| strings(v, out));
            }
        }),
        Node::Structs(items) => items.iter().flatten().for_each(|(_, v)| strings(v, out)),
        _ => {}
    }
}

fn payload_strings(p: &Payload) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    if let Body::Fields(f) = &p.value.body {
        f.iter().for_each(|(_, v)| strings(v, &mut out));
    }
    out
}

/// A texture's path (an image) rather than a render target's name.
fn is_path(s: &[u8]) -> bool {
    s.starts_with(b"$/") || s.ends_with(b".ctxr")
}

struct Pass<'a> {
    f: &'a cgpr::File,
    classes: Vec<Option<u32>>,
    /// Half the extra width, in UI units.
    dx: f32,
    /// The canvas's width in UI units.
    width: f32,
    element: u32,
    quad: u32,
    own_layout: [u32; 4],
    /// Render targets the file's quads show (their names).
    targets: Vec<Vec<u8>>,
    /// Changed Element payloads to append (their indices follow the file's components).
    added: Vec<cgpr::Component>,
    moved: usize,
    widened: usize,
}

impl Pass<'_> {
    fn cls(&self, i: u32) -> Option<u32> {
        self.classes.get(i as usize).copied().flatten()
    }

    /// `shift`: how far an ancestor was moved right (UI units).
    fn visit(&mut self, e: &mut cgpr::Entity, shift: f32) {
        let mut shift_kids = shift;
        let own = e.comps.iter().any(|(_, i)| self.cls(*i).is_some_and(|c| self.own_layout.contains(&c)));
        let slot = e.comps.iter().position(|(_, i)| self.cls(*i) == Some(self.element));
        // The render target's own element (what it draws into) stays.
        let target = e.comps.iter().any(|(_, i)| {
            self.cls(*i) != Some(self.quad) && Payload::parse(&self.f.comps[*i as usize].payload).is_some_and(|p| payload_strings(&p).iter().any(|s| self.targets.contains(s)))
        });
        if target {
            return;
        }
        if let (false, Some(slot)) = (own, slot) {
            let idx = e.comps[slot].1 as usize;
            if let Some(mut el) = Payload::parse(&self.f.comps[idx].payload) {
                // The 16:9 frame (within a few units: the loading screen's fog quad is 1921 wide).
                let full = matches!((get_f32(&el, h("Width")), get_f32(&el, h("Height"))), (Some(w), Some(hh)) if (w - 1920.0).abs() <= 8.0 && (hh - 1080.0).abs() <= 8.0);
                if full {
                    let x = get_f32(&el, X).unwrap_or(0.0);
                    // A fill: a Quad without a texture, or showing a render target.
                    let solid = e.comps.iter().any(|(_, i)| {
                        self.cls(*i) == Some(self.quad) && Payload::parse(&self.f.comps[*i as usize].payload).is_some_and(|p| payload_strings(&p).iter().all(|s| !is_path(s)))
                    });
                    let changed = if solid {
                        // The whole canvas: from its left edge (the ancestors' shift undone).
                        self.widened += 1;
                        set_f32(&mut el, h("Width"), self.width) && set_f32(&mut el, X, x - shift)
                    } else if shift == 0.0 {
                        // The outermost 16:9 frame of its branch: centred.
                        self.moved += 1;
                        shift_kids = self.dx;
                        set_f32(&mut el, X, x + self.dx)
                    } else {
                        false
                    };
                    if changed {
                        self.added.push(cgpr::Component { cat: self.f.comps[idx].cat, payload: el.ser() });
                        e.comps[slot].1 = (self.f.comps.len() + self.added.len() - 1) as u32;
                    }
                }
            }
        }
        for k in e.kids.iter_mut() {
            self.visit(k, shift_kids);
        }
    }
}

/// Adapts a UI file for a canvas `factor` times as wide as 16:9 (below 1 for 16:10: the frames
/// then overhang both sides equally): the file, the count of 16:9 frames centred and of fills
/// fitted.
pub fn adapt(d: &[u8], factor: f32) -> Result<(Vec<u8>, usize, usize), String> {
    let mut f = cgpr::parse(d).ok_or("not a UI file")?;
    let classes: Vec<Option<u32>> = f.comps.iter().map(|c| Payload::parse(&c.payload).map(|p| p.value.hash)).collect();
    let quad = h("Quad");
    let mut targets: Vec<Vec<u8>> = Vec::new();
    for (c, cls) in f.comps.iter().zip(&classes) {
        if *cls == Some(quad) {
            if let Some(p) = Payload::parse(&c.payload) {
                targets.extend(payload_strings(&p).into_iter().filter(|s| !is_path(s)));
            }
        }
    }
    let width = 1920.0 * factor;
    let mut roots = std::mem::take(&mut f.roots);
    let mut pass = Pass {
        f: &f,
        classes,
        dx: (width - 1920.0) / 2.0,
        width,
        element: h("Element"),
        quad,
        own_layout: [h("AlignRelativeToParent"), h("FitRelativeToParent"), h("FitSizeToParent"), h("UpdateElementPosAndSize")],
        targets,
        added: Vec::new(),
        moved: 0,
        widened: 0,
    };
    for r in roots.iter_mut() {
        pass.visit(r, 0.0);
    }
    let (added, moved, widened) = (std::mem::take(&mut pass.added), pass.moved, pass.widened);
    f.roots = roots;
    f.comps.extend(added);
    Ok((cgpr::serialize(&f), moved, widened))
}

/// The HUD scenes the PC tab's HUD Area keeps in the middle of a wide screen (issue #33): each
/// lays its gauges, slots and counters out against the edges of a screen-sized scene (its
/// `Viewport` without options: the safe area of the canvas). The scenes that follow points in
/// the world (enemies' bars, the lock-on cursor, other players: a `Viewport` with an option)
/// and the 16:9 frames (`adapt` centres those) are left as they are.
const HUD_SCENES: [&str; 8] = ["HUD_Gauges", "HUD_Equipment", "HUD_Souls", "HUD_Contextual", "HUD_Boss", "HUD_Boss_Alt", "HUD_Tendency", "HUD_ActionPrompt"];

/// A constant number's class (`{Value: f32}`).
const CONSTANT: u32 = 0x1f86_5589;
/// The horizontal centre in an `AlignRelativeToParent`'s alignment list.
const CENTRE: [u8; 4] = [0x28, 0x8a, 0x97, 0x72];
/// `AlignRelativeToParent`'s fields: horizontal alignment, x offset, vertical alignment, y offset.
const ALIGN_H: u32 = 0xd063_97e2;
const ALIGN_X: u32 = 0xd2fc_8f16;
const ALIGN_V: u32 = 0x494f_54c4;
const ALIGN_Y: u32 = 0x98ab_7d98;

/// A number field set: the `Value` of a constant object, else the field becomes the raw float
/// (as many of the title's own are; a value bound to something else included).
fn set_num(n: &mut Node, v: f32) {
    match n {
        Node::Obj { hash: CONSTANT, fields } if fields.iter().any(|(k, _)| *k == h("Value")) => {
            if let Some((_, x)) = fields.iter_mut().find(|(k, _)| *k == h("Value")) {
                *x = Node::Raw(v.to_le_bytes().to_vec());
            }
        }
        other => *other = Node::Raw(v.to_le_bytes().to_vec()),
    }
}

fn empty_list(n: &Node) -> bool {
    matches!(n, Node::Raw(b) if b == &[0, 0]) || matches!(n, Node::List(l) if l.is_empty())
}

fn has_16_9_frame(f: &cgpr::File, e: &cgpr::Entity, element: u32) -> bool {
    e.comps.iter().any(|(_, i)| {
        Payload::parse(&f.comps[*i as usize].payload).is_some_and(|p| {
            p.value.hash == element && matches!((get_f32(&p, h("Width")), get_f32(&p, h("Height"))), (Some(w), Some(hh)) if (w - 1920.0).abs() <= 8.0 && (hh - 1080.0).abs() <= 8.0)
        })
    }) || e.kids.iter().any(|k| has_16_9_frame(f, k, element))
}

/// The HUD file with each of `HUD_SCENES` laid out in the middle `fraction` of its scene's width
/// (the HUD area's aspect over the output's): the scene's children moved into one new element
/// (`PC_HudArea`) that the title's own layout makes that fraction of the scene wide, its full
/// height, centred (`FitRelativeToParent`, `AlignRelativeToParent`), so what was anchored to the
/// screen's edges is anchored to the area's, at its size, and HUD Margin's safe area still
/// applies. The file and the scenes done.
pub fn hud_area(d: &[u8], fraction: f32) -> Result<(Vec<u8>, Vec<String>), String> {
    let mut f = cgpr::parse(d).ok_or("not a UI file")?;
    let class = |f: &cgpr::File, i: u32| Payload::parse(&f.comps[i as usize].payload).map(|p| p.value.hash);
    let (fit, align, element, viewport, base) = (h("FitRelativeToParent"), h("AlignRelativeToParent"), h("Element"), h("Viewport"), h("BaseGameProperties"));
    // The two layout components, from the file's own: a fit of the parent's full height and
    // `fraction` of its width, and an alignment to the parent's horizontal centre.
    // (One whose numbers are all constants: some take a width from a game value, as a gauge's.)
    let constant = |n: &Node| matches!(n, Node::Raw(b) if b.len() == 4) || matches!(n, Node::Obj { hash: CONSTANT, fields } if fields.len() == 1 && fields[0].0 == h("Value"));
    let fit_tpl = (0..f.comps.len() as u32)
        .find(|&i| {
            class(&f, i) == Some(fit)
                && Payload::parse(&f.comps[i as usize].payload).is_some_and(|p| matches!(&p.value.body, Body::Fields(fs) if fs.iter().any(|(k, _)| *k == h("Width")) && fs.iter().any(|(k, _)| *k == h("Height")) && fs.iter().all(|(_, v)| constant(v))))
        })
        .ok_or("no FitRelativeToParent of constants")?;
    let mut fit_p = Payload::parse(&f.comps[fit_tpl as usize].payload).ok_or("fit unreadable")?;
    let Body::Fields(fields) = &mut fit_p.value.body else { return Err("fit without fields".into()) };
    let (mut has_w, mut has_h) = (false, false);
    for (k, v) in fields.iter_mut() {
        if *k == h("Width") {
            set_num(v, fraction);
            has_w = true;
        } else if *k == h("Height") {
            set_num(v, 1.0);
            has_h = true;
        } else {
            set_num(v, 0.0);
        }
    }
    if !(has_w && has_h) {
        return Err("fit without Width and Height".into());
    }
    fit_p.links = Default::default();
    let align_tpl = (0..f.comps.len() as u32)
        .find(|&i| {
            class(&f, i) == Some(align)
                && Payload::parse(&f.comps[i as usize].payload).is_some_and(|p| {
                    let Body::Fields(fs) = &p.value.body else { return false };
                    let centred = fs.iter().any(|(k, v)| *k == ALIGN_H && matches!(v, Node::List(l) if l.len() == 1 && matches!(&l[0].body, Body::Raw(b) if b[..] == CENTRE)));
                    let top = fs.iter().any(|(k, v)| *k == ALIGN_V && empty_list(v));
                    centred && top
                })
        })
        .ok_or("no centring AlignRelativeToParent")?;
    let mut align_p = Payload::parse(&f.comps[align_tpl as usize].payload).ok_or("alignment unreadable")?;
    for k in [ALIGN_X, ALIGN_Y] {
        if let Some(v) = align_p.value.field_mut(k) {
            set_num(v, 0.0);
        }
    }
    align_p.links = Default::default();
    let cat_of = |f: &cgpr::File, i: u32| f.comps[i as usize].cat;
    let (fit_cat, align_cat) = (cat_of(&f, fit_tpl), cat_of(&f, align_tpl));
    f.comps.push(cgpr::Component { cat: fit_cat, payload: fit_p.ser() });
    let fit_idx = (f.comps.len() - 1) as u32;
    f.comps.push(cgpr::Component { cat: align_cat, payload: align_p.ser() });
    let align_idx = (f.comps.len() - 1) as u32;
    let mut done = Vec::new();
    for name in HUD_SCENES {
        let Some(r) = f.roots.iter().position(|r| r.name == name.as_bytes()) else { continue };
        let root = &f.roots[r];
        // Laid out against the screen (a Viewport without options), not 16:9 frames.
        let screen = root.comps.iter().any(|(_, i)| Payload::parse(&f.comps[*i as usize].payload).is_some_and(|p| p.value.hash == viewport && matches!(&p.value.body, Body::Fields(fs) if fs.is_empty())));
        if !screen || root.kids.is_empty() || has_16_9_frame(&f, root, element) {
            continue;
        }
        let el = root.comps.iter().map(|(_, i)| *i).find(|&i| class(&f, i) == Some(element)).ok_or("scene without Element")?;
        let bg = root.comps.iter().map(|(_, i)| *i).find(|&i| class(&f, i) == Some(base)).ok_or("scene without BaseGameProperties")?;
        let s = cgpr::salt(&format!("PCHudArea/{name}"));
        let root = &mut f.roots[r];
        let kids = std::mem::take(&mut root.kids);
        let comp = |k: u8, idx: u32| {
            let mut g = cgpr::salted(&root.guid, &s);
            g[0] ^= k;
            (g, idx)
        };
        let area = cgpr::Entity { guid: cgpr::salted(&root.guid, &s), name: b"PC_HudArea".to_vec(), flags: 0, comps: vec![comp(1, bg), comp(2, el), comp(3, fit_idx), comp(4, align_idx)], kids };
        root.kids = vec![area];
        done.push(name.to_string());
    }
    if done.is_empty() {
        return Err("no HUD scene to place".into());
    }
    let out = cgpr::serialize(&f);
    cgpr::parse(&out).ok_or("the placed file does not parse")?;
    Ok((out, done))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pcsettings::value::Typed;

    fn comp(class: &str, fields: Vec<(u32, Node)>) -> cgpr::Component {
        cgpr::Component { cat: 1, payload: Payload { value: Typed { hash: h(class), body: Body::Fields(fields) }, links: Default::default() }.ser() }
    }

    fn num(v: f32) -> Node {
        Node::Obj { hash: CONSTANT, fields: vec![(h("Value"), Node::Raw(v.to_le_bytes().to_vec()))] }
    }

    fn ent(name: &str, g: u8, comps: Vec<u32>, kids: Vec<cgpr::Entity>) -> cgpr::Entity {
        cgpr::Entity { guid: [g; 16], name: name.as_bytes().to_vec(), flags: 0, comps: comps.into_iter().enumerate().map(|(k, i)| ([g ^ (k as u8 + 1); 16], i)).collect(), kids }
    }

    /// A screen-anchored HUD scene gets one centred area element holding its old children, sized
    /// by the parent; a scene that follows the world (a Viewport with an option) and one holding
    /// a 16:9 frame stay as they were.
    #[test]
    fn hud_area_wraps_screen_scenes() {
        let comps = vec![
            comp("BaseGameProperties", vec![]),
            comp("Element", vec![]),
            comp("Viewport", vec![]),
            comp("Viewport", vec![(0x4511_263f, Node::Raw(vec![1]))]),
            comp("FitRelativeToParent", vec![(X, Node::Raw(vec![0; 4])), (h("Width"), num(0.82)), (h("Height"), num(1.1))]),
            comp(
                "AlignRelativeToParent",
                vec![(ALIGN_H, Node::List(vec![Typed { hash: 0x1b8d_5152, body: Body::Raw(CENTRE.to_vec()) }])), (ALIGN_X, Node::Raw(vec![0; 4])), (ALIGN_V, Node::Raw(vec![0, 0])), (ALIGN_Y, num(300.0))],
            ),
            comp("Element", vec![(h("Width"), Node::Raw(1920f32.to_le_bytes().to_vec())), (h("Height"), Node::Raw(1080f32.to_le_bytes().to_vec()))]),
        ];
        let souls = ent("HUD_Souls", 1, vec![0, 1, 2], vec![ent("SoulsFrame", 2, vec![0, 1, 5], vec![])]);
        let lock = ent("HUD_Boss", 3, vec![0, 1, 3], vec![ent("BossFrame", 4, vec![0, 1], vec![])]);
        let tend = ent("HUD_Tendency", 5, vec![0, 1, 2], vec![ent("Frame169", 6, vec![0, 6], vec![])]);
        let f = cgpr::File { comps, roots: vec![souls, lock, tend], footer: *b"PRPG\x86\0\0\0\0\0\0\0" };
        let d = cgpr::serialize(&f);
        let (out, done) = hud_area(&d, 0.5).expect("placed");
        assert_eq!(done, vec!["HUD_Souls".to_string()]);
        let g = cgpr::parse(&out).expect("parses");
        let souls = &g.roots[0];
        assert_eq!(souls.kids.len(), 1);
        let area = &souls.kids[0];
        assert_eq!(area.name, b"PC_HudArea");
        assert_eq!(area.kids[0].name, b"SoulsFrame");
        let fit = area.comps.iter().find_map(|(_, i)| Payload::parse(&g.comps[*i as usize].payload).filter(|p| p.value.hash == h("FitRelativeToParent"))).expect("a fit");
        let width = |p: &Payload, k: u32| {
            let Body::Fields(fs) = &p.value.body else { return None };
            match fs.iter().find(|(n, _)| *n == k).map(|(_, v)| v) {
                Some(Node::Obj { fields, .. }) => fields.iter().find(|(n, _)| *n == h("Value")).and_then(|(_, v)| raw_f32(v)),
                Some(n) => raw_f32(n),
                None => None,
            }
        };
        assert_eq!(width(&fit, h("Width")), Some(0.5));
        assert_eq!(width(&fit, h("Height")), Some(1.0));
        let align = area.comps.iter().find_map(|(_, i)| Payload::parse(&g.comps[*i as usize].payload).filter(|p| p.value.hash == h("AlignRelativeToParent"))).expect("an alignment");
        assert_eq!(width(&align, ALIGN_Y), Some(0.0));
        // The others as they were.
        assert_eq!(g.roots[1].kids[0].name, b"BossFrame");
        assert_eq!(g.roots[2].kids[0].name, b"Frame169");
        // Unique GUIDs.
        let mut seen = std::collections::HashSet::new();
        assert!(seen.insert(area.guid) && area.comps.iter().all(|(c, _)| seen.insert(*c)));
    }
}
