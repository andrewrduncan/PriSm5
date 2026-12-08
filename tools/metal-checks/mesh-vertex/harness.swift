// Draws the same vertex stage two ways and compares, pixel by pixel:
//  reference: the vertex stage in a vertex pipeline (Metal's own list/strip/indexed draws; fans
//             as an equivalent indexed list), the pixel stage reading `pv` interpolated;
//  mesh:      the vertex stage converted by rdna::translate::mesh::vertex_to_mesh, the pixel stage
//             rebuilding `pv` from the three per-primitive corner values and the barycentrics.
// Attachment 0 (pv) checks per-vertex values and corner order; attachment 1 (a) checks the
// passed-through parameter; coverage checks positions, indexing, topology and winding.
// Usage: harness <dir with vs.metal ref.metal meshfs.metal mesh.metal>
import Metal

let dir = CommandLine.arguments[1]
let dev = MTLCreateSystemDefaultDevice()!
let q = dev.makeCommandQueue()!
func lib(_ f: String) throws -> MTLLibrary {
    let o = MTLCompileOptions(); o.languageVersion = .version3_1
    return try dev.makeLibrary(source: String(contentsOfFile: "\(dir)/\(f).metal", encoding: .utf8), options: o)
}
let vsL = try lib("vs"), refL = try lib("ref"), mfsL = try lib("meshfs"), meshL = try lib("mesh")
let W = 320, H = 320
func targets() -> [MTLTexture] {
    (0..<2).map { _ in
        let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Float, width: W, height: H, mipmapped: false)
        td.usage = [.renderTarget]; td.storageMode = .shared
        return dev.makeTexture(descriptor: td)!
    }
}
func pass(_ t: [MTLTexture]) -> MTLRenderPassDescriptor {
    let rp = MTLRenderPassDescriptor()
    for i in 0..<2 {
        rp.colorAttachments[i].texture = t[i]; rp.colorAttachments[i].loadAction = .clear
        rp.colorAttachments[i].clearColor = MTLClearColor(red: -7, green: -7, blue: -7, alpha: -7); rp.colorAttachments[i].storeAction = .store
    }
    return rp
}
func read(_ t: MTLTexture) -> [Float] {
    var o = [Float](repeating: 0, count: W * H * 4)
    t.getBytes(&o, bytesPerRow: W * 16, from: MTLRegionMake2D(0, 0, W, H), mipmapLevel: 0); return o
}
let refPS: MTLRenderPipelineState = try {
    let d = MTLRenderPipelineDescriptor()
    d.vertexFunction = vsL.makeFunction(name: "main0"); d.fragmentFunction = refL.makeFunction(name: "main0")
    for i in 0..<2 { d.colorAttachments[i].pixelFormat = .rgba32Float }
    return try dev.makeRenderPipelineState(descriptor: d)
}()
let meshPS: MTLRenderPipelineState = try {
    let d = MTLMeshRenderPipelineDescriptor()
    d.meshFunction = meshL.makeFunction(name: "main0"); d.fragmentFunction = mfsL.makeFunction(name: "main0")
    for i in 0..<2 { d.colorAttachments[i].pixelFormat = .rgba32Float }
    return try dev.makeRenderPipelineState(descriptor: d, options: []).0
}()

enum Topo: UInt32 { case list = 0, strip = 1, fan = 2 }
struct Case { let name: String; let topo: Topo; let tris: Int; let first: Int; let voff: Int32; let index: Int /* 0, 16, 32 */; let instances: Int; let firstInstance: Int }
let cases = [
    Case(name: "list", topo: .list, tris: 9, first: 0, voff: 0, index: 0, instances: 1, firstInstance: 0),
    Case(name: "list first 6", topo: .list, tris: 5, first: 6, voff: 0, index: 0, instances: 1, firstInstance: 0),
    Case(name: "list u32 idx", topo: .list, tris: 40, first: 2, voff: 5, index: 32, instances: 1, firstInstance: 0),
    Case(name: "list u16 idx odd first", topo: .list, tris: 40, first: 3, voff: 7, index: 16, instances: 1, firstInstance: 0),
    Case(name: "strip", topo: .strip, tris: 20, first: 0, voff: 0, index: 0, instances: 1, firstInstance: 0),
    Case(name: "strip u16 idx", topo: .strip, tris: 33, first: 1, voff: 2, index: 16, instances: 1, firstInstance: 0),
    Case(name: "fan", topo: .fan, tris: 12, first: 0, voff: 0, index: 0, instances: 1, firstInstance: 0),
    Case(name: "list x3 instances", topo: .list, tris: 10, first: 0, voff: 0, index: 0, instances: 3, firstInstance: 2),
    Case(name: "list 70 tris (3 groups)", topo: .list, tris: 70, first: 0, voff: 0, index: 32, instances: 1, firstInstance: 0),
]
var failures = 0
for c in cases {
    // The index data: a scrambled but valid pattern.
    let nIdx = c.first + (c.topo == .list ? c.tris * 3 : c.tris + 2) + 8
    let idx: [UInt32] = (0..<nIdx).map { UInt32(($0 * 7 + 3) % 61) }
    // Reference draw.
    let rt = targets()
    var cb = q.makeCommandBuffer()!
    var e = cb.makeRenderCommandEncoder(descriptor: pass(rt))!
    e.setRenderPipelineState(refPS)
    let verts = c.topo == .list ? c.tris * 3 : c.tris + 2
    switch (c.topo, c.index) {
    case (.fan, _):
        // Vulkan fan triangle i = (i+1, i+2, 0), drawn as an indexed list.
        var l: [UInt32] = []
        for i in 0..<c.tris { l += [UInt32(c.first + i + 1), UInt32(c.first + i + 2), UInt32(c.first)] }
        let ib = dev.makeBuffer(bytes: l, length: l.count * 4)!
        e.drawIndexedPrimitives(type: .triangle, indexCount: l.count, indexType: .uint32, indexBuffer: ib, indexBufferOffset: 0, instanceCount: c.instances, baseVertex: 0, baseInstance: c.firstInstance)
    case (_, 0):
        e.drawPrimitives(type: c.topo == .list ? .triangle : .triangleStrip, vertexStart: c.first, vertexCount: verts, instanceCount: c.instances, baseInstance: c.firstInstance)
    case (_, 32):
        let ib = dev.makeBuffer(bytes: idx, length: idx.count * 4)!
        e.drawIndexedPrimitives(type: c.topo == .list ? .triangle : .triangleStrip, indexCount: verts, indexType: .uint32, indexBuffer: ib, indexBufferOffset: c.first * 4, instanceCount: c.instances, baseVertex: Int(c.voff), baseInstance: c.firstInstance)
    default:
        let i16 = idx.map { UInt16($0) }
        let ib = dev.makeBuffer(bytes: i16, length: i16.count * 2 + 4)!
        e.drawIndexedPrimitives(type: c.topo == .list ? .triangle : .triangleStrip, indexCount: verts, indexType: .uint16, indexBuffer: ib, indexBufferOffset: c.first * 2, instanceCount: c.instances, baseVertex: Int(c.voff), baseInstance: c.firstInstance)
    }
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    // Mesh draw: draw description + index words (16-bit indices packed two per word).
    let mt = targets()
    cb = q.makeCommandBuffer()!
    e = cb.makeRenderCommandEncoder(descriptor: pass(mt))!
    e.setRenderPipelineState(meshPS)
    let flags = UInt32(c.index == 16 ? 1 : c.index == 32 ? 2 : 0) | (c.topo.rawValue << 2)
    let desc: [UInt32] = [UInt32(c.tris), UInt32(c.first), UInt32(bitPattern: c.voff), flags, UInt32(c.firstInstance)]
    e.setMeshBytes(desc, length: desc.count * 4, index: 0)
    var words: [UInt32] = idx
    if c.index == 16 { words = stride(from: 0, to: idx.count, by: 2).map { idx[$0] | ((($0 + 1) < idx.count ? idx[$0 + 1] : 0) << 16) } }
    let wb = dev.makeBuffer(bytes: words, length: max(4, words.count * 4))!
    e.setMeshBuffer(wb, offset: 0, index: 1)
    let groups = (c.tris + 31) / 32
    e.drawMeshThreadgroups(MTLSize(width: groups, height: c.instances, depth: 1), threadsPerObjectThreadgroup: MTLSize(width: 1, height: 1, depth: 1), threadsPerMeshThreadgroup: MTLSize(width: 96, height: 1, depth: 1))
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    // Compare.
    var covRef = 0, covMesh = 0, covDiff = 0, worstPv: Float = 0, worstA: Float = 0
    let rp = read(rt[0]), ra = read(rt[1]), mp = read(mt[0]), ma = read(mt[1])
    for i in stride(from: 0, to: W * H * 4, by: 4) {
        let r = rp[i + 3] != -7, m = mp[i + 3] != -7
        if r { covRef += 1 }; if m { covMesh += 1 }
        if r != m { covDiff += 1; continue }
        if !r { continue }
        for k in 0..<4 {
            worstPv = max(worstPv, abs(rp[i + k] - mp[i + k]) / max(1, abs(rp[i + k])))
            worstA = max(worstA, abs(ra[i + k] - ma[i + k]) / max(1, abs(ra[i + k])))
        }
    }
    // Depth-free overdraw makes the later triangle win in both; a few edge pixels may differ.
    let ok = covRef > 0 && covDiff <= covRef / 1000 && worstPv < 1e-3 && worstA < 1e-3
    if !ok { failures += 1 }
    print(String(format: "%-26@ %@ coverage ref %6d mesh %6d differ %4d | pv rel %.2e | a rel %.2e", c.name as NSString, ok ? "OK  " : "FAIL", covRef, covMesh, covDiff, worstPv, worstA))
}
print(failures == 0 ? "all cases match" : "\(failures) cases differ")
