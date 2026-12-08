// Checks Metal 4 per-vertex fragment inputs (vertex_value<T>) against what Vulkan's PerVertexKHR
// + BaryCoordKHR promise: for every pixel, sum_i bary[i] * vertex_value.get(i) equals the
// hardware's own perspective-correct interpolation of the same attribute. Two triangles with
// varied w; prints the worst difference and an ordering check.
import Metal

let src = """
#include <metal_stdlib>
using namespace metal;
struct VOut { float4 pos [[position]]; float4 a; };
struct FIn { float4 a; };
struct FInPV { float4 pos [[position]]; float3 b [[barycentric_coord, center_perspective]]; vertex_value<float4> a; };
vertex VOut vs(uint vid [[vertex_id]]) {
    float2 p[6] = { float2(-0.9,-0.9), float2(0.9,-0.8), float2(-0.2,0.9), float2(0.95,0.95), float2(-0.95,0.5), float2(0.4,-0.95) };
    float w[6] = { 1.0, 2.5, 0.7, 1.3, 3.0, 0.9 };
    VOut o; o.pos = float4(p[vid] * w[vid], 0.5 * w[vid], w[vid]);
    o.a = float4(float(vid), float(vid * vid) * 0.37, sin(float(vid)) * 5.0, 1.0 + float(vid) * 11.0);
    return o;
}
fragment float4 fs_smooth(FIn i [[stage_in]]) { return i.a; }
fragment float4 fs_pv(FInPV i [[stage_in]]) {
    float4 v0 = i.a.get(vertex_index::first), v1 = i.a.get(vertex_index::second), v2 = i.a.get(vertex_index::third);
    return i.b.x * v0 + i.b.y * v1 + i.b.z * v2;
}
fragment float4 fs_first(FInPV i [[stage_in]]) { return i.a.get(vertex_index::first); }
"""

let dev = MTLCreateSystemDefaultDevice()!
print("device:", dev.name, "metal4:", dev.supportsFamily(.metal4), "apple9:", dev.supportsFamily(.apple9), "apple10:", dev.supportsFamily(.apple10), "bary:", dev.supportsShaderBarycentricCoordinates)
let opts = MTLCompileOptions(); opts.languageVersion = .version4_0
let lib = try dev.makeLibrary(source: src, options: opts)
let W = 256, H = 256

func render(_ fs: String) throws -> [Float] {
    let pd = MTLRenderPipelineDescriptor()
    pd.vertexFunction = lib.makeFunction(name: "vs")
    pd.fragmentFunction = lib.makeFunction(name: fs)
    pd.colorAttachments[0].pixelFormat = .rgba32Float
    let ps = try dev.makeRenderPipelineState(descriptor: pd)
    let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Float, width: W, height: H, mipmapped: false)
    td.usage = [.renderTarget]; td.storageMode = .shared
    let tex = dev.makeTexture(descriptor: td)!
    let rp = MTLRenderPassDescriptor()
    rp.colorAttachments[0].texture = tex; rp.colorAttachments[0].loadAction = .clear
    rp.colorAttachments[0].clearColor = MTLClearColor(red: -1, green: -1, blue: -1, alpha: -1)
    rp.colorAttachments[0].storeAction = .store
    let q = dev.makeCommandQueue()!, cb = q.makeCommandBuffer()!
    let e = cb.makeRenderCommandEncoder(descriptor: rp)!
    e.setRenderPipelineState(ps); e.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 6); e.endEncoding()
    cb.commit(); cb.waitUntilCompleted()
    var out = [Float](repeating: 0, count: W * H * 4)
    tex.getBytes(&out, bytesPerRow: W * 16, from: MTLRegionMake2D(0, 0, W, H), mipmapLevel: 0)
    return out
}

let smooth = try render("fs_smooth"), pv = try render("fs_pv"), first = try render("fs_first")
var worst: Float = 0, covered = 0, rel: Float = 0
var firstIds = Set<Int>()
for i in stride(from: 0, to: W * H * 4, by: 4) where smooth[i + 3] > 0 {
    covered += 1
    for c in 0..<4 {
        let d = abs(smooth[i + c] - pv[i + c]); worst = max(worst, d)
        rel = max(rel, d / max(abs(smooth[i + c]), 1e-3))
    }
    firstIds.insert(Int(first[i].rounded()))
}
print("covered pixels:", covered, "worst abs diff:", worst, "worst rel diff:", rel)
print("vertex_index::first ids seen:", firstIds.sorted())
func px(_ a: [Float], _ x: Int, _ y: Int) -> String { let i = (y * W + x) * 4; return String(format: "(%.2f %.2f %.2f %.2f)", a[i], a[i+1], a[i+2], a[i+3]) }
for (x, y) in [(60, 180), (128, 128), (200, 60), (220, 230), (40, 100)] {
    print(x, y, "smooth", px(smooth, x, y), "pv", px(pv, x, y), "first", px(first, x, y))
}
