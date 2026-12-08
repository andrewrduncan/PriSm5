// Per-vertex values on Apple9 (no vertex_value): a mesh shader emits each triangle with its three
// vertices' raw attribute values as per-primitive data; the fragment shader rebuilds the value
// from them and [[barycentric_coord]]. Checked against the hardware's own interpolation of the
// same attribute, pixel by pixel. If they agree, the barycentric weights are in the order the
// mesh shader emitted the vertices and per-vertex access is exact.
import Metal

let src = """
#include <metal_stdlib>
using namespace metal;
constant float2 P[6] = { float2(-0.9,-0.9), float2(0.9,-0.8), float2(-0.2,0.9), float2(0.95,0.95), float2(-0.95,0.5), float2(0.4,-0.95) };
constant float W[6] = { 1.0, 2.5, 0.7, 1.3, 3.0, 0.9 };
float4 attr(uint v) { return float4(float(v), float(v * v) * 0.37, sin(float(v)) * 5.0, 1.0 + float(v) * 11.0); }
struct VOut { float4 pos [[position]]; float4 a; };
struct PrimOut { float4 a0 [[flat]]; float4 a1 [[flat]]; float4 a2 [[flat]]; };
using Mesh = metal::mesh<VOut, PrimOut, 6, 2, topology::triangle>;
[[mesh]] void ms(Mesh m, uint t [[thread_index_in_threadgroup]]) {
    if (t < 6) { VOut o; o.pos = float4(P[t] * W[t], 0.5 * W[t], W[t]); o.a = attr(t); m.set_vertex(t, o); m.set_index(t, t); }
    if (t < 2) { PrimOut p; p.a0 = attr(3 * t); p.a1 = attr(3 * t + 1); p.a2 = attr(3 * t + 2); m.set_primitive(t, p); }
    if (t == 0) m.set_primitive_count(2);
}
struct FIn { VOut v; PrimOut p; };
struct FInB { float4 a; };
fragment float4 fs_smooth(FIn i [[stage_in]]) { return i.v.a; }
fragment float4 fs_pv(FIn i [[stage_in]], float3 b [[barycentric_coord]]) { return b.x * i.p.a0 + b.y * i.p.a1 + b.z * i.p.a2; }
"""
let dev = MTLCreateSystemDefaultDevice()!
let opts = MTLCompileOptions(); opts.languageVersion = .version3_1
let lib = try dev.makeLibrary(source: src, options: opts)
let Wd = 256, Hd = 256
func render(_ fs: String) throws -> [Float] {
    let pd = MTLMeshRenderPipelineDescriptor()
    pd.meshFunction = lib.makeFunction(name: "ms"); pd.fragmentFunction = lib.makeFunction(name: fs)
    pd.colorAttachments[0].pixelFormat = .rgba32Float
    let (ps, _) = try dev.makeRenderPipelineState(descriptor: pd, options: [])
    let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Float, width: Wd, height: Hd, mipmapped: false)
    td.usage = [.renderTarget]; td.storageMode = .shared
    let tex = dev.makeTexture(descriptor: td)!
    let rp = MTLRenderPassDescriptor(); rp.colorAttachments[0].texture = tex; rp.colorAttachments[0].loadAction = .clear
    rp.colorAttachments[0].clearColor = MTLClearColor(red: -1, green: -1, blue: -1, alpha: -1); rp.colorAttachments[0].storeAction = .store
    let cb = dev.makeCommandQueue()!.makeCommandBuffer()!, e = cb.makeRenderCommandEncoder(descriptor: rp)!
    e.setRenderPipelineState(ps)
    e.drawMeshThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerObjectThreadgroup: MTLSize(width: 1, height: 1, depth: 1), threadsPerMeshThreadgroup: MTLSize(width: 6, height: 1, depth: 1))
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    var out = [Float](repeating: 0, count: Wd * Hd * 4)
    tex.getBytes(&out, bytesPerRow: Wd * 16, from: MTLRegionMake2D(0, 0, Wd, Hd), mipmapLevel: 0)
    return out
}
let smooth = try render("fs_smooth"), pv = try render("fs_pv")
var worst: Float = 0, rel: Float = 0, covered = 0
for i in stride(from: 0, to: Wd * Hd * 4, by: 4) where smooth[i + 3] > 0 {
    covered += 1
    for c in 0..<4 { let d = abs(smooth[i + c] - pv[i + c]); worst = max(worst, d); rel = max(rel, d / max(abs(smooth[i + c]), 1e-3)) }
}
print("mesh per-vertex: covered", covered, "worst abs diff", worst, "worst rel diff", rel)
