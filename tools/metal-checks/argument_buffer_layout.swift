// Where does an argument buffer member with [[id(n)]] live when the CPU writes the buffer
// directly (Metal 3: gpuAddress / gpuResourceID)? Writes the resources at 8*id and, separately,
// packed in declaration order, and reports which layout the shader reads correctly.
import Metal

let src = """
#include <metal_stdlib>
using namespace metal;
struct AB {
    device float* a [[id(0)]];
    texture2d<float> t [[id(5)]];
    device float* b [[id(9)]];
    array<texture2d<float>, 3> ts [[id(12)]];
    sampler s [[id(20)]];
};
kernel void k(constant AB& ab [[buffer(0)]], device float* out [[buffer(1)]]) {
    out[0] = ab.a[0];
    out[1] = ab.b[0];
    out[2] = ab.t.read(uint2(0, 0)).x;
    out[3] = ab.ts[2].read(uint2(0, 0)).x;
    out[4] = ab.ts[0].sample(ab.s, float2(0.5)).x;
}
"""
let dev = MTLCreateSystemDefaultDevice()!
print("argument buffers tier:", dev.argumentBuffersSupport == .tier2 ? 2 : 1)
let lib = try dev.makeLibrary(source: src, options: nil)
let ps = try dev.makeComputePipelineState(function: lib.makeFunction(name: "k")!)
func buf(_ v: Float) -> MTLBuffer { dev.makeBuffer(bytes: [v], length: 4, options: .storageModeShared)! }
func tex(_ v: Float) -> MTLTexture {
    let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Float, width: 1, height: 1, mipmapped: false)
    d.usage = .shaderRead; d.storageMode = .shared
    let t = dev.makeTexture(descriptor: d)!
    t.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: [v], bytesPerRow: 4); return t
}
let sd = MTLSamplerDescriptor(); sd.supportArgumentBuffers = true
let smp = dev.makeSamplerState(descriptor: sd)!
let a = buf(11), b = buf(22), t = tex(33), ts = [tex(44), tex(55), tex(66)]
func run(_ offsets: [String: Int]) -> [Float] {
    let ab = dev.makeBuffer(length: 512, options: .storageModeShared)!
    let p = ab.contents()
    func put(_ at: Int, _ v: UInt64) { p.storeBytes(of: v, toByteOffset: at, as: UInt64.self) }
    put(offsets["a"]!, a.gpuAddress); put(offsets["b"]!, b.gpuAddress)
    put(offsets["t"]!, t.gpuResourceID._impl)
    for i in 0..<3 { put(offsets["ts"]! + 8 * i, ts[i].gpuResourceID._impl) }
    put(offsets["s"]!, smp.gpuResourceID._impl)
    let out = dev.makeBuffer(length: 64, options: .storageModeShared)!
    let cb = dev.makeCommandQueue()!.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
    e.setComputePipelineState(ps); e.setBuffer(ab, offset: 0, index: 0); e.setBuffer(out, offset: 0, index: 1)
    e.useResources([a, b], usage: .read); e.useResources([t] + ts, usage: .read)
    e.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    return Array(UnsafeBufferPointer(start: out.contents().assumingMemoryBound(to: Float.self), count: 5))
}
let want: [Float] = [11, 22, 33, 66, 44]
let byId = run(["a": 0, "t": 40, "b": 72, "ts": 96, "s": 160])
let packed = run(["a": 0, "t": 8, "b": 16, "ts": 24, "s": 48])
print("offset 8*id:      ", byId, byId == want ? "MATCH" : "no")
print("declaration order:", packed, packed == want ? "MATCH" : "no")
