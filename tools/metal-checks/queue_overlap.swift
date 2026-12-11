// Whether this GPU overlaps work submitted on two Metal 4 command queues (docs/design/
// async-compute.md, stage 0). The same chains of dependent dispatches, each dispatch behind an
// encoder barrier as the backend records them, run (1) in one command buffer on one queue, fully
// ordered, and (2) split in halves over two queues committed together; the wall time of (2) over
// (1) is the overlap ratio (1.0: none, 0.5: perfect). Also (3): both halves as two command
// buffers of one commit on one queue (Metal 4 orders nothing between command buffers without a
// barrier: they overlap too). Three shapes: narrow (one threadgroup per dispatch: latency-bound, like
// the frame's thousands of small barriered dispatches), wide (enough threadgroups to fill the
// GPU: throughput-bound) and mixed (a wide chain beside a narrow one).
//
//     swiftc -O queue_overlap.swift -o /tmp/qo && /tmp/qo
import Metal
import Foundation

let src = """
#include <metal_stdlib>
using namespace metal;
kernel void chain(device float* out [[buffer(0)]], constant uint& iters [[buffer(1)]],
                  uint gid [[thread_position_in_grid]]) {
    float v = out[gid] + float(gid & 7);
    for (uint i = 0; i < iters; ++i) { v = fma(v, 1.0001f, 0.5f); v = v * 0.9999f; }
    out[gid] = v;
}
"""

let dev = MTLCreateSystemDefaultDevice()!
precondition(dev.supportsFamily(.metal4), "Metal 4 needed")
let lib = try! dev.makeLibrary(source: src, options: nil)
let pso = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "chain")!)
let elems = 1 << 22
let rd = MTLResidencySetDescriptor()
let residency = try! dev.makeResidencySet(descriptor: rd)
func buffer(_ n: Int) -> MTLBuffer {
    let b = dev.makeBuffer(length: n, options: .storageModeShared)!
    memset(b.contents(), 0, n)
    residency.addAllocation(b)
    return b
}
let bufA = buffer(elems * 4), bufB = buffer(elems * 4)
let itersA = buffer(4), itersB = buffer(4)
residency.commit()
let q1 = dev.makeMTL4CommandQueue()!, q2 = dev.makeMTL4CommandQueue()!
q1.addResidencySet(residency); q2.addResidencySet(residency)
let event = dev.makeSharedEvent()!
var eventValue: UInt64 = 0

func table(_ out: MTLBuffer, _ iters: MTLBuffer) -> MTL4ArgumentTable {
    let d = MTL4ArgumentTableDescriptor(); d.maxBufferBindCount = 2
    let t = try! dev.makeArgumentTable(descriptor: d)
    t.setAddress(out.gpuAddress, index: 0); t.setAddress(iters.gpuAddress, index: 1)
    return t
}
let tableA = table(bufA, itersA), tableB = table(bufB, itersB)

/// A command buffer of `n` dispatches of `groups` threadgroups (64 threads), each after the last.
func chain(_ n: Int, groups: Int, _ t: MTL4ArgumentTable) -> (MTL4CommandBuffer, MTL4CommandAllocator) {
    let alloc = dev.makeCommandAllocator()!
    let cb = dev.makeCommandBuffer()!
    cb.beginCommandBuffer(allocator: alloc)
    let e = cb.makeComputeCommandEncoder()!
    e.setComputePipelineState(pso); e.setArgumentTable(t)
    for k in 0..<n {
        if k > 0 { e.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device) }
        e.dispatchThreads(threadsPerGrid: MTLSize(width: groups * 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    }
    e.endEncoding(); cb.endCommandBuffer()
    return (cb, alloc)
}

/// One command buffer: chain A then chain B behind a barrier (one queue, fully ordered, as the
/// backend's batches run: each begins behind a queue barrier).
func serial(_ n: Int, _ ga: Int, _ gb: Int) -> (MTL4CommandBuffer, MTL4CommandAllocator) {
    let alloc = dev.makeCommandAllocator()!
    let cb = dev.makeCommandBuffer()!
    cb.beginCommandBuffer(allocator: alloc)
    let e = cb.makeComputeCommandEncoder()!
    e.setComputePipelineState(pso)
    for (t, g) in [(tableA, ga), (tableB, gb)] {
        e.setArgumentTable(t)
        for _ in 0..<n {
            e.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)
            e.dispatchThreads(threadsPerGrid: MTLSize(width: g * 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        }
    }
    e.endEncoding(); cb.endCommandBuffer()
    return (cb, alloc)
}

/// Wall time in ms until every queue's work finished (each queue signals the event once).
func run(_ work: [(MTL4CommandQueue, [MTL4CommandBuffer])]) -> Double {
    let start = eventValue
    let t0 = DispatchTime.now().uptimeNanoseconds
    for (q, cbs) in work {
        q.commit(cbs)
        eventValue += 1
        q.signalEvent(event, value: eventValue)
    }
    // (Each queue signals its own value; the last is reached once both finished only if both
    // ran: wait for every value in turn.)
    for v in (start + 1)...eventValue { _ = event.wait(untilSignaledValue: v, timeoutMS: 20000) }
    return Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
}

func median(_ f: () -> Double) -> Double {
    var v = (0..<7).map { _ in f() }
    v.sort(); return v[3]
}

func setIters(_ a: UInt32, _ b: UInt32) {
    itersA.contents().storeBytes(of: a, as: UInt32.self)
    itersB.contents().storeBytes(of: b, as: UInt32.self)
}

print("device:", dev.name)
// (shape, dispatches per half, groups A, groups B, iterations A, iterations B)
let shapes: [(String, Int, Int, Int, UInt32, UInt32)] = [
    ("narrow (1 group, 64 threads)", 400, 1, 1, 2000, 2000),
    ("small (16 groups)", 400, 16, 16, 2000, 2000),
    ("wide (4096 groups)", 40, 4096, 4096, 2000, 2000),
    ("mixed (wide beside narrow)", 40, 4096, 1, 2000, 20000),
]
for (name, n, ga, gb, ia, ib) in shapes {
    setIters(ia, ib)
    // Warm-up.
    _ = run([(q1, [chain(n, groups: ga, tableA).0])])
    let ordered = median { let c = serial(n, ga, gb); return run([(q1, [c.0])]) }
    let one = median {
        let a = chain(n, groups: ga, tableA), b = chain(n, groups: gb, tableB)
        return run([(q1, [a.0, b.0])])
    }
    let two = median {
        let a = chain(n, groups: ga, tableA), b = chain(n, groups: gb, tableB)
        return run([(q1, [a.0]), (q2, [b.0])])
    }
    let aloneA = median { run([(q1, [chain(n, groups: ga, tableA).0])]) }
    let aloneB = median { run([(q1, [chain(n, groups: gb, tableB).0])]) }
    print(String(format: "%@: halves alone %.2f + %.2f ms; one queue ordered %.2f ms; one queue, two command buffers %.2f ms; two queues %.2f ms; two queues / ordered %.2f", name, aloneA, aloneB, ordered, one, two, two / ordered))
}
