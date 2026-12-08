// Checks gpu::hal::metal::shader's argument buffer layouts against Metal's reflection: for each
// <name>.metal with <name>.layout (written by the runtime test compile_dumped_stages with
// METAL_OUT), the members of the argument buffer at [[buffer(0)]] must sit at the layout's offsets,
// in its order, with its kinds and array lengths.
// Usage: verify <dir>
import Metal

let dir = CommandLine.arguments[1]
let dev = MTLCreateSystemDefaultDevice()!
let o = MTLCompileOptions(); o.languageVersion = .version3_1
var checked = 0, bad = 0, empty = 0
let files = try FileManager.default.contentsOfDirectory(atPath: dir).filter { $0.hasSuffix(".layout") }.sorted()
for f in files {
    let name = String(f.dropLast(7))
    let lines = try String(contentsOfFile: "\(dir)/\(f)", encoding: .utf8).split(separator: "\n")
    // "<binding> <Kind> <count> <offset>" per slot after the header line.
    let slots = lines.dropFirst().map { $0.split(separator: " ") }.map { (kind: String($0[1]), count: Int($0[2])!, offset: Int($0[3])!) }
    let lib = try dev.makeLibrary(source: String(contentsOfFile: "\(dir)/\(name).metal", encoding: .utf8), options: o)
    guard let r = lib.reflection(functionName: "main0") else { print("\(name): no reflection"); bad += 1; continue }
    guard let ab = r.bindings.first(where: { $0.type == .buffer && $0.index == 0 }) as? MTLBufferBinding else {
        if slots.isEmpty { empty += 1 } else { print("\(name): no argument buffer but \(slots.count) slots"); bad += 1 }
        continue
    }
    let members = (ab.bufferPointerType?.elementStructType()?.members ?? []).sorted { $0.offset < $1.offset }
    var problems: [String] = []
    if members.count != slots.count { problems.append("\(members.count) members, \(slots.count) slots") }
    for (m, s) in zip(members, slots) {
        if m.offset != s.offset { problems.append("\(m.name) at \(m.offset), layout \(s.offset)") }
        var t = m.dataType, len = 1
        if t == .array, let a = m.arrayType() { len = a.arrayLength; t = a.elementType }
        if len != s.count { problems.append("\(m.name) length \(len), layout \(s.count)") }
        let kind: String
        switch t {
        case .pointer: kind = "buffer"
        case .texture: kind = "texture"
        case .sampler: kind = "sampler"
        default: kind = "other(\(t.rawValue))"
        }
        let want = s.kind == "Buffer" || s.kind == "UniformBuffer" ? "buffer" : s.kind == "Sampler" ? "sampler" : "texture"
        if kind != want { problems.append("\(m.name) is \(kind), layout \(s.kind)") }
    }
    checked += 1
    if !problems.isEmpty { bad += 1; print("\(name): " + problems.prefix(4).joined(separator: "; ")) }
}
print("layouts checked \(checked), mismatched \(bad), stages without descriptors \(empty)")
