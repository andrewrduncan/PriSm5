#version 450
#extension GL_EXT_mesh_shader : require
// What titles do with the three vertices' values, scalar by scalar as the translator writes it
// (`rdna::translate::corners`): compared with the mesh stage it was made for.
layout(location=0) in vec4 a;
layout(location=1) perprimitiveEXT flat in vec4 pv0;
layout(location=20) perprimitiveEXT flat in vec4 pv1;
layout(location=21) perprimitiveEXT flat in vec4 pv2;
layout(location=24) in vec4 bp;
layout(location=0) out vec4 o0;
layout(location=1) out vec4 o1;
// Two halves of a dword as numbers.
float low(float x) { return float(floatBitsToUint(x) & 0xffffu); }
// A decode that isn't linear, with a choice.
float decode(float x) {
    float t = x * 2.0 - 1.0;
    float s = sqrt(abs(t) + 0.25);
    return mix(-s * 0.5, s, t < 0.3) + t;
}
uint sign_of(float x) { return uint(bitfieldExtract(int(floatBitsToUint(x)), 13, 1)); }
void main() {
    float i = bp.y, j = bp.z, w = 1.0 - i - j;
    // Lanes go off half way, and registers keep what they had there.
    bool on = fract(a.x * 7.0) < 0.8;
    float r0 = pv1.y, r1 = pv2.y;
    float x = w * low(pv0.y);
    x = i * low(pv1.y) + x;
    x = j * low(pv2.y) + x;
    // Differences from vertex 0.
    float y = pv0.y + i * (pv1.y - pv0.y) + j * (pv2.y - pv0.y);
    if (on) {
        r0 = w * decode(pv0.z);
        r1 = i * decode(pv1.z);
    }
    r0 = on ? r0 + r1 : r1;
    r1 = on ? j * decode(pv2.z) : r1;
    float z = on ? r0 + r1 : -3.0;
    // A vertex's sign put on its weight.
    uint m0 = sign_of(pv0.y), m1 = sign_of(pv1.y), m2 = sign_of(pv2.y);
    uint ui = floatBitsToUint(i), uj = floatBitsToUint(j), uw = floatBitsToUint(w);
    float si = uintBitsToFloat((m1 & ui) | (~m1 & (ui ^ 0x80000000u)));
    float sj = uintBitsToFloat((m2 & uj) | (~m2 & (uj ^ 0x80000000u)));
    float sw = uintBitsToFloat((m0 & uw) | (~m0 & (uw ^ 0x80000000u)));
    float q = decode(pv0.y) * sw + si * decode(pv1.y);
    q = decode(pv2.y) * sj + q;
    o0 = vec4(x * 0.001, y, z, q);
    // Vertex 0's bits, and a weight on its own.
    o1 = vec4(a.x, low(pv0.y), i, 1.0);
}
