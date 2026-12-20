// The Metal backend's clip distance test: vertices pulled from a storage buffer (position,
// colour pairs), the first distance their x, so the half of the screen left of x = 0 is cut.
// HLSL, as glslang writes its clip distances as their own variable, as the translator does
// (GLSL puts them in gl_PerVertex):
// glslangValidator -D -V -S vert -e main --target-env vulkan1.3 clip.hlsl -o clip_vs.spv
[[vk::binding(0, 0)]] StructuredBuffer<float4> verts;
struct O {
    float4 pos : SV_Position;
    float d : SV_ClipDistance0;
    [[vk::location(0)]] float4 a : A;
    [[vk::location(1)]] float4 pv : PV;
};
O main(uint v : SV_VertexID) {
    O o;
    o.pos = verts[v * 2];
    o.d = o.pos.x;
    o.a = verts[v * 2 + 1];
    o.pv = o.a;
    return o;
}
