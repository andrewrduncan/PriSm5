#version 460
// (glslangValidator -V --target-env vulkan1.3 cut.vert -o cut_vs.spv)
// A bent sheet of 64 x 64 cells, six vertices each: depths of every last bit.
layout(location = 0) out vec4 a;
invariant gl_Position;
void main() {
    uint c = gl_VertexIndex / 6u, k = gl_VertexIndex % 6u;
    uvec2 q = uvec2(c % 64u, c / 64u) + uvec2(k == 1u || k == 2u || k == 4u, k == 2u || k == 4u || k == 5u);
    vec2 p = vec2(q) / 32.0 - 1.0;
    float w = 3.0 + 0.7 * p.x - 0.4 * p.y + 0.31 * sin(p.x * 5.0 + p.y * 3.0);
    gl_Position = vec4(p * w, 0.1 + 1e-5 * p.x, w);
    a = vec4(p * 9.0, w, 1.0);
}
