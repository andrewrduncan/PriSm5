#version 450
// The Metal backend's draw tests: vertices pulled from a storage buffer (position, colour pairs),
// moved by the push constant's offset per instance.
// (glslangValidator -V --target-env vulkan1.3 draw.vert -o draw_vs.spv)
layout(set = 0, binding = 0) readonly buffer V { vec4 v[]; } verts;
layout(location = 0) out vec4 color;
layout(push_constant) uniform P { vec4 offset; } pc;
void main() {
    gl_Position = verts.v[gl_VertexIndex * 2] + vec4(pc.offset.xy * float(gl_InstanceIndex), 0.0, 0.0);
    color = verts.v[gl_VertexIndex * 2 + 1];
}
