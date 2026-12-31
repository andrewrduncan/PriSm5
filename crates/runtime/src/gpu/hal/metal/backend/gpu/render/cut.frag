#version 460
// (glslangValidator -V --target-env vulkan1.3 cut.frag -o cut_fs.spv)
// Cuts holes, writes no colour, and notes something for the emulator.
layout(location = 0) in vec4 a;
layout(set = 0, binding = 0, std430) buffer Notes { uint n; } notes;
void main() {
    if (fract(a.x) > 0.5) atomicAdd(notes.n, 1u);
    if (fract(a.x + a.y) < 0.3) discard;
}
