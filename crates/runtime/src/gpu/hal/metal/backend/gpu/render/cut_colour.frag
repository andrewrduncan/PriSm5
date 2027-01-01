#version 460
// (glslangValidator -V --target-env vulkan1.3 cut_colour.frag -o cut_colour_fs.spv)
layout(early_fragment_tests) in;
layout(location = 0) in vec4 a;
layout(location = 0) out vec4 o;
void main() { o = vec4(1.0, fract(a.xy), 1.0); }
