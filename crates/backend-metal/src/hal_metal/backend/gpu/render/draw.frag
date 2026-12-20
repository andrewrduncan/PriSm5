#version 450
// The Metal backend's draw tests: the interpolated colour.
// (glslangValidator -V --target-env vulkan1.3 draw.frag -o draw_fs.spv)
layout(location = 0) in vec4 color;
layout(location = 0) out vec4 o;
void main() {
    o = color;
}
