#version 450
// The Metal backend's rect-list test: the interpolated colour plus location 1, which the vertex
// stage does not write (the rect-list route writes zeros there).
// (glslangValidator -V --target-env vulkan1.3 rect.frag -o rect_fs.spv)
layout(location = 0) in vec4 color;
layout(location = 1) in vec4 extra;
layout(location = 0) out vec4 o;
void main() {
    o = color + extra;
}
