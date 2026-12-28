#version 450
#extension GL_EXT_mesh_shader : require
// One sum over the three vertices, scalar by scalar as the translator writes it
// (`rdna::translate::corners`'s tests break it one operation at a time).
layout(location=1) perprimitiveEXT flat in vec4 pv0;
layout(location=20) perprimitiveEXT flat in vec4 pv1;
layout(location=21) perprimitiveEXT flat in vec4 pv2;
layout(location=24) in vec4 bp;
layout(location=0) out vec4 o0;
void main() {
    float i = bp.y, j = bp.z, w = 1.0 - i - j;
    float x = w * pv0.x;
    x = i * pv1.x + x;
    x = j * pv2.x + x;
    o0 = vec4(x, 0.0, 0.0, 1.0);
}
