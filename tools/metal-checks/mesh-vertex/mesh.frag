#version 450
#extension GL_EXT_mesh_shader : require
layout(location=0) in vec4 a;
layout(location=1) perprimitiveEXT flat in vec4 pv0;
layout(location=20) perprimitiveEXT flat in vec4 pv1;
layout(location=21) perprimitiveEXT flat in vec4 pv2;
layout(location=24) in vec4 bp;
layout(location=0) out vec4 o0;
layout(location=1) out vec4 o1;
void main() { o0 = bp.x * pv0 + bp.y * pv1 + bp.z * pv2; o1 = a; }
