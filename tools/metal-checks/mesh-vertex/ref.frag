#version 450
layout(location=0) in vec4 a;
layout(location=1) in vec4 pv;
layout(location=0) out vec4 o0;
layout(location=1) out vec4 o1;
void main() { o0 = pv; o1 = a; }
