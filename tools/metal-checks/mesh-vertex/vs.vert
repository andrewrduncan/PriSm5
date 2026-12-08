#version 450
layout(location=0) out vec4 a;
layout(location=1) out vec4 pv;
layout(location=2) out vec4 pv2;
void main() {
    int v = gl_VertexIndex; int i = gl_InstanceIndex;
    float ang = float(v) * 0.7;
    float r = 0.35 + 0.06 * float(v % 7);
    float w = 1.0 + 0.3 * float(v % 5);
    vec2 p = vec2(cos(ang), sin(ang)) * r + vec2(float(i) * 0.25 - 0.1, float(i) * 0.1);
    gl_Position = vec4(p * w, 0.5 * w, w);
    a = vec4(float(v), float(i), sin(float(v)), 1.0);
    pv = vec4(float(v) * 3.0 + 1.0, cos(float(v)) * 4.0, float(v * v) * 0.1, float(i) + 2.0);
    pv2 = pv * 0.5;
}
