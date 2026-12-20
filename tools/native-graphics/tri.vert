#version 450
layout(location=0) out vec4 col;
void main(){ vec2 p = vec2((gl_VertexIndex<<1)&2, gl_VertexIndex&2); gl_Position=vec4(p*2.0-1.0,0.0,1.0); col=vec4(p*0.5,0.25,1.0); }
