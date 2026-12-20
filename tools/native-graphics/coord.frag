#version 450
layout(location=0) out uvec2 o;
void main(){ o=uvec2(gl_FragCoord.xy); }
