#version 460
// (glslangValidator -V --target-env vulkan1.3 -DOWN_DEPTH noted.frag -o noted_depth_fs.spv, -DEARLY for noted_early_fs.spv)
// A program with a note for the emulator that gives its own depth, or is tested early.
#ifdef OWN_DEPTH
layout(depth_less) out float gl_FragDepth;
#else
layout(early_fragment_tests) in;
#endif
layout(set = 0, binding = 0, std430) buffer Notes { uint n; } notes;
layout(location = 0) in vec4 a;
layout(location = 0) out vec4 o;

void main()
{
    if (fract(a.x) > 0.5)
        atomicAdd(notes.n, 1u);
#ifdef OWN_DEPTH
    gl_FragDepth = gl_FragCoord.z * 0.5;
#endif
    o = vec4(1.0, fract(a.xy), 1.0);
}
