# RADV with the raw ray test

A patch for RADV (Mesa's Vulkan driver for AMD cards) that lets PriSm5 use the card's own ray
tracing unit for PS5 games, and a script that builds it for use by single programs.

## Why

PS5 programs trace rays with one instruction, `image_bvh_intersect_ray`: one ray against one node
of a tree in the console's format. The program itself walks the tree. AMD cards from RDNA 2 on
have the same instruction for the same nodes. Vulkan does not offer it: its ray queries only work
on trees the driver built. So PriSm5 does the test in arithmetic, which costs the
card more. With this patch the driver passes the instruction through and PriSm5 uses it.

## What the patch adds

- The device extension `VK_MESAX_shader_bvh_intersect_ray`: a name only, no types, no features.
- The SPIR-V extended instruction set `SPV_MESAX_shader_bvh_intersect_ray` with one instruction,
  `BvhIntersectRayMESAX` (1). Operands: descriptor (uvec4, the same for the whole subgroup), node
  pointer (uvec2), extent (float), origin, direction, inverse direction (vec3 each). Result: uvec4.
  They are the instruction's own; the driver changes nothing.

Both are experimental and registered nowhere (MESAX: Mesa, experimental). They may change or go.
The driver offers them on every card with the instruction (RDNA 2, 3, 3.5 and 4). Tested on RDNA
3.5 (Radeon 8060S) and RDNA 4 (RX 9070 XT): `--bvh-check 25` ends with status 0 on both.

## Build and use

    drivers/radv-bvh/build.sh [PREFIX]

It fetches Mesa 26.2.4, applies the patch and builds RADV alone, in a container of docker or podman
(on Fedora and Bazzite a Fedora of the same release, elsewhere Ubuntu; `HOST=1`: with the system's
own tools), into `PREFIX` (default `~/.local/share/prism5/radv-bvh`). It needs no root and
leaves the system's driver alone. Then, for one program:

    VK_DRIVER_FILES=~/.local/share/prism5/radv-bvh/radv-bvh.json prism5 ...

The log says `ray tests: the card's own instruction` when it is in use. `DS_RT_HW=0` keeps the
arithmetic. `prism5 --app GAME --bvh-check 25` compares the two on random rays; it ends with status
0 when every difference has a known reason ([docs/ray-tracing.md](../../docs/ray-tracing.md)).

## Files

- `0001-*.patch`: the change, made with `git format-patch` against the tag `mesa-26.2.4`
- `build.sh`, `Dockerfile` (apt), `Dockerfile.fedora`: the build
- `radv-bvh.json.in`: the template of the file `VK_DRIVER_FILES` names

## Licence

The patch is under Mesa's licence (MIT), like the files it changes. No Mesa sources are kept here;
the script fetches them from https://gitlab.freedesktop.org/mesa/mesa.
