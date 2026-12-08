# Metal capability checks

Small standalone programs that check, on the Mac they run on, the GPU behaviour the Metal backend
depends on (docs/gpu-backends.md). Build and run with the Xcode command line tools:

    swiftc -O vertex_value.swift -o /tmp/vv && /tmp/vv
    swiftc -O mesh_per_vertex.swift -o /tmp/mpv && /tmp/mpv

- `vertex_value.swift`: MSL 4 `vertex_value<T>` per-vertex fragment inputs, rebuilt with
  `[[barycentric_coord]]` and compared pixel by pixel with the hardware's interpolation. Apple10
  GPUs (M5, A19) only: on an M4 Max (Apple9) it compiles and links but reads zeros (worst relative
  difference 1.0).
- `mesh_per_vertex.swift`: the Apple7+ route. A mesh shader emits each triangle with its three
  vertices' values as per-primitive data. On an M4 Max: worst absolute difference 1.1e-5 over
  38,928 pixels (exact up to float rounding; vertex order and barycentric weights agree).
- `mesh-vertex/run.sh`: rdna's vertex-to-mesh conversion (`rdna::translate::mesh`, the per-vertex
  route for Apple7-9). Draws a vertex stage through Metal's vertex pipeline and as the generated
  mesh stage for lists, strips, fans, 16/32-bit indices, first-index/vertex offsets and instancing.
  On an M4 Max: identical coverage in all 9 cases, per-vertex values within 1.1e-5 (relative) of
  the hardware's interpolation, the passed-through parameter bit-identical.
