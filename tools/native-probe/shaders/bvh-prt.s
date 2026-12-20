// Synthetic E2 ray against a zero box32 node; output four result dwords.
v_mov_b32 v0, 5
v_mov_b32 v1, 0
v_mov_b32 v2, 0x41200000
v_mov_b32 v3, -1.0
v_mov_b32 v4, -1.0
v_mov_b32 v5, -1.0
v_mov_b32 v6, 1.0
v_mov_b32 v7, 1.0
v_mov_b32 v8, 1.0
v_mov_b32 v9, 1.0
v_mov_b32 v10, 1.0
v_mov_b32 v11, 1.0
image_bvh64_intersect_ray v[12:15], v[0:11], s[0:3]
s_waitcnt vmcnt(0)
buffer_store_dwordx4 v[12:15], off, s[4:7], 0
s_waitcnt vmcnt(0)
s_endpgm
