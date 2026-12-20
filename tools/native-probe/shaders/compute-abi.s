// Synthetic 3D dispatch: 4x5x4 local size, 2x3x2 workgroups.
// Preserve guest launch registers through the host ACO entry prologue.
// s0:3 output V#, s4/s5/s6 group X/Y/Z, v0/v1/v2 local X/Y/Z.
s_mul_i32 s8, s6, 3
s_add_u32 s8, s8, s5
s_lshl_b32 s8, s8, 1
s_add_u32 s8, s8, s4
v_mul_lo_u32 v3, v2, 5
v_add_nc_u32 v3, v3, v1
v_lshl_add_u32 v3, v3, 2, v0
v_lshl_add_u32 v3, s8, 7, v3
buffer_store_dword v3, v3, s[0:3], 0 idxen
s_waitcnt vmcnt(0)
s_endpgm
