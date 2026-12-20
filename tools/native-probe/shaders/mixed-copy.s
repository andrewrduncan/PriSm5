// Synthetic native leg of Vulkan -> native -> Vulkan timeline proof.
// s0:3 is a stride-4 input V#, s4:7 output V#, s8 workgroup X, v0 local X.
v_lshl_add_u32 v1, s8, 6, v0
buffer_load_dword v2, v1, s[0:3], 0 idxen
s_waitcnt vmcnt(0)
v_mul_lo_u32 v2, v2, 7
buffer_store_dword v2, v1, s[4:7], 0 idxen
s_waitcnt vmcnt(0)
s_endpgm
