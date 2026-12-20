// Loop-carried VMEM register hazard. The first iteration reads the initial v1,
// subsequent iterations must wait for the previous iteration's buffer_load.
v_mov_b32 v1, 0
s_mov_b32 s8, 0
Lloop:
v_add_nc_u32 v2, 1, v1
buffer_store_dword v2, off, s[4:7], s8
buffer_load_dword v1, off, s[0:3], s8
s_waitcnt vmcnt(0)
s_add_u32 s8, s8, 4
s_cmp_lt_u32 s8, 12
s_cbranch_scc1 Lloop
s_endpgm
