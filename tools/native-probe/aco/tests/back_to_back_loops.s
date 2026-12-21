  s_mov_b32 s0, 4
L1:
  v_add_f32_e32 v0, 1.0, v0
  s_sub_u32 s0, s0, 1
  s_cmp_lg_u32 s0, 0
  s_cbranch_scc1 L1
L2:
  v_add_f32_e32 v1, 1.0, v1
  s_sub_u32 s1, s1, 1
  s_cmp_lg_u32 s1, 0
  s_cbranch_scc1 L2
  s_endpgm
