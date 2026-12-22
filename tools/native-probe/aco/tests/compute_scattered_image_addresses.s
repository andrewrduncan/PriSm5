  image_sample_d_cl v[0:3], [v32, v31, v33, v34, v5, v4, v3], s[0:7], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D
  s_waitcnt vmcnt(0)
  image_store v[0:3], [v6, v7], s[0:7] dmask:0xf dim:SQ_RSRC_IMG_2D unorm
  s_endpgm
