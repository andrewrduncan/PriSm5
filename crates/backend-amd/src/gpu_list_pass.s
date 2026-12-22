s_load_dwordx16 s[4:19], s[0:1], 0x0
s_load_dwordx16 s[20:35], s[0:1], 0x40
s_load_dwordx8 s[36:43], s[0:1], 0x80
s_load_dword s44, s[0:1], 0xa0
s_waitcnt lgkmcnt(0)
s_load_dword s26, s[10:11], 0x0
s_waitcnt lgkmcnt(0)
v_mov_b32_e32 v1, 0
v_writelane_b32 v1, s29, 0
v_writelane_b32 v1, s30, 1
v_writelane_b32 v1, s31, 2
v_writelane_b32 v1, s32, 3
v_writelane_b32 v1, s33, 4
v_writelane_b32 v1, s34, 5
v_writelane_b32 v1, s35, 6
v_writelane_b32 v1, s36, 7
v_writelane_b32 v1, s37, 8
v_writelane_b32 v1, s38, 9
v_writelane_b32 v1, s39, 10
v_writelane_b32 v1, s40, 11
v_writelane_b32 v1, s41, 12
v_writelane_b32 v1, s42, 13
v_writelane_b32 v1, s43, 14
v_writelane_b32 v1, s44, 15
s_and_b32 s45, s25, 0xffff
s_mov_b32 s46, 0
s_mov_b32 s47, 0
s_mov_b32 s88, 0
s_mov_b32 s89, -1
LTOP:
s_cmp_ge_u32 s46, s24
s_cbranch_scc1 LNOTAIL
s_lshl_b32 s50, s46, 2
s_load_dword s48, s[4:5], s50
s_waitcnt lgkmcnt(0)
s_cmp_eq_u32 s48, 0xffff1000
s_cbranch_scc0 LPKT
s_add_u32 s53, s46, 1
s_branch LNEXT
LPKT:
s_lshr_b32 s49, s48, 30
s_cmp_eq_u32 s49, 3
s_cbranch_scc0 LOPC
s_bfe_u32 s51, s48, 0x80008
s_bfe_u32 s52, s48, 0xe0010
s_add_u32 s52, s52, 1
s_add_u32 s53, s46, 1
s_add_u32 s53, s53, s52
s_cmp_gt_u32 s53, s24
s_cbranch_scc1 LTRUNC
s_add_u32 s54, s50, 4
s_cmp_eq_u32 s51, 0x63
s_cbranch_scc1 LLOAD
s_cmp_eq_u32 s51, 0x76
s_cbranch_scc1 LSET
s_cmp_eq_u32 s51, 0x16
s_cbranch_scc1 LDISP
s_cmp_eq_u32 s51, 0x3f
s_cbranch_scc1 LTAIL
s_branch LOPC
LLOAD:
s_cmp_eq_u32 s52, 3
s_cbranch_scc0 LOPC
s_and_b32 s49, s48, 0xff
s_cmp_eq_u32 s49, 0
s_cbranch_scc0 LFORM
s_load_dword s55, s[4:5], s54
s_add_u32 s49, s54, 4
s_load_dword s56, s[4:5], s49
s_add_u32 s49, s54, 8
s_load_dword s57, s[4:5], s49
s_waitcnt lgkmcnt(0)
s_and_b32 s49, s55, 3
s_cmp_eq_u32 s49, 0
s_cbranch_scc0 LFORM
s_sext_i32_i16 s56, s56
s_and_b32 s59, s57, 0x3fff
s_cmp_eq_u32 s59, 0
s_cbranch_scc1 LSRC
s_lshl_b32 s49, s59, 3
s_add_u32 s62, s55, s49
s_addc_u32 s63, s56, 0
s_mov_b32 s58, 0
LR0:
s_cmp_ge_u32 s58, s27
s_cbranch_scc1 LSRC
s_lshl_b32 s49, s58, 4
s_load_dwordx4 s[64:67], s[12:13], s49
s_waitcnt lgkmcnt(0)
s_add_u32 s58, s58, 1
s_sub_u32 s49, s55, s64
s_subb_u32 s49, s56, s65
s_cbranch_scc1 LRN
s_sub_u32 s49, s66, s62
s_subb_u32 s49, s67, s63
s_cbranch_scc0 LRF
LRN:
s_branch LR0
LRF:
s_mov_b32 s58, 0
LP0:
s_cmp_ge_u32 s58, s59
s_cbranch_scc1 LNEXT
s_lshl_b32 s49, s58, 3
s_add_u32 s68, s55, s49
s_addc_u32 s69, s56, 0
s_load_dwordx2 s[70:71], s[68:69], 0x0
s_waitcnt lgkmcnt(0)
s_add_u32 s58, s58, 1
s_and_b32 s72, s70, 0xffff
s_sub_u32 s49, s72, 0x200
s_cmp_ge_u32 s49, 0x50
s_cbranch_scc1 LREG
s_lshl_b32 s49, s49, 2
s_load_dword s74, s[8:9], s49
s_waitcnt lgkmcnt(0)
s_cmp_ge_u32 s74, 32
s_cbranch_scc1 LREG
v_writelane_b32 v1, s71, s74
s_lshl_b32 s49, 1, s74
s_or_b32 s45, s45, s49
s_branch LP0
LSET:
s_cmp_lt_u32 s52, 2
s_cbranch_scc1 LOPC
s_and_b32 s49, s48, 0xfd
s_cmp_eq_u32 s49, 0
s_cbranch_scc0 LFORM
s_load_dword s57, s[4:5], s54
s_waitcnt lgkmcnt(0)
s_and_b32 s57, s57, 0xffff
s_mov_b32 s58, 1
LS0:
s_cmp_ge_u32 s58, s52
s_cbranch_scc1 LNEXT
s_lshl_b32 s49, s58, 2
s_add_u32 s49, s49, s54
s_load_dword s71, s[4:5], s49
s_waitcnt lgkmcnt(0)
s_add_u32 s72, s57, s58
s_sub_u32 s72, s72, 1
s_add_u32 s58, s58, 1
s_sub_u32 s49, s72, 0x200
s_cmp_ge_u32 s49, 0x50
s_cbranch_scc1 LREG
s_lshl_b32 s49, s49, 2
s_load_dword s74, s[8:9], s49
s_waitcnt lgkmcnt(0)
s_cmp_ge_u32 s74, 32
s_cbranch_scc1 LREG
v_writelane_b32 v1, s71, s74
s_lshl_b32 s49, 1, s74
s_or_b32 s45, s45, s49
s_branch LS0
LDISP:
s_cmp_eq_u32 s52, 2
s_cbranch_scc0 LOPC
s_load_dword s55, s[4:5], s54
s_add_u32 s49, s54, 4
s_load_dword s56, s[4:5], s49
s_waitcnt lgkmcnt(0)
s_andn2_b32 s49, s56, 0x8067
s_cmp_eq_u32 s49, 0
s_cbranch_scc0 LINIT
s_and_b32 s49, s56, 1
s_cmp_eq_u32 s49, 0
s_cbranch_scc1 LINIT
s_and_b32 s49, s45, 0xef0000
s_cmp_eq_u32 s49, 0xef0000
s_cbranch_scc0 LUNSET
v_readlane_b32 s57, v1, 19
s_bfe_u32 s58, s57, 0x50001
s_min_u32 s58, s58, 16
s_lshl_b32 s49, 1, s58
s_sub_u32 s49, s49, 1
s_and_b32 s59, s45, s49
s_cmp_eq_u32 s59, s49
s_cbranch_scc0 LUNSET
v_readlane_b32 s64, v1, 16
v_readlane_b32 s65, v1, 17
s_and_b32 s65, s65, 0xff
v_readlane_b32 s66, v1, 18
s_bfe_u32 s67, s56, 0x1000f
s_mov_b32 s58, 0
LG0:
s_cmp_ge_u32 s58, s26
s_cbranch_scc1 LPROG
s_mul_i32 s49, s58, 48
s_add_u32 s49, s49, 4
s_load_dwordx8 s[72:79], s[10:11], s49
s_add_u32 s50, s49, 32
s_load_dwordx2 s[80:81], s[10:11], s50
s_waitcnt lgkmcnt(0)
s_add_u32 s58, s58, 1
s_cmp_eq_u32 s72, s64
s_cbranch_scc0 LGN
s_cmp_eq_u32 s73, s65
s_cbranch_scc0 LGN
s_cmp_eq_u32 s74, s66
s_cbranch_scc0 LGN
s_cmp_eq_u32 s75, s57
s_cbranch_scc0 LGN
s_cmp_eq_u32 s76, s67
s_cbranch_scc0 LGN
s_cmp_eq_u32 s81, 1
s_cbranch_scc1 LGF
LGN:
s_branch LG0
LGF:
v_mov_b32_e32 v2, v1
v_writelane_b32 v2, s77, 16
v_writelane_b32 v2, s78, 17
v_writelane_b32 v2, s79, 18
v_writelane_b32 v2, s80, 19
s_add_u32 s81, s22, s55
s_addc_u32 s82, s23, 0
v_writelane_b32 v2, s81, 25
v_writelane_b32 v2, s82, 26
s_or_b32 s83, s56, 4
v_writelane_b32 v2, s83, 27
s_add_u32 s84, s47, 1
s_mul_i32 s84, s84, 66
s_cmp_gt_u32 s84, s28
s_cbranch_scc1 LOVER
s_mul_i32 s85, s47, 66
s_mov_b32 s58, 0
LW0:
s_cmp_ge_u32 s58, 66
s_cbranch_scc1 LWEND
s_lshl_b32 s49, s58, 2
s_load_dword s86, s[18:19], s49
s_load_dword s87, s[16:17], s49
s_waitcnt lgkmcnt(0)
s_cmp_eq_u32 s86, -1
s_cbranch_scc1 LW1
v_readlane_b32 s87, v2, s86
LW1:
s_add_u32 s49, s85, s58
s_lshl_b32 s49, s49, 2
v_mov_b32_e32 v3, s49
v_mov_b32_e32 v4, s87
global_store_dword v3, v4, s[14:15]
s_add_u32 s58, s58, 1
s_branch LW0
LOVER:
s_mov_b32 s88, 1
LWEND:
s_add_u32 s47, s47, 1
s_branch LNEXT
LPROG:
s_cmp_eq_u32 s89, -1
s_cbranch_scc0 LNEXT
s_mov_b32 s89, s46
s_branch LNEXT
LNEXT:
s_mov_b32 s46, s53
s_branch LTOP
LTAIL:
s_cmp_eq_u32 s52, 13
s_cbranch_scc0 LOPC
s_load_dword s55, s[4:5], s54
s_add_u32 s49, s54, 12
s_load_dwordx4 s[64:67], s[4:5], s49
s_add_u32 s49, s54, 28
s_load_dword s56, s[4:5], s49
s_add_u32 s49, s54, 32
s_load_dword s57, s[4:5], s49
s_waitcnt lgkmcnt(0)
s_cmp_eq_u32 s55, 1
s_cbranch_scc0 LTAILR
s_or_b32 s49, s64, s65
s_or_b32 s49, s49, s66
s_or_b32 s49, s49, s67
s_cmp_eq_u32 s49, 0
s_cbranch_scc0 LTAILR
s_sext_i32_i16 s57, s57
s_cmp_eq_u32 s56, s6
s_cbranch_scc0 LTAILR
s_cmp_eq_u32 s57, s7
s_cbranch_scc0 LTAILR
s_mov_b32 s58, s53
LT0:
s_cmp_ge_u32 s58, s24
s_cbranch_scc1 LOK
s_lshl_b32 s49, s58, 2
s_load_dword s50, s[4:5], s49
s_waitcnt lgkmcnt(0)
s_cmp_eq_u32 s50, 0xffff1000
s_cbranch_scc0 LTAILR
s_add_u32 s58, s58, 1
s_branch LT0
LOK:
s_cmp_eq_u32 s89, -1
s_cbranch_scc0 LPROGR
s_cmp_eq_u32 s88, 0
s_cbranch_scc0 LCAP
s_mul_i32 s84, s47, 66
s_sub_u32 s85, s28, s84
s_cmp_eq_u32 s85, 0
s_cbranch_scc1 LDONE
s_mov_b32 s87, 0xffff1000
s_cmp_eq_u32 s85, 1
s_cbranch_scc1 LPAD
s_sub_u32 s86, s85, 2
s_cmp_ge_u32 s86, 0x4000
s_cbranch_scc1 LCAP
s_lshl_b32 s86, s86, 16
s_or_b32 s87, s86, 0xc0001000
LPAD:
s_lshl_b32 s49, s84, 2
v_mov_b32_e32 v3, s49
v_mov_b32_e32 v4, s87
global_store_dword v3, v4, s[14:15]
LDONE:
s_mov_b32 s60, 0
s_mov_b32 s61, 0
s_branch LSTATUS
LOPC:
s_mov_b32 s60, 1
s_branch LFAIL
LTRUNC:
s_mov_b32 s60, 2
s_branch LFAIL
LFORM:
s_mov_b32 s60, 3
s_branch LFAIL
LREG:
s_mov_b32 s60, 4
s_branch LFAIL
LSRC:
s_mov_b32 s60, 5
s_branch LFAIL
LINIT:
s_mov_b32 s60, 6
s_branch LFAIL
LUNSET:
s_mov_b32 s60, 8
s_branch LFAIL
LTAILR:
s_mov_b32 s60, 9
s_branch LFAIL
LPROGR:
s_mov_b32 s60, 7
s_mov_b32 s46, s89
s_branch LFAIL
LNOTAIL:
s_mov_b32 s60, 10
s_mov_b32 s46, 0
s_branch LFAIL
LCAP:
s_mov_b32 s60, 11
s_mov_b32 s46, 0
LFAIL:
s_mov_b32 s61, s46
s_mov_b32 s47, 0
LSTATUS:
s_cmp_eq_u32 s60, 0
s_cselect_b32 s62, 1, 0
s_cselect_b32 s63, 0, 1
v_mov_b32_e32 v3, 0
v_mov_b32_e32 v4, s60
v_mov_b32_e32 v5, s61
v_mov_b32_e32 v6, s47
v_mov_b32_e32 v7, s62
global_store_dwordx4 v3, v[4:7], s[20:21]
v_mov_b32_e32 v8, s63
global_store_dword v3, v8, s[20:21] offset:16
s_endpgm
