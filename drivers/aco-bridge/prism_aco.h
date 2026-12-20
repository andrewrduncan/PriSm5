/*
 * PriSm5's ACO bridge: a C ABI over ACO's back end (insert_waitcnt, insert_NOPs, insert_delay_alu,
 * form_hard_clauses, emit_program) for guest RDNA (gfx10.1) code lifted post-RA, built inside the
 * pinned Mesa tree and loaded by backend-amd with dlopen (native-engine-session/DESIGN.md §4.1).
 *
 * Stable across bridge builds as long as PRISM_ACO_ABI is unchanged; the build id names the
 * Mesa tag, the lift source and the patch set, and is part of the native program store's key.
 */
#ifndef PRISM_ACO_H
#define PRISM_ACO_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PRISM_ACO_ABI 1

/* prism_aco_in.flags */
#define PRISM_ACO_COMPUTE_ABI   (1u << 0) /* compute_rsrc2 is valid: insert the host compute entry prologue */
#define PRISM_ACO_KEEP_WAITS    (1u << 1) /* keep the guest's waits (diagnostics only) */
#define PRISM_ACO_NO_DELAY_ALU  (1u << 2) /* skip s_delay_alu insertion (diagnostics only) */

typedef struct prism_aco_in {
   uint32_t abi;           /* PRISM_ACO_ABI */
   uint32_t gfx;           /* host: 1030, 1100, 1150, 1200 */
   uint32_t wave_size;     /* guest wave size: 32 or 64 */
   uint32_t flags;
   uint32_t compute_rsrc2; /* guest COMPUTE_PGM_RSRC2, with PRISM_ACO_COMPUTE_ABI */
   uint32_t reserved;
   const char *listing;    /* the re-encoded guest program as llvm-mc RDNA text */
   size_t listing_len;
} prism_aco_in;

typedef struct prism_aco_out {
   uint32_t *code;         /* host machine code (malloc'd; prism_aco_free) */
   size_t code_dwords;
   uint32_t vgprs;         /* highest VGPR used + 1 */
   uint32_t reserved;
   char *log;              /* diagnostics: refusal reason or statistics (malloc'd, NUL-terminated) */
} prism_aco_out;

/* Optional graphics extension to ABI 1. An older bridge can still lift compute.
 * The extension symbol is versioned independently of the compute ABI. */
#define PRISM_ACO_STAGE_PIXEL     1u
#define PRISM_ACO_STAGE_PRIMITIVE 2u

typedef struct prism_aco_graphics_in {
   prism_aco_in base;
   uint32_t stage;
   uint32_t ngg_user_sgprs; /* guest user SGPR count, relative to USER_DATA_GS_0 */
} prism_aco_graphics_in;

typedef struct prism_aco_graphics_out {
   prism_aco_out base; /* release using prism_aco_free(&out.base) */
   uint32_t attr_ring_user_sgpr; /* UINT32_MAX if no attribute-ring descriptor */
   uint32_t host_user_sgprs;
   uint32_t param_exports;
} prism_aco_graphics_out;

uint32_t prism_aco_abi_version(void);
const char *prism_aco_build_id(void);
/* 0 on success; otherwise out->log says why (the lift refuses what it cannot prove).
 * Each call has independent lift state and may run on any thread. */
int prism_aco_lift(const prism_aco_in *in, prism_aco_out *out);
void prism_aco_free(prism_aco_out *out);
int prism_aco_lift_graphics_v1(const prism_aco_graphics_in *in, prism_aco_graphics_out *out);

#ifdef __cplusplus
}
#endif
#endif
