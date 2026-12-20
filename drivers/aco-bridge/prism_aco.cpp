/* The bridge's C ABI over the native probe's in-memory ACO lift. */
#include "prism_aco.h"

#include <cstdlib>
#include <cstring>
#include <string>

// The command-line entry is retained in the shared source for CPU diagnostics.
#define main aco_lift_cli_main
#include "aco_lift.cpp"
#undef main

#ifndef PRISM_ACO_BUILD_ID
#define PRISM_ACO_BUILD_ID "unknown"
#endif

namespace {
char *dup_str(const std::string &s)
{
   char *p = static_cast<char *>(malloc(s.size() + 1));
   if (p)
      memcpy(p, s.c_str(), s.size() + 1);
   return p;
}

const char *target_of(uint32_t gfx)
{
   switch (gfx) {
   case 1030: return "gfx103";
   case 1100: return "gfx11";
   case 1150: return "gfx1151";
   case 1200: return "gfx12";
   default: return nullptr;
   }
}
} // namespace

extern "C" __attribute__((visibility("default"))) uint32_t
prism_aco_abi_version(void)
{
   return PRISM_ACO_ABI;
}

extern "C" __attribute__((visibility("default"))) const char *
prism_aco_build_id(void)
{
   return PRISM_ACO_BUILD_ID;
}

extern "C" __attribute__((visibility("default"))) void
prism_aco_free(prism_aco_out *out)
{
   if (!out)
      return;
   free(out->code);
   free(out->log);
   memset(out, 0, sizeof *out);
}

static int
lift_common(const prism_aco_in *in, prism_aco_out *out, LiftStage stage,
            unsigned ngg_user_sgprs, prism_aco_graphics_out *graphics)
{
   if (!out)
      return 2;
   memset(out, 0, sizeof *out);
   if (!in || in->abi != PRISM_ACO_ABI) {
      out->log = dup_str("ABI version mismatch");
      return 2;
   }
   const char *target = target_of(in->gfx);
   if (!target || (in->wave_size != 32 && in->wave_size != 64)) {
      out->log = dup_str("unsupported host gfx level or wave size");
      return 2;
   }
   if (!in->listing || !in->listing_len) {
      out->log = dup_str("empty input listing");
      return 2;
   }
   try {
      LiftIn input;
      input.stage = stage;
      input.ngg_user_sgprs = ngg_user_sgprs;
      input.target = target;
      input.listing.assign(in->listing, in->listing_len);
      input.wave_size = in->wave_size;
      input.keep_waits = (in->flags & PRISM_ACO_KEEP_WAITS) != 0;
      input.delay_alu = (in->flags & PRISM_ACO_NO_DELAY_ALU) == 0;
      input.compute_abi = (in->flags & PRISM_ACO_COMPUTE_ABI) != 0;
      input.compute_rsrc2 = in->compute_rsrc2;
      LiftOut lifted;
      std::string log;
      int rc = aco_lift_core(input, lifted, log);
      if (rc) {
         out->log = dup_str(log);
         return rc;
      }
      if (lifted.code.empty()) {
         out->log = dup_str("no code produced");
         return 5;
      }
      const size_t bytes = lifted.code.size() * sizeof(uint32_t);
      out->code = static_cast<uint32_t *>(malloc(bytes));
      if (!out->code) {
         out->log = dup_str("allocating output code failed");
         return 5;
      }
      memcpy(out->code, lifted.code.data(), bytes);
      out->code_dwords = lifted.code.size();
      out->vgprs = lifted.vgprs;
      if (graphics) {
         graphics->attr_ring_user_sgpr = lifted.attr_ring_user_sgpr;
         graphics->host_user_sgprs = lifted.host_user_sgprs;
         graphics->param_exports = lifted.param_exports;
      }
      out->log = dup_str(log);
      return 0;
   } catch (const std::exception &e) {
      prism_aco_free(out);
      out->log = dup_str(std::string("exception: ") + e.what());
      return 4;
   }
}

extern "C" __attribute__((visibility("default"))) int
prism_aco_lift(const prism_aco_in *in, prism_aco_out *out)
{
   return lift_common(in, out, LiftStage::Compute, UINT_MAX, nullptr);
}

extern "C" __attribute__((visibility("default"))) int
prism_aco_lift_graphics_v1(const prism_aco_graphics_in *in, prism_aco_graphics_out *out)
{
   if (!out)
      return 2;
   memset(out, 0, sizeof *out);
   out->attr_ring_user_sgpr = UINT32_MAX;
   if (!in || (in->stage != PRISM_ACO_STAGE_PIXEL && in->stage != PRISM_ACO_STAGE_PRIMITIVE) ||
       (in->base.flags & PRISM_ACO_COMPUTE_ABI) || in->ngg_user_sgprs > 32 ||
       (in->stage == PRISM_ACO_STAGE_PIXEL && in->ngg_user_sgprs != 0)) {
      out->base.log = dup_str("invalid graphics stage or user SGPR count");
      return 2;
   }
   LiftStage stage = in->stage == PRISM_ACO_STAGE_PIXEL ? LiftStage::Pixel : LiftStage::Primitive;
   return lift_common(&in->base, &out->base, stage, in->ngg_user_sgprs, out);
}
