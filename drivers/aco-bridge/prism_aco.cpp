/*
 * The bridge's C ABI (prism_aco.h) over the native probe's lift (tools/native-probe/aco/aco_lift.cpp).
 *
 * Phase 1: aco_lift.cpp is compiled unchanged inside this file, with its process-level effects
 * turned into library ones: exit() throws, its stdout/stderr text is captured into the result's log,
 * and its file input/output go through memfds. When the lift grows a library entry point of its own
 * this wrapper shrinks to the ABI conversion.
 */
#include "prism_aco.h"

/* Everything aco_lift.cpp includes, first, so the macros below touch only its own code. */
#include "aco_builder.h"
#include "aco_ir.h"
#include "ac_gpu_info.h"
#include <algorithm>
#include <array>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>
#include <sys/mman.h>
#include <unistd.h>

#ifndef PRISM_ACO_BUILD_ID
#define PRISM_ACO_BUILD_ID "unknown"
#endif

namespace {
struct lift_exit {
   int code;
};
thread_local std::string *capture;

[[noreturn]] void
lift_exit_throw(int code)
{
   throw lift_exit{code};
}

int
lift_vfprintf(FILE *f, const char *fmt, va_list ap)
{
   if (!capture || (f != stdout && f != stderr))
      return vfprintf(f, fmt, ap);
   char buf[1024];
   va_list aq;
   va_copy(aq, ap);
   int n = vsnprintf(buf, sizeof buf, fmt, ap);
   if (n >= (int)sizeof buf) {
      std::string big(n + 1, '\0');
      vsnprintf(&big[0], n + 1, fmt, aq);
      capture->append(big.c_str(), n);
   } else if (n > 0) {
      capture->append(buf, n);
   }
   va_end(aq);
   return n;
}

int
lift_fprintf(FILE *f, const char *fmt, ...)
{
   va_list ap;
   va_start(ap, fmt);
   int n = lift_vfprintf(f, fmt, ap);
   va_end(ap);
   return n;
}

int
lift_printf(const char *fmt, ...)
{
   va_list ap;
   va_start(ap, fmt);
   int n = lift_vfprintf(stdout, fmt, ap);
   va_end(ap);
   return n;
}
} // namespace

#define exit(c) lift_exit_throw(c)
#define fprintf lift_fprintf
#define printf lift_printf
#define main aco_lift_cli_main
#include "aco_lift.cpp"
#undef main
#undef printf
#undef fprintf
#undef exit

namespace {
std::mutex lift_lock;

struct Memfd {
   int fd = -1;
   explicit Memfd(const char *name) { fd = memfd_create(name, MFD_CLOEXEC); }
   ~Memfd() { if (fd >= 0) close(fd); }
   std::string path() const { return "/proc/self/fd/" + std::to_string(fd); }
};

char *
dup_str(const std::string &s)
{
   char *p = (char *)malloc(s.size() + 1);
   if (p)
      memcpy(p, s.c_str(), s.size() + 1);
   return p;
}

const char *
target_of(uint32_t gfx)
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

extern "C" __attribute__((visibility("default"))) int
prism_aco_lift(const prism_aco_in *in, prism_aco_out *out)
{
   memset(out, 0, sizeof *out);
   std::string log;
   if (!in || in->abi != PRISM_ACO_ABI) {
      out->log = dup_str("ABI version mismatch");
      return 2;
   }
   const char *target = target_of(in->gfx);
   if (!target || in->wave_size != 64) {
      out->log = dup_str("unsupported host gfx level or wave size");
      return 2;
   }
   std::lock_guard<std::mutex> g(lift_lock);
   Memfd src("prism-aco-in"), dst("prism-aco-out");
   if (src.fd < 0 || dst.fd < 0) {
      out->log = dup_str("memfd_create failed");
      return 3;
   }
   for (size_t done = 0; done < in->listing_len;) {
      ssize_t n = write(src.fd, in->listing + done, in->listing_len - done);
      if (n <= 0) {
         out->log = dup_str("writing the listing failed");
         return 3;
      }
      done += n;
   }
   std::string sp = src.path(), dp = dst.path(), rsrc2;
   std::vector<std::string> args = {"aco_lift", target, sp, dp};
   if (in->flags & PRISM_ACO_KEEP_WAITS)
      args.push_back("--keep-waits");
   if (in->flags & PRISM_ACO_NO_DELAY_ALU)
      args.push_back("--no-delay-alu");
   if (in->flags & PRISM_ACO_COMPUTE_ABI) {
      char b[40];
      snprintf(b, sizeof b, "--compute-rsrc2=0x%x", in->compute_rsrc2);
      args.push_back(b);
   }
   std::vector<char *> argv;
   for (auto &a : args)
      argv.push_back(&a[0]);
   argv.push_back(nullptr);
   int rc;
   capture = &log;
   try {
      opcode_by_name.clear();
      rc = aco_lift_cli_main((int)args.size(), argv.data());
   } catch (const lift_exit &e) {
      rc = e.code ? e.code : 1;
   } catch (const std::exception &e) {
      log += std::string("exception: ") + e.what();
      rc = 4;
   }
   capture = nullptr;
   if (rc == 0) {
      off_t size = lseek(dst.fd, 0, SEEK_END);
      if (size <= 0 || size % 4) {
         rc = 5;
         log += "no code written";
      } else {
         out->code = (uint32_t *)malloc(size);
         out->code_dwords = size / 4;
         if (!out->code || pread(dst.fd, out->code, size, 0) != size) {
            rc = 5;
            log += "reading the code failed";
         }
      }
      size_t at = log.rfind("vgprs ");
      if (at != std::string::npos)
         out->vgprs = (uint32_t)strtoul(log.c_str() + at + 6, nullptr, 10);
   }
   out->log = dup_str(log);
   if (rc != 0) {
      free(out->code);
      out->code = nullptr;
      out->code_dwords = 0;
   }
   return rc;
}
