/*
 * E3: ACO as the back end of the native re-encoder.
 *
 * aco_lift <gfx11|gfx1151|gfx12|gfx1201|gfx103> <in.s> <out.bin> [--keep-waits] [--no-delay-alu] [--compute-rsrc2=HEX]
 *
 * Reads a guest compute program as llvm-mc text (after reencode.py's ISA-level rewrites: SDWA,
 * v_mad/v_mac, labels), builds a post-RA aco::Program from it (one aco::Instruction per guest
 * instruction, the guest's physical registers, the real CFG from its branches), drops the guest's
 * waits and runs ACO's own back end for the host gfx level: insert_waitcnt, insert_NOPs,
 * insert_delay_alu, form_hard_clauses, emit_program. Prints the result with aco_print_program and
 * writes the code.
 *
 * Built inside the pinned Mesa tree (src/amd/compiler/native/), linked with libaco + libamd_common.
 */
#include "aco_builder.h"
#include "aco_ir.h"
#include "ac_gpu_info.h"

#include <cstdio>
#include <cstring>
#include <array>
#include <fstream>
#include <map>
#include <memory>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace aco;

namespace aco {
void insert_waitcnt(Program* program);
void insert_NOPs(Program* program);
void insert_delay_alu(Program* program);
void form_hard_clauses(Program* program);
unsigned emit_program(Program* program, std::vector<uint32_t>& code,
                      std::vector<struct aco_symbol>* symbols, bool append_endpgm);
} // namespace aco

enum class LiftStage { Compute, Pixel, Primitive };

struct LiftIn {
   LiftStage stage = LiftStage::Compute;
   std::string target;
   std::string listing;
   bool keep_waits = false;
   bool delay_alu = true;
   bool compute_abi = false;
   bool print_ir = false;
   uint32_t compute_rsrc2 = 0;
   unsigned wave_size = 64;
   unsigned ngg_user_sgprs = UINT_MAX;
};

struct LiftOut {
   std::vector<uint32_t> code;
   unsigned vgprs = 0;
   unsigned sgprs = 0;
   unsigned attr_ring_user_sgpr = UINT_MAX;
   unsigned host_user_sgprs = 0;
   unsigned param_exports = 0;
   std::string ir;
};

enum BarrierWait : unsigned {
   barrier_vm = 1 << 0,
   barrier_exp = 1 << 1,
   barrier_lgkm = 1 << 2,
   barrier_vs = 1 << 3,
   barrier_all = barrier_vm | barrier_exp | barrier_lgkm | barrier_vs,
};

[[noreturn]] static void
die(const std::string& m)
{
   throw std::runtime_error(m);
}

struct Line {
   std::vector<std::string> labels;
   std::string mn;
   std::vector<std::string> ops;
   std::vector<std::string> mods;
   unsigned barrier_waits = barrier_all;
};

struct GraphicsRegisters {
   // GFX11+ allocates s0..s105 normally; s106/s107 are VCC.
   std::array<bool, 106> used_s{};
   unsigned highest_v = 0;
};

static GraphicsRegisters
graphics_registers(const std::vector<Line>& code, unsigned reserved_s)
{
   GraphicsRegisters regs;
   std::fill(regs.used_s.begin(), regs.used_s.begin() + std::min<unsigned>(reserved_s, regs.used_s.size()), true);
   std::regex registers(R"(\b([sv])(?:\[([0-9]+):([0-9]+)\]|([0-9]+)\b))");
   for (const Line& line : code) {
      if (line.mn.rfind("s_movrel", 0) == 0 || line.mn.rfind("v_movrel", 0) == 0 ||
          line.mn.rfind("s_set_gpr_idx", 0) == 0)
         die("graphics lowering requires provably unused registers");
      for (const auto& token : line.ops) {
         for (std::sregex_iterator it(token.begin(), token.end(), registers), end; it != end; ++it) {
            const auto& m = *it;
            unsigned lo = std::stoul(m[2].matched ? m[2].str() : m[4].str());
            unsigned hi = m[3].matched ? std::stoul(m[3].str()) : lo;
            if (m[1].str()[0] == 'v') regs.highest_v = std::max(regs.highest_v, hi + 1);
            else for (unsigned r = lo; r <= hi && r < regs.used_s.size(); ++r) regs.used_s[r] = true;
         }
      }
   }
   return regs;
}

static unsigned
guest_barrier_wait(const Line& line)
{
   if (!line.labels.empty())
      return barrier_all;
   if (line.mn == "s_waitcnt_vscnt" && line.ops.size() == 2 &&
       line.ops[0] == "null" && (line.ops[1] == "0" || line.ops[1] == "0x0"))
      return barrier_vs;
   if (line.mn != "s_waitcnt")
      return barrier_all;
   unsigned counters = 0;
   std::vector<std::string> tokens = line.ops;
   tokens.insert(tokens.end(), line.mods.begin(), line.mods.end());
   for (const std::string& token : tokens) {
      if (token == "vmcnt(0)")
         counters |= barrier_vm;
      else if (token == "expcnt(0)")
         counters |= barrier_exp;
      else if (token == "lgkmcnt(0)")
         counters |= barrier_lgkm;
      else
         return barrier_all;
   }
   return counters ? counters : barrier_all;
}

static std::string
trim(const std::string& s)
{
   size_t a = s.find_first_not_of(" \t"), b = s.find_last_not_of(" \t\r\n");
   return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}

static std::vector<Line>
read_listing(const std::string& listing)
{
   std::istringstream f(listing);
   std::vector<Line> out;
   std::vector<std::string> pending_label;
   std::string s;
   while (std::getline(f, s)) {
      size_t c = s.find("//");
      if (c != std::string::npos)
         s = s.substr(0, c);
      c = s.find(';');
      if (c != std::string::npos)
         s = s.substr(0, c);
      s = trim(s);
      if (s.empty())
         continue;
      if (s.back() == ':') {
         pending_label.push_back(s.substr(0, s.size() - 1));
         continue;
      }
      Line l;
      l.labels = pending_label;
      pending_label.clear();
      size_t sp = s.find_first_of(" \t");
      l.mn = s.substr(0, sp);
      std::string rest = sp == std::string::npos ? "" : trim(s.substr(sp));
      /* comma-separated operands; space-separated modifiers after the last one */
      std::vector<std::string> parts;
      std::string cur;
      int depth = 0;
      for (char ch : rest) {
         if (ch == '[' || ch == '(')
            depth++;
         if (ch == ']' || ch == ')')
            depth--;
         if (ch == ',' && depth == 0) {
            parts.push_back(trim(cur));
            cur.clear();
         } else {
            cur += ch;
         }
      }
      if (!trim(cur).empty())
         parts.push_back(trim(cur));
      if (!parts.empty()) {
         std::istringstream ss(parts.back());
         std::string tok, first;
         ss >> first;
         parts.back() = first;
         while (ss >> tok)
            l.mods.push_back(tok);
         /* "s_endpgm" style mnemonics with modifiers only, e.g. "s_waitcnt vmcnt(0) lgkmcnt(0)" */
      }
      l.ops = parts;
      out.push_back(l);
   }
   return out;
}

/* llvm (RDNA) mnemonic -> ACO opcode */
using OpcodeMap = std::map<std::string, aco_opcode>;

static const OpcodeMap&
opcode_names()
{
   static const OpcodeMap names = [] {
      OpcodeMap result;
      for (int i = 0; i < (int)aco_opcode::num_opcodes; i++) {
         if (instr_info.name[i])
            result.emplace(instr_info.name[i], (aco_opcode)i);
      }
      return result;
   }();
   return names;
}

static aco_opcode
lookup(const OpcodeMap& opcode_by_name, std::string mn, bool* vop3, bool* e32)
{
   *vop3 = false;
   *e32 = false;
   auto ends = [&](const char* suf) {
      size_t n = strlen(suf);
      return mn.size() > n && mn.compare(mn.size() - n, n, suf) == 0;
   };
   if (ends("_e64")) {
      *vop3 = true;
      mn.resize(mn.size() - 4);
   } else if (ends("_e32")) {
      *e32 = true;
      mn.resize(mn.size() - 4);
   }
   static const std::map<std::string, std::string> alias = {
      {"v_add_nc_u32", "v_add_u32"},         {"v_sub_nc_u32", "v_sub_u32"},
      {"v_add_nc_u16", "v_add_u16"},         {"v_sub_nc_u16", "v_sub_u16"},
      {"v_subrev_nc_u32", "v_subrev_u32"},   {"v_add_co_ci_u32", "v_addc_co_u32"},
      {"v_sub_co_ci_u32", "v_subb_co_u32"},  {"v_subrev_co_ci_u32", "v_subbrev_co_u32"},
      {"s_andn1_saveexec_b64", "s_andn1_saveexec_b64"},
      {"s_and_not1_saveexec_b64", "s_andn2_saveexec_b64"},
      {"s_and_not0_saveexec_b64", "s_andn1_saveexec_b64"},
      {"s_and_not1_b64", "s_andn2_b64"},     {"s_and_not1_b32", "s_andn2_b32"},
      {"s_load_b32", "s_load_dword"},        {"s_load_b64", "s_load_dwordx2"},
      {"s_load_b128", "s_load_dwordx4"},     {"s_load_b256", "s_load_dwordx8"},
   };
   /* integer compares: llvm "ne" is ACO's "lg" */
   for (const char* t : {"_ne_i", "_ne_u"}) {
      size_t p = mn.find(t);
      if (mn.rfind("v_cmp", 0) == 0 && p != std::string::npos)
         mn.replace(p, 3, "_lg");
   }
   auto a = alias.find(mn);
   if (a != alias.end())
      mn = a->second;
   /* ACO keeps the VOP3-only forms of old VOP2 opcodes (v_mbcnt_*, v_bcnt_*, v_bfm_b32, ...) as
    * separate "_e64" opcodes; llvm prints those without a suffix */
   // Packed RTZ conversion uses the promoted VOP2 encoding on GFX10+;
   // Mesa retains the separate _e64 opcode only for older targets.
   if (!*e32 && mn != "v_cvt_pkrtz_f16_f32" && opcode_by_name.count(mn + "_e64")) {
      *vop3 = true;
      mn += "_e64";
   }
   auto it = opcode_by_name.find(mn);
   if (it == opcode_by_name.end())
      die("unknown opcode " + mn);
   return it->second;
}

static bool
parse_int(const std::string& t, int64_t* v)
{
   if (t.empty())
      return false;
   char* end;
   long long x = strtoll(t.c_str(), &end, 0);
   if (*end)
      return false;
   *v = x;
   return true;
}

static bool
parse_float_bits(const std::string& t, uint32_t* bits)
{
   static const std::map<std::string, uint32_t> fl = {
      {"0.5", 0x3f000000},  {"-0.5", 0xbf000000}, {"1.0", 0x3f800000},  {"-1.0", 0xbf800000},
      {"2.0", 0x40000000},  {"-2.0", 0xc0000000}, {"4.0", 0x40800000},  {"-4.0", 0xc0800000},
      {"0.15915494", 0x3e22f983},
   };
   auto it = fl.find(t);
   if (it == fl.end())
      return false;
   *bits = it->second;
   return true;
}

struct RegTok {
   PhysReg reg;
   unsigned dwords;
   bool vgpr;
};

static bool
parse_reg(std::string t, RegTok* r)
{
   if (t == "vcc" || t == "vcc_lo") {
      *r = {vcc, t == "vcc" ? 2u : 1u, false};
      return true;
   }
   if (t == "vcc_hi") {
      *r = {vcc_hi, 1, false};
      return true;
   }
   if (t == "exec" || t == "exec_lo") {
      *r = {exec, t == "exec" ? 2u : 1u, false};
      return true;
   }
   if (t == "exec_hi") {
      *r = {exec_hi, 1, false};
      return true;
   }
   if (t == "m0") {
      *r = {m0, 1, false};
      return true;
   }
   if (t == "scc" || t == "src_scc") {
      *r = {scc, 1, false};
      return true;
   }
   if (t.rfind("ttmp", 0) == 0) {
      int64_t index;
      if (parse_int(t.substr(4), &index) && index >= 0 && index <= 15) {
         /* GFX9+ trap temporaries start at scalar encoding 108. */
         *r = {PhysReg{108u + (unsigned)index}, 1, false};
         return true;
      }
   }
   if (t == "null") {
      *r = {sgpr_null, 1, false};
      return true;
   }
   if (t.size() < 2 || (t[0] != 's' && t[0] != 'v'))
      return false;
   bool v = t[0] == 'v';
   unsigned lo, hi;
   if (sscanf(t.c_str() + 1, "[%u:%u]", &lo, &hi) == 2) {
   } else if (t[1] >= '0' && t[1] <= '9' && sscanf(t.c_str() + 1, "%u", &lo) == 1) {
      hi = lo;
      if (std::to_string(lo) != t.substr(1))
         return false;
   } else {
      return false;
   }
   if (lo > hi || hi >= (v ? 256u : 128u) || hi - lo + 1 > 16)
      return false;
   *r = {PhysReg{(v ? 256u : 0u) + lo}, hi - lo + 1, v};
   return true;
}

static RegClass
rc_of(const RegTok& r)
{
   return RegClass(r.vgpr ? RegType::vgpr : RegType::sgpr, r.dwords);
}

struct Mods {
   bool neg = false, abs = false;
};

static std::string
strip_mods(std::string t, Mods* m)
{
   /* llvm's function forms for modifiers on constants: neg(0), abs(...) */
   if (t.rfind("neg(", 0) == 0 && t.back() == ')') {
      m->neg = true;
      t = t.substr(4, t.size() - 5);
   }
   if (t.rfind("abs(", 0) == 0 && t.back() == ')') {
      m->abs = true;
      t = t.substr(4, t.size() - 5);
   }
   if (!t.empty() && t[0] == '-' && t.size() > 1 && (t[1] == '|' || t[1] == 'v' || t[1] == 's')) {
      m->neg = true;
      t = t.substr(1);
   }
   if (t.size() > 2 && t.front() == '|' && t.back() == '|') {
      m->abs = true;
      t = t.substr(1, t.size() - 2);
   }
   return t;
}

/* An operand of `bytes` size (4 or 8) from a token: register or constant. */
static Operand
operand(const std::string& t, unsigned bytes, Mods* m)
{
   std::string s = strip_mods(t, m);
   RegTok r;
   if (parse_reg(s, &r))
      return Operand(r.reg, rc_of(r));
   int64_t v;
   uint32_t bits;
   /* LLVM spells a forced literal lit(...), even if the value also has an
    * inline encoding. Keep the operand's literal encoding through the lift. */
   if (bytes == 4 && s.size() > 5 && s.rfind("lit(", 0) == 0 && s.back() == ')' &&
       parse_int(s.substr(4, s.size() - 5), &v) && v >= 0 && v <= UINT32_MAX)
      return Operand::literal32((uint32_t)v);
   /* Every supported target is GFX10.3 or newer, so the common inline
    * constants include 1/(2*pi). Preserve the exact value without a literal
    * dword that LLVM would canonicalize away on reassembly. */
   if (parse_float_bits(s, &bits))
      return Operand::get_const(GFX10_3, bits, bytes == 8 ? 8 : 4);
   if (parse_int(s, &v))
      return Operand::get_const(GFX10_3, bytes == 8 ? (uint64_t)v : (uint32_t)v, bytes == 8 ? 8 : 4);
   die("bad operand " + t);
   return Operand();
}

static Definition
definition(const std::string& t)
{
   RegTok r;
   if (!parse_reg(t, &r))
      die("bad definition " + t);
   return Definition(r.reg, rc_of(r));
}

/* LLVM prints an NSA address as [v0, v7, ...], possibly with a contiguous
 * register range in the final position. ACO models each independently encoded
 * address register as its own operand, with a contiguous tail if necessary. */
static std::vector<Operand>
image_addresses(const std::string& token, const Program* program, bool sampled,
                Builder& bld, unsigned temporary_base)
{
   std::vector<std::string> names;
   if (!token.empty() && token.front() == '[' && token.back() == ']') {
      std::stringstream list(token.substr(1, token.size() - 2));
      std::string name;
      while (std::getline(list, name, ','))
         names.push_back(trim(name));
   } else {
      names.push_back(token);
   }
   unsigned max_addresses = program->dev.max_nsa_vgprs;
   if (program->gfx_level >= GFX11)
      max_addresses += 1 + (program->gfx_level >= GFX12 && !sampled);
   if (names.empty())
      die("empty image address list");
   std::vector<Operand> operands;
   for (unsigned i = 0; i < names.size(); i++) {
      RegTok r;
      if (!parse_reg(names[i], &r) || !r.vgpr || !r.dwords || r.reg.reg() + r.dwords > 512 ||
          (i + 1 < names.size() && r.dwords != 1))
         die("unsupported image address register: " + names[i]);
      operands.emplace_back(r.reg, rc_of(r));
   }
   if (names.size() > max_addresses) {
      // A contiguous VADDR vector is encodable without NSA. Copy the
      // scattered guest registers in order above all named registers.
      unsigned width = 0;
      for (const Operand& src : operands) width += src.size();
      if (temporary_base == UINT_MAX || width > 16 || temporary_base + width > 256)
         die("image address list exceeds target NSA encoding: " + token);
      unsigned next = temporary_base;
      for (const Operand& src : operands) {
         for (unsigned i = 0; i < src.size(); ++i)
            bld.vop1(aco_opcode::v_mov_b32, Definition(PhysReg{256 + next++}, v1),
                     Operand(PhysReg{src.physReg().reg() + i}, v1));
      }
      operands = {Operand(PhysReg{256 + temporary_base}, RegClass(RegType::vgpr, width))};
   }
   return operands;
}

/* BVH NSA encodes five logical groups on GFX11+ rather than one address
 * byte per VGPR. Flatten the guest address list, preserve groups already
 * contiguous, and copy only scattered groups above the guest's named VGPRs. */
static std::vector<Operand>
bvh_addresses(const Line& line, Program* program, Builder& bld, unsigned temporary_base,
              bool indexed_vgprs)
{
   const bool wide = line.mn == "image_bvh64_intersect_ray";
   if (!wide && line.mn != "image_bvh_intersect_ray")
      die("unsupported BVH opcode " + line.mn);
   if (std::find(line.mods.begin(), line.mods.end(), "a16") != line.mods.end())
      die("packed A16 BVH address grouping is not proved");
   const std::string& token = line.ops[1];
   if (token.empty())
      die("missing BVH address list");
   std::vector<std::string> names;
   if (token.front() == '[' && token.back() == ']') {
      std::stringstream list(token.substr(1, token.size() - 2));
      std::string name;
      while (std::getline(list, name, ','))
         names.push_back(trim(name));
   } else {
      names.push_back(token);
   }
   std::vector<unsigned> registers;
   for (const auto& name : names) {
      RegTok r;
      if (!parse_reg(name, &r) || !r.vgpr)
         die("invalid BVH address register " + name);
      for (unsigned i = 0; i < r.dwords; i++)
         registers.push_back(r.reg.reg() + i);
   }
   const unsigned node_width = wide ? 2 : 1;
   if (registers.size() != node_width + 10)
      die("incorrect BVH address size " + token);
   std::vector<Operand> addresses;
   if (program->gfx_level < GFX11) {
      for (unsigned reg : registers)
         addresses.emplace_back(PhysReg{reg}, v1);
      return addresses;
   }
   unsigned offset = 0, next_temp = temporary_base;
   for (unsigned width : {node_width, 1u, 3u, 3u, 3u}) {
      unsigned first = registers[offset];
      bool contiguous = true;
      for (unsigned i = 1; i < width; i++)
         contiguous &= registers[offset + i] == first + i;
      if (!contiguous) {
         if (indexed_vgprs || next_temp + width > 256)
            die("BVH scattered address needs proved free VGPRs");
         first = 256 + next_temp;
         for (unsigned i = 0; i < width; i++) {
            bld.vop1(aco_opcode::v_mov_b32, Definition(PhysReg{first + i}, v1),
                     Operand(PhysReg{registers[offset + i]}, v1));
         }
         next_temp += width;
      }
      addresses.emplace_back(PhysReg{first}, RegClass(RegType::vgpr, width));
      offset += width;
   }
   return addresses;
}

static unsigned
type_bytes(const aco_type& t, unsigned wave)
{
   if (t.base_type == aco_base_type_lanemask)
      return wave / 8;
   return std::max(4u, t.bytes());
}

/* Translate the guest GFX10 cache policy, not the raw flags. See
 * ac_get_hw_cache_flags in Mesa ac_shader_util.c for the scope/hint meanings.
 * GFX10 SA scope has no exact host encoding; widen it to SE on GFX12 and
 * device on GFX11. Bypass combinations requiring different coherence or
 * ordering are outside this conversion. Atomic GLC is the return control. */
static ac_hw_cache_flags
native_cache(amd_gfx_level gfx, ac_access_type access, unsigned guest)
{
   ac_hw_cache_flags result{};
   if (gfx < GFX11) {
      result.value = guest;
      return result;
   }
   bool glc = guest & ac_glc, dlc = guest & ac_dlc, slc = guest & ac_slc;
   bool load = access == ac_access_type_load;
   bool atomic = access == ac_access_type_atomic;
   if (dlc && (!load || !glc))
      die("guest cache bypass combination has no admitted host policy");
   if (gfx < GFX12) {
      if (glc && (load || atomic))
         result.value |= ac_glc;
      if (slc)
         result.value |= ac_slc;
      return result;
   }
   if (atomic) {
      result.gfx12.scope = gfx12_scope_device;
      result.gfx12.temporal_hint = (glc ? gfx12_atomic_return : 0) |
                                  (slc ? gfx12_atomic_non_temporal : 0);
   } else {
      result.gfx12.scope = glc ? (load && !dlc ? gfx12_scope_se : gfx12_scope_device) : gfx12_scope_cu;
      if (slc && load)
         result.gfx12.temporal_hint = gfx12_load_near_non_temporal_far_regular_temporal;
      else if (slc)
         result.gfx12.temporal_hint = gfx12_store_near_non_temporal_far_regular_temporal;
   }
   return result;
}


/* ACO stores legacy DFMT/NFMT and maps them to the target's combined FORMAT
 * with Mesa ac_get_tbuffer_format. Admit only pairs that helper implements on
 * all initial targets; other packed forms need a direct format representation. */
static std::pair<unsigned, unsigned>
typed_buffer_format(const std::string& token)
{
   const std::string prefix = "format:[BUF_FMT_";
   if (token.rfind(prefix, 0) != 0 || token.back() != ']')
      die("invalid MTBUF format " + token);
   std::string name = token.substr(prefix.size(), token.size() - prefix.size() - 1);
   size_t split = name.rfind('_');
   static const std::map<std::string, unsigned> data_formats = {
      {"8", 1}, {"16", 2}, {"8_8", 3}, {"32", 4}, {"16_16", 5}, {"10_11_11", 6},
      {"2_10_10_10", 9}, {"8_8_8_8", 10}, {"32_32", 11}, {"16_16_16_16", 12},
      {"32_32_32", 13}, {"32_32_32_32", 14},
   };
   static const std::map<std::string, unsigned> numeric_formats = {
      {"UNORM", 0}, {"SNORM", 1}, {"USCALED", 2}, {"SSCALED", 3},
      {"UINT", 4}, {"SINT", 5}, {"FLOAT", 7},
   };
   auto data = data_formats.find(name.substr(0, split));
   auto numeric = numeric_formats.find(split == std::string::npos ? "" : name.substr(split + 1));
   if (data == data_formats.end() || numeric == numeric_formats.end())
      die("unsupported MTBUF format " + token);
   unsigned d = data->second, n = numeric->second;
   bool valid = ((d == 1 || d == 3 || d == 9 || d == 10) && n <= 5) ||
                ((d == 2 || d == 5 || d == 12) && (n <= 5 || n == 7)) ||
                ((d == 4 || d == 11 || d == 13 || d == 14) && (n == 4 || n == 5 || n == 7)) ||
                (d == 6 && n == 7);
   if (!valid)
      die("unsupported MTBUF format " + token);
   return {d, n};
}

static void
aco_lift_impl(const LiftIn& in, LiftOut& result, FILE* debug, std::string& stats)
{
   const std::string& target = in.target;
   const unsigned wave_size = in.wave_size;
   const uint32_t compute_rsrc2 = in.compute_rsrc2;
   if (wave_size != 32 && wave_size != 64)
      die("unsupported wave size");
   amd_gfx_level gfx;
   radeon_family fam;
   if (target == "gfx103") {
      gfx = GFX10_3, fam = CHIP_NAVI21;
   } else if (target == "gfx11") {
      gfx = GFX11, fam = CHIP_NAVI31;
   } else if (target == "gfx1151") {
      gfx = GFX11_5, fam = CHIP_STRIX_HALO;
   } else if (target == "gfx12" || target == "gfx1201") {
      gfx = GFX12, fam = CHIP_GFX1201;
   } else {
      die("unknown target " + target);
   }

   const OpcodeMap& opcode_by_name = opcode_names();
   const int16_t* target_opcodes = gfx >= GFX12 ? &instr_info.opcode_gfx12[0] :
                                  gfx >= GFX11 ? &instr_info.opcode_gfx11[0] : &instr_info.opcode_gfx10[0];
   radeon_info rad_info = {};
   rad_info.gfx_level = gfx;
   rad_info.family = fam;
   ac_fill_compiler_info(&rad_info, NULL, false);
   aco_compiler_options options = {};
   options.compiler_info = &rad_info.compiler_info;
   options.family = fam;
   options.gfx_level = gfx;
   aco_shader_info info = {};
   info.wave_size = wave_size;
   ac_shader_config config = {};
   std::unique_ptr<Program> program(new Program);
   const Stage stage = in.stage == LiftStage::Pixel ? fragment_fs :
                       in.stage == LiftStage::Primitive ? vertex_ngg : compute_cs;
   if (in.compute_abi && in.stage != LiftStage::Compute)
      die("compute entry ABI cannot be used for a graphics shader");
   if (in.stage != LiftStage::Compute && gfx < GFX11)
      die("graphics lift requires gfx11 or newer");
   init_program(program.get(), stage, &info, &options, &config);
   program->workgroup_size = UINT_MAX;
   calc_min_waves(program.get());
   program->debug.func = nullptr;
   program->debug.private_data = nullptr;
   program->debug.output = debug;

   std::vector<Line> lines = read_listing(in.listing);
   /* drop guest waits (recomputed for the host) */
   std::vector<Line> code;
   unsigned dropped = 0;
   unsigned preceding_waits = 0;
   for (Line& l : lines) {
      bool wait = l.mn.rfind("s_waitcnt", 0) == 0 || l.mn.rfind("s_wait_", 0) == 0;
      if (wait && !in.keep_waits) {
         dropped++;
         preceding_waits |= guest_barrier_wait(l);
         if (!l.labels.empty()) {
            /* move the label to the next instruction */
            Line nop = l;
            nop.mn = "";
            code.push_back(nop);
         }
         continue;
      }
      if (l.mn == "s_barrier" && preceding_waits && l.labels.empty())
         l.barrier_waits = preceding_waits;
      preceding_waits = 0;
      code.push_back(l);
   }
   /* fold label-only placeholders onto their successors */
   for (size_t i = 0; i + 1 < code.size(); i++) {
      if (code[i].mn.empty()) {
         code[i + 1].labels.insert(code[i + 1].labels.end(), code[i].labels.begin(), code[i].labels.end());
         code.erase(code.begin() + i);
         i--;
      }
   }

   if (code.empty() || std::none_of(code.begin(), code.end(), [](const Line& line) { return line.mn == "s_endpgm"; }))
      die("listing lacks a program end");

   // Preserve an explicit compute table header while constructing the guest
   // entry prologue. The table setup is inserted first, so shifted ordinary
   // system inputs are restored before that prologue uses guest numbering.
   Line compute_image_header;
   const bool compute_image_table = !code.empty() && code.front().mn == "native_cs_image_table";
   if (compute_image_table) {
      compute_image_header = std::move(code.front());
      code.erase(code.begin());
      if (!in.compute_abi || in.stage != LiftStage::Compute)
         die("compute host image table requires guest compute entry ABI");
   }

   /* Guest compute entry ABI. Workgroup IDs are ordinary SGPRs until gfx12,
    * where X comes from TTMP9 and Y/Z are packed in TTMP7. gfx11+ supplies
    * local IDs packed in v0. Keep the original entry label on the guest code
    * so a branch back to guest PC 0 does not rerun the entry moves. */
   if (in.compute_abi) {
      if (compute_rsrc2 & 1)
         die("compute entry ABI with scratch is not implemented");
      std::vector<Line> prologue;
      auto emit = [&](const char* mn, std::vector<std::string> ops) {
         prologue.push_back(Line{{}, mn, std::move(ops), {}});
      };
      unsigned user = (compute_rsrc2 >> 1) & 31;
      unsigned ids = (compute_rsrc2 >> 7) & 7;
      bool tg_size = compute_rsrc2 & (1 << 10);
      unsigned tg_reg = user + __builtin_popcount(ids);
      auto sgpr = [](unsigned s) { return "s" + std::to_string(s); };
      if (gfx >= GFX12) {
         unsigned dst = user;
         std::string saved_scc;
         std::string first_wave;
         if (tg_size) {
            // RDNA4 ISA Table 12: TG_SIZE is after user data, before the
            // guest's restored workgroup IDs. It lacks the first-wave flag.
            if (tg_reg >= 106)
               die("gfx12 TG_SIZE needs valid SGPR metadata");
            std::array<bool, 106> used{};
            std::fill(used.begin(), used.begin() + tg_reg + 1, true);
            for (const Line& line : code) {
               if (line.mn.rfind("s_movrel", 0) == 0 || line.mn.rfind("s_set_gpr_idx", 0) == 0)
                  die("gfx12 TG_SIZE synthesis needs a proved unused SGPR");
               for (const auto& token : line.ops) {
                  RegTok r;
                  Mods m;
                  if (!parse_reg(strip_mods(token, &m), &r) || r.vgpr || r.reg.reg() >= used.size())
                     continue;
                  for (unsigned k = r.reg.reg(); k < std::min<unsigned>(used.size(), r.reg.reg() + r.dwords); k++)
                     used[k] = true;
               }
            }
            auto spare = std::find(used.begin(), used.end(), false);
            if (spare == used.end())
               die("gfx12 TG_SIZE synthesis needs an unused SGPR for SCC");
            saved_scc = sgpr(spare - used.begin());
            *spare = true;
            spare = std::find(used.begin(), used.end(), false);
            if (spare == used.end())
               die("gfx12 TG_SIZE synthesis needs an unused SGPR for first wave");
            first_wave = sgpr(spare - used.begin());
            emit("s_cselect_b32", {saved_scc, "1", "0"});
            if (tg_reg != user)
               emit("s_mov_b32", {sgpr(tg_reg), sgpr(user)});
         }
         if (ids & 1)
            emit("s_mov_b32", {sgpr(dst++), "ttmp9"});
         // Extract the 16-bit IDs without changing the entry SCC, which may
         // still be read by guest instructions before its first definition.
         if (ids & 2)
            emit("s_pack_ll_b32_b16", {sgpr(dst++), "ttmp7", "0"});
         if (ids & 4)
            emit("s_pack_hh_b32_b16", {sgpr(dst++), "ttmp7", "0"});
         if (tg_size) {
            const std::string tg = sgpr(dst);
            emit("s_bfe_u32", {first_wave, "ttmp8", "0x50019"});
            emit("s_cselect_b32", {first_wave, "0", "0x80000000"});
            emit("s_or_b32", {tg, tg, first_wave});
            emit("s_cmp_lg_u32", {saved_scc, "0"});
         }
      } else if (tg_size && gfx >= GFX10_3) {
         // RDNA2/3 add an independent wave ID at bits [24:20], reserved on
         // the guest RDNA1. S_BITSET0 does not touch SCC and needs no scratch.
         for (unsigned bit = 20; bit <= 24; bit++)
            emit("s_bitset0_b32", {sgpr(tg_reg), std::to_string(bit)});
      }
      if (gfx >= GFX11) {
         unsigned local = (compute_rsrc2 >> 11) & 3;
         if (local > 2)
            die("invalid TIDIG_COMP_CNT");
         if (local >= 2)
            emit("v_bfe_u32", {"v2", "v0", "20", "10"});
         if (local >= 1)
            emit("v_bfe_u32", {"v1", "v0", "10", "10"});
         emit("v_and_b32", {"v0", "0x3ff", "v0"});
      }
      code.insert(code.begin(), prologue.begin(), prologue.end());
   }

   if (compute_image_table)
      code.insert(code.begin(), std::move(compute_image_header));

   // An explicit host image table supplies native T#s at draw/dispatch
   // time. Its appended user pointer shifts ordinary system inputs. Save
   // the pointer and restore their guest numbering
   // before executing the original shader. Decorated MIMG instructions load
   // the selected descriptor into a never-used scalar register group.
   if (!code.empty() && (code.front().mn == "native_ps_image_table" || code.front().mn == "native_cs_image_table")) {
      const Line& header = code.front();
      int64_t guest_user, system_count;
      if (gfx < GFX11 || !header.labels.empty() || header.ops.size() != 2 || !header.mods.empty() ||
          !parse_int(header.ops[0], &guest_user) || !parse_int(header.ops[1], &system_count) || guest_user < 0 || guest_user > 30)
         die("invalid host image table ABI");
      if (compute_image_table) {
         unsigned expected_system = !!(compute_rsrc2 & (1 << 10));
         if (gfx < GFX12)
            expected_system += __builtin_popcount((compute_rsrc2 >> 7) & 7);
         if (guest_user != ((compute_rsrc2 >> 1) & 31) || system_count != expected_system)
            die("compute host image table system inputs disagree with guest RSRC2");
      } else if (in.stage != LiftStage::Pixel || system_count < 1 || system_count > 8) {
         die("invalid pixel host image table ABI");
      }
      unsigned slot = ((unsigned)guest_user + 1) & ~1u;
      unsigned host_user = slot + 2;
      if (host_user > (compute_image_table ? 16u : 32u)) die("host image table exceeds user SGPR allocation");
      auto regs = graphics_registers(code, std::max(32u, host_user + (unsigned)system_count));
      auto unused = [&](unsigned count, unsigned align) {
         for (unsigned s = 32; s + count <= regs.used_s.size(); s += align) {
            if (std::none_of(regs.used_s.begin()+s, regs.used_s.begin()+s+count, [](bool used){return used;})) {
               std::fill(regs.used_s.begin()+s, regs.used_s.begin()+s+count, true);
               return s;
            }
         }
         return (unsigned)regs.used_s.size();
      };
      // From the top: a persistent pair there leaves the low globally unused registers to
      // the per-MIMG descriptor octets (a pointer at the first unused pair can take the
      // only octet dead at some MIMG).
      // (Down to the entry inputs, not s32: registers below 32 the code never names are as
      // free as any; the pair is marked used, so the octets search still sees it.)
      unsigned entry_end = compute_image_table ? (host_user + (unsigned)system_count + 1) & ~1u : 32u;
      auto unused_top = [&](unsigned count, unsigned align) {
         for (unsigned s = ((unsigned)regs.used_s.size() - count) / align * align; s >= entry_end && s + count <= regs.used_s.size(); s -= align) {
            if (std::none_of(regs.used_s.begin()+s, regs.used_s.begin()+s+count, [](bool used){return used;})) {
               std::fill(regs.used_s.begin()+s, regs.used_s.begin()+s+count, true);
               return s;
            }
         }
         return (unsigned)regs.used_s.size();
      };
      unsigned limit = regs.used_s.size();
      auto scratch_mod = [](auto& mods) {
         return std::find_if(mods.begin(), mods.end(), [](const std::string& m) { return m.rfind("host_image_scratch:",0)==0; });
      };
      auto scratch_mask = [](const std::string& mod) {
         int64_t octets;
         if (!parse_int(mod.substr(19), &octets) || octets < 0 || octets > UINT32_MAX)
            die("invalid host image scratch mask");
         return (uint32_t)octets;
      };
      auto dead_octet = [limit](uint32_t octets, unsigned ptr, unsigned save) {
         for (unsigned s = 32; s + 8 <= limit; s += 4) {
            if (!(octets & (1u << (s / 4)))) continue;
            if (s < ptr + 2 && ptr < s + 8) continue;
            if (s < save + 2 && save < s + 8) continue;
            return s;
         }
         return limit;
      };
      int lane_pointer = -1;
      bool has_interp = std::any_of(code.begin(), code.end(), [](const Line& l) { return l.mn.rfind("v_interp_",0)==0; });
      unsigned descriptor = unused(8, 4);
      unsigned pointer = descriptor == limit ? limit : unused(2, 2);
      unsigned interp_save = has_interp && pointer != limit ? unused(2, 2) : limit;
      if (pointer == limit || (has_interp && interp_save == limit)) {
         // A persistent pointer must still be globally unused. Only the
         // descriptor may borrow registers dead at an individual MIMG.
         // (Compute: only the entry inputs are reserved below s32.)
         regs = graphics_registers(code, compute_image_table ? host_user + (unsigned)system_count : std::max(32u, host_user + (unsigned)system_count));
         descriptor = limit;
         pointer = unused_top(2, 2);
         // Even a globally unused pair can occupy the only dead octet at a
         // particular MIMG. In that case use the same lane path as when no
         // pair is free. Never invent scratch registers for an empty mask.
         if (compute_image_table && !has_interp && pointer != limit && regs.highest_v <= 255) {
            for (const Line& line : code) {
               if (line.mn.rfind("image_", 0) != 0) continue;
               auto mod = scratch_mod(line.mods);
               if (mod == line.mods.end()) continue;
               uint32_t mask = scratch_mask(*mod);
               if (dead_octet(mask, pointer, limit) == limit && dead_octet(mask, limit, limit) != limit) {
                  pointer = limit;
                  break;
               }
            }
         }
         if (pointer == limit && compute_image_table && !has_interp && regs.highest_v <= 255)
            lane_pointer = regs.highest_v;
         else if (pointer == limit) die("host image table requires unused scalar pointer registers");
         if (has_interp) {
            interp_save = unused_top(2, 2);
            if (interp_save == limit) die("host image table requires unused interpolation save registers");
         }
      }
      auto sgpr = [](unsigned s) { return "s" + std::to_string(s); };
      auto range = [](unsigned s, unsigned count) { return "s[" + std::to_string(s) + ":" + std::to_string(s+count-1) + "]"; };
      std::string table = lane_pointer >= 0 ? std::string() : range(pointer, 2);
      std::string lane_v = "v" + std::to_string(lane_pointer);
      std::vector<Line> lowered;
      if (lane_pointer >= 0) {
         lowered.push_back(Line{{}, "v_writelane_b32", {lane_v, sgpr(slot), "0"}, {}});
         lowered.push_back(Line{{}, "v_writelane_b32", {lane_v, sgpr(slot + 1), "1"}, {}});
      } else {
         lowered.push_back(Line{{}, "s_mov_b64", {table, range(slot,2)}, {}});
      }
      for (unsigned i = 0; i < (unsigned)system_count; ++i)
         lowered.push_back(Line{{}, "s_mov_b32", {sgpr((unsigned)guest_user+i), sgpr(host_user+i)}, {}});
      unsigned loads = 0;
      for (size_t i = 1; i < code.size(); ++i) {
         Line line = code[i];
         unsigned borrowed = limit;
         if (line.mn.rfind("image_", 0) == 0) {
            auto mod = std::find_if(line.mods.begin(), line.mods.end(), [](const std::string& m) { return m.rfind("host_image_table:",0)==0; });
            int64_t offset;
            if (line.mn.rfind("image_bvh",0)==0 || line.ops.size()<3 || mod==line.mods.end() ||
                !parse_int(mod->substr(17), &offset) || offset<0 || offset>0xfffff || offset%32)
               die("missing or invalid host image table offset");
            line.mods.erase(mod);
            auto scratch = scratch_mod(line.mods);
            uint32_t octets = 0;
            bool annotated = scratch != line.mods.end();
            if (annotated) {
               octets = scratch_mask(*scratch);
               line.mods.erase(scratch);
            }
            unsigned local = descriptor;
            if (local == limit) {
               local = dead_octet(octets, pointer, interp_save);
               if (local == limit && compute_image_table && gfx == GFX12 && !has_interp &&
                   regs.highest_v <= 255 && annotated) {
                  // The T# itself is replaced by this load. Preserve all eight guest
                  // words through the MIMG, including those live on a loop backedge.
                  // Read/write-lane ignore EXEC and preserve SCC. Lanes 0:1 may
                  // already hold the table pointer. The pointer SGPR pair, if any,
                  // is globally unused and cannot be part of the guest resource.
                  RegTok src;
                  if (!parse_reg(line.ops[2], &src) || src.vgpr || src.dwords != 8 ||
                      src.reg.reg() % 4 || src.reg.reg() + 8 > limit)
                     die("cannot preserve image resource");
                  local = src.reg.reg();
                  for (size_t j = 3; j < line.ops.size(); ++j) {
                     RegTok other;
                     if (!parse_reg(line.ops[j], &other) ||
                         (!other.vgpr && other.reg.reg() < local + 8 && local < other.reg.reg() + other.dwords))
                        die("cannot preserve overlapping image operands");
                  }
                  borrowed = local;
                  for (unsigned j = 0; j < 8; ++j) {
                     lowered.push_back(Line{std::move(line.labels), "v_writelane_b32",
                         {"v" + std::to_string(regs.highest_v), sgpr(local + j), std::to_string(j + 2)}, {}});
                     line.labels.clear();
                  }
               }
               if (local == limit) die("host image table has no dead scalar descriptor octet");
            }
            std::string resource = range(local, 8);
            if (lane_pointer >= 0) {
               // (The octet's first pair takes the pointer; the load then overwrites it.)
               lowered.push_back(Line{std::move(line.labels), "v_readlane_b32", {sgpr(local), lane_v, "0"}, {}});
               line.labels.clear();
               lowered.push_back(Line{{}, "v_readlane_b32", {sgpr(local + 1), lane_v, "1"}, {}});
               lowered.push_back(Line{{}, "s_load_dwordx8", {resource, range(local, 2), std::to_string(offset)}, {}});
            } else {
               lowered.push_back(Line{std::move(line.labels), "s_load_dwordx8", {resource, table, std::to_string(offset)}, {}});
               line.labels.clear();
            }
            line.ops[2] = resource;
            ++loads;
         }
         lowered.push_back(std::move(line));
         if (borrowed != limit) {
            for (unsigned j = 0; j < 8; ++j)
               lowered.push_back(Line{{}, "v_readlane_b32",
                   {sgpr(borrowed + j), "v" + std::to_string(regs.highest_v), std::to_string(j + 2)}, {}});
         }
      }
      if (!loads) die("host image table has no image loads");
      code = std::move(lowered);
   }

   // GFX11+ interpolation loads one vertex parameter per lane. Expand
   // EXEC to whole quads for the load and interpolation, then restore the
   // exact guest mask before writing its destination. The temporary result
   // must not overwrite registers in lanes disabled by the guest instruction.
   if (in.stage == LiftStage::Pixel && gfx >= GFX11 &&
       std::any_of(code.begin(), code.end(), [](const Line& l) { return l.mn.rfind("v_interp_", 0) == 0; })) {
      auto regs = graphics_registers(code, 32);
      auto& used_s = regs.used_s;
      unsigned highest_v = regs.highest_v;
      if (highest_v > 254)
         die("interpolation requires two unused VGPRs");
      unsigned save = used_s.size();
      for (unsigned i = 32; i + 1 < used_s.size(); i += 2) {
         if (!used_s[i] && !used_s[i + 1]) { save = i; used_s[i] = used_s[i + 1] = true; break; }
      }
      auto spare = std::find(used_s.begin() + 32, used_s.end(), false);
      if (save == used_s.size() || spare == used_s.end())
         die("interpolation requires unused SGPRs for EXEC and SCC");
      std::string saved_scc = "s" + std::to_string(spare - used_s.begin());
      std::string saved_exec = wave_size == 32 ? "s" + std::to_string(save) :
         "s[" + std::to_string(save) + ":" + std::to_string(save + 1) + "]";
      std::string exec_name = wave_size == 32 ? "exec_lo" : "exec";
      std::string bits = wave_size == 32 ? "b32" : "b64";
      std::string param = "v" + std::to_string(highest_v);
      std::string result = "v" + std::to_string(highest_v + 1);
      std::vector<Line> lowered;
      for (const Line& line : code) {
         if (line.mn.rfind("v_interp_", 0) != 0) { lowered.push_back(line); continue; }
         bool p1_half = line.mn == "v_interp_p1ll_f16";
         bool p2_half = line.mn == "v_interp_p2_f16";
         bool high = false, clamp = false;
         int dst_half = -1;
         for (const auto& mod : line.mods) {
            if ((p1_half || p2_half) && mod == "high") high = true;
            else if (p2_half && mod == "clamp") clamp = true;
            else if (p2_half && (mod == "dst_half:0" || mod == "dst_half:1")) dst_half = mod.back() - '0';
            else die("unsupported interpolation modifier " + mod);
         }
         if (line.ops.size() != (p2_half ? 4u : 3u) || (p2_half && dst_half < 0))
            die("unsupported interpolation form " + line.mn);
         bool mov = line.mn.rfind("v_interp_mov_f32", 0) == 0;
         bool p1 = line.mn.rfind("v_interp_p1_f32", 0) == 0;
         bool p2 = line.mn.rfind("v_interp_p2_f32", 0) == 0;
         if (!mov && !p1 && !p2 && !p1_half && !p2_half)
            die("unsupported interpolation type " + line.mn);
         auto emit = [&](std::string mn, std::vector<std::string> ops, std::vector<std::string> mods = {}) {
            lowered.push_back(Line{{}, std::move(mn), std::move(ops), std::move(mods)});
         };
         size_t first = lowered.size();
         emit("s_mov_" + bits, {saved_exec, exec_name});
         emit("s_cselect_b32", {saved_scc, "1", "0"});
         emit("s_wqm_" + bits, {exec_name, exec_name});
         emit("lds_param_load", {param, line.ops[2]});
         if (mov) {
            unsigned vertex = line.ops[1] == "p0" ? 0 : line.ops[1] == "p10" ? 1 : line.ops[1] == "p20" ? 2 : 3;
            if (vertex == 3) die("unknown interpolation vertex " + line.ops[1]);
            std::string v = std::to_string(vertex);
            emit("v_mov_b32_dpp", {result, param}, {"quad_perm:["+v+","+v+","+v+","+v+"]", "row_mask:0xf", "bank_mask:0xf"});
         } else if (p1_half || p2_half) {
            std::vector<std::string> mods;
            if (high) mods.push_back(p1_half ? "op_sel:[1,0,1,0]" : "op_sel:[1,0,0,0]");
            if (clamp) mods.push_back("clamp");
            emit(p1_half ? "v_interp_p10_f16_f32_inreg" : "v_interp_p2_f16_f32_inreg",
                 {result, param, line.ops[1], p1_half ? param : line.ops[3]}, std::move(mods));
         } else {
            emit(p1 ? "v_interp_p10_f32_inreg" : "v_interp_p2_f32_inreg",
                 {result, param, line.ops[1], p1 ? param : line.ops[0]});
         }
         emit("s_mov_" + bits, {exec_name, saved_exec});
         if (p2_half) {
            if (dst_half) emit("v_lshlrev_b32_e64", {result, "16", result});
            emit("v_bfi_b32", {line.ops[0], dst_half ? "0xffff0000" : "0xffff", result, line.ops[0]});
         } else {
            emit("v_mov_b32_e32", {line.ops[0], result});
         }
         emit("s_cmp_lg_u32", {saved_scc, "0"});
         lowered[first].labels = line.labels;
      }
      code = std::move(lowered);
   }

   // Parameter exports become indexed attribute-ring stores on GFX11+.
   // The backend owns the swizzled V# and supplies it as additional user data.
   // Preserve the hardware system inputs before guest code reuses s3/s5.
   auto export_target = [](const Line& line) {
      if (line.mn != "exp" || line.ops.empty()) return std::string();
      return line.ops[0].substr(0, line.ops[0].find(' '));
   };
   if (in.stage == LiftStage::Primitive &&
       std::any_of(code.begin(), code.end(), [&](const Line& l) { return export_target(l).rfind("param", 0) == 0; })) {
      if (in.ngg_user_sgprs == UINT_MAX)
         die("NGG parameter exports require explicit attribute-ring user data");
      unsigned user_slot = (in.ngg_user_sgprs + 3) & ~3u;
      if (user_slot + 4 > 32)
         die("NGG attribute ring exceeds the hardware user SGPR count");
      unsigned incoming = 8 + user_slot;
      auto regs = graphics_registers(code, incoming + 4);
      if (regs.highest_v > 251)
         die("NGG attribute stores require five unused VGPRs");
      unsigned descriptor = regs.used_s.size();
      for (unsigned s = 32; s + 3 < regs.used_s.size(); s += 4) {
         if (std::none_of(regs.used_s.begin()+s, regs.used_s.begin()+s+4, [](bool used){return used;})) {
            descriptor = s;
            std::fill(regs.used_s.begin()+s, regs.used_s.begin()+s+4, true);
            break;
         }
      }
      if (descriptor == regs.used_s.size()) die("NGG attribute ring needs four unused SGPRs");
      std::vector<unsigned> temps;
      for (unsigned s = 32; s < regs.used_s.size() && temps.size() < 3; ++s)
         if (!regs.used_s[s]) { temps.push_back(s); regs.used_s[s] = true; }
      if (temps.size() != 3) die("NGG attribute ring needs three temporary SGPRs");
      auto sgpr = [](unsigned s) { return "s" + std::to_string(s); };
      auto pair = [](unsigned s) { return "s[" + std::to_string(s) + ":" + std::to_string(s+1) + "]"; };
      std::string saved_scc = sgpr(temps[0]), offset = sgpr(temps[1]), wave = sgpr(temps[2]);
      std::string index = "v" + std::to_string(regs.highest_v);
      std::string data = "v[" + std::to_string(regs.highest_v+1) + ":" + std::to_string(regs.highest_v+4) + "]";
      std::string resource = "s[" + std::to_string(descriptor) + ":" + std::to_string(descriptor+3) + "]";
      unsigned param_count = 0;
      std::vector<Line> positions;
      std::array<bool, 256> position_regs{};
      std::array<bool, 256> overwritten_position_regs{};
      bool in_export_tail = false;
      const Line* skip_params = nullptr;
      const std::string position_label = "native_attr_position";
      // GFX11 attribute-ring wait bug: finish attribute stores before the
      // position export. Move only a provably straight-line export tail;
      // Copy position sources that the remaining tail overwrites at the
      // original export point. EXEC changes still cannot cross a moved export.
      for (const Line& line : code) {
         std::string target = export_target(line);
         if (target.rfind("pos", 0) == 0) {
            if (line.ops.size()!=4 || !line.labels.empty() || skip_params) die("position export tail has an entry label or bypass");
            in_export_tail = true;
            std::istringstream first(line.ops[0]); std::string name, arg; first >> name >> arg;
            std::array<std::string,4> names={arg,line.ops[1],line.ops[2],line.ops[3]};
            for (const auto& n : names) {
               if (n=="off") continue;
               RegTok reg; if (!parse_reg(n,&reg) || !reg.vgpr || reg.dwords!=1) die("invalid position export source");
               position_regs[reg.reg.reg()-256]=true;
            }
            positions.push_back(line);
            continue;
         }
         if (target.rfind("param",0)==0) {
            int64_t slot;
            if (!in_export_tail || !line.labels.empty() || line.ops.size()!=4 || !line.mods.empty() ||
                !parse_int(target.substr(5), &slot) || slot<0 || slot>31)
               die("attribute export is outside a simple position/parameter tail");
            param_count=std::max(param_count,(unsigned)slot+1);
            continue;
         }
         if (!in_export_tail || line.mn=="s_endpgm") continue;
         // A scalar branch may skip the remaining parameter stores but must
         // still execute the position exports moved below them. Redirect only
         // this branch; earlier whole-tail bypasses retain the terminal label.
         if (!skip_params && line.labels.empty() && line.ops.size() == 1 &&
             (line.mn == "s_cbranch_scc0" || line.mn == "s_cbranch_scc1") &&
             std::find(code.back().labels.begin(), code.back().labels.end(), line.ops[0]) != code.back().labels.end()) {
            skip_params = &line;
            continue;
         }
         if (!line.labels.empty())
            die("attribute export tail contains control flow or EXEC changes");
         // Captured NGG tails also finish read-only scalar/global loads and
         // their waits between position and parameter exports. These cannot
         // change EXEC. Scalar mask operations may define VCC or SCC, whose
         // values are unaffected by moving a position export. Restrict the
         // scalar destinations to ordinary SGPRs and VCC; never accept EXEC,
         // M0, trap registers, or an unrecognized scalar operation.
         if (line.mn == "s_waitcnt" || line.mn == "s_waitcnt_vscnt" || line.mn == "s_nop")
            continue;
         bool scalar_load = line.mn.rfind("s_load_dword", 0) == 0 ||
                            line.mn.rfind("s_buffer_load_dword", 0) == 0;
         bool scalar_mask = line.mn == "s_and_b64";
         bool global_load = line.mn.rfind("global_load_", 0) == 0;
         bool valu = line.mn.rfind("v_", 0) == 0 && line.mn.rfind("v_cmpx", 0) != 0;
         if (!(scalar_load || scalar_mask || global_load || valu) || line.ops.empty())
            die("attribute export tail contains control flow or EXEC changes");
         RegTok def;
         if (!parse_reg(line.ops[0], &def))
            die("attribute export tail has an unproved definition");
         if (!def.vgpr) {
            bool scalar_condition = valu && line.mn.rfind("v_cmp", 0) == 0;
            if (!(scalar_condition || scalar_load || scalar_mask) ||
                def.reg.reg() + def.dwords > vcc.reg() + 2)
               die("attribute export tail has an unproved scalar definition");
            continue;
         }
         if (scalar_load || scalar_mask || def.reg.reg() + def.dwords > 512)
            die("attribute export tail has an unproved vector definition");
         for (unsigned i=def.reg.reg()-256; i<def.reg.reg()-256+def.dwords; ++i)
            if (position_regs[i]) overwritten_position_regs[i] = true;
      }
      if (positions.empty() || !param_count || code.back().mn!="s_endpgm" ||
          std::count_if(code.begin(),code.end(),[](const Line& l){return l.mn=="s_endpgm";})!=1)
         die("unsupported NGG attribute export control flow");
      std::vector<Line> lowered;
      auto emit = [&](std::string mn, std::vector<std::string> ops, std::vector<std::string> mods = {}) {
         lowered.push_back(Line{{}, std::move(mn), std::move(ops), std::move(mods)});
      };
      emit("s_cselect_b32", {saved_scc,"1","0"});
      emit("s_mov_b64", {pair(descriptor), pair(incoming)});
      emit("s_mov_b64", {pair(descriptor+2), pair(incoming+2)});
      emit("s_bfe_u32", {offset,"s5","0xf0000"});
      emit("s_lshl_b32", {offset,offset,"9"});
      emit("s_bfe_u32", {wave,"s3","0x40018"});
      emit("s_lshl_b32", {wave,wave,wave_size==64?"6":"5"});
      emit("s_cmp_lg_u32", {saved_scc,"0"});
      positions.clear();
      unsigned position_temp = regs.highest_v + 5;
      for (const Line& line : code) {
         std::string target=export_target(line);
         if (target.rfind("pos",0)==0) {
            Line saved = line;
            std::istringstream first(line.ops[0]);
            std::string name, arg;
            first >> name >> arg;
            std::array<std::string, 4> operands = {arg, line.ops[1], line.ops[2], line.ops[3]};
            for (auto& operand : operands) {
               if (operand == "off") continue;
               RegTok reg;
               if (!parse_reg(operand, &reg) || !reg.vgpr || reg.dwords != 1)
                  die("invalid position export source");
               if (!overwritten_position_regs[reg.reg.reg() - 256]) continue;
               if (position_temp >= 256) die("position export snapshot needs unused VGPRs");
               std::string copy = "v" + std::to_string(position_temp++);
               emit("v_mov_b32_e32", {copy, operand});
               operand = std::move(copy);
            }
            saved.ops = {name + " " + operands[0], operands[1], operands[2], operands[3]};
            positions.push_back(std::move(saved));
            continue;
         }
         if (target.rfind("param",0)==0) {
            unsigned slot=std::stoul(target.substr(5));
            std::istringstream first(line.ops[0]);std::string name,arg;first>>name>>arg;
            std::array<std::string,4> names={arg,line.ops[1],line.ops[2],line.ops[3]};
            emit("v_mbcnt_lo_u32_b32_e64", {index,"-1",wave});
            if (wave_size==64) emit("v_mbcnt_hi_u32_b32_e64", {index,"-1",index});
            for (unsigned i=0;i<4;++i)
               emit("v_mov_b32_e32", {"v"+std::to_string(regs.highest_v+1+i), names[i]=="off"?"0":names[i]});
            emit("buffer_store_dwordx4", {data,index,resource,offset}, {"idxen","offset:"+std::to_string(slot*16),"glc"});
            continue;
         }
         if (&line == skip_params) {
            lowered.push_back(line);
            lowered.back().ops[0] = position_label;
            continue;
         }
         if (line.mn=="s_endpgm") {
            // Preserve labels on END_PGM itself: earlier branches which
            // skipped the guest export tail must skip the moved tail too.
            emit("s_attr_ring_wait", {});
            if (skip_params) lowered.back().labels.push_back(position_label);
            lowered.insert(lowered.end(),positions.begin(),positions.end());
         }
         lowered.push_back(line);
      }
      code=std::move(lowered);
      result.attr_ring_user_sgpr=user_slot;
      result.host_user_sgprs=user_slot+4;
      result.param_exports=param_count;
   }

   // For BVH repacking, no named register in the program may overlap copies.
   // Relative VGPR arrays have no named bound, so scattered repacks refuse them.
   unsigned guest_vgprs = 0;
   bool indexed_vgprs = false;
   if (std::any_of(code.begin(), code.end(), [](const Line& line) { return line.mn.rfind("image_bvh", 0) == 0; })) {
      for (const Line& line : code) {
         indexed_vgprs |= line.mn.rfind("v_movrel", 0) == 0;
         for (const auto& token : line.ops) {
            if (token.empty())
               continue;
            std::stringstream list(token.front() == '[' && token.back() == ']' ?
                                   token.substr(1, token.size() - 2) : token);
            std::string name;
            while (std::getline(list, name, ',')) {
               RegTok r;
               Mods m;
               if (parse_reg(strip_mods(trim(name), &m), &r) && r.vgpr)
                  guest_vgprs = std::max(guest_vgprs, r.reg.reg() - 256 + r.dwords);
            }
         }
      }
   }

   unsigned image_temporary_base = UINT_MAX;
   /* Compute too: the launch takes the lift's VGPR count, which covers the copies. */
   if (gfx >= GFX11 &&
       std::any_of(code.begin(), code.end(), [&](const Line& line) {
          if (line.mn.rfind("image_", 0) != 0 || line.mn.rfind("image_bvh", 0) == 0 || line.ops.size() < 3)
             return false;
          const bool sampled = line.ops.size() > 3 || line.mn == "image_msaa_load";
          unsigned max_addresses = program->dev.max_nsa_vgprs + 1 + (gfx >= GFX12 && !sampled);
          return std::count(line.ops[1].begin(), line.ops[1].end(), ',') + 1 > max_addresses;
       })) {
      image_temporary_base = graphics_registers(code, 0).highest_v;
      if (guest_vgprs) image_temporary_base = std::max(image_temporary_base, guest_vgprs);
   }

   /* blocks: leaders at labels, after branches and s_endpgm */
   auto is_branch = [](const std::string& mn) {
      return mn.rfind("s_cbranch_", 0) == 0 || mn == "s_branch";
   };
   std::vector<size_t> starts;
   std::map<std::string, unsigned> label_block;
   for (size_t i = 0; i < code.size(); i++) {
      bool lead = i == 0 || !code[i].labels.empty() || is_branch(code[i - 1].mn) || code[i - 1].mn == "s_endpgm";
      if (lead)
         starts.push_back(i);
      for (auto& lb : code[i].labels)
         label_block[lb] = starts.size() - 1;
   }
   /* Back-to-back loops: when a latch's layout successor is another loop's
    * header, that block would be both the first loop's exit and the second's
    * header, which ACO's hazard passes (header-or-exit per block) can't
    * represent. Give each such latch an empty fall-through exit block: its
    * start repeats the header's, and labels name the later (real) block. */
   {
      auto block_of = [&](size_t line) {
         return unsigned(std::upper_bound(starts.begin(), starts.end(), line) - starts.begin() - 1);
      };
      std::vector<bool> header(starts.size()), latch(starts.size());
      for (size_t i = 0; i < code.size(); i++) {
         if (!is_branch(code[i].mn) || code[i].ops.empty())
            continue;
         auto t = label_block.find(code[i].ops[0]);
         unsigned b = block_of(i);
         if (t != label_block.end() && t->second <= b) {
            header[t->second] = true;
            latch[b] = true;
         }
      }
      std::vector<size_t> padded;
      for (unsigned b = 0; b < starts.size(); b++) {
         if (b > 0 && header[b] && latch[b - 1])
            padded.push_back(starts[b]);
         padded.push_back(starts[b]);
      }
      if (padded.size() != starts.size()) {
         starts = padded;
         for (size_t i = 0; i < code.size(); i++)
            for (auto& lb : code[i].labels)
               label_block[lb] = block_of(i);
      }
   }
   unsigned nblocks = starts.size();
   for (unsigned b = 0; b < nblocks; b++) {
      Block* block = program->create_and_insert_block();
      block->kind = block_kind_uniform;
      if (b == 0)
         block->kind |= block_kind_top_level;
   }
   for (unsigned b = 0; b < nblocks; b++) {
      Block& block = program->blocks[b];
      size_t end = b + 1 < nblocks ? starts[b + 1] : code.size();
      Builder bld(program.get(), &block);
      for (size_t i = starts[b]; i < end; i++) {
         Line& l = code[i];
         if (l.mn == "s_endpgm") {
            bld.sopp(aco_opcode::s_endpgm);
            continue;
         }
         if (l.mn == "s_attr_ring_wait") {
            wait_imm wait;
            wait.vs = 0;
            wait.build_waitcnt(bld);
            continue;
         }
         if (l.mn == "s_barrier") {
            // The guest can use this as the workgroup rendezvous after its
            // own waitcnts. Preserve an uninterrupted, recognized sequence of
            // zero waits. Otherwise conservatively drain all memory counters.
            wait_imm wait;
            if (l.barrier_waits & barrier_vm)
               wait.vm = 0;
            if (l.barrier_waits & barrier_exp)
               wait.exp = 0;
            if (l.barrier_waits & barrier_lgkm)
               wait.lgkm = 0;
            if (l.barrier_waits & barrier_vs)
               wait.vs = 0;
            if (gfx >= GFX12) {
               if (l.barrier_waits & barrier_vm)
                  wait.sample = wait.bvh = 0;
               if (l.barrier_waits & barrier_lgkm)
                  wait.km = 0;
               wait.build_waitcnt(bld);
               bld.sop1(aco_opcode::s_barrier_signal, Operand::c32(-1));
               bld.sopp(aco_opcode::s_barrier_wait, UINT16_MAX);
            } else {
               wait.build_waitcnt(bld);
               bld.sopp(aco_opcode::s_barrier);
            }
            continue;
         }
         if (l.mn == "exp") {
            if (in.stage == LiftStage::Compute || l.ops.size() != 4)
               die("invalid graphics export form");
            std::istringstream first(l.ops[0]);
            std::string target, source;
            first >> target >> source;
            if (source.empty())
               die("missing first export operand");
            unsigned dest;
            if (target == "null")
               dest = gfx >= GFX11 ? 0 : 9;
            else if (target == "mrtz")
               dest = 8;
            else if (target == "prim")
               dest = 20;
            else if (target.rfind("mrt", 0) == 0 || target.rfind("pos", 0) == 0 ||
                     target.rfind("param", 0) == 0) {
               const bool param = target.rfind("param", 0) == 0;
               const bool pos = target.rfind("pos", 0) == 0;
               int64_t index;
               if (!parse_int(target.substr(param ? 5 : 3), &index) || index < 0 ||
                   index > (param ? 31 : pos ? 3 : 7))
                  die("invalid export target " + target);
               if (param && gfx >= GFX11)
                  die("NGG parameter export requires attribute-ring lowering");
               dest = (param ? 32 : pos ? 12 : 0) + index;
            } else {
               die("unknown export target " + target);
            }
            if ((in.stage == LiftStage::Pixel && dest > 9) ||
                (in.stage == LiftStage::Primitive && dest < 12))
               die("export target does not belong to the shader stage");
            std::array<std::string, 4> names = {source, l.ops[1], l.ops[2], l.ops[3]};
            bool done = false, compressed = false, vm = false;
            for (const std::string& mod : l.mods) {
               if (mod == "done") done = true;
               else if (mod == "compr") compressed = true;
               else if (mod == "vm") vm = true;
               else die("unknown guest export modifier " + mod);
            }
            if (compressed && dest > 8)
               die("compressed non-pixel export");
            // LLVM prints a compressed pair twice. On GFX11+ the packed
            // pair lives in one export operand and the pair's mask is one bit.
            if (compressed && gfx >= GFX11) {
               if (names[0] != names[1] || names[2] != names[3])
                  die("partial compressed export pair is unsupported");
               names = {names[0], names[2], "off", "off"};
               compressed = false;
            }
            Instruction* exp = create_instruction(aco_opcode::exp, Format::EXP, 4, 0);
            unsigned mask = 0;
            for (unsigned channel = 0; channel < 4; ++channel) {
               if (names[channel] == "off") {
                  exp->operands[channel] = Operand(v1);
               } else {
                  Mods mods;
                  exp->operands[channel] = operand(names[channel], 4, &mods);
                  if (exp->operands[channel].isConstant() ||
                      exp->operands[channel].physReg() < 256)
                     die("export operand is not a VGPR");
                  mask |= 1 << channel;
               }
            }
            exp->exp().dest = dest;
            exp->exp().enabled_mask = mask;
            exp->exp().done = done;
            exp->exp().compressed = compressed;
            exp->exp().valid_mask = vm;
            if (in.stage == LiftStage::Pixel)
               program->has_color_exports = true;
            if (done && (in.stage == LiftStage::Pixel || (dest >= 12 && dest <= 15)))
               block.kind |= block_kind_export_end;
            block.instructions.emplace_back(exp);
            continue;
         }
         if (is_branch(l.mn)) {
            auto t = label_block.find(l.ops.at(0));
            if (t == label_block.end())
               die("unknown label " + l.ops[0]);
            unsigned target_b = t->second;
            aco_opcode op = opcode_by_name.at(l.mn);
            bld.sopp(op, target_b);
            block.linear_succs.push_back(target_b);
            if (l.mn != "s_branch" && b + 1 < nblocks)
               block.linear_succs.push_back(b + 1);
            if (target_b <= b) {
               program->blocks[target_b].kind |= block_kind_loop_header;
               block.kind |= block_kind_loop_latch;
            }
            continue;
         }
         bool vop3, e32;
         /* DPP16 (gfx10 and gfx11 share it): "v_add_f16_dpp vD, vA, vB row_shr:1 row_mask:0xf ..." */
         std::string mn = l.mn;
         bool dpp = mn.size() > 4 && mn.compare(mn.size() - 4, 4, "_dpp") == 0;
         if (dpp)
            mn.resize(mn.size() - 4);
         aco_opcode op = lookup(opcode_by_name, mn, &vop3, &e32);
         if (target_opcodes[(int)op] < 0)
            die("instruction unavailable on target: " + l.mn);
         Format fmt = instr_info.format[(int)op];
         if (vop3)
            fmt = (fmt == Format::VOP3 || fmt == Format::VOP3P) ? fmt : asVOP3(fmt);
         if (dpp)
            fmt = (Format)((uint32_t)fmt | (uint32_t)Format::DPP16);
         instr_class cls = instr_info.classes[(int)op];
         (void)cls;
         if (fmt == Format::LDSDIR) {
            if (in.stage != LiftStage::Pixel || l.mn != "lds_param_load" || l.ops.size() != 2)
               die("unsupported LDS parameter load form");
            unsigned attr;
            char component, trailing;
            if (sscanf(l.ops[1].c_str(), "attr%u.%c%c", &attr, &component, &trailing) != 2 || attr >= 64)
               die("invalid interpolation attribute " + l.ops[1]);
            const char* channels = "xyzw";
            const char* channel = strchr(channels, component);
            if (!channel) die("invalid interpolation channel");
            Instruction* load = create_instruction(op, Format::LDSDIR, 1, 1);
            load->operands[0] = Operand(m0, s1);
            load->definitions[0] = definition(l.ops[0]);
            load->ldsdir().attr = attr;
            load->ldsdir().attr_chan = channel - channels;
            load->ldsdir().wait_vdst = 0;
            load->ldsdir().wait_vsrc = 0;
            block.instructions.emplace_back(load);
            continue;
         }
         if (fmt == Format::SMEM) {
            /* s_load_dwordxN sdst, sbase, offset   |   s_buffer_load sdst, srsrc, soffset|imm [offset:N] */
            bool has_def = l.mn.find("load") != std::string::npos;
            if (!has_def || l.ops.size() < 2 || l.ops.size() > 3)
               die("unsupported SMEM form " + l.mn); // stores/maintenance need their own semantics
            unsigned imm = 0;
            unsigned cache = 0;
            for (auto& m : l.mods) {
               if (m.rfind("offset:", 0) == 0)
                  imm = strtoul(m.c_str() + 7, nullptr, 0);
               else if (m == "glc")
                  cache |= ac_glc;
               else if (m == "dlc")
                  cache |= ac_dlc;
               else
                  die("unsupported SMEM modifier " + m);
            }
            Mods mm;
            std::vector<Operand> ops;
            ops.push_back(operand(l.ops[1], 8, &mm));
            Operand off = l.ops.size() > 2 ? operand(l.ops[2], 4, &mm) : Operand::zero();
            if (off.isConstant()) {
               ops.push_back(Operand::c32(off.constantValue() + imm));
            } else if (imm) {
               ops.push_back(Operand::c32(imm));
               ops.push_back(off); /* SOFFSET */
            } else {
               ops.push_back(off);
            }
            Instruction* in = create_instruction(op, Format::SMEM, ops.size(), has_def ? 1 : 0);
            for (unsigned k = 0; k < ops.size(); k++)
               in->operands[k] = ops[k];
            if (has_def)
               in->definitions[0] = definition(l.ops[0]);
            in->smem().sync = memory_sync_info(storage_buffer, semantic_none);
            in->smem().cache = native_cache(gfx, ac_access_type_load, cache);
            block.instructions.emplace_back(in);
            continue;
         }
         if (fmt == Format::MIMG) {
            /* image_*: vdata, vaddr, srsrc [, ssamp]  dmask:N dim:SQ_RSRC_IMG_* [unorm glc dlc a16 d16 r128 tfe lwe] */
            if (l.ops.size() < 3 || l.ops.size() > 4)
               die("unsupported image operand form " + l.mn);
            bool store = l.mn.rfind("image_store", 0) == 0;
            bool atomic = instr_info.is_atomic[(int)op];
            bool glc = false;
            unsigned cache = 0;
            for (auto& m : l.mods)
               if (m == "glc")
                  glc = true;
            bool def = !store && !(atomic && !glc);
            Mods mm;
            bool sampled = l.ops.size() > 3 || op == aco_opcode::image_msaa_load;
            bool bvh = l.mn.rfind("image_bvh", 0) == 0;
            auto addresses = bvh ? bvh_addresses(l, program.get(), bld, guest_vgprs, indexed_vgprs)
                                 : image_addresses(l.ops[1], program.get(), sampled, bld, image_temporary_base);
            Instruction* in = create_instruction(op, Format::MIMG, 3 + addresses.size(), def ? 1 : 0);
            in->operands[0] = operand(l.ops[2], 32, &mm);
            in->operands[1] = l.ops.size() > 3 ? operand(l.ops[3], 16, &mm) : Operand(s4);
            in->operands[2] = def && !atomic ? Operand(v1) : operand(l.ops[0], 4, &mm);
            for (unsigned a = 0; a < addresses.size(); a++)
               in->operands[3 + a] = addresses[a];
            if (def)
               in->definitions[0] = definition(l.ops[0]);
            MIMG_instruction& mi = in->mimg();
            if (bvh) {
               // LLVM omits these fixed fields when printing BVH opcodes.
               mi.dmask = 0xf;
               mi.unrm = true;
               mi.r128 = true;
            }
            static const char* dims[] = {"SQ_RSRC_IMG_1D", "SQ_RSRC_IMG_2D", "SQ_RSRC_IMG_3D", "SQ_RSRC_IMG_CUBE",
                                         "SQ_RSRC_IMG_1D_ARRAY", "SQ_RSRC_IMG_2D_ARRAY", "SQ_RSRC_IMG_2D_MSAA",
                                         "SQ_RSRC_IMG_2D_MSAA_ARRAY"};
            for (auto& m : l.mods) {
               if (m.rfind("dmask:", 0) == 0)
                  mi.dmask = strtoul(m.c_str() + 6, nullptr, 0);
               else if (m.rfind("dim:", 0) == 0) {
                  unsigned d = 0;
                  while (d < 8 && m.substr(4) != dims[d])
                     d++;
                  if (d == 8)
                     die("unknown dim " + m);
                  mi.dim = d;
               } else if (m == "unorm")
                  mi.unrm = true;
               else if (m == "glc")
                  cache |= ac_glc;
               else if (m == "dlc")
                  cache |= ac_dlc;
               else if (m == "slc")
                  cache |= ac_slc;
               else if (m == "a16")
                  mi.a16 = true;
               else if (m == "d16")
                  mi.d16 = true;
               else if (m == "r128")
                  mi.r128 = true;
               else if (m == "tfe")
                  mi.tfe = true;
               else if (m == "lwe")
                  mi.lwe = true;
               else
                  die("unknown image modifier " + m);
            }
            mi.cache = native_cache(gfx, atomic ? ac_access_type_atomic : store ? ac_access_type_store : ac_access_type_load, cache);
            mi.sync = memory_sync_info(storage_image, atomic ? semantic_atomicrmw : semantic_none);
            block.instructions.emplace_back(in);
            continue;
         }
         if (fmt == Format::DS) {
            /* ds_*: [vdst,] [addr,] [data0[, data1]]  offset:N | offset0:N offset1:N  [gds]
             * addtid: no address (LDS base from M0 + offset + lane * 4) */
            bool addtid = l.mn.find("addtid") != std::string::npos;
            bool def = l.mn.find("read") != std::string::npos || l.mn.find("_rtn_") != std::string::npos ||
                       l.mn.find("swizzle") != std::string::npos || l.mn.find("permute") != std::string::npos ||
                       l.mn.find("ds_load") != std::string::npos;
            Mods mm;
            std::vector<Operand> ops;
            unsigned t = def ? 1 : 0;
            if (addtid)
               ops.push_back(Operand(v1));
            for (; t < l.ops.size(); t++)
               ops.push_back(operand(l.ops[t], 4, &mm));
            if (addtid)
               ops.push_back(Operand(PhysReg{124}, s1)); /* m0 */
            Instruction* in = create_instruction(op, Format::DS, ops.size(), def ? 1 : 0);
            for (unsigned k = 0; k < ops.size(); k++)
               in->operands[k] = ops[k];
            if (def)
               in->definitions[0] = definition(l.ops[0]);
            DS_instruction& d = in->ds();
            for (auto& m : l.mods) {
               if (m.rfind("offset:", 0) == 0)
                  d.offset0 = strtoul(m.c_str() + 7, nullptr, 0);
               else if (m.rfind("offset0:", 0) == 0)
                  d.offset0 = strtoul(m.c_str() + 8, nullptr, 0);
               else if (m.rfind("offset1:", 0) == 0)
                  d.offset1 = strtoul(m.c_str() + 8, nullptr, 0);
               else if (m == "gds")
                  d.gds = true;
               else
                  die("unknown ds modifier " + m);
            }
            d.sync = memory_sync_info(storage_shared);
            block.instructions.emplace_back(in);
            continue;
         }
         if (fmt == Format::MUBUF || fmt == Format::MTBUF) {
            /* vdata, vaddr|off, srsrc, soffset [format:... idxen offen offset:N glc slc dlc] */
            if (l.ops.size() != 4)
               die("unsupported buffer operand form " + l.mn);
            bool typed = fmt == Format::MTBUF;
            bool load = l.mn.find("load") != std::string::npos;
            bool atomic = instr_info.is_atomic[(int)op];
            bool glc = false, idxen = false, offen = false;
            unsigned offset = 0, cache = 0, dfmt = 0, nfmt = 0;
            for (auto& m : l.mods) {
               if (m == "glc") {
                  glc = true;
                  cache |= ac_glc;
               } else if (m == "slc")
                  cache |= ac_slc;
               else if (m == "dlc")
                  cache |= ac_dlc;
               else if (m == "idxen")
                  idxen = true;
               else if (m == "offen")
                  offen = true;
               else if (m.rfind("offset:", 0) == 0)
                  offset = strtoul(m.c_str() + 7, nullptr, 0);
               else if (typed && m.rfind("format:", 0) == 0) {
                  auto format = typed_buffer_format(m);
                  dfmt = format.first;
                  nfmt = format.second;
               } else
                  die("unsupported buffer modifier " + m);
            }
            if (typed && !dfmt)
               die("missing MTBUF instruction format");
            bool def = load || (atomic && glc);
            Mods mm;
            Operand soffset = operand(l.ops[3], 4, &mm);
            if (gfx >= GFX12 && soffset.isConstant() && soffset.constantValue() != 0)
               die("gfx12 buffer SOFFSET needs a scalar register");
            Instruction* in = create_instruction(op, fmt, load ? 3 : 4, def ? 1 : 0);
            in->operands[0] = operand(l.ops[2], 16, &mm);
            in->operands[1] = l.ops[1] == "off" ? Operand(v1) : operand(l.ops[1], 4, &mm);
            in->operands[2] = soffset;
            if (!load)
               in->operands[3] = operand(l.ops[0], 4, &mm);
            if (def)
               in->definitions[0] = definition(l.ops[0]);
            auto set_fields = [&](auto& buf) {
               buf.offset = offset;
               buf.idxen = idxen;
               buf.offen = offen;
               buf.sync = memory_sync_info(storage_buffer, atomic ? semantic_atomicrmw : semantic_none);
               buf.cache = native_cache(gfx, atomic ? ac_access_type_atomic : load ? ac_access_type_load : ac_access_type_store, cache);
            };
            if (typed) {
               MTBUF_instruction& mt = in->mtbuf();
               set_fields(mt);
               mt.dfmt = dfmt;
               mt.nfmt = nfmt;
            } else {
               set_fields(in->mubuf());
            }
            block.instructions.emplace_back(in);
            continue;
         }
         if (fmt == Format::GLOBAL) {
            /* Ordinary non-atomic global load/store: VADDR is either a full
             * 64-bit vector address (SADDR off) or a 32-bit vector offset plus
             * a scalar 64-bit base. Scratch and LDS forms have separate ABIs. */
            bool load = l.mn.rfind("global_load_", 0) == 0;
            bool store = l.mn.rfind("global_store_", 0) == 0;
            if ((!load && !store) || l.ops.size() != 3 || l.mn.find("_d16") != std::string::npos ||
                l.mn.find("_lds") != std::string::npos)
               die("unsupported GLOBAL operand form " + l.mn);
            bool saddr_off = l.ops[2] == "off" || l.ops[2] == "null";
            RegTok vaddr, saddr, data;
            if (!parse_reg(l.ops[load ? 1 : 0], &vaddr) || !vaddr.vgpr ||
                vaddr.dwords != (saddr_off ? 2u : 1u) ||
                (!saddr_off && (!parse_reg(l.ops[2], &saddr) || saddr.vgpr || saddr.dwords != 2)) ||
                !parse_reg(l.ops[load ? 0 : 1], &data) || !data.vgpr)
               die("unsupported GLOBAL registers: " + l.mn);
            int64_t offset = 0;
            unsigned cache = 0;
            for (const auto& m : l.mods) {
               if (m == "glc")
                  cache |= ac_glc;
               else if (m == "slc")
                  cache |= ac_slc;
               else if (m == "dlc")
                  cache |= ac_dlc;
               else if (m.rfind("offset:", 0) == 0 && parse_int(m.substr(7), &offset)) {
                  if (offset < -2048 || offset > 2047)
                     die("GLOBAL offset outside guest immediate field");
               } else {
                  die("unsupported GLOBAL modifier " + m);
               }
            }
            Instruction* in = create_instruction(op, Format::GLOBAL, load ? 2 : 3, load ? 1 : 0);
            in->operands[0] = Operand(vaddr.reg, rc_of(vaddr));
            in->operands[1] = saddr_off ? Operand(s2) : Operand(saddr.reg, rc_of(saddr));
            if (load)
               in->definitions[0] = Definition(data.reg, rc_of(data));
            else
               in->operands[2] = Operand(data.reg, rc_of(data));
            FLAT_instruction& global = in->flatlike();
            global.offset = offset;
            global.cache = native_cache(gfx, load ? ac_access_type_load : ac_access_type_store, cache);
            global.sync = memory_sync_info(storage_buffer, semantic_none);
            block.instructions.emplace_back(in);
            continue;
         }
         if (fmt == Format::FLAT || fmt == Format::SCRATCH)
            die("unsupported flat or scratch address form " + l.mn);
         if (fmt == Format::SOPP) {
            /* s_nop N, s_inst_prefetch/s_set_inst_prefetch_distance, s_sleep ... */
            int64_t v = 0;
            if (!l.ops.empty()) {
               if (in.stage == LiftStage::Primitive && op == aco_opcode::s_sendmsg &&
                   l.ops[0] == "sendmsg(MSG_GS_ALLOC_REQ)") {
                  v = sendmsg_gs_alloc_req;
               } else if (!parse_int(l.ops[0], &v) && in.stage != LiftStage::Compute) {
                  die("unknown graphics SOPP operand " + l.ops[0]);
               }
            }
            if (op == aco_opcode::s_inst_prefetch)
               continue;
            bld.sopp(op, (uint32_t)v);
            continue;
         }
         if (fmt == Format::SOPK) {
            /* The compact ALU forms have implicit old-destination and SCC
             * operands/definitions. Keep those dependencies in the ACO IR.
             * Register-control and PC-changing forms need separate semantics. */
            if (l.mn == "s_version")
               continue;
            bool cmp = l.mn.rfind("s_cmpk_", 0) == 0;
            if (!cmp && l.mn != "s_movk_i32" && l.mn != "s_cmovk_i32" &&
                l.mn != "s_addk_i32" && l.mn != "s_mulk_i32")
               die("unsupported SOPK form " + l.mn);
            int64_t v = 0;
            if (l.ops.size() != 2 || !parse_int(l.ops[1], &v) || v < -32768 || v > 65535)
               die("invalid SOPK operands: " + l.mn);
            const aco_alu_opcode_info& ai = instr_info.alu_opcode_infos[(int)op];
            Instruction* in = create_instruction(op, Format::SOPK, ai.num_operands, ai.num_defs);
            Definition reg = definition(l.ops[0]);
            for (unsigned d = 0; d < ai.num_defs; d++)
               in->definitions[d] = ai.def_fixed_reg[d] == fixed_reg::fixed_scc ? Definition(scc, s1) : reg;
            for (unsigned o = 0; o < ai.num_operands; o++)
               in->operands[o] = ai.op_fixed_reg[o] == fixed_reg::fixed_scc ? Operand(scc, s1) : Operand(reg.physReg(), reg.regClass());
            in->salu().imm = (uint32_t)v & 0xffff;
            block.instructions.emplace_back(in);
            continue;
         }
         /* SALU / VALU: the opcode table says which definitions and operands are implicit */
         const aco_alu_opcode_info& ai = instr_info.alu_opcode_infos[(int)op];
         unsigned nd = ai.num_defs, no = ai.num_operands;
         Instruction* in = create_instruction(op, fmt, no, nd);
         if (dpp) {
            in->dpp16().row_mask = 0xf;
            in->dpp16().bank_mask = 0xf;
            in->dpp16().fetch_inactive = 0;
            in->dpp16().bound_ctrl = false;
         }
         size_t tok = 0;
         for (unsigned d = 0; d < nd; d++) {
            switch (ai.def_fixed_reg[d]) {
            case fixed_reg::fixed_exec:
               in->definitions[d] = Definition(exec, RegClass(RegType::sgpr, type_bytes(ai.def_types[d], wave_size) / 4));
               break;
            case fixed_reg::fixed_scc: in->definitions[d] = Definition(scc, s1); break;
            case fixed_reg::fixed_m0: in->definitions[d] = Definition(m0, s1); break;
            default:
               if (tok >= l.ops.size())
                  die("missing definition: " + l.mn);
               in->definitions[d] = definition(l.ops[tok++]);
               if (ai.def_types[d].base_type == aco_base_type_lanemask &&
                   in->definitions[d].regClass() != program->lane_mask)
                  die("incorrect wave-size mask definition: " + l.mn);
            }
         }
         bool valu = in->isVALU();
         /* LLVM omits op_sel_hi on packed ALU when every high result
          * source selects the high half. ACO's zero-initialized field
          * otherwise selects the low half a second time. Mixed FMA
          * opcodes have different defaults; leave those unchanged.
          * The explicit modifier parsing below overrides these defaults. */
         if (in->isVOP3P() && (l.mn.rfind("v_pk_", 0) == 0 || l.mn.rfind("v_dot", 0) == 0))
            in->valu().opsel_hi = BITFIELD_MASK(std::min(no, 3u));
         /* LLVM omits the old destination on read-modify-write ALU forms (e.g.
          * v_fmac, v_writelane, s_bitset). Use ACO's own tied-definition metadata
          * so its hazard passes see the dependency on the previous register value. */
         const auto tied = get_tied_defs(in);
         unsigned explicit_ops = 0;
         for (unsigned o = 0; o < no; o++) {
            switch (ai.op_fixed_reg[o]) {
            case fixed_reg::fixed_exec:
            case fixed_reg::fixed_scc:
            case fixed_reg::fixed_m0: break;
            default: explicit_ops++; break;
            }
         }
         const bool implicit_tied = l.ops.size() - tok + tied.size() == explicit_ops;
         for (unsigned o = 0; o < no; o++) {
            Mods mm;
            switch (ai.op_fixed_reg[o]) {
            case fixed_reg::fixed_exec:
               in->operands[o] = Operand(exec, RegClass(RegType::sgpr, type_bytes(ai.op_types[o], wave_size) / 4));
               break;
            case fixed_reg::fixed_scc: in->operands[o] = Operand(scc, s1); break;
            case fixed_reg::fixed_m0: in->operands[o] = Operand(m0, s1); break;
            default:
               if (implicit_tied) {
                  auto it = std::find(tied.begin(), tied.end(), o);
                  if (it != tied.end()) {
                     unsigned d = it - tied.begin();
                     if (d >= nd)
                        die("missing tied definition: " + l.mn);
                     const Definition& dst = in->definitions[d];
                     in->operands[o] = Operand(dst.physReg(), dst.regClass());
                     break;
                  }
               }
               if (tok >= l.ops.size())
                  die("missing operand: " + l.mn);
               in->operands[o] = operand(l.ops[tok++], type_bytes(ai.op_types[o], wave_size), &mm);
               if (ai.op_types[o].base_type == aco_base_type_lanemask &&
                   in->operands[o].regClass() != program->lane_mask)
                  die("incorrect wave-size mask operand: " + l.mn);
               if (valu && (mm.neg || mm.abs)) {
                  if (!in->isVOP3() && !in->isVOP3P())
                     die("modifier needs VOP3: " + l.mn);
                  in->valu().neg[o] = mm.neg;
                  in->valu().abs[o] = mm.abs;
               }
            }
         }
         if (tok != l.ops.size())
            die("operand count mismatch: " + l.mn + " (" + std::to_string(l.ops.size()) + " tokens)");
         for (auto& m : l.mods) {
            if (!valu)
               die("modifier on SALU: " + l.mn + " " + m);
            if (m == "clamp")
               in->valu().clamp = true;
            else if (m == "mul:2")
               in->valu().omod = 1;
            else if (m == "mul:4")
               in->valu().omod = 2;
            else if (m == "div:2")
               in->valu().omod = 3;
            else if (m.rfind("op_sel:[", 0) == 0 || m.rfind("op_sel_hi:[", 0) == 0) {
               bool hi = m[6] == '_';
               const char* p = strchr(m.c_str(), '[') + 1;
               for (unsigned k = 0; *p && *p != ']'; k++) {
                  int bit = *p - '0';
                  if (in->isVOP3P() || op == aco_opcode::v_fma_mix_f32 || op == aco_opcode::v_fma_mixlo_f16 ||
                      op == aco_opcode::v_fma_mixhi_f16) {
                     if (hi)
                        in->valu().opsel_hi[k] = bit;
                     else
                        in->valu().opsel_lo[k] = bit;
                  } else if (!hi) {
                     /* LLVM's two-source VOP3 half-result spelling has
                      * two source selectors followed by the destination
                      * selector. ACO reserves slot 2 for SRC2 even when
                      * absent, and stores the destination in slot 3. */
                     unsigned slot = k;
                     if (in->isVOP3() && no == 2 && nd == 1 &&
                         ai.def_types[0].bytes() == 2 && k == 2 && p[1] == ']')
                        slot = 3;
                     in->valu().opsel[slot] = bit;
                  }
                  p += 2;
               }
            } else if (m.rfind("neg_lo:[", 0) == 0 || m.rfind("neg_hi:[", 0) == 0) {
               if (!in->isVOP3P()) die("packed negation on non-VOP3P " + l.mn);
               const bool high = m[4] == 'h';
               if (m.back() != ']') die("bad packed negation " + m);
               std::stringstream values(m.substr(8, m.size() - 9));
               std::string bit;
               unsigned k = 0;
               while (std::getline(values, bit, ',')) {
                  if (k >= 3 || (bit != "0" && bit != "1")) die("bad packed negation " + m);
                  if (high) in->valu().neg_hi[k] = bit == "1";
                  else in->valu().neg_lo[k] = bit == "1";
                  ++k;
               }
               if (!k) die("empty packed negation " + m);
            } else if (dpp && m.rfind("row_shr:", 0) == 0) {
               in->dpp16().dpp_ctrl = 0x110 | strtoul(m.c_str() + 8, nullptr, 0);
            } else if (dpp && m.rfind("row_shl:", 0) == 0) {
               in->dpp16().dpp_ctrl = 0x100 | strtoul(m.c_str() + 8, nullptr, 0);
            } else if (dpp && m.rfind("row_ror:", 0) == 0) {
               in->dpp16().dpp_ctrl = 0x120 | strtoul(m.c_str() + 8, nullptr, 0);
            } else if (dpp && m.rfind("quad_perm:[", 0) == 0) {
               unsigned a, b, c, d;
               if (sscanf(m.c_str(), "quad_perm:[%u,%u,%u,%u]", &a, &b, &c, &d) != 4)
                  die("bad " + m);
               in->dpp16().dpp_ctrl = a | b << 2 | c << 4 | d << 6;
            } else if (dpp && m == "row_mirror") {
               in->dpp16().dpp_ctrl = 0x140;
            } else if (dpp && m == "row_half_mirror") {
               in->dpp16().dpp_ctrl = 0x141;
            } else if (dpp && m.rfind("row_share:", 0) == 0) {
               in->dpp16().dpp_ctrl = 0x150 | strtoul(m.c_str() + 10, nullptr, 0);
            } else if (dpp && m.rfind("row_xmask:", 0) == 0) {
               in->dpp16().dpp_ctrl = 0x160 | strtoul(m.c_str() + 10, nullptr, 0);
            } else if (dpp && m.rfind("row_mask:", 0) == 0) {
               in->dpp16().row_mask = strtoul(m.c_str() + 9, nullptr, 0);
            } else if (dpp && m.rfind("bank_mask:", 0) == 0) {
               in->dpp16().bank_mask = strtoul(m.c_str() + 10, nullptr, 0);
            } else if (dpp && (m == "bound_ctrl:1" || m == "bound_ctrl:0")) {
               /* llvm prints the encoding bit set as bound_ctrl:1 (gfx10+: BOUND_CTRL=1 reads 0 for invalid lanes) */
               in->dpp16().bound_ctrl = true;
            } else if (dpp && m == "fi:1") {
               in->dpp16().fetch_inactive = 1;
            } else {
               die("unknown modifier " + m + " on " + l.mn);
            }
         }
         block.instructions.emplace_back(in);
      }
      bool falls = block.instructions.empty() ||
                   (block.instructions.back()->opcode != aco_opcode::s_endpgm &&
                    block.instructions.back()->opcode != aco_opcode::s_branch);
      if (block.linear_succs.empty() && falls && b + 1 < nblocks)
         block.linear_succs.push_back(b + 1);
   }
   for (unsigned b = 0; b < nblocks; b++) {
      for (unsigned s : program->blocks[b].linear_succs) {
         program->blocks[s].linear_preds.push_back(b);
         program->blocks[s].logical_preds.push_back(b);
         program->blocks[b].logical_succs.push_back(s);
      }
   }
   for (Block& blk : program->blocks) {
      std::sort(blk.linear_preds.begin(), blk.linear_preds.end());
      std::sort(blk.logical_preds.begin(), blk.logical_preds.end());
   }
   /* ACO's wait/NOP/delay passes require a structured layout loop stack.
    * Admit natural contiguous intervals with one latch and no external entry
    * into the body. A loop exit marker at latch+1 makes the passes revisit
    * backedge hazards. More complicated guest CFGs need canonicalization. */
   std::map<unsigned, unsigned> loops;
   for (const Block& blk : program->blocks) {
      for (unsigned succ : blk.linear_succs) {
         if (succ > blk.index)
            continue;
         if (!loops.emplace(succ, blk.index).second)
            die("CFG loop has multiple backedges; canonicalization required");
      }
   }
   for (auto h = loops.begin(); h != loops.end(); ++h) {
      unsigned first = h->first, last = h->second;
      if (last + 1 >= nblocks)
         die("CFG loop has no layout exit block");
      if (program->blocks[last + 1].kind & (block_kind_loop_header | block_kind_loop_exit))
         die("CFG loop exit overlaps another loop boundary");
      for (auto nested = std::next(h); nested != loops.end() && nested->first <= last; ++nested)
         if (nested->second >= last)
            die("CFG loop intervals cross or share a latch");
      for (unsigned b = first; b <= last; ++b) {
         Block& blk = program->blocks[b];
         if (b != first && std::any_of(blk.linear_preds.begin(), blk.linear_preds.end(),
                                       [&](unsigned pred) { return pred < first || pred > last; }))
            die("CFG loop has an external entry into its body");
         for (unsigned succ : blk.linear_succs)
            if (succ < first)
               die("CFG loop exits backward; canonicalization required");
         ++blk.loop_nest_depth;
      }
      program->blocks[last + 1].kind |= block_kind_loop_exit;
   }

   /* max VGPR / SGPR for the config */
   unsigned max_v = 0;
   for (Block& blk : program->blocks)
      for (auto& in : blk.instructions) {
         for (auto& d : in->definitions)
            if (d.physReg() >= 256)
               max_v = std::max<unsigned>(max_v, d.physReg() - 256 + d.size());
         for (auto& o : in->operands)
            if (!o.isConstant() && !o.isUndefined() && o.physReg() >= 256)
               max_v = std::max<unsigned>(max_v, o.physReg() - 256 + o.size());
      }
   program->config->num_vgprs = max_v;
   program->config->num_sgprs = 106;

   insert_waitcnt(program.get());
   insert_NOPs(program.get());
   if (program->gfx_level >= GFX11 && in.delay_alu)
      insert_delay_alu(program.get());
   if (program->gfx_level >= GFX10)
      form_hard_clauses(program.get());

   if (in.print_ir)
      aco_print_program(program.get(), debug);

   // ACO's assembler rotates a distinct loop latch before its header, relying
   // on explicit branches in Mesa's canonical loop CFG. Guest code can enter
   // the header and latch by fallthrough. Keep the loop structure for all
   // hazard passes above, but emit the original guest block order. The
   // header remains marked for alignment/prefetch of the physical loop start.
   for (Block& block : program->blocks) {
      if ((block.kind & block_kind_loop_latch) && !(block.kind & block_kind_loop_header))
         block.kind &= ~block_kind_loop_latch;
   }
   if (in.stage == LiftStage::Primitive &&
       std::none_of(program->blocks.begin(), program->blocks.end(), [](const Block& block) {
          return block.kind & block_kind_export_end;
       }))
      die("NGG shader lacks a completed position export");
   unsigned exec_size = emit_program(program.get(), result.code, nullptr, false);
   result.vgprs = max_v;
   result.sgprs = program->config->num_sgprs;
   /* statistics: instructions by kind */
   unsigned waits = 0, nops = 0, delays = 0, clauses = 0, total = 0;
   for (Block& blk : program->blocks)
      for (auto& in : blk.instructions) {
         total++;
         std::string n = instr_info.name[(int)in->opcode];
         if (n.rfind("s_waitcnt", 0) == 0 || n.rfind("s_wait_", 0) == 0)
            waits++;
         else if (n == "s_nop" || n == "s_waitcnt_depctr")
            nops++;
         else if (n == "s_delay_alu")
            delays++;
         else if (n == "s_clause")
            clauses++;
      }
   std::ostringstream message;
   message << "aco_lift " << target << ": " << code.size() << " guest instructions ("
           << dropped << " guest waits dropped), " << nblocks << " blocks -> " << total
           << " instructions: " << waits << " waits, " << nops << " nops/depctr, "
           << delays << " delay_alu, " << clauses << " clauses; " << result.code.size() * 4
           << " bytes (exec " << exec_size * 4 << ")\n";
   stats = message.str();
}

/* Library entry point. This owns all per-lift state and reports refusals to its
 * caller. The CLI is only one consumer of the same in-memory implementation. */
int
aco_lift_core(const LiftIn& in, LiftOut& out, std::string& log)
{
   out = {};
   log.clear();
   std::unique_ptr<FILE, decltype(&fclose)> debug(tmpfile(), fclose);
   if (!debug) {
      log = "aco_lift: cannot create diagnostic stream\n";
      return 1;
   }
   std::string stats;
   int rc = 0;
   try {
      aco_lift_impl(in, out, debug.get(), stats);
   } catch (const std::exception& e) {
      stats = std::string("aco_lift: ") + e.what() + "\n";
      out = {};
      rc = 1;
   }
   rewind(debug.get());
   char buffer[4096];
   std::string diagnostics;
   for (size_t n; (n = fread(buffer, 1, sizeof(buffer), debug.get())) != 0;)
      diagnostics.append(buffer, n);
   if (!rc && in.print_ir)
      out.ir = std::move(diagnostics);
   else
      log = std::move(diagnostics);
   log += stats;
   return rc;
}

int
main(int argc, char** argv)
{
   try {
      if (argc < 4)
         die("usage: aco_lift <gfx103|gfx11|gfx1151|gfx12|gfx1201> <in.s> <out.bin> [--keep-waits] [--no-delay-alu] [--compute-rsrc2=HEX] [--wave-size=32|64] [--stage=cs|ps|ngg] [--ngg-user-sgprs=N]");
      LiftIn in;
      in.target = argv[1];
      in.print_ir = getenv("ACO_LIFT_PRINT") != nullptr;
      for (int i = 4; i < argc; i++) {
         if (!strcmp(argv[i], "--keep-waits"))
            in.keep_waits = true;
         else if (!strcmp(argv[i], "--no-delay-alu"))
            in.delay_alu = false;
         else if (!strcmp(argv[i], "--stage=ps"))
            in.stage = LiftStage::Pixel;
         else if (!strcmp(argv[i], "--stage=ngg"))
            in.stage = LiftStage::Primitive;
         else if (!strcmp(argv[i], "--stage=cs"))
            in.stage = LiftStage::Compute;
         else if (!strcmp(argv[i], "--wave-size=32"))
            in.wave_size = 32;
         else if (!strcmp(argv[i], "--wave-size=64"))
            in.wave_size = 64;
         else if (!strncmp(argv[i], "--ngg-user-sgprs=", 17)) {
            int64_t n;
            if (!parse_int(argv[i]+17,&n) || n<0 || n>32) die("invalid NGG guest user SGPR count");
            in.ngg_user_sgprs=(unsigned)n;
         }
         else if (!strncmp(argv[i], "--compute-rsrc2=", 16)) {
            int64_t n;
            if (!parse_int(argv[i] + 16, &n) || n < 0 || n > UINT32_MAX)
               die("invalid COMPUTE_PGM_RSRC2");
            in.compute_rsrc2 = (uint32_t)n;
            in.compute_abi = true;
         } else {
            die(std::string("unknown option ") + argv[i]);
         }
      }
      std::ifstream f(argv[2]);
      if (!f)
         die(std::string("cannot read ") + argv[2]);
      std::ostringstream listing;
      listing << f.rdbuf();
      in.listing = listing.str();
      LiftOut out;
      std::string log;
      int rc = aco_lift_core(in, out, log);
      if (!out.ir.empty())
         printf("%s", out.ir.c_str());
      if (!log.empty())
         fprintf(stderr, "%s", log.c_str());
      if (rc)
         return rc;
      std::ofstream code(argv[3], std::ios::binary);
      if (!code.write(reinterpret_cast<const char*>(out.code.data()), out.code.size() * sizeof(uint32_t)))
         die("cannot write output");
      printf("vgprs %u\n", out.vgprs);
      if (out.attr_ring_user_sgpr != UINT_MAX)
         printf("attr_ring_user_sgpr %u host_user_sgprs %u param_exports %u\n", out.attr_ring_user_sgpr, out.host_user_sgprs, out.param_exports);
      return 0;
   } catch (const std::exception& e) {
      fprintf(stderr, "aco_lift: %s\n", e.what());
      return 1;
   }
}
