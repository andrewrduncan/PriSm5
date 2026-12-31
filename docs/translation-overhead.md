# Translation overhead: our code against the console's

How many instructions a GPU program costs on an AMD card after translation, against the PS5's own
program, what the difference is made of, and what each change took away. Measured on GTA VI's
dearest compute programs. Switches are off by default unless stated.

## Measuring

RADV compiles our SPIR-V for Navi 48 without a card (Mesa's drm-shim), from the title's learned
specializations (`--compile-bench`, `DS_PIPELINE_ISA=all`). Counts are static: instructions in the
program, not instructions run. They say where overhead comes from; only the profiler on the card
says what it costs. ACO's "latency" and "inverse throughput" are no measure across these variants
(blocks behind uniform branches count half, those behind divergent ones whole).

The floor is above 1: RDNA 4 has no unfused multiply-add (`v_mad_f32`, `v_mac_f32` become two
instructions), needs `s_delay_alu` and split waits, and has no typed buffer descriptors of the
console's kinds.

## Where the excess came from

1. **Lockstep.** A program that uses LDS, or reads another lane in a block some lanes skip, ran with
   every lane in every block and EXEC as data: a select for each vector write. 599 of 1,023 compute
   programs ran so, half of them only for the compiler's register spills to LDS.
2. **The loop watchdog's record.** It stored 108 SGPRs at the end of every program with a loop, to
   report a stopped one. Every SGPR ever written was thereby alive to the end: spills in lockstep,
   vector registers and moves at each branch where lanes branch on their own.
3. **Masks as integers.** In lockstep a lane's bit of a mask was shifted out, masked and compared at
   each use. The card reads it as it is (an inverse ballot).
4. **Relative register reads.** `v_movrels_b32` became a select among all registers the program
   writes: 15 reads of 115 registers are 1,700 instructions in one lighting program.
5. **Conversions.** Float to integer took seven instructions to saturate as the hardware does,
   which the card's own instruction does already.
6. **Scalar reads as vector loads.** RADV makes a scalar load only of a read that is said to be
   read only. Nothing said so: every page table lookup was a vector load, and what is computed from
   it stayed in vector registers. For bound buffers one store anywhere in the program, our own
   watchdog's record included, had the same effect on the constants.
7. **Addresses read anew.** Programs of 3,000 and more instructions read the page table's, the
   mirror's and the zero page's address again at every lookup (a net under a fault of RADV 26.2.4
   with spilled registers): 2,400 loads in a shading program of 16,000 instructions. Programs that
   long take about half of the compute time of GTA VI's first playable scene.
8. **A page lookup for every dword.** A buffer the program finds by itself (a V# it loads from a
   table: lights, materials, a ray tree's instances) has no binding, so its loads go through the
   guest page table. Each dword of a vector load looked its page up on its own, and each
   instruction the V#'s base as well. A lookup is some seventy instructions with 64-bit shifts,
   compares and selects per lane, and four 64-bit loads in the machine code (so the loads counted
   there are four times the lookups). GTA VI's long shading programs hold about 180 lookups, a
   fifth of their code; sharing them between the loads of one record leaves 125 and takes 3 to
   6 % off their instructions (12 % in one), 1 % over the 45 dearest programs.

Static size is not time on the card: much of the excess is code that seldom runs (the second-page
path of a lookup, the ladder of a relative register move, the six store sizes of a run-time
format). What it does cost is the driver's compile time, which is hitch time in play. For the 45
dearest compute programs of GTA VI (RADV for Navi 48, one CPU of the test machine, two runs each):
54 and 60 s with no switch, 38 and 39 s with the seven switches, 36 and 30 s with `DS_BUF_RUNS=3`
as well. `DS_TR_COUNTS=1` prints, for each translation, the SPIR-V instructions each guest mnemonic
made (loads through the page table marked `:rt`, those in a run `:run`): over these programs
vector arithmetic is about half (five to eight each, nearly all folded by the driver), a formatted
store of a format only known at run time 570, a relative register move 500, a load through the
page table 90 to 280, a formatted load 100.

## Switches

| switch | what it does |
|---|---|
| `DS_WATCHDOG_SGPRS=0` | the watchdog's record without SGPRs (its report then shows none) |
| `DS_NATIVE_WAVES=1` | a wave that is one subgroup runs on the card's EXEC; relative reads by a tree of scalar branches |
| `DS_NATIVE_MASKS=0` | (on by default since 2026-12-31) without: programs that stay in lockstep, with waves as subgroups: whole masks, inverse ballots, longer lane guards |
| `DS_TR_NATIVE_FLOAT=1023` | adds bit 512 (conversions) to the default parts |
| `DS_UNDEF_REGS=1` | VGPRs of compute programs start without a value instead of zero |
| `DS_SCALAR_READS=1` | table entries and what scalar loads read are said to be read only |
| `DS_BUF_RUNS=3` (default) | loads through one run-time V# at constant offsets from the same registers look their pages up once (bit 1 vector loads, bit 2 scalar ones) |

They are also one live switch, `tune tr_set` (`DS_TR_SET`), so one game load compares them: 1
turns every one off, 255 the seven on that the rig measured together (the card busy 50.6 ms a flip
against 59.9, 2026-12-19), 0 leaves them to the environment. The bits after the first: 2 native
waves, 4 native masks, 8 undefined registers, 16 scalar reads, 32 no SGPRs in the watchdog's
record, 64 the float conversions (without it the default parts, whatever `DS_TR_NATIVE_FLOAT` was
at the start), 128 nothing (once the fixed addresses, gone 2026-12-23: programs are handed the
base addresses as start values; the bit is taken out of every set), 256 and 512 the two bits of
`DS_BUF_RUNS`. The log says which set is in force. A program is translated and compiled the
first time it is used under a set, and a stored spec keeps its set, so the next session prepares
it. With any of the eight variables in the environment the translation and pipeline stores are
off; with the tune alone they stay on.

`DS_BUF_RUNS` had a fault until 2026-12-28: a run whose offsets wrap around 4 GiB (an unbounded V#
indexed just under it) read the loads past the wrap as out of range, where each load by itself reads
from the V#'s start. Such a run now starts at the V#'s start, and its loads before the wrap give 0
(two conformance cases).

On by default for every game and system since 2026-12-28: `DS_BUF_RUNS` (3), `DS_MARK_RUNS`,
`DS_INFO_ONCE` and `DS_PT_INDEX32`; 0 turns one off. Together they took 130 to 111 ms of GPU work a
frame in a wide view of NBA 2K27 on an M4 Max, with the same picture. They have not been measured on
Vulkan.

The float conversions left to the card (bit 64, `DS_TR_NATIVE_FLOAT`'s 512) had no
`NoContraction` until 2026-12-19: Mesa then takes `float(int(x))` for a truncation
(`~i2f(f2i(a))`), and a NaN stays a NaN where the two instructions give 0. They carry it now, and
a set with the bit hashes anew. That day the rig saw square blocks in the picture with masks and
float on together, and none with waves alone; whether this was their cause was not yet settled.

`DS_NATIVE_MASKS` broke GTA VI's picture on the rig (2026-12-19: square blocks on the boat's deck
and on faces, with masks alone; waves alone and float alone were clean). Its long lane guards move
scalar instructions up past the vector instructions before them when those read nothing the scalar
writes, and that test knew SGPRs only: the condition code and VCC's zero flag are not SGPRs. 75 of
the title's 1,021 learned compute programs read the condition code in a vector instruction
(`s_bitcmp1_b32 s6, 10` ... `v_and_or_b32 v0, scc, v1, v0` ... `s_cmp_lg_u32 0, 0`: a draw's
flag bit merged into each pixel's word), and the later compare ran first: a whole wave took the
wrong flag. A scalar instruction now stays behind such a read. `DS_NATIVE_MASKS_PARTS` (1 ballot
masks, 2 bits read by inverse ballots, 4 the long guards) splits the switch for diagnosis.

That fault was real but not the deck's: masks alone stayed blocky on the rig with the fix
(2026-12-19, v183), so `DS_NATIVE_MASKS` stayed out of the set until 2026-12-31. Then, on the
rig's card and bundle x, eleven recorded dispatches of the boat scene wrote the same bytes with and
without it, and 12 turns with it on the standing boat show no blocks. What had made them, or what
took them away, was not found; `DS_NATIVE_MASKS=0` is the way back. What was known by December:
`conformance::masks` generates programs of compares, scalar mask code, selects, the condition code
read by vector code, EXEC narrowed and given back, branches, a waterfall, a loop lanes leave,
buffer loads and stores under EXEC, float compares with NaNs, counts, ranks and first lanes of
masks, in a random order from a seed, and checks a card against the interpreter. On the evo's
card (RADV, Strix Halo) every case translated with whole masks passes with masks alone and with
native waves and masks (302 of 302 in one wave, 302 of 302 in two; the switch changes every one
of those translations). So the deck's fault needs a construct the generator lacks (image
instructions, the ray instruction, which a long guard now holds, far longer programs) or the
rig's card; the rig owes the split by `DS_NATIVE_MASKS_PARTS` and the generator's run on its card.

The generator found two gaps of the default translation, both in the analysis that decides
whether a program reads lane masks as values (and so needs whole masks), both closed:
the condition code of a mask operation taken as data (`s_and_b64 s, mask, exec` then
`s_cselect` or `v_mov_b32 v, scc`: a lane alone has its own bit's, the wave's is of all lanes;
`DS_SCC_VALUES=0` is the old way; none of GTA VI's programs changes), and a mask counted after a
saveexec made it EXEC (`DS_EXEC_VALUES`, now on by default; the card's standing conformance
passes whole for the first time, 53 of 53; four small GTA VI programs change plan). What it
still shows wrong is known and left: a branch on VCC or the condition code over vector code is
taken by each lane for itself where a wave takes it as one (19 of 302 uncounted cases).
The lockstep census counts such branches (`wave_branches=`: on VCC or the condition code, lane
dependent to `uniform`): 610 of GTA VI's 1,023 learned compute programs have one, 133 of them
translated per lane. Read by hand they are of two forms, both right per lane: VCC is the EXEC
just narrowed (`s_cselect_b64 s32, exec, 0; s_mov_b64 vcc, s32; s_mov_b64 exec, s32;
s_cbranch_vccz`: the lane that leaves is off in the wave too), or the compare is of values every
lane holds alike though they sit in vector registers (a loop's counter, `v_cmp_ge_f32 vcc, s20,
v9; s_cbranch_vccz`). The generator's form, lanes that differ and vector code behind that all of
them run, no compiler's output had.

Review C30 (native waves: an EXEC widened in one block is forgotten in the next) is written as
`DS_WIDE_EXEC_BLOCKS` and off: closing it by pattern sends 350 (strict) or 239 (moves trusted as
restores) of GTA VI's 1,021 programs out of the native plan, 18 or 11 of the 45 heaviest. Their
loops set EXEC whole at the merge points of lane-dependent branches with first-lane reads behind;
no fault is known from it.

Three faults of the default translation in waves of 64, from the review (C33, C24, C34), each
with a conformance case that fails on a card without the fix (2026-12-20):
a 32-bit constant written to one half of EXEC (`s_mov_b32 exec_hi, 0`) changed all lanes or none
per lane (now sliced by half; `DS_EXEC_CONSTS=0` shows the fault);
`s_ff1` + `v_readlane` was taken for "the first lane of a mask" by shape, also of a plain number
(now the register must be proved a lane mask on every path, `ff1_of_masks`; `DS_FF1_PROVED=0`;
none of GTA VI's programs has one the proof refuses);
and a compute program in several waves of 64 read lanes within subgroups of 32, lane 63 as lane
31 of the reader's half (now translated again asking for subgroups of 64 where the device has
them; `DS_WAVE_SG_READS=0`). The last changes two GTA VI programs, one an f16 sum over a wave
that came out as twice its lower half's: their consumers' picture is not yet seen on the rig.

`DS_TR_PICK=<lo>-<hi>,...` (hex program addresses) finds the one program a switch breaks: of a
given set only the programs in the ranges keep native waves, native masks and the float
conversions (`DS_TR_PICK_BITS`: other bits), and translations are keyed by address meanwhile.

Two more bits are candidates not yet measured on the card. 1024: a store's write marks remember
the map word and the page the invocation marked last, so a run of stores into one record or one
list loads the map once per 128 bytes and the page's bit once a page, where each store loaded both
and waited for each. 2048: the words about a resource (bounds, address, mark word) are loaded
once, at the program's start, in programs short enough to read their header once.

`DS_SCALAR_READS` moves values into scalar registers, and more of them spill. (Measured below with
the fixed addresses of the time, which kept the addresses out of registers; they are gone, and
long programs that read their bases from the header keep scalar reads off.) Of 100 compute programs of 800
to 2,309 guest instructions (under the 3,000 where the header is read fresh), 50 spill scalar
registers by default, one of them 1,950 (a wave64 program of 1,907 instructions; the next 244);
with those two switches alone 58 spill and that one 2,921; with all eight switches 21 spill, the
highest 54, and that one none. The pair is not to be run without the rest.

`DS_NATIVE_WAVES` must refuse what a lane cannot know from its own bit: masks or EXEC counted,
computed with, stored, or made from a pattern of lanes. The conformance case "lanes swapped" found a
hole in that (a compare's mask counted after passing through a saveexec).

## Results

Before and after, the seven switches of the table all on; the 45 programs are the dearest with a
known specialization, the first 16 shown. Weighted by each program's share of the time on the card
before: instructions 0.83, vector arithmetic 0.72, vector memory 0.69 of what they were. These are
static counts with a made-up set of fixed addresses (as the compile bench had them then). **The time on the card is not measured yet.**

| program | instructions | vector arithmetic | vector memory | spilled SGPRs |
|---|---|---|---|---|
| 1071ac6400 | 4825 → 3831 | 2376 → 1500 | 152 → 91 | 0 → 0 |
| 1075defc00 | 97833 → 87764 | 42201 → 25559 | 4423 → 2872 | 320 → 149 |
| 107325a800 | 16698 → 15162 | 8462 → 6083 | 523 → 286 | 88 → 16 |
| 1073171e00 | 14138 → 14631 | 7076 → 4630 | 358 → 268 | 236 → 143 |
| 1075ec7a00 | 2415 → 1988 | 1233 → 947 | 117 → 74 | 0 → 0 |
| 1071cc4c00 | 5539 → 3860 | 2653 → 1906 | 241 → 164 | 20 → 0 |
| 1073868000 | 100730 → 82327 | 45373 → 35734 | 6055 → 2760 | 1374 → 1033 |
| 10730bb600 | 21265 → 15059 | 8849 → 7770 | 645 → 562 | 299 → 23 |
| 1073afd600 | 101030 → 81969 | 45807 → 35348 | 6032 → 2746 | 1383 → 1018 |
| 1072080800 | 22839 → 16898 | 8694 → 5891 | 985 → 760 | 721 → 120 |
| 1071ddd200 | 51554 → 45797 | 22867 → 20013 | 2802 → 2542 | 0 → 0 |
| 1071d6fa00 | 3110 → 1791 | 1797 → 976 | 69 → 50 | 0 → 0 |
| 10743bde00 | 90968 → 78950 | 42928 → 34205 | 3477 → 2632 | 1564 → 803 |
| 1071d48800 | 17196 → 15167 | 8417 → 7151 | 795 → 719 | 0 → 0 |
| 10731e4800 | 7043 → 5747 | 2070 → 1396 | 1255 → 1126 | 25 → 0 |
| 1073167a00 | 11466 → 12683 | 6012 → 3885 | 300 → 213 | 221 → 117 |
