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

## Switches

| switch | what it does |
|---|---|
| `DS_WATCHDOG_SGPRS=0` | the watchdog's record without SGPRs (its report then shows none) |
| `DS_NATIVE_WAVES=1` | a wave that is one subgroup runs on the card's EXEC; relative reads by a tree of scalar branches |
| `DS_NATIVE_MASKS=1` | programs that stay in lockstep, with waves as subgroups: whole masks, inverse ballots, longer lane guards |
| `DS_TR_NATIVE_FLOAT=1023` | adds bit 512 (conversions) to the default parts |
| `DS_UNDEF_REGS=1` | VGPRs of compute programs start without a value instead of zero |

`DS_NATIVE_WAVES` must refuse what a lane cannot know from its own bit: masks or EXEC counted,
computed with, stored, or made from a pattern of lanes. The conformance case "lanes swapped" found a
hole in that (a compare's mask counted after passing through a saveexec).

## Results

See the table at the end of this note's commit; taken with the LOD statistics off, as seven of eight
dispatches run.
