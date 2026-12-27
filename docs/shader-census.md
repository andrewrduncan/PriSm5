# Saved shader inventory

Build `cargo build --release -p rdna --example census` and pass saved
`shader-specs.code` files or raw shader `.bin` files to `census`. It opens inputs
read-only and writes a TSV to stdout and totals to stderr. Keep corpus files and
reports outside the repository. On the shared machine, use the normal container
build wrapper and turn lock for building and running it.

Records are checked against the runtime's saved-code hash and deduplicated across
all input stores. An invalid or truncated record fails the run rather than
silently changing its denominator. Decode failures appear in the totals.

Each row counts distinct programs containing an encoding, opcode, and operand
signature. The signature retains literal presence, raw vector source classes,
SDWA/DPP controls, VOP3 modifiers, packed controls and scalar destination classes.
Register numbers and immediate values are not separate forms. The three raw
VOP3 source slots include unused slots; this is not an arity analysis. Memory
addressing flags and scalar source classes are not yet separated. Modifier control
words are hexadecimal field signatures, not program bytes.

Sibling `.txt` recipes supply recorded wave sizes. A program can appear in both
wave columns; neither column is inferred from code. Programs without a recipe
are counted as unknown. Raw frame capture metadata is not joined yet.

`opcode_in_case` and `form_in_case` mean structural presence in decoded
conformance programs, including their setup instructions. They do not prove a
case checks that instruction's result. Wave size is reported separately and is
not included in structural case matching.

The interpreter column uses the coverage module's synthetic **base** instruction
probe. It says nothing about the observed operands or whole program. Probes run
in child processes because a release panic can abort rather than unwind;
`probe-crashed` is inconclusive. Disable core dumps when scanning a large corpus.
Pixel-only instructions are n/a. A successful census is not a card correctness
check or a dynamic frequency measurement.

Pass `--users=s_wqm_b32,s_wqm_b64` before the input paths to list each
distinct matching program by hash, operation and first input path instead of
producing form rows. This mode skips the interpreter probes.
