# Session purpose and executable tool hooks

Ordinary Linux and Windows starts use `player` purpose. Camera observers, self-play hooks,
benchmarks and diagnostic hooks (including DS_TEXT_HOOK) are not installed in those starts, even if a diagnosis variable
is inherited or present in diagnostics.txt. The engine map's hooks are among them: only
censuses read what they note. Runtime repairs retain their existing policy.

For an explicit tool run, pass `--session-purpose diagnosis` or `--session-purpose benchmark`
to prism5. Existing diagnosis variables then select the tools as before. A control file,
headless/offscreen rendering, or an environment variable alone does not select tool purpose.
The purpose is fixed before module loading; a later control command cannot add a missing hook.

Validated `--prepare-play` children and Linux relay self-play select `preparation` automatically.
`--session-purpose player` together with self-play is rejected. The outer Prepare shaders
process needs no extra argument; its self-play children choose their purpose themselves.

This policy applies to the native x86 executable hooks in titlefix. The separate arm64
translation-pack hooks are outside this change. It does not disable runtime correctness
repairs, change the shader translator, or claim that all game-specific behavior is gone.
