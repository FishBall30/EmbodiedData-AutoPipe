# Relative-depth extreme-value development probe

This is a transcription of an actual `exec_command` tool response (chunk
`17f34e`). The probe was executed before the numerical-boundary correction.
It demonstrated nonfinite normalization/median outputs from finite float64
inputs and silent coercion of mixed boolean/numeric input.

The original process did not separately save stdout/stderr files. The combined
tool-return text is preserved in `tool_return_combined.txt`; it is not claimed
to be the original raw stream bytes. Exact execution wall timestamps and stream
byte hashes are unknown. Exit code and the actual command are retained in
`probe.json`. The probe was not rerun to fabricate a pre-fix result.

The subsequent source correction and its regression tests belong to the main
Day 5 development/formal evidence, not to this historical transcription.
