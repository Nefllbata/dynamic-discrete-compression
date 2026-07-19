# Discrete Token Codec Implementation Plan

**Goal:** Serialize CA-CFRVQ's variable-size discrete tokens and reconstruct
images from them without executing the encoder or gate.

1. Add failing codec tests for packet round trips, invalid files, logical bit
   accounting, and an encoder/gate-disabled decode path.
2. Implement the immutable NPZ packet format, validation, stable token names,
   and separate logical/serialized bitrate reporting.
3. Add strict model hashing plus `encode_to_tokens` and `decode_tokens` to the
   adaptive model.  Keep the frozen forward API unchanged.
4. Implement encode/decode CLIs using existing config/checkpoint/model helpers
   and deterministic image preprocessing.
5. Document the format, run focused tests, run a CPU CLI smoke round trip, and
   run the complete regression suite.

**Verification:** The tests must prove a decoded packet is independent from
both the encoder and gate, while the full project regression remains green.
