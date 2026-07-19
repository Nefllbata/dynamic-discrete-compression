# Discrete Token Codec Design

## Scope

Add a portable, per-image representation for `AdaptiveCFRVQ` without changing
`AdaptiveOutput` or `AdaptiveCFRVQ.forward`.  A packet contains only coarse
code IDs, a packed coarse-group mask, selected fine residual code IDs, fixed
geometry metadata, and a deterministic model fingerprint.  It never stores an
input image, encoder feature, gate activation, or quantized floating tensor.

## Packet and validation

`compression.format.TokenPacket` is an immutable dataclass whose arrays use
canonical dtypes: `uint16` for version, codebooks, and index grids, `uint8` for
the 8-by-8 geometry and `np.packbits` mask.  The model hash is a fixed-width
Unicode scalar.  Serialization uses `np.savez`; loading always passes
`allow_pickle=False`.

The 64 group mask is flattened row-major and packed with explicitly selected
big-endian bit ordering.  Fine IDs are emitted row-major by coarse group, with
each selected group contributing `(0,0), (0,1), (1,0), (1,1)` from its 2-by-2
fine window.  Validation rejects unknown versions, malformed geometry, index
range violations, masks of the wrong packed length, and a fine-ID length that
does not equal four times the number of selected groups.

## Independent decoding

`encode_to_tokens` temporarily uses evaluation mode and no gradients, so token
creation does not mutate either EMA table.  It may run the encoder, coarse
head, gate, and quantizers.  `decode_tokens` may only perform codebook lookup,
coarse upsampling, mask unpacking, residual-grid assembly, and decoding.  It
does not reference or invoke `encoder`, `coarse_head`, `gate`, or `forward`.

The fingerprint hashes structural fields and the sorted state tensors of the
decoder, the coarse/fine embedding tables, and the coarse upsampler.  Thus a
loaded checkpoint changes the fingerprint through its model parameters without
including its machine-specific path.  Packet decoding verifies the fingerprint
strictly.  The CLI escape hatch logs a warning then replaces only the expected
hash in an immutable packet copy before the strict model method is called.

## Accounting and CLIs

`compression.bitrate` separately reports logical core bits and serialized
container bytes.  For K=512, a zero-fine packet has `(64 * 9) + 64 = 640` core
bits; a full-fine packet has `(64 * 9) + (256 * 9) + 64 = 2944` core bits.
NPZ bytes include ZIP and metadata overhead and are never presented as the
theoretical token cost.

The encode CLI applies the existing deterministic evaluation transform, writes
one NPZ per source image plus CSV accounting.  The decode CLI restores a
compatible model checkpoint, decodes NPZ files without loading source images,
and writes PNGs plus a CSV summary.

## Tests

Round-trip tests compare in-memory and reload decoding, inspect NPZ dtypes,
and exercise zero/full masks and malformed packets.  Independent-decoder tests
replace `encoder.forward` and `gate.forward` with failures after encoding; the
decode path must still succeed.
