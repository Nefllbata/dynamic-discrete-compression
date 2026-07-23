# Canonical inference

Training may use AMP.  Official CA-CFRVQ threshold calibration, token encoding,
and report evaluation may not: they use the `canonical` FP32 profile.

Canonical inference disables autocast and TF32, enables deterministic PyTorch
algorithms, sets deterministic cuDNN behavior, and processes each input image
as a complete microbatch of one.  Therefore an outer DataLoader batch size does
not alter an image's TokenPacket for a fixed checkpoint, software stack, and
hardware environment.  CUDA invocations require:

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python encode.py --inference-profile canonical ...
```

The decoder can still be batched for exploratory display.  Official packet
quality checks instead decode the saved TokenPackets with the canonical B=1
path and verify equality with the direct canonical reconstruction.  `fast`
mode is deliberately non-official: it can use ordinary external batches,
hardware TF32, and configured AMP, and its output directory must be labelled
`fast` or `noncanonical`.

The guarantee is intentionally local.  It does not claim bitwise equality
across PyTorch releases, GPUs, or CPU versus GPU.  The cost is throughput: one
full encoder/quantizer/gate pass per image.  Record `fast` and canonical
images/s plus peak CUDA memory with each audit rather than hiding that
engineering trade-off.

Schema-v2 `threshold_calibration.json` records the exact hexadecimal threshold,
comparison operator, score-domain, checkpoint/model/manifest hashes, canonical
profile, and transformed validation score-set hash.  Official `metrics.json`
records `metric_source="token_packet_decode"`, the packet-set semantic hash,
and direct-vs-packet maximum error.  Semantic hashes cover TokenPacket fields;
they never compare raw NPZ ZIP bytes.
