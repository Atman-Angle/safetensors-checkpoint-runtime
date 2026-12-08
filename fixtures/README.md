'# Fixture conventions

Fixtures will be generated from Python `safetensors` and NumPy with a pinned environment. Each fixture records its source parameters, expected tensor metadata, expected raw ranges, and reference values.

Required fixture groups include valid single-file checkpoints, valid sharded checkpoints, truncation, malformed JSON, duplicate keys, unsafe shard names, invalid offsets, resource limits, unknown dtypes, scalar tensors, and contract mismatches.

Large model weights are not committed. The test harness should download or generate them explicitly and record a content hash.
'
