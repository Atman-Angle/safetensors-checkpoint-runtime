///|
fn requirements() -> @contract.Contract {
  @contract.Contract::new([
    @contract.TensorRequirement::new("scalar", F32, []),
    @contract.TensorRequirement::new("matrix", F16, [2UL, 2UL]),
    @contract.TensorRequirement::new("bf16", BF16, [3UL]),
  ])
}

///|
fn decoded(spec : @format.TensorSpec, bytes : Bytes) -> Array[UInt32] raise {
  let values = FixedArray::make(spec.element_count.to_int(), 0.0F)
  let result = @decode.decode_into(spec.dtype, bytes[:], values)
  assert_true(result is Ok(count) && count == values.length())
  [
    for value in values => value.reinterpret_as_uint()
  ]
}

///|
fn compare_descriptor(
  spec : @format.TensorSpec,
  dtype : @format.DType,
  shape : Array[UInt64],
  offset : UInt64,
  length : UInt64,
  elements : UInt64,
) -> Unit raise {
  assert_true(spec.dtype == dtype)
  assert_eq(spec.shape(), shape)
  assert_eq(spec.data_offset, offset)
  assert_eq(spec.byte_length, length)
  assert_eq(spec.element_count, elements)
}

///|
test "P-01 named read and P-05 exact single-file metadata, report, bytes and floats" {
  let source = @testsupport.RecordingSource::new(
    @source.BytesSource::new(single_file()),
  )
  let checkpoint = @runtime.Checkpoint::open(source)
  let matrix = checkpoint.tensor("matrix")
  compare_descriptor(matrix, F16, [2UL, 2UL], 10UL, 8UL, 4UL)
  compare_descriptor(checkpoint.tensor("scalar"), F32, [], 0UL, 4UL, 1UL)
  compare_descriptor(checkpoint.tensor("bf16"), BF16, [3UL], 4UL, 6UL, 3UL)
  let contract = checkpoint.check_contract(requirements(), policy=RejectExtra)
  assert_true(contract.is_success())
  assert_true(contract.validation_error is None)
  assert_eq(contract.missing.length(), 0)
  assert_eq(contract.dtype_mismatches.length(), 0)
  assert_eq(contract.shape_mismatches.length(), 0)
  assert_eq(contract.extra_errors.length(), 0)
  assert_eq(contract.extra_warnings.length(), 0)
  let observed = checkpoint.read_raw("matrix")
  assert_eq(observed, b"\x00\x3c\x00\xc0\x00\x38\x00\x80")
  assert_eq(decoded(matrix, observed), matrix_words())
  let offset = checkpoint.header.layout.data_offset
  assert_eq(source.reads(), [
    { offset: 0UL, requested: 8UL, returned: 8UL, },
    { offset: 8UL, requested: offset - 8UL, returned: offset - 8UL, },
    { offset: offset + 10UL, requested: 8UL, returned: 8UL, },
  ])
  assert_eq(source.stats(), {
    range_reads: 3UL,
    requested_bytes: offset + 8UL,
    returned_bytes: offset + 8UL,
  })
  assert_eq(
    decoded(checkpoint.tensor("scalar"), checkpoint.read_raw("scalar")),
    scalar_words(),
  )
  assert_eq(
    decoded(checkpoint.tensor("bf16"), checkpoint.read_raw("bf16")),
    bf16_words(),
  )
}

///|
struct Resolver {
  opened : Array[String]
  first : @testsupport.RecordingSource
  second : @testsupport.RecordingSource
}

///|
#warnings("-result_error_return")
impl @shard.ShardResolver for Resolver with fn open_shard(self, name) {
  self.opened.push(name)
  match name {
    "weights-01.safetensors" => Ok(self.first)
    "weights-02.safetensors" => Ok(self.second)
    _ => Err(@shard.Missing(shard=name))
  }
}

///|
test "P-02 lazily opens the target shard and locates missing names, P-05 sharded report" {
  let resolver : Resolver = {
    opened: [],
    first: @testsupport.RecordingSource::new(
      @source.BytesSource::new(shard_one()),
    ),
    second: @testsupport.RecordingSource::new(
      @source.BytesSource::new(shard_two()),
    ),
  }
  let checkpoint = @shard.ShardedCheckpoint::open(
    @source.BytesSource::new(shard_index()),
    resolver,
  )
  assert_eq(resolver.opened.length(), 0)
  assert_eq(checkpoint.index.shard_of("bf16"), Some("weights-02.safetensors"))
  let target = checkpoint.tensor("bf16")
  compare_descriptor(target, BF16, [3UL], 0UL, 6UL, 3UL)
  assert_eq(resolver.opened, ["weights-02.safetensors"])
  let payload = checkpoint.read_raw("bf16")
  assert_eq(payload, b"\x80\x3f\x20\xc0\x01\x00")
  assert_eq(decoded(target, payload), bf16_words())
  assert_true(resolver.first.reads().is_empty())
  let metadata_bytes = shard_two().length().to_uint64() - 6UL
  assert_eq(resolver.second.reads(), [
    { offset: 0UL, requested: 8UL, returned: 8UL, },
    {
      offset: 8UL,
      requested: metadata_bytes - 8UL,
      returned: metadata_bytes - 8UL,
    },
    { offset: metadata_bytes, requested: 6UL, returned: 6UL, },
  ])
  try {
    ignore(checkpoint.tensor("absent"))
    fail("missing name succeeded")
  } catch {
    @shard.TensorNotFound(tensor="absent") => ()
    error => raise error
  }
  assert_eq(resolver.opened, ["weights-02.safetensors"])
  let report = checkpoint.check_contract(requirements(), policy=RejectExtra)
  assert_true(report.is_success())
  assert_true(report.validation_error is None)
  assert_eq(report.missing.length(), 0)
  assert_eq(report.dtype_mismatches.length(), 0)
  assert_eq(report.shape_mismatches.length(), 0)
  assert_eq(report.extra_warnings.length(), 0)
  assert_eq(report.extra_errors.length(), 0)
  assert_eq(resolver.opened, [
    "weights-02.safetensors", "weights-01.safetensors",
  ])
  assert_eq(
    resolver.first.stats().returned_bytes,
    shard_one().length().to_uint64() - 12UL,
  )
  assert_eq(resolver.second.stats().range_reads, 3UL)
}

///|
test "P-04 payload budgets stop before forwarding the rejected range" {
  let source = @testsupport.RecordingSource::new(
    @source.BytesSource::new(single_file()),
  )
  let checkpoint = @runtime.Checkpoint::open(source)
  let offset = checkpoint.header.layout.data_offset
  try {
    ignore(
      checkpoint.read_raw("matrix", budget={
        max_range_bytes: 7UL,
        max_total_bytes: 100UL,
      }),
    )
    fail("oversized range succeeded")
  } catch {
    @runtime.Limit(
      resource="range bytes",
      actual=8UL,
      maximum=7UL,
      tensor="matrix",
      stats~,
    ) => {
      assert_eq(stats.range_reads, 0UL)
      assert_eq(source.stats().range_reads, 2UL)
    }
    error => raise error
  }
  let seen = []
  try {
    ignore(
      checkpoint.read_all((spec, _) => seen.push(spec.name), budget={
        max_range_bytes: 10UL,
        max_total_bytes: 9UL,
      }),
    )
    fail("oversized cumulative read succeeded")
  } catch {
    @runtime.Limit(
      resource="total bytes",
      actual=10UL,
      maximum=9UL,
      tensor="bf16",
      stats~,
    ) => {
      assert_eq(stats.range_reads, 1UL)
      assert_eq(stats.requested_bytes, 4UL)
      assert_eq(stats.returned_bytes, 4UL)
    }
    error => raise error
  }
  assert_eq(seen, ["scalar"])
  assert_eq(source.reads()[2], { offset, requested: 4UL, returned: 4UL, })
  assert_eq(source.stats().range_reads, 3UL)
}
