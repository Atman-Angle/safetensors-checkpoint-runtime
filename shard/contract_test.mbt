///|
test "E-06 locates required and extra tensors from the index, with header reads only" {
  let resolver = TestResolver::new(two_shards())
  let checkpoint = @shard.ShardedCheckpoint::open(
    @source.BytesSource::new(index_valid()),
    resolver,
    cache_limits={ max_shards: 0UL, max_total_file_bytes: 0UL, },
  )
  let total = shard_one_data_offset() + shard_two_data_offset()
  let budget : @format.ReadBudget = {
    max_range_bytes: total,
    max_total_bytes: total,
  }
  let contract = @contract.Contract::new([
    @contract.TensorRequirement::new("gamma", F16, [1UL, 1UL]),
    @contract.TensorRequirement::new("missing", U8, []),
    @contract.TensorRequirement::new("alpha", F32, [2UL]),
  ])
  let report = checkpoint.check_contract(contract, policy=WarnExtra, budget~)
  assert_false(report.is_success())
  assert_true(report.validation_error is None)
  assert_eq(report.missing.map(item => (item.entry, item.requirement.name)), [
    (1, "missing"),
  ])
  assert_eq(report.dtype_mismatches.length(), 1)
  let dtype = report.dtype_mismatches[0]
  assert_eq((dtype.name, dtype.shard), ("gamma", Some(shard_two_name)))
  assert_true((dtype.expected, dtype.actual) is (F16, F32))
  assert_eq(report.shape_mismatches.length(), 1)
  let shape = report.shape_mismatches[0]
  assert_eq((shape.name, shape.shard), ("gamma", Some(shard_two_name)))
  assert_eq((shape.expected, shape.actual), ([1UL, 1UL], [1UL]))
  assert_eq(report.extra_warnings.map(item => (item.name, item.shard)), [
    ("beta", Some(shard_one_name)),
    ("delta", Some(shard_two_name)),
  ])
  assert_eq(report.extra_errors, [])
  assert_eq(resolver.opened, [shard_one_name, shard_two_name])
  for
    (name, data_offset) in [
      (shard_one_name, shard_one_data_offset()),
      (shard_two_name, shard_two_data_offset()),
    ] {
    guard resolver.shards.get(name) is Some(source) else {
      fail("missing test source")
    }
    let expected : Array[@testsupport.RangeRead] = [
      { offset: 0UL, requested: 8UL, returned: 8UL, },
      {
        offset: 8UL,
        requested: data_offset - 8UL,
        returned: data_offset - 8UL,
      },
    ]
    assert_eq(source.reads(), expected)
  }
}

///|
test "E-06 reports missing shards and inconsistent mappings as structured validation errors" {
  let contract = @contract.Contract::new([
    @contract.TensorRequirement::new("gamma", F32, [1UL]),
  ])
  let missing_shard = @shard.ShardedCheckpoint::open(
    @source.BytesSource::new(index_valid()),
    TestResolver::new(Map([(shard_one_name, shard_one())])),
  ).check_contract(contract)
  assert_false(missing_shard.is_success())
  guard missing_shard.validation_error
    is Some(@shard.Index(@index.MissingShard(tensor~, shard~))) else {
    fail("expected a structured missing shard error")
  }
  assert_eq((tensor, shard), ("gamma", shard_two_name))
  assert_eq(missing_shard.missing, [])

  let wrong_mapping = @shard.ShardedCheckpoint::open(
    @source.BytesSource::new(index_with_unknown_tensor()),
    TestResolver::new(two_shards()),
  ).check_contract(contract)
  guard wrong_mapping.validation_error
    is Some(@shard.Index(@index.MissingFromShard(tensor~, shard~))) else {
    fail("expected a structured missing mapping error")
  }
  assert_eq((tensor, shard), ("epsilon", shard_one_name))

  let unindexed = @shard.ShardedCheckpoint::open(
    @source.BytesSource::new(index_without_delta()),
    TestResolver::new(two_shards()),
  ).check_contract(contract, policy=WarnExtra)
  guard unindexed.validation_error
    is Some(@shard.Index(@index.MissingFromIndex(tensor~, shard~))) else {
    fail("expected a structured unindexed tensor error")
  }
  assert_eq((tensor, shard), ("delta", shard_two_name))
  assert_eq(unindexed.extra_warnings, [])
}

///|
test "E-06 reports remaining budget at the failing shard and allows a fresh retry" {
  let resolver = TestResolver::new(two_shards())
  let checkpoint = open_valid(resolver)
  let contract = @contract.Contract::new([
    @contract.TensorRequirement::new("alpha", F16, [2UL]),
  ])
  let report = checkpoint.check_contract(contract, budget={
    max_range_bytes: shard_one_data_offset(),
    max_total_bytes: shard_one_data_offset() + 9UL,
  })
  assert_false(report.is_success())
  guard report.validation_error
    is Some(
      @shard.ShardFormat(
        shard~,
        tensor~,
        error=@format.Limit(resource~, maximum~, ..),
      ),
    ) else {
    fail("expected a structured shard budget error")
  }
  assert_eq(
    (shard, tensor, resource, maximum),
    (shard_two_name, "gamma", "total bytes", 9UL),
  )
  assert_eq(resolver.opened, [shard_one_name])
  assert_eq(report.dtype_mismatches, [])
  let retry = checkpoint.check_contract(contract)
  assert_true(retry.validation_error is None)
  assert_eq(retry.dtype_mismatches.length(), 1)
  assert_eq(resolver.opened, [shard_one_name, shard_one_name, shard_two_name])
}

///|
test "E-06 preserves the explicit option for larger exporter totals" {
  let checkpoint = @shard.ShardedCheckpoint::open(
    @source.BytesSource::new(index_with_total(20UL)),
    TestResolver::new(two_shards()),
  )
  let contract = @contract.Contract::new([
    @contract.TensorRequirement::new("alpha", F32, [2UL]),
    @contract.TensorRequirement::new("gamma", F32, [1UL]),
  ])
  let strict = checkpoint.check_contract(contract)
  assert_false(strict.is_success())
  assert_true(
    strict.validation_error
    is Some(@shard.Index(@index.TotalSizeMismatch(declared=20UL, actual=19UL))),
  )
  assert_true(
    checkpoint
    .check_contract(contract, allow_larger_declared_total=true)
    .is_success(),
  )
}

///|
test "E-06 reports mismatches in contract order across shards and repeated entries" {
  let resolver = TestResolver::new(two_shards())
  let checkpoint = open_valid(resolver)
  let contract = @contract.Contract::new([
    @contract.TensorRequirement::new("gamma", BF16, []),
    @contract.TensorRequirement::new("alpha", I16, [1UL, 2UL]),
    @contract.TensorRequirement::new("gamma", U8, [2UL]),
  ])
  let report = checkpoint.check_contract(contract)
  assert_false(report.is_success())
  assert_true(report.validation_error is None)
  assert_eq(report.missing, [])
  let expected = [
    (0, "gamma", Some(shard_two_name)),
    (1, "alpha", Some(shard_one_name)),
    (2, "gamma", Some(shard_two_name)),
  ]
  assert_eq(
    report.dtype_mismatches.map(item => (item.entry, item.name, item.shard)),
    expected,
  )
  assert_eq(
    report.shape_mismatches.map(item => (item.entry, item.name, item.shard)),
    expected,
  )
  assert_eq(report.shape_mismatches.map(item => item.expected), [
    [],
    [1UL, 2UL],
    [2UL],
  ])
  assert_eq(resolver.opened, [shard_one_name, shard_two_name])
}

///|
struct HeaderOnlySource {
  inner : &@source.ByteSource
  header_end : UInt64
}

///|
fn HeaderOnlySource::new(header : Bytes) -> HeaderOnlySource {
  let bytes = checkpoint_bytes(header, b"")
  {
    inner: @source.BytesSource::new(bytes),
    header_end: bytes.length().to_uint64(),
  }
}

///|
impl @source.ByteSource for HeaderOnlySource with fn size(self) {
  Ok(self.header_end + 0x8000_0000_0000_0000UL)
}

///|
impl @source.ByteSource for HeaderOnlySource with fn read_range(
  self,
  offset,
  count,
) {
  self.inner.read_range(offset, count)
}

///|
impl @source.ByteSource for HeaderOnlySource with fn read_range_into(
  self,
  offset,
  count,
  destination,
) {
  self.inner.read_range_into(offset, count, destination)
}

///|
struct LargeShardResolver {
  sources : Map[String, HeaderOnlySource]
}

///|
#warnings("-result_error_return")
impl @shard.ShardResolver for LargeShardResolver with fn open_shard(self, name) {
  match self.sources.get(name) {
    Some(source) => Ok(source)
    None => Err(@shard.Missing(shard=name))
  }
}

///|
test "E-06 reports the tensor and shard that overflow the mapped payload total" {
  // The source supplies only the prefix and header. A payload read fails.
  let resolver : LargeShardResolver = {
    sources: Map([
      (
        "a.safe",
        HeaderOnlySource::new(
          b"{\"a\":{\"dtype\":\"U8\",\"shape\":[9223372036854775808],\"data_offsets\":[0,9223372036854775808]}}",
        ),
      ),
      (
        "b.safe",
        HeaderOnlySource::new(
          b"{\"b\":{\"dtype\":\"U8\",\"shape\":[9223372036854775808],\"data_offsets\":[0,9223372036854775808]}}",
        ),
      ),
    ]),
  }
  let index = @source.BytesSource::new(
    b"{\"metadata\":{\"total_size\":18446744073709551615},\"weight_map\":{\"a\":\"a.safe\",\"b\":\"b.safe\"}}",
  )
  let checkpoint = @shard.ShardedCheckpoint::open(index, resolver)
  let contract = @contract.Contract::new([
    @contract.TensorRequirement::new("a", F32, []),
  ])
  let report = checkpoint.check_contract(contract)
  assert_false(report.is_success())
  assert_eq(report.validation_location, Some({ tensor: "b", shard: "b.safe", }))
  assert_eq(report.dtype_mismatches, [])
  assert_eq(report.shape_mismatches, [])
  let consistency_error = Ok(checkpoint.check_consistency()) catch {
    error => Err(error)
  }
  let reason = "sum of mapped payload bytes exceeds UInt64"
  assert_true(
    report.validation_error
    is Some(
      @shard.Index(@index.InvalidIndex(field="total_size", reason=reported)),
    ) &&
    reported == reason,
  )
  assert_true(
    consistency_error
    is Err(
      @shard.Index(@index.InvalidIndex(field="total_size", reason=reported)),
    ) &&
    reported == reason,
  )
}
