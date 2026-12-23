///|
let shard_one_name : String = "model-00001-of-00002.safetensors"

///|
let shard_two_name : String = "model-00002-of-00002.safetensors"

///|
fn checkpoint_bytes(header : Bytes, payload : Bytes) -> Bytes {
  let length = header.length().to_uint64()
  let prefix = Array::makei(8, index => (length >> (index * 8)).to_byte())
  Bytes::from_array(prefix[:]) + header + payload
}

///|
fn shard_one_header() -> Bytes {
  b"{\"alpha\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}," +
  b"\"beta\":{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[8,11]}}"
}

///|
fn shard_one() -> Bytes {
  checkpoint_bytes(
    shard_one_header(),
    b"\x00\x00\x80\x3f\x00\x00\x00\x40\x11\x22\x33",
  )
}

///|
fn shard_two_header() -> Bytes {
  b"{\"gamma\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}," +
  b"\"delta\":{\"dtype\":\"I16\",\"shape\":[2],\"data_offsets\":[4,8]}}"
}

///|
fn shard_two() -> Bytes {
  checkpoint_bytes(shard_two_header(), b"\x00\x00\xa0\x3f\x01\x00\x02\x00")
}

///|
// The absolute offset of the payload section, derived from the header length.
fn shard_two_data_offset() -> UInt64 {
  8UL + shard_two_header().length().to_uint64()
}

///|
fn shard_one_data_offset() -> UInt64 {
  8UL + shard_one_header().length().to_uint64()
}

///|
fn index_valid() -> Bytes {
  b"{\"metadata\":{\"total_size\":19},\"weight_map\":{" +
  b"\"alpha\":\"model-00001-of-00002.safetensors\"," +
  b"\"beta\":\"model-00001-of-00002.safetensors\"," +
  b"\"gamma\":\"model-00002-of-00002.safetensors\"," +
  b"\"delta\":\"model-00002-of-00002.safetensors\"}}"
}

///|
// Maps alpha, beta and gamma. Shard two also holds delta, which no entry maps.
fn index_without_delta() -> Bytes {
  b"{\"metadata\":{\"total_size\":15},\"weight_map\":{" +
  b"\"alpha\":\"model-00001-of-00002.safetensors\"," +
  b"\"beta\":\"model-00001-of-00002.safetensors\"," +
  b"\"gamma\":\"model-00002-of-00002.safetensors\"}}"
}

///|
// Maps epsilon to shard one, which does not declare it.
fn index_with_unknown_tensor() -> Bytes {
  b"{\"metadata\":{\"total_size\":19},\"weight_map\":{" +
  b"\"alpha\":\"model-00001-of-00002.safetensors\"," +
  b"\"epsilon\":\"model-00001-of-00002.safetensors\"}}"
}

///|
// Maps alpha to shard two while shard one also declares it.
fn index_with_mismatch() -> Bytes {
  b"{\"metadata\":{\"total_size\":19},\"weight_map\":{" +
  b"\"alpha\":\"model-00002-of-00002.safetensors\"," +
  b"\"beta\":\"model-00001-of-00002.safetensors\"," +
  b"\"gamma\":\"model-00002-of-00002.safetensors\"}}"
}

///|
fn index_with_total(total : UInt64) -> Bytes {
  b"{\"metadata\":{\"total_size\":" +
  @utf8.encode(total.to_string()) +
  b"},\"weight_map\":{" +
  b"\"alpha\":\"model-00001-of-00002.safetensors\"," +
  b"\"beta\":\"model-00001-of-00002.safetensors\"," +
  b"\"gamma\":\"model-00002-of-00002.safetensors\"," +
  b"\"delta\":\"model-00002-of-00002.safetensors\"}}"
}

///|
// Escapes the backslashes and quotes of a shard name for JSON.
fn json_name(name : String) -> Bytes {
  let mut escaped = ""
  for index in 0..<name.length() {
    let unit = name.get(index).unwrap_or(0)
    if unit == 0x5c || unit == 0x22 {
      escaped = escaped + "\\"
    }
    escaped = escaped + name[index:index + 1].to_owned()
  }
  @utf8.encode(escaped)
}

///|
fn index_with_shard(shard : String) -> Bytes {
  b"{\"metadata\":{\"total_size\":8},\"weight_map\":{\"alpha\":\"" +
  json_name(shard) +
  b"\"}}"
}

///|
// Shard two also declares alpha, which the mismatch index maps here.
fn shard_two_with_alpha() -> Bytes {
  checkpoint_bytes(
    b"{\"alpha\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}," +
    b"\"gamma\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[8,12]}}",
    b"\x00\x00\x80\x3f\x00\x00\x00\x40\x00\x00\xa0\x3f",
  )
}

///|
fn two_shards() -> Map[String, Bytes] {
  Map([(shard_one_name, shard_one()), (shard_two_name, shard_two())])
}

///|
struct TestResolver {
  shards : Map[String, @testsupport.RecordingSource]
  opened : Array[String]
  refuse : Array[String]
}

///|
fn TestResolver::new(shards : Map[String, Bytes]) -> TestResolver {
  let sources = Map([])
  for name, bytes in shards {
    sources[name] = @testsupport.RecordingSource::new(
      @source.BytesSource::new(bytes),
    )
  }
  { shards: sources, opened: [], refuse: [], }
}

///|
#warnings("-result_error_return")
impl @shard.ShardResolver for TestResolver with fn open_shard(self, name) {
  self.opened.push(name)
  if self.refuse.contains(name) {
    return Err(@shard.ResolveError::Failed(shard=name, reason="refused"))
  }
  match self.shards.get(name) {
    Some(source) => Ok(source)
    None => Err(@shard.ResolveError::Missing(shard=name))
  }
}

///|
#warnings("-result_error_return")
fn open_result(
  index : Bytes,
  resolver : TestResolver,
  budget~ : @format.ReadBudget = @format.ReadBudget::default(),
) -> Result[@shard.ShardedCheckpoint, @shard.ShardError] {
  Ok(
    @shard.ShardedCheckpoint::open(
      @source.BytesSource::new(index),
      resolver,
      budget~,
    ),
  ) catch {
    error => Err(error)
  }
}

///|
fn open_valid(
  resolver : TestResolver,
) -> @shard.ShardedCheckpoint raise @shard.ShardError {
  @shard.ShardedCheckpoint::open(
    @source.BytesSource::new(index_valid()),
    resolver,
  )
}

///|
test "D-01 locates a named tensor in its shard and reads its payload" {
  let resolver = TestResolver::new(two_shards())
  let index_source = @testsupport.RecordingSource::new(
    @source.BytesSource::new(index_valid()),
  )
  let checkpoint = @shard.ShardedCheckpoint::open(index_source, resolver)
  let spec = checkpoint.tensor("gamma")
  assert_eq(
    (spec.name, spec.data_offset, spec.byte_length, spec.element_count),
    ("gamma", 0UL, 4UL, 1UL),
  )
  assert_eq(checkpoint.read_raw("gamma"), b"\x00\x00\xa0\x3f")
  assert_eq(checkpoint.read_raw("beta"), b"\x11\x22\x33")
  assert_eq(resolver.opened, [shard_two_name, shard_one_name])
  let size = index_valid().length().to_uint64()
  let expected_index_read : Array[@testsupport.RangeRead] = [
    { offset: 0UL, requested: size, returned: size, },
  ]
  assert_eq(index_source.reads(), expected_index_read)
  let two = resolver.shards.get(shard_two_name).unwrap()
  let data_offset = shard_two_data_offset()
  let expected_two : Array[@testsupport.RangeRead] = [
    { offset: 0UL, requested: 8UL, returned: 8UL, },
    { offset: 8UL, requested: data_offset - 8UL, returned: data_offset - 8UL, },
    { offset: data_offset, requested: 4UL, returned: 4UL, },
  ]
  assert_eq(two.reads(), expected_two)
  let missing = Ok(checkpoint.tensor("absent")) catch { error => Err(error) }
  assert_true(missing is Err(@shard.TensorNotFound(tensor="absent")))
  assert_eq(resolver.opened, [shard_two_name, shard_one_name])
}

///|
test "D-02 reports a missing shard at the mapping that needs it" {
  let resolver = TestResolver::new(Map([(shard_one_name, shard_one())]))
  let checkpoint = open_valid(resolver)
  let failed = Ok(checkpoint.tensor("gamma")) catch { error => Err(error) }
  guard failed
    is Err(@shard.Index(@index.MissingShard(tensor="gamma", shard=found))) else {
    fail("expected a missing shard error")
  }
  assert_eq(found, shard_two_name)
  let failed_check = Ok(checkpoint.check_consistency()) catch {
    error => Err(error)
  }
  guard failed_check
    is Err(@shard.Index(@index.MissingShard(tensor="gamma", shard=checked))) else {
    fail("expected a missing shard error from the full check")
  }
  assert_eq(checked, shard_two_name)
  assert_eq(resolver.opened, [shard_two_name, shard_one_name, shard_two_name])
}

///|
test "D-02 reports a shard tensor that the index does not map" {
  let resolver = TestResolver::new(two_shards())
  guard open_result(index_without_delta(), resolver) is Ok(checkpoint) else {
    fail("expected a valid index")
  }
  let failed = Ok(checkpoint.check_consistency()) catch { error => Err(error) }
  guard failed
    is Err(
      @shard.Index(@index.MissingFromIndex(tensor="delta", shard=found_shard)),
    ) else {
    fail("expected an unmapped tensor error")
  }
  assert_eq(found_shard, shard_two_name)
}

///|
test "D-02 rejects a tensor mapped twice before opening any shard" {
  let resolver = TestResolver::new(two_shards())
  let duplicated = b"{\"metadata\":{\"total_size\":8},\"weight_map\":{" +
    b"\"alpha\":\"model-00001-of-00002.safetensors\"," +
    b"\"alpha\":\"model-00002-of-00002.safetensors\"}}"
  assert_true(
    open_result(duplicated, resolver)
    is Err(@shard.Index(@index.DuplicateKey(key="alpha", ..))),
  )
  assert_eq(resolver.opened, [])
}

///|
test "D-02 reports a resolver that refuses a mapped shard" {
  let resolver = TestResolver::new(two_shards())
  resolver.refuse.push(shard_two_name)
  let checkpoint = open_valid(resolver)
  let failed = Ok(checkpoint.tensor("gamma")) catch { error => Err(error) }
  guard failed
    is Err(
      @shard.Index(
        @index.UnresolvedShard(
          tensor="gamma",
          shard=found_shard,
          reason=found_reason,
        ),
      ),
    ) else {
    fail("expected an unresolved shard error")
  }
  assert_eq((found_shard, found_reason), (shard_two_name, "refused"))
}

///|
test "D-03 rejects unsafe shard names before opening any shard" {
  for
    (shard, reason) in [
      ("/etc/passwd", "absolute path"),
      ("C:\\model.safetensors", "drive letter"),
      ("../escape.safetensors", "path separator"),
      ("..\\escape.safetensors", "path separator"),
      ("..", "path traversal"),
      ("", "empty shard name"),
      ("CoM¹.safetensors", "reserved device name"),
      ("LPT².safetensors", "reserved device name"),
      ("com³", "reserved device name"),
      ("CONIN$", "reserved device name"),
      ("conout$.safetensors", "reserved device name"),
      ("NUL .safetensors", "reserved device name"),
    ] {
    let resolver = TestResolver::new(two_shards())
    guard open_result(index_with_shard(shard), resolver)
      is Err(
        @shard.Index(
          @index.UnsafeShardName(
            tensor="alpha",
            shard=found_shard,
            reason=found_reason,
          ),
        ),
      ) else {
      fail("expected an unsafe shard name for " + shard)
    }
    assert_eq((found_shard, found_reason), (shard, reason))
    assert_eq(resolver.opened, [])
  }
}

///|
test "D-04 fails when the index maps a tensor the shard does not declare" {
  let resolver = TestResolver::new(two_shards())
  guard open_result(index_with_unknown_tensor(), resolver) is Ok(checkpoint) else {
    fail("expected a valid index")
  }
  let failed = Ok(checkpoint.check_consistency()) catch { error => Err(error) }
  guard failed
    is Err(
      @shard.Index(@index.MissingFromShard(tensor="epsilon", shard=found_shard)),
    ) else {
    fail("expected a missing tensor error")
  }
  assert_eq(found_shard, shard_one_name)
  let single = Ok(checkpoint.tensor("epsilon")) catch { error => Err(error) }
  guard single
    is Err(
      @shard.Index(
        @index.MissingFromShard(tensor="epsilon", shard=single_shard),
      ),
    ) else {
    fail("expected a missing tensor error from the single query")
  }
  assert_eq(single_shard, shard_one_name)
}

///|
test "D-04 fails when a shard declares a tensor mapped to another shard" {
  let resolver = TestResolver::new(
    Map([
      (shard_one_name, shard_one()),
      (shard_two_name, shard_two_with_alpha()),
    ]),
  )
  guard open_result(index_with_mismatch(), resolver) is Ok(checkpoint) else {
    fail("expected a valid index")
  }
  let failed = Ok(checkpoint.check_consistency()) catch { error => Err(error) }
  guard failed
    is Err(
      @shard.Index(
        @index.ShardMismatch(
          tensor="alpha",
          shard=found_shard,
          mapped_to=found_mapped,
        ),
      ),
    ) else {
    fail("expected a shard mismatch error")
  }
  assert_eq((found_shard, found_mapped), (shard_one_name, shard_two_name))
}

///|
test "D-05 compares the declared total with the mapped payload bytes" {
  let resolver = TestResolver::new(two_shards())
  guard open_result(index_with_total(20UL), resolver) is Ok(checkpoint) else {
    fail("expected a valid index")
  }
  let failed = Ok(checkpoint.check_consistency()) catch { error => Err(error) }
  guard failed
    is Err(@shard.Index(@index.TotalSizeMismatch(declared~, actual~))) else {
    fail("expected a total size mismatch")
  }
  assert_eq((declared, actual), (20UL, 19UL))
  let exact = TestResolver::new(two_shards())
  let report = open_valid(exact).check_consistency()
  assert_eq(report.shards, 2UL)
  assert_eq(report.tensors, 4UL)
  assert_eq(report.total_size, 19UL)
}

///|
test "D-05 compatibility accepts only larger declared totals" {
  let resolver = TestResolver::new(two_shards())
  guard open_result(index_with_total(20UL), resolver) is Ok(checkpoint) else {
    fail("expected a valid index")
  }
  let report = checkpoint.check_consistency(allow_larger_declared_total=true)
  assert_eq(
    (report.shards, report.tensors, report.total_size),
    (2UL, 4UL, 19UL),
  )
  for _, source in resolver.shards {
    assert_eq(source.reads().length(), 2)
  }
  guard open_result(index_with_total(18UL), resolver) is Ok(checkpoint) else {
    fail("expected a valid index")
  }
  let failed = Ok(
    checkpoint.check_consistency(allow_larger_declared_total=true),
  ) catch {
    error => Err(error)
  }
  assert_true(
    failed
    is Err(@shard.Index(@index.TotalSizeMismatch(declared=18UL, actual=19UL))),
  )
}

///|
test "D-05 compatibility still rejects incomplete shard mappings" {
  let resolver = TestResolver::new(two_shards())
  guard open_result(index_without_delta(), resolver) is Ok(checkpoint) else {
    fail("expected a valid index")
  }
  let failed = Ok(
    checkpoint.check_consistency(allow_larger_declared_total=true),
  ) catch {
    error => Err(error)
  }
  assert_true(
    failed is Err(@shard.Index(@index.MissingFromIndex(tensor="delta", ..))),
  )
}

///|
test "D-06 opens only the required shard and caches its metadata" {
  let resolver = TestResolver::new(two_shards())
  let checkpoint = open_valid(resolver)
  let _ = checkpoint.tensor("gamma")
  assert_eq(resolver.opened, [shard_two_name])
  let two = resolver.shards.get(shard_two_name).unwrap()
  assert_eq(two.reads().length(), 2)
  let _ = checkpoint.read_raw("delta")
  assert_eq(resolver.opened, [shard_two_name])
  let _ = checkpoint.read_raw("alpha")
  assert_eq(resolver.opened, [shard_two_name, shard_one_name])
  let one = resolver.shards.get(shard_one_name).unwrap()
  assert_eq(one.reads().length(), 3)
}

///|
test "D-06 full check traverses every mapping and opens every shard" {
  let resolver = TestResolver::new(two_shards())
  let index = b"{\"metadata\":{\"total_size\":19},\"weight_map\":{" +
    b"\"alpha\":\"model-00001-of-00002.safetensors\"," +
    b"\"gamma\":\"model-00002-of-00002.safetensors\"," +
    b"\"beta\":\"model-00001-of-00002.safetensors\"," +
    b"\"delta\":\"model-00002-of-00002.safetensors\"}}"
  guard open_result(index, resolver) is Ok(checkpoint) else {
    fail("expected a valid index with interleaved shard mappings")
  }
  assert_eq(resolver.opened, [])
  let report = checkpoint.check_consistency()
  assert_eq(resolver.opened, [shard_one_name, shard_two_name])
  assert_eq(report.shards, 2UL)
  assert_eq(report.tensors, 4UL)
  let one = resolver.shards.get(shard_one_name).unwrap()
  let two = resolver.shards.get(shard_two_name).unwrap()
  assert_eq(one.reads().length(), 2)
  assert_eq(two.reads().length(), 2)
  // The full check must not fill the cache used by later named reads.
  let _ = checkpoint.tensor("alpha")
  assert_eq(resolver.opened, [shard_one_name, shard_two_name, shard_one_name])
}

///|
test "D-06 charges the shard header to the same operation budget" {
  let data_offset = shard_two_data_offset()
  let resolver = TestResolver::new(two_shards())
  let checkpoint = open_valid(resolver)
  let exact = checkpoint.read_raw("gamma", budget={
    max_range_bytes: data_offset,
    max_total_bytes: data_offset + 4UL,
  })
  assert_eq(exact, b"\x00\x00\xa0\x3f")

  let short = TestResolver::new(two_shards())
  let checkpoint = open_valid(short)
  let failed = Ok(
    checkpoint.read_raw("gamma", budget={
      max_range_bytes: data_offset,
      max_total_bytes: data_offset + 3UL,
    }),
  ) catch {
    error => Err(error)
  }
  guard failed
    is Err(
      @shard.Payload(
        shard=found_shard,
        tensor="gamma",
        error=@runtime.Limit(
          resource="total bytes",
          actual=4UL,
          maximum=3UL,
          ..
        ),
      ),
    ) else {
    fail("expected the payload to exceed the remaining budget")
  }
  assert_eq(found_shard, shard_two_name)
  let two = short.shards.get(shard_two_name).unwrap()
  assert_eq(two.reads().length(), 2)

  let starved = TestResolver::new(two_shards())
  let checkpoint = open_valid(starved)
  let failed_open = Ok(
    checkpoint.read_raw("gamma", budget={
      max_range_bytes: data_offset,
      max_total_bytes: 4UL,
    }),
  ) catch {
    error => Err(error)
  }
  guard failed_open
    is Err(
      @shard.ShardFormat(
        shard=format_shard,
        tensor="gamma",
        error=@format.Limit(
          resource="total bytes",
          actual=10UL,
          maximum=4UL,
          tensor=None,
        ),
      ),
    ) else {
    fail("expected the shard header to exceed the budget")
  }
  assert_eq(format_shard, shard_two_name)
  assert_eq(starved.opened, [])
}

///|
test "D-06 does not open a shard whose header cannot fit the budget" {
  let resolver = TestResolver::new(two_shards())
  let checkpoint = open_valid(resolver)
  let failed = Ok(
    checkpoint.read_raw("gamma", budget={
      max_range_bytes: 7UL,
      max_total_bytes: 1_000UL,
    }),
  ) catch {
    error => Err(error)
  }
  guard failed
    is Err(
      @shard.ShardFormat(
        shard=found_shard,
        tensor="gamma",
        error=@format.Limit(
          resource="range bytes",
          actual=8UL,
          maximum=7UL,
          tensor=None,
        ),
      ),
    ) else {
    fail("expected a range budget rejection before opening")
  }
  assert_eq(found_shard, shard_two_name)
  assert_eq(resolver.opened, [])

  let second = TestResolver::new(two_shards())
  let checkpoint = open_valid(second)
  let one_offset = shard_one_data_offset()
  let failed_check = Ok(
    checkpoint.check_consistency(budget={
      max_range_bytes: one_offset,
      max_total_bytes: one_offset + 7UL,
    }),
  ) catch {
    error => Err(error)
  }
  guard failed_check
    is Err(
      @shard.ShardFormat(
        shard=check_shard,
        tensor="gamma",
        error=@format.Limit(
          resource="total bytes",
          actual=10UL,
          maximum=7UL,
          tensor=None,
        ),
      ),
    ) else {
    fail("expected the second shard to be rejected before opening")
  }
  assert_eq(check_shard, shard_two_name)
  assert_eq(second.opened, [shard_one_name])
}

///|
test "D-06 rejects totals below the smallest shard header before resolution" {
  for allowance in [8UL, 9UL] {
    let resolver = TestResolver::new(two_shards())
    let checkpoint = open_valid(resolver)
    let failed = Ok(
      checkpoint.tensor("gamma", budget={
        max_range_bytes: 1000UL,
        max_total_bytes: allowance,
      }),
    ) catch {
      error => Err(error)
    }
    assert_eq(resolver.opened, [])
    guard failed
      is Err(
        @shard.ShardFormat(
          error=@format.Limit(resource="total bytes", actual=10UL, maximum~, ..),
          ..
        ),
      ) else {
      fail("expected rejection before reading the prefix")
    }
    assert_eq(maximum, allowance)
    assert_eq(resolver.shards[shard_two_name].reads(), [])
  }
}

///|
test "D-06 failed consistency checks release the shards opened by each attempt" {
  let resolver = TestResolver::new(two_shards())
  let checkpoint = open_valid(resolver)
  let allowance = shard_one_data_offset().max(shard_two_data_offset())
  let budget : @format.ReadBudget = {
    max_range_bytes: allowance,
    max_total_bytes: allowance,
  }
  for _ in 0..<2 {
    let failed = Ok(checkpoint.check_consistency(budget~)) catch {
      error => Err(error)
    }
    assert_true(failed is Err(@shard.ShardFormat(error=@format.Limit(..), ..)))
  }
  assert_eq(resolver.opened, [shard_one_name, shard_one_name])
  assert_eq(resolver.shards[shard_one_name].reads().length(), 4)
  assert_eq(resolver.shards[shard_two_name].reads(), [])
}

///|
test "D-06 named reads keep working when either shard cache limit is reached" {
  let one_size = shard_one().length().to_uint64()
  let two_size = shard_two().length().to_uint64()
  let limits_to_test : Array[@shard.ShardCacheLimits] = [
    { max_shards: 1UL, max_total_file_bytes: one_size + two_size, },
    { max_shards: 2UL, max_total_file_bytes: one_size + two_size - 1UL, },
  ]
  for limits in limits_to_test {
    let resolver = TestResolver::new(two_shards())
    let checkpoint = @shard.ShardedCheckpoint::open(
      @source.BytesSource::new(index_valid()),
      resolver,
      cache_limits=limits,
    )
    let _ = checkpoint.tensor("alpha")
    assert_eq(checkpoint.read_raw("gamma"), b"\x00\x00\xa0\x3f")
    assert_eq(
      checkpoint.read_raw("alpha", budget={
        max_range_bytes: 8UL,
        max_total_bytes: 8UL,
      }),
      b"\x00\x00\x80\x3f\x00\x00\x00\x40",
    )
    assert_eq(checkpoint.read_raw("delta"), b"\x01\x00\x02\x00")
    assert_eq(resolver.opened, [shard_one_name, shard_two_name, shard_two_name])

    let report = checkpoint.check_consistency(budget={
      max_range_bytes: shard_two_data_offset() - 8UL,
      max_total_bytes: shard_two_data_offset(),
    })
    assert_eq(
      (report.shards, report.tensors, report.total_size),
      (2UL, 4UL, 19UL),
    )
    assert_eq(resolver.opened, [
      shard_one_name, shard_two_name, shard_two_name, shard_two_name,
    ])
  }
}

///|
test "D-06 cache admits a shard that exactly fits the combined file size limit" {
  let one_size = shard_one().length().to_uint64()
  let resolver = TestResolver::new(two_shards())
  let checkpoint = @shard.ShardedCheckpoint::open(
    @source.BytesSource::new(index_valid()),
    resolver,
    cache_limits={ max_shards: 2UL, max_total_file_bytes: one_size, },
  )
  let _ = checkpoint.tensor("alpha")
  let _ = checkpoint.tensor("beta", budget={
    max_range_bytes: 0UL,
    max_total_bytes: 0UL,
  })
  assert_eq(resolver.opened, [shard_one_name])
}

///|
test "D-06 cache admission and payload budget at adjacent byte limits" {
  let size = shard_two().length().to_uint64()
  for capacity in [0UL, size - 1UL, size, size + 1UL] {
    let resolver = TestResolver::new(two_shards())
    let checkpoint = @shard.ShardedCheckpoint::open(
      @source.BytesSource::new(index_valid()),
      resolver,
      cache_limits={ max_shards: 1UL, max_total_file_bytes: capacity, },
    )
    let _ = checkpoint.tensor("gamma")
    let cached = capacity >= size
    let metadata = if cached { 0UL } else { shard_two_data_offset() }
    let budget : @format.ReadBudget = {
      max_range_bytes: 200UL,
      max_total_bytes: metadata + 3UL,
    }
    try checkpoint.read_raw("gamma", budget~) catch {
      Payload(error=Limit(stats~, ..), ..) => assert_eq(stats.range_reads, 0UL)
      _ => fail("expected a payload limit")
    } noraise {
      _ => fail("one byte short")
    }
    let data = checkpoint.read_raw("gamma", budget={
      ..budget,
      max_total_bytes: metadata + 4UL,
    })
    assert_eq(data, b"\x00\x00\xa0\x3f")
    assert_eq(resolver.opened.length(), if cached { 1 } else { 3 })
    let reads = resolver.shards.get(shard_two_name).unwrap().reads()
    assert_eq(reads.length(), if cached { 3 } else { 7 })
  }
}
