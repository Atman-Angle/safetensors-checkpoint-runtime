///|
test "Q1-05 library reports every duplicate even past the CLI limit" {
  let header = b"{\"x\":{\"dtype\":\"CUSTOM_" +
    @utf8.encode("x".repeat(65000)) +
    b"\",\"shape\":[1],\"data_offsets\":[0,1]}}"
  let file = checkpoint_bytes(header, b"\x00")
  let contract = @contract.Contract::new(
    Array::make(24, @contract.TensorRequirement::new("x", U8, [])),
  )
  let single = @runtime.Checkpoint::open(@source.BytesSource::new(file))
  let full = single.check_contract(contract)
  assert_eq(full.dtype_mismatches.length(), 24)
  assert_eq(full.shape_mismatches.length(), 24)
  assert_eq(full.dtype_mismatches[0].entry, 0)
  assert_eq(full.shape_mismatches[23].entry, 23)
  let resolver = TestResolver::new(Map([("first.safe", file)]))
  let valid = @source.BytesSource::new(
    b"{\"metadata\":{\"total_size\":1},\"weight_map\":{\"x\":\"first.safe\"}}",
  )
  let report = @shard.ShardedCheckpoint::open(valid, resolver).check_contract(
    contract,
  )
  assert_eq(report.dtype_mismatches.length(), 24)
  assert_eq(report.shape_mismatches.length(), 24)
  for i in [0, 23] {
    assert_eq(report.dtype_mismatches[i].entry, i)
    assert_eq(
      report.dtype_mismatches[i].actual.code(),
      "CUSTOM_" + "x".repeat(65000),
    )
    assert_eq(report.shape_mismatches[i].entry, i)
    assert_eq(report.shape_mismatches[i].actual, [1UL])
  }
  let broken = @source.BytesSource::new(
    b"{\"metadata\":{\"total_size\":2},\"weight_map\":{\"x\":\"first.safe\",\"y\":\"second.safe\"}}",
  )
  let failed = @shard.ShardedCheckpoint::open(broken, resolver).check_contract(
    contract,
  )
  assert_true(
    failed.validation_error
    is Some(@shard.Index(@index.MissingShard(tensor="y", shard="second.safe"))),
  )
  assert_true(failed.validation_location is None)
  assert_eq(failed.dtype_mismatches, [])
  assert_eq(failed.shape_mismatches, [])
  assert_eq(failed.extra_errors, [])
  assert_eq(failed.extra_warnings, [])
  assert_eq(failed.missing, [])
}
