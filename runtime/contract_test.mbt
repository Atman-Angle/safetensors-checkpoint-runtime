///|
test "E-01 all required tensors match without any source reads" {
  let source = mixed_source()
  let checkpoint = @runtime.Checkpoint::open(source)
  let reads = source.reads()
  let contract = @contract.Contract::new([
    @contract.TensorRequirement::new("target", F32, []),
    @contract.TensorRequirement::new("tail", U8, [3UL]),
    @contract.TensorRequirement::new("empty", F16, [0UL]),
    @contract.TensorRequirement::new("head", U8, [1UL]),
  ])
  let report = checkpoint.check_contract(contract, policy=RejectExtra)
  assert_true(report.is_success())
  assert_true(report.validation_error is None)
  assert_eq(report.missing, [])
  assert_eq(report.dtype_mismatches, [])
  assert_eq(report.shape_mismatches, [])
  assert_eq(report.extra_warnings, [])
  assert_eq(report.extra_errors, [])
  assert_eq(source.reads(), reads)
}

///|
test "E-02 reports each missing tensor with its declaration index and requirement" {
  let checkpoint = @runtime.Checkpoint::open(mixed_source())
  let required = [
    @contract.TensorRequirement::new("target", F32, []),
    @contract.TensorRequirement::new("missing", F16, [2UL, 3UL]),
    @contract.TensorRequirement::new("missing", BF16, [6UL]),
  ]
  let report = checkpoint.check_contract(@contract.Contract::new(required))
  assert_false(report.is_success())
  assert_eq(report.missing.length(), 2)
  assert_eq(report.missing[0].entry, 1)
  assert_eq(report.missing[0].requirement, required[1])
  assert_eq(report.missing[1].entry, 2)
  assert_eq(report.missing[1].requirement, required[2])
  assert_eq(report.dtype_mismatches, [])
  assert_eq(report.shape_mismatches, [])
}

///|
test "E-03 reports expected and actual dtype even when shape also differs" {
  let checkpoint = @runtime.Checkpoint::open(mixed_source())
  let contract = @contract.Contract::new([
    @contract.TensorRequirement::new("target", F16, [1UL]),
    @contract.TensorRequirement::new("head", U8, [1UL]),
  ])
  let report = checkpoint.check_contract(contract)
  assert_false(report.is_success())
  assert_eq(report.dtype_mismatches.length(), 1)
  let mismatch = report.dtype_mismatches[0]
  assert_eq(
    (mismatch.entry, mismatch.name, mismatch.shard),
    (0, "target", None),
  )
  assert_true((mismatch.expected, mismatch.actual) is (F16, F32))
  assert_eq(report.shape_mismatches.length(), 1)
  assert_eq(report.shape_mismatches[0].name, "target")
}

///|
test "E-04 compares exact dimensions and keeps the contract independent of mutable arrays" {
  let checkpoint = @runtime.Checkpoint::open(mixed_source())
  let shape = [1UL, 3UL]
  let tail = @contract.TensorRequirement::new("tail", U8, shape)
  let required = [tail, @contract.TensorRequirement::new("empty", F16, [])]
  let contract = @contract.Contract::new(required)
  shape[0] = 2UL
  let exposed = tail.shape()
  exposed[1] = 2UL
  required[0] = @contract.TensorRequirement::new("tail", U8, [3UL])
  let report = checkpoint.check_contract(contract)
  assert_false(report.is_success())
  assert_eq(report.dtype_mismatches, [])
  assert_eq(report.shape_mismatches.length(), 2)
  let mismatch = report.shape_mismatches[0]
  assert_eq((mismatch.entry, mismatch.name, mismatch.shard), (0, "tail", None))
  assert_eq((mismatch.expected, mismatch.actual), ([1UL, 3UL], [3UL]))
  assert_eq(report.shape_mismatches[1].expected, [])
  assert_eq(report.shape_mismatches[1].actual, [0UL])
  mismatch.expected[0] = 2UL
  mismatch.actual[0] = 1UL
  assert_eq(checkpoint.check_contract(contract).shape_mismatches[0].expected, [
    1UL, 3UL,
  ])
  assert_eq(checkpoint.tensor("tail").shape(), [3UL])
}

///|
test "E-05 allows extras by default and reports warnings and errors in header order" {
  let source = mixed_source()
  let checkpoint = @runtime.Checkpoint::open(source)
  let reads = source.reads()
  let contract = @contract.Contract::new([
    @contract.TensorRequirement::new("target", F32, []),
  ])
  let allowed = checkpoint.check_contract(contract)
  assert_true(allowed.is_success())
  assert_eq(allowed.extra_warnings, [])
  assert_eq(allowed.extra_errors, [])
  let warn = checkpoint.check_contract(contract, policy=WarnExtra)
  assert_true(warn.is_success())
  assert_eq(warn.extra_errors, [])
  let expected = [("tail", None), ("empty", None), ("head", None)]
  assert_eq(warn.extra_warnings.map(item => (item.name, item.shard)), expected)
  let rejected = checkpoint.check_contract(contract, policy=RejectExtra)
  assert_false(rejected.is_success())
  assert_eq(rejected.extra_warnings, [])
  assert_eq(
    rejected.extra_errors.map(item => (item.name, item.shard)),
    expected,
  )
  assert_eq(source.reads(), reads)
}

///|
test "contract report keeps its outcome after diagnostic consumption" {
  let checkpoint = @runtime.Checkpoint::open(mixed_source())
  let contract = @contract.Contract::new([
    @contract.TensorRequirement::new("missing", F32, []),
  ])
  let report = checkpoint.check_contract(contract)
  assert_false(report.is_success())
  assert_true(report.missing.pop() is Some(_))
  assert_false(report.is_success())
}

///|
test "direct contract metadata checker infers the report type" {
  let checkpoint = @runtime.Checkpoint::open(mixed_source())
  let contract = @contract.Contract::new([
    @contract.TensorRequirement::new("target", F32, []),
  ])
  let report = @contract.check_contract(
    contract,
    name => checkpoint.header.tensor(name).map(spec => (spec, None)),
    checkpoint.header.iter_tensors().map(spec => (spec.name, None)),
    policy=WarnExtra,
  )
  assert_true(report.is_success())
  assert_eq(report.extra_warnings.length(), 3)
}
