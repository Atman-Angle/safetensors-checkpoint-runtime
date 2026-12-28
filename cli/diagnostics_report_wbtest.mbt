///|
fn sample_spec(name : String, dtype : String) -> @format.TensorSpec raise {
  let header = @utf8.encode(
    "{\"x\":{\"dtype\":\"" +
    dtype +
    "\",\"shape\":[1,1],\"data_offsets\":[0,1]}}",
  )
  let n = header.length().to_uint64()
  let bytes = Bytes::from_array(
      Array::makei(8, i => (n >> (8 * i)).to_byte())[:],
    ) +
    header +
    b"\x00"
  @runtime.Checkpoint::open(@source.BytesSource::new(bytes)).tensor(name)
}

///|
test "Q1-02 independent per-entry charges at C-1, C and C+1" {
  let long = "CUSTOM_" + "a".repeat(1000)
  let spec = sample_spec("x", long)
  let special = "引\"\\"
  let missing = @contract.TensorRequirement::new(special, F32, [])
  let dtype = @contract.TensorRequirement::new("x", U8, [1UL, 1UL])
  let shape = @contract.TensorRequirement::new("x", spec.dtype, [])
  // 32 per node; 6 per UTF-16 unit in keys and string values.
  let m = 5 * 32 + 6 * (19 + 3 + 3)
  let d = 6 * 32 + 6 * (28 + 1 + 3 + 2 + long.length())
  let s = 6 * 32 + 6 * (28 + 1 + 3) + 2 * (32 + 6)
  let e = 3 * 32 + 6 * (9 + 3 + 3)
  for
    (requirements, policy, c) in [
      ([missing], @contract.AllowExtra, m),
      ([dtype], AllowExtra, d),
      ([shape], AllowExtra, s),
      ([], WarnExtra, e),
      ([], RejectExtra, e),
      ([missing, dtype, shape], RejectExtra, m + d + s + e),
    ] {
    for delta in [-1, 0, 1] {
      let report = Diagnostics::new(requirements, {
        remaining: (c + delta).to_uint64(),
      })
      report.observe(spec, Some(special))
      let name = if requirements.length() == 3 { "外\"\\" } else { special }
      let result = try {
        ignore(report.finish([(name, Some(special))].iter(), policy))
        true
      } catch {
        Failure(_) => false
      }
      assert_eq(result, delta >= 0)
      assert_eq(report.overflow, delta < 0)
      if result {
        assert_eq(report.budget.remaining, delta.to_uint64())
      }
    }
  }
}

///|
test "Q1-06 retained entries stop at the first rejected charge" {
  let spec = sample_spec("x", "CUSTOM_" + "x".repeat(65000))
  let item = @contract.TensorRequirement::new("x", U8, [])
  let per_pair = 360UL + 6UL * (1UL + 2UL + 65007UL) + 360UL + 6UL + 76UL
  for count in [24, 20000] {
    let report = Diagnostics::new(Array::make(count, item), {
      remaining: output_maximum,
    })
    report.observe(spec, None)
    assert_true(report.overflow)
    assert_true(report.seen[21] && !report.seen[22])
    assert_eq(report.dtype.length(), 21)
    assert_eq(report.shape.length(), 21)
    assert_true(
      per_pair * 21UL <= output_maximum && per_pair * 22UL > output_maximum,
    )
    let audit : OutputBudget = { remaining: output_maximum, }
    for pair in report.dtype {
      assert_true(audit.add(pair.1))
    }
    for pair in report.shape {
      assert_true(audit.add(pair.1))
    }
    let charged = output_maximum - audit.remaining
    assert_eq(charged, per_pair * 21UL)
    let kept = report.dtype.length() + report.shape.length()
    report.observe(spec, None)
    let added = report.dtype.length() + report.shape.length() - kept
    assert_eq(added, 0)
    println(
      "Q1-06 n=\{count} firstRejected=\{kept+1} retained=\{kept} charge=\{charged} added=\{added}",
    )
    let extra = Diagnostics::new([], { remaining: output_maximum, })
    let suffix = "z".repeat(65000)
    let mut visited = 0
    let names = Array::makei(count.min(1000), i => i)
      .iter()
      .map(i => {
        visited += 1
        (i.to_string() + suffix, None)
      })
    let ok = try {
      ignore(extra.finish(names, WarnExtra))
      true
    } catch {
      Failure(_) => false
    }
    assert_false(ok)
    assert_eq(visited, 22)
    let remaining : OutputBudget = { remaining: output_maximum, }
    for entry in extra.extras {
      assert_true(remaining.add(entry))
    }
    assert_eq(extra.extras.length(), 21)
    let charge = output_maximum - remaining.remaining
    assert_eq(charge, 21UL * (150UL + 6UL * 65000UL) + 6UL * 32UL)
    println(
      "extras firstRejected=\{visited} retained=\{extra.extras.length()} charge=\{charge}",
    )
  }
}

///|
test "Q1-04 total overflow location uses shard order" {
  let index = @index.parse_index(
    @source.BytesSource::new(
      b"{\"metadata\":{\"total_size\":0},\"weight_map\":{\"a\":\"1.safe\",\"b\":\"2.safe\",\"c\":\"1.safe\"}}",
    ),
  )
  let diagnostic = Json::object({})
  locate_overflow(diagnostic, index, 1)
  assert_eq(diagnostic, Json::object({ "tensor": "c", "shard": "1.safe" }))
}

///|
test "derived diagnostic paths fit the text bound without splitting Unicode" {
  let prefix = "x".repeat(1021)
  let shard = prefix + "\u{1F680}end.safetensors"
  let diagnostic = shard_error(
    @shard.ShardFormat(
      shard~,
      tensor="weight",
      error=@format.InvalidHeader(tensor=None, field="header", reason="invalid"),
    ),
    "d/index.json",
  )
  bound_diagnostic(diagnostic)
  guard diagnostic is Object(fields) else {
    fail("expected a diagnostic object")
  }
  assert_eq(fields["file"], @json.to_json("d/" + prefix))
  assert_eq(fields["shard"], @json.to_json(prefix + "\u{1F680}e"))
  assert_eq(fields["truncated"], @json.to_json(true))
}
