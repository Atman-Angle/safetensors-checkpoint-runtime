///|
test "Native positive control reads one payload byte, then repeats across boundary" {
  let m = Meter::new()
  let file = m.watch(
    @native.FileSource::open("fixtures/acceptance/single.safetensors"),
  )
  assert_true(file.read_range(0UL, 8UL) is Ok(_))
  assert_true(file.read_range(8UL, 184UL) is Ok(_))
  assert_eq(m.payload, 0UL)
  assert_true(file.read_range(192UL, 1UL) is Ok(_))
  assert_true(
    m.json() is Object(stats) && stats.get("payload_bytes") is Some(String("1")),
  )
  assert_true(file.read_range_into(191UL, 2UL, [0, 0]) is Ok(_))
  assert_true(file.read_range(192UL, 1UL) is Ok(_))
  assert_eq(m.payload, 3UL)
  assert_true(file.read_range(192UL, 0UL) is Ok(_))
  assert_true(file.read_range_into(192UL, 1UL, []) is Err(Destination(..)))
  assert_true(file.read_range(210UL, 1UL) is Err(Io(..)))
  assert_eq(m.reads, 6UL)
  assert_eq(m.requested, 197UL)
  assert_eq(m.returned, 196UL)
  assert_eq(m.payload, 3UL)
}

///|
test "prefix plus payload in one read, separate sources and trace cap" {
  let m = Meter::new()
  let bytes = @source.BytesSource::new(b"\x02\x00\x00\x00\x00\x00\x00\x00{}abc")
  let index = m.watch(bytes, index=true)
  assert_true(index.read_range(0UL, 13UL) is Ok(_))
  let a = m.watch(bytes, shard="a")
  assert_true(a.read_range_into(0UL, 11UL, FixedArray::make(11, 0)) is Ok(_))
  assert_eq(m.payload, 1UL)
  let b = m.watch(
    @native.FileSource::open("fixtures/acceptance/weights-02.safetensors"),
    shard="b",
  )
  assert_true(b.read_range(0UL, 73UL) is Ok(_))
  assert_eq(m.payload, 2UL)
  for _ in 0..<520 {
    assert_true(a.read_range(11UL, 1UL) is Ok(_))
  }
  assert_eq(m.payload, 522UL)
  assert_eq(m.ranges.length(), 512)
  assert_true(m.trace() is Object(t) && t.get("truncated") is Some(True))
}

///|
test "short and changed transfers count only returned suffix, with no end overflow" {
  let m = Meter::new()
  let file = MeasuredSource::{
    inner: @source.BytesSource::new(b""),
    meter: m,
    shard: None,
    index: false,
    boundary: Some(10UL),
  }
  file.record(
    9UL,
    5UL,
    Err(@source.ShortRead(offset=9UL, requested=5UL, returned=2UL)),
  )
  assert_eq(m.payload, 1UL)
  file.record(
    10UL,
    4UL,
    Err(
      @source.SourceChanged(
        offset=Some(10UL),
        expected_size=14UL,
        observed_size=12UL,
        returned=2UL,
      ),
    ),
  )
  assert_eq(m.payload, 3UL)
  assert_eq(m.returned, 4UL)
  assert_eq(m.requested, 9UL)
  assert_eq(suffix(0xffff_ffff_ffff_fffeUL, 2UL, 10UL), 2UL)
}
