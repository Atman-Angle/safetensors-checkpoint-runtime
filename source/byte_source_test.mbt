///|
fn fixture_bytes() -> Bytes {
  b"\x00\x80\xff\x42\x13\x37\x00\xfe"
}

///|
test "A-01 reads exact half-open ranges from immutable bytes" {
  let bytes = fixture_bytes()
  let source : &@source.ByteSource = @source.BytesSource::new(bytes)
  assert_eq(source.size(), Ok(8UL))
  assert_eq(source.read_range(0UL, 8UL), Ok(bytes))
  assert_eq(source.read_range(1UL, 3UL), Ok(b"\x80\xff\x42"))
  assert_eq(source.read_range(7UL, 1UL), Ok(b"\xfe"))
  assert_eq(source.read_range(1UL, 3UL), Ok(b"\x80\xff\x42"))
}

///|
test "A-02 zero lengths are no-ops including at EOF and on an empty source" {
  let recorder = @testsupport.RecordingSource::new(
    @source.BytesSource::new(fixture_bytes()),
  )
  let source : &@source.ByteSource = recorder
  assert_eq(source.read_range(2UL, 0UL), Ok(b""))
  assert_eq(source.read_range(8UL, 0UL), Ok(b""))
  let destination : FixedArray[Byte] = [0xa5]
  let zero : @source.ReadStats = {
    range_reads: 0UL,
    requested_bytes: 0UL,
    returned_bytes: 0UL,
  }
  assert_eq(source.read_range_into(8UL, 0UL, destination), Ok(zero))
  assert_eq(destination, [0xa5])
  assert_eq(recorder.stats(), zero)
  assert_eq(recorder.reads(), [])
  let empty : &@source.ByteSource = @source.BytesSource::new(b"")
  assert_eq(empty.size(), Ok(0UL))
  assert_eq(empty.read_range(0UL, 0UL), Ok(b""))
  assert_eq(empty.read_range_into(0UL, 0UL, []), Ok(zero))
}

///|
test "A-03 invalid ranges, EOF and UInt64 overflow report coordinates" {
  let source : &@source.ByteSource = @source.BytesSource::new(fixture_bytes())
  for
    (offset, length) in [
      (7UL, 2UL),
      (8UL, 1UL),
      (9UL, 0UL),
      (0xffff_ffff_ffff_ffffUL, 2UL),
      (1UL, 0xffff_ffff_ffff_ffffUL),
    ] {
    assert_eq(
      source.read_range(offset, length),
      Err(
        Io(
          offset~,
          requested=length,
          size=8UL,
          reason="range exceeds source size",
        ),
      ),
    )
  }
  let destination : FixedArray[Byte] = [0xa5, 0x5a]
  assert_eq(
    source.read_range_into(7UL, 2UL, destination),
    Err(
      Io(
        offset=7UL,
        requested=2UL,
        size=8UL,
        reason="range exceeds source size",
      ),
    ),
  )
  assert_eq(destination, [0xa5, 0x5a])
}

///|
// Exposes the expected fixture length and injects an incomplete transfer.
struct ShortSource {
  snapshot : &@source.ByteSource
  available : UInt64
}

///|
impl @source.ByteSource for ShortSource with fn size(self) {
  self.snapshot.size()
}

///|
fn ShortSource::transfer_length(
  self : ShortSource,
  offset : UInt64,
  requested : UInt64,
) -> Result[UInt64, @source.ReadError] {
  let size = match self.snapshot.size() {
    Err(error) => return Err(error)
    Ok(size) => size
  }
  if offset > size || requested > size - offset {
    return Err(
      Io(offset~, requested~, size~, reason="range exceeds source size"),
    )
  }
  Ok(requested.min(self.available - self.available.min(offset)))
}

///|
impl @source.ByteSource for ShortSource with fn read_range(self, offset, length) {
  let returned = match self.transfer_length(offset, length) {
    Err(error) => return Err(error)
    Ok(count) => count
  }
  let result = self.snapshot.read_range(offset, returned)
  if result is Ok(_) && returned < length {
    return Err(ShortRead(offset~, requested=length, returned~))
  }
  result
}

///|
impl @source.ByteSource for ShortSource with fn read_range_into(
  self,
  offset,
  length,
  destination,
) {
  let capacity = destination.length().to_uint64()
  if length > capacity {
    return Err(Destination(offset~, required=length, capacity~))
  }
  let returned = match self.transfer_length(offset, length) {
    Err(error) => return Err(error)
    Ok(count) => count
  }
  let result = self.snapshot.read_range_into(offset, returned, destination)
  if result is Ok(_) && returned < length {
    return Err(ShortRead(offset~, requested=length, returned~))
  }
  result
}

///|
test "A-03 short read reports partial transfer and immediate EOF" {
  let backing = @testsupport.RecordingSource::new(
    @source.BytesSource::new(fixture_bytes()),
  )
  let recorder = @testsupport.RecordingSource::new(ShortSource::{
    snapshot: backing,
    available: 3UL,
  })
  let source : &@source.ByteSource = recorder
  assert_eq(source.size(), Ok(8UL))
  assert_eq(
    source.read_range(1UL, 4UL),
    Err(ShortRead(offset=1UL, requested=4UL, returned=2UL)),
  )
  assert_eq(
    source.read_range(3UL, 1UL),
    Err(ShortRead(offset=3UL, requested=1UL, returned=0UL)),
  )
  let destination : FixedArray[Byte] = [0xa5, 0xa5, 0xa5, 0xa5]
  assert_eq(
    source.read_range_into(1UL, 4UL, destination),
    Err(ShortRead(offset=1UL, requested=4UL, returned=2UL)),
  )
  assert_eq(destination, [0x80, 0xff, 0xa5, 0xa5])
  assert_eq(backing.reads(), [
    { offset: 1UL, requested: 2UL, returned: 2UL, },
    { offset: 1UL, requested: 2UL, returned: 2UL, },
  ])
  assert_eq(recorder.reads(), [
    { offset: 1UL, requested: 4UL, returned: 2UL, },
    { offset: 3UL, requested: 1UL, returned: 0UL, },
    { offset: 1UL, requested: 4UL, returned: 2UL, },
  ])
  assert_eq(recorder.stats(), {
    range_reads: 3UL,
    requested_bytes: 9UL,
    returned_bytes: 4UL,
  })
}

///|
test "A-04 insufficient capacity fails before writing or forwarding a read" {
  let memory = @source.BytesSource::new(fixture_bytes())
  let recorder = @testsupport.RecordingSource::new(memory)
  for source in ([memory, recorder] : Array[&@source.ByteSource]) {
    let destination : FixedArray[Byte] = [0xa5, 0x5a]
    assert_eq(
      source.read_range_into(1UL, 3UL, destination),
      Err(Destination(offset=1UL, required=3UL, capacity=2UL)),
    )
    assert_eq(destination, [0xa5, 0x5a])
  }
  assert_eq(recorder.reads(), [])
}

///|
test "A-05 records requested and returned bytes across both read methods" {
  let recorder = @testsupport.RecordingSource::new(
    @source.BytesSource::new(fixture_bytes()),
  )
  let source : &@source.ByteSource = recorder
  assert_eq(source.size(), Ok(8UL))
  assert_eq(source.read_range(1UL, 3UL), Ok(b"\x80\xff\x42"))
  let destination : FixedArray[Byte] = [0xa5, 0xa5, 0xa5]
  assert_eq(
    source.read_range_into(5UL, 2UL, destination),
    Ok({ range_reads: 1UL, requested_bytes: 2UL, returned_bytes: 2UL, }),
  )
  assert_eq(destination, [0x37, 0x00, 0xa5])
  assert_eq(recorder.reads(), [
    { offset: 1UL, requested: 3UL, returned: 3UL, },
    { offset: 5UL, requested: 2UL, returned: 2UL, },
  ])
  assert_eq(recorder.stats(), {
    range_reads: 2UL,
    requested_bytes: 5UL,
    returned_bytes: 5UL,
  })
}

///|
test "A-05 large failed requests do not wrap cumulative statistics" {
  let recorder = @testsupport.RecordingSource::new(
    @source.BytesSource::new(fixture_bytes()),
  )
  let source : &@source.ByteSource = recorder
  let max = 0xffff_ffff_ffff_ffffUL
  assert_eq(
    source.read_range(1UL, max),
    Err(
      Io(
        offset=1UL,
        requested=max,
        size=8UL,
        reason="range exceeds source size",
      ),
    ),
  )
  assert_eq(source.read_range(0UL, 1UL), Ok(b"\x00"))
  assert_eq(recorder.stats(), {
    range_reads: 2UL,
    requested_bytes: max,
    returned_bytes: 1UL,
  })
  assert_eq(recorder.reads(), [
    { offset: 1UL, requested: max, returned: 0UL, },
    { offset: 0UL, requested: 1UL, returned: 1UL, },
  ])
}

///|
// A mutable test backing store whose snapshot becomes invalid after a change.
struct ChangingSource {
  snapshot : &@source.ByteSource
  snapshot_size : UInt64
  mut backing : Bytes
  mut invalidated : Bool
  mut after_write : Bytes?
}

///|
fn ChangingSource::new(bytes : Bytes) -> ChangingSource {
  {
    snapshot: @source.BytesSource::new(bytes),
    snapshot_size: bytes.length().to_uint64(),
    backing: bytes,
    invalidated: false,
    after_write: None,
  }
}

///|
fn ChangingSource::replace(self : ChangingSource, bytes : Bytes) -> Unit {
  if bytes != self.backing {
    self.invalidated = true
    self.backing = bytes
  }
}

///|
fn ChangingSource::validate(
  self : ChangingSource,
  offset : UInt64?,
  returned : UInt64,
) -> Result[Unit, @source.ReadError] {
  if self.invalidated {
    return Err(
      SourceChanged(
        offset~,
        expected_size=self.snapshot_size,
        observed_size=self.backing.length().to_uint64(),
        returned~,
      ),
    )
  }
  Ok(())
}

///|
impl @source.ByteSource for ChangingSource with fn size(self) {
  match self.validate(None, 0UL) {
    Ok(_) => self.snapshot.size()
    Err(error) => Err(error)
  }
}

///|
impl @source.ByteSource for ChangingSource with fn read_range(
  self,
  offset,
  length,
) {
  match self.validate(Some(offset), 0UL) {
    Ok(_) => self.snapshot.read_range(offset, length)
    Err(error) => Err(error)
  }
}

///|
impl @source.ByteSource for ChangingSource with fn read_range_into(
  self,
  offset,
  length,
  destination,
) {
  let capacity = destination.length().to_uint64()
  if length > capacity {
    return Err(Destination(offset~, required=length, capacity~))
  }
  if self.validate(Some(offset), 0UL) is Err(error) {
    return Err(error)
  }
  let result = self.snapshot.read_range_into(offset, length, destination)
  if result is Ok(stats) &&
    stats.returned_bytes != 0UL &&
    self.after_write is Some(bytes) {
    self.after_write = None
    self.replace(bytes)
    if self.validate(Some(offset), stats.returned_bytes) is Err(error) {
      return Err(error)
    }
  }
  result
}

///|
test "A-06 detects size, same-size header, and same-size payload changes" {
  let snapshot = b"HEADdata"
  for
    (replacement, observed_size) in [
      (b"HEADdat", 7UL),
      (b"HEAddata", 8UL),
      (b"HEADdatA", 8UL),
    ] {
    let fixture = ChangingSource::new(snapshot)
    let source : &@source.ByteSource = @testsupport.RecordingSource::new(
      fixture,
    )
    assert_eq(source.size(), Ok(8UL))
    assert_eq(source.read_range(0UL, 4UL), Ok(b"HEAD"))
    fixture.replace(b"HEAD" + b"data")
    assert_eq(source.read_range(4UL, 4UL), Ok(b"data"))
    fixture.replace(replacement)
    assert_eq(
      source.size(),
      Err(
        SourceChanged(
          offset=None,
          expected_size=8UL,
          observed_size~,
          returned=0UL,
        ),
      ),
    )
    assert_eq(
      source.read_range(0UL, 4UL),
      Err(
        SourceChanged(
          offset=Some(0UL),
          expected_size=8UL,
          observed_size~,
          returned=0UL,
        ),
      ),
    )
    let destination : FixedArray[Byte] = [0xa5, 0xa5, 0xa5, 0xa5]
    assert_eq(
      source.read_range_into(4UL, 4UL, destination),
      Err(
        SourceChanged(
          offset=Some(4UL),
          expected_size=8UL,
          observed_size~,
          returned=0UL,
        ),
      ),
    )
    assert_eq(destination, [0xa5, 0xa5, 0xa5, 0xa5])
  }
}

///|
test "A-06 change during a direct read reports and records the written bytes" {
  let fixture = ChangingSource::new(b"HEADdata")
  fixture.after_write = Some(b"HEADdatA")
  let recorder = @testsupport.RecordingSource::new(fixture)
  let source : &@source.ByteSource = recorder
  let destination : FixedArray[Byte] = [0xa5, 0xa5, 0xa5, 0xa5, 0xa5]
  assert_eq(
    source.read_range_into(4UL, 4UL, destination),
    Err(
      SourceChanged(
        offset=Some(4UL),
        expected_size=8UL,
        observed_size=8UL,
        returned=4UL,
      ),
    ),
  )
  assert_eq(destination, [b'd', b'a', b't', b'a', 0xa5])
  assert_eq(recorder.reads(), [{ offset: 4UL, requested: 4UL, returned: 4UL, }])
}
