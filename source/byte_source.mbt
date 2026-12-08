///|
/// Errors from a source. All offsets are absolute byte positions in that source.
#derive(Eq, @debug.Debug)
pub(all) enum ReadError {
  Io(offset~ : UInt64, requested~ : UInt64, size~ : UInt64, reason~ : String)
  ShortRead(offset~ : UInt64, requested~ : UInt64, returned~ : UInt64)
  Destination(offset~ : UInt64, required~ : UInt64, capacity~ : UInt64)
  /// The offset is the start of the affected request, or None for size().
  /// returned is the number of bytes transferred before detecting the change.
  SourceChanged(
    offset~ : UInt64?,
    expected_size~ : UInt64,
    observed_size~ : UInt64,
    returned~ : UInt64,
  )
}

///|
/// Logical range reads, measured in calls and bytes.
#derive(Eq, @debug.Debug)
pub(all) struct ReadStats {
  range_reads : UInt64
  requested_bytes : UInt64
  returned_bytes : UInt64
}

///|
/// A read-only snapshot. Implementations must keep the size and contents stable
/// for the lifetime of the source. Mutable backends must check their snapshot
/// identity on size and reads and return SourceChanged when it no longer matches.
/// size does not count as a range read.
///
/// Offsets and lengths describe a half-open range. An empty range at or before
/// EOF succeeds without a range read. A nonempty range must fit in the snapshot.
/// An incomplete transfer returns ShortRead with the actual byte count.
/// A change detected during a transfer returns SourceChanged with that count.
///
/// read_range_into writes at the start of the destination and leaves its unused
/// suffix untouched. Check capacity before any write or range read. Discard the
/// destination after a failed transfer, which can leave a prefix written.
pub(open) trait ByteSource {
  fn size(Self) -> Result[UInt64, ReadError]
  fn read_range(Self, UInt64, UInt64) -> Result[Bytes, ReadError]
  fn read_range_into(Self, UInt64, UInt64, FixedArray[Byte]) -> Result[
    ReadStats,
    ReadError,
  ]
}

///|
/// A source backed by immutable in-memory bytes.
struct BytesSource {
  bytes : Bytes
}

///|
/// Opens a source over immutable bytes without copying them.
pub fn BytesSource::new(bytes : Bytes) -> BytesSource {
  { bytes, }
}

///|
pub impl ByteSource for BytesSource with fn size(self) {
  Ok(self.bytes.length().to_uint64())
}

///|
fn BytesSource::check_range(
  self : BytesSource,
  offset : UInt64,
  length : UInt64,
) -> Result[Unit, ReadError] {
  let size = self.bytes.length().to_uint64()
  // Check before addition and before converting to the array index type.
  if offset > size || length > size - offset {
    return Err(
      Io(offset~, requested=length, size~, reason="range exceeds source size"),
    )
  }
  Ok(())
}

///|
pub impl ByteSource for BytesSource with fn read_range(self, offset, length) {
  match self.check_range(offset, length) {
    Err(error) => Err(error)
    Ok(_) if length == 0 => Ok(b"")
    Ok(_) => {
      let start = offset.to_int()
      Ok(self.bytes[start:start + length.to_int()].to_owned())
    }
  }
}

///|
pub impl ByteSource for BytesSource with fn read_range_into(
  self,
  offset,
  length,
  destination,
) {
  let capacity = destination.length().to_uint64()
  if length > capacity {
    return Err(Destination(offset~, required=length, capacity~))
  }
  match self.check_range(offset, length) {
    Err(error) => Err(error)
    Ok(_) => {
      let range_reads = if length == 0 { 0UL } else { 1UL }
      if length != 0 {
        destination.blit_from_bytes(
          0,
          self.bytes,
          offset.to_int(),
          length.to_int(),
        )
      }
      Ok({ range_reads, requested_bytes: length, returned_bytes: length, })
    }
  }
}
