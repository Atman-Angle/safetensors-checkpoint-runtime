///|
// parse_index requests the whole document after checking size and budgets.
// Split that logical request at the SafeTensors length prefix so a binary
// checkpoint mislabeled as JSON never transfers its tensor data.
priv struct IndexInput {
  file : &@source.ByteSource
  mut binary : Bool
  mut tail_io : @source.ReadError?
}

///|
impl @source.ByteSource for IndexInput with fn size(self) {
  self.file.size()
}

///|
impl @source.ByteSource for IndexInput with fn read_range(self, offset, length) {
  self.tail_io = None
  self.binary = false
  if offset != 0UL || length <= 8UL {
    return self.file.read_range(offset, length)
  }
  let prefix = match self.file.read_range(0UL, 8UL) {
    Ok(bytes) => bytes
    Err(ShortRead(returned~, ..)) =>
      return Err(@source.ShortRead(offset~, requested=length, returned~))
    Err(error) => return Err(error)
  }
  for byte in prefix {
    if byte == b'\x00' {
      self.binary = true
      return Err(@source.ShortRead(offset~, requested=length, returned=8UL))
    }
  }
  match self.file.read_range(8UL, length - 8UL) {
    Ok(tail) => Ok(prefix + tail)
    Err(Io(..) as cause) => {
      // The meter needs the logical count. Keep the physical cause for the CLI.
      self.tail_io = Some(cause)
      Err(@source.ShortRead(offset~, requested=length, returned=8UL))
    }
    Err(ShortRead(returned~, ..)) =>
      Err(@source.ShortRead(offset~, requested=length, returned=8UL + returned))
    Err(SourceChanged(expected_size~, observed_size~, returned~, ..)) =>
      Err(
        @source.SourceChanged(
          offset=Some(offset),
          expected_size~,
          observed_size~,
          returned=8UL + returned,
        ),
      )
    Err(error) => Err(error)
  }
}

///|
impl @source.ByteSource for IndexInput with fn read_range_into(
  self,
  offset,
  length,
  destination,
) {
  let capacity = destination.length().to_uint64()
  if length > capacity {
    return Err(@source.Destination(offset~, required=length, capacity~))
  }
  @source.ByteSource::read_range(self, offset, length).map(bytes => {
    destination.blit_from_bytes(0, bytes, 0, bytes.length())
    @source.ReadStats::{
      range_reads: if length == 0UL {
        0UL
      } else {
        1UL
      },
      requested_bytes: length,
      returned_bytes: length,
    }
  })
}
