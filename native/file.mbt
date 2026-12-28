///|
/// A read-only local regular file pinned by a native handle. The handle is
/// released when the last reference goes out of scope.
struct FileSource {
  handle : FileHandle
  file_size : UInt64
}

///|
#derive(Eq, @debug.Debug)
pub(all) suberror OpenError {
  FileMissing
  NotRegularFile
  FileIo
}

///|
pub type FileHandle

///|
#borrow(path, status, size)
extern "C" fn file_open(
  path : Bytes,
  status : FixedArray[Int32],
  size : FixedArray[UInt64],
) -> FileHandle = "st_file_open"

///|
#borrow(handle, buffer, result)
extern "C" fn file_transfer(
  handle : FileHandle,
  offset : UInt64,
  length : Int32,
  buffer : FixedArray[Byte],
  result : FixedArray[UInt64],
) -> Int32 = "st_file_transfer"

///|
pub fn FileSource::open(path : String) -> FileSource raise OpenError {
  if path.contains("\u0000") {
    raise FileIo
  }
  let path = @utf8.encode((path + "\u0000")[:])
  let status : FixedArray[Int32] = [0]
  let size : FixedArray[UInt64] = [0UL]
  let handle = file_open(path, status, size)
  match status[0] {
    0 => { handle, file_size: size[0], }
    1 => raise FileMissing
    2 => raise NotRegularFile
    _ => raise FileIo
  }
}

///|
fn FileSource::transfer(
  self : FileSource,
  offset : UInt64,
  length : Int32,
  buffer : FixedArray[Byte],
  checking_size~ : Bool = false,
) -> Result[Unit, @source.ReadError] {
  let result = FixedArray::make(2, 0UL)
  let status = file_transfer(self.handle, offset, length, buffer, result)
  transfer_result(
    status,
    result,
    offset=if checking_size { None } else { Some(offset) },
    requested=length.to_uint64(),
    size=self.file_size,
  )
}

///|
fn transfer_result(
  status : Int32,
  result : FixedArray[UInt64],
  offset~ : UInt64?,
  requested~ : UInt64,
  size~ : UInt64,
) -> Result[Unit, @source.ReadError] {
  let start = offset.unwrap_or(0UL)
  let returned = result[1]
  match status {
    0 => Ok(())
    4 =>
      Err(
        @source.SourceChanged(
          offset~,
          expected_size=size,
          observed_size=result[0],
          returned~,
        ),
      )
    5 => Err(@source.ShortRead(offset=start, requested~, returned~))
    _ =>
      Err(
        @source.Io(offset=start, requested~, size~, reason="file read failed"),
      )
  }
}

///|
fn FileSource::check_range(
  self : FileSource,
  offset : UInt64,
  length : UInt64,
) -> Result[Unit, @source.ReadError] {
  let size = self.file_size
  if offset > size || length > size - offset || length > 0x7fff_ffffUL {
    return Err(
      @source.Io(offset~, requested=length, size~, reason="invalid file range"),
    )
  }
  Ok(())
}

///|
pub impl @source.ByteSource for FileSource with fn size(self) {
  self.transfer(0UL, 0, [], checking_size=true).map(_ => self.file_size)
}

///|
pub impl @source.ByteSource for FileSource with fn read_range(
  self,
  offset,
  length,
) {
  self
  .check_range(offset, length)
  .bind(_ => {
    let buffer = FixedArray::make(length.to_int(), b'\x00')
    self
    .transfer(offset, length.to_int(), buffer)
    .map(
      // This buffer is exclusively owned by this transfer.
      _ => buffer.unsafe_reinterpret_as_bytes(),
    )
  })
}

///|
pub impl @source.ByteSource for FileSource with fn read_range_into(
  self,
  offset,
  length,
  destination,
) {
  let capacity = destination.length().to_uint64()
  if length > capacity {
    return Err(@source.Destination(offset~, required=length, capacity~))
  }
  self
  .check_range(offset, length)
  .bind(_ => {
    self
    .transfer(offset, length.to_int(), destination)
    .map(_ => {
      range_reads: if length == 0UL {
        0UL
      } else {
        1UL
      },
      requested_bytes: length,
      returned_bytes: length,
    })
  })
}

///|
extern "C" fn windows_paths() -> Bool = "st_windows_paths"

///|
/// Resolves a shard name already validated by the shard index, against the
/// directory portion of its index path. Keep paths relative if supplied so.
pub fn sibling_path(index_path : String, shard_name : String) -> String {
  let windows = windows_paths()
  for i = index_path.length() - 1; i >= 0; i = i - 1 {
    if index_path[i] == '/' || (windows && index_path[i] == '\\') {
      return index_path[:i + 1].to_owned() + shard_name
    }
  }
  if windows && index_path.get(1) == Some(0x3a) {
    return index_path[:2].to_owned() + shard_name
  }
  shard_name
}
