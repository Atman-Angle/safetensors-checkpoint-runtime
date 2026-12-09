///|
let prefix_bytes : UInt64 = 8UL

///|
let max_uint64 : UInt64 = 0xffff_ffff_ffff_ffffUL

///|
// SafeTensors caps header length at 100 MB. This also bounds index conversions.
let header_ceiling : UInt64 = 100_000_000UL

///|
/// Structure limits applied during metadata inspection.
#derive(Eq, @debug.Debug)
pub(all) struct Limits {
  max_header_bytes : UInt64
  max_file_bytes : UInt64
  max_tensors : UInt64
  max_rank : UInt64
  max_dimension : UInt64
  max_elements : UInt64
}

///|
pub fn Limits::default() -> Limits {
  {
    max_header_bytes: header_ceiling,
    max_file_bytes: max_uint64,
    max_tensors: 1_000_000UL,
    max_rank: 64UL,
    max_dimension: max_uint64,
    max_elements: max_uint64,
  }
}

///|
/// Requested byte limits for one inspection, including the fixed prefix.
#derive(Eq, @debug.Debug)
pub(all) struct ReadBudget {
  max_range_bytes : UInt64
  max_total_bytes : UInt64
}

///|
pub fn ReadBudget::default() -> ReadBudget {
  {
    max_range_bytes: header_ceiling,
    max_total_bytes: header_ceiling + prefix_bytes,
  }
}

///|
#derive(Eq, @debug.Debug)
pub(all) suberror FormatError {
  Source(@source.ReadError)
  Limit(
    resource~ : String,
    actual~ : UInt64,
    maximum~ : UInt64,
    tensor~ : String?,
  )
  Utf8
  /// position is a UTF-16 code unit index within the header text.
  Json(position~ : Int32, reason~ : String)
  DuplicateKey(position~ : Int32, key~ : String, tensor~ : String?)
  InvalidHeader(tensor~ : String?, field~ : String, reason~ : String)
  /// When available, offset is relative to the data section.
  InvalidLayout(tensor~ : String?, offset~ : UInt64?, reason~ : String)
}

///|
/// A validated tensor descriptor. Offsets are relative to the data section.
pub struct TensorSpec {
  name : String
  dtype : DType
  priv dimensions : Array[UInt64]
  data_offset : UInt64
  byte_length : UInt64
  element_count : UInt64
}

///|
/// Returns a copy of the dimensions. An empty shape denotes a scalar.
pub fn TensorSpec::shape(self : TensorSpec) -> Array[UInt64] {
  self.dimensions.copy()
}

///|
#derive(Eq, @debug.Debug)
pub struct FileLayout {
  header_offset : UInt64
  data_offset : UInt64
  file_size : UInt64
}

///|
/// Validated layout, tensor descriptors, and optional string metadata.
pub struct Header {
  layout : FileLayout
  priv tensors : Map[String, TensorSpec]
  priv attributes : Map[String, String]
}

///|
pub fn Header::tensor(self : Header, name : String) -> TensorSpec? {
  self.tensors.get(name)
}

///|
/// Iterates over the validated specifications in header order.
pub fn Header::iter_tensors(self : Header) -> Iter[TensorSpec] {
  self.tensors.iter().map(entry => entry.1)
}

///|
/// Returns a new array of specifications in header order.
pub fn Header::list_tensors(self : Header) -> Array[TensorSpec] {
  self.iter_tensors().collect()
}

///|
pub fn Header::metadata(self : Header) -> Map[String, String] {
  self.attributes.copy()
}

///|
fn enforce_limit(
  resource : String,
  actual : UInt64,
  maximum : UInt64,
  tensor? : String,
) -> Unit raise FormatError {
  if actual > maximum {
    raise Limit(resource~, actual~, maximum~, tensor~)
  }
}

///|
fn read_exact(
  source : &@source.ByteSource,
  offset : UInt64,
  requested : UInt64,
) -> Bytes raise FormatError {
  match source.read_range(offset, requested) {
    Err(error) => raise Source(error)
    Ok(bytes) => {
      let returned = bytes.length().to_uint64()
      if returned != requested {
        raise Source(@source.ShortRead(offset~, requested~, returned~))
      }
      bytes
    }
  }
}

///|
/// Reads and validates the prefix and header. Performs no payload reads.
pub fn Header::open(
  source : &@source.ByteSource,
  limits~ : Limits = Limits::default(),
  budget~ : ReadBudget = ReadBudget::default(),
) -> Header raise FormatError {
  let file_size = match source.size() {
    Ok(size) => size
    Err(error) => raise Source(error)
  }
  enforce_limit("file bytes", file_size, limits.max_file_bytes)
  if file_size < prefix_bytes {
    raise InvalidHeader(
      tensor=None,
      field="prefix",
      reason="truncated length prefix",
    )
  }
  enforce_limit("range bytes", prefix_bytes, budget.max_range_bytes)
  enforce_limit("total bytes", prefix_bytes, budget.max_total_bytes)
  let prefix = read_exact(source, 0UL, prefix_bytes)
  let mut header_bytes = 0UL
  for index in 0..<8 {
    header_bytes = header_bytes | (prefix[index].to_uint64() << (index * 8))
  }
  enforce_limit(
    "header bytes",
    header_bytes,
    limits.max_header_bytes.min(header_ceiling),
  )
  if header_bytes < 2UL || header_bytes > file_size - prefix_bytes {
    raise InvalidHeader(
      tensor=None,
      field="header",
      reason="invalid or truncated header length",
    )
  }
  let data_offset = prefix_bytes + header_bytes
  enforce_limit("range bytes", header_bytes, budget.max_range_bytes)
  enforce_limit("total bytes", data_offset, budget.max_total_bytes)
  let bytes = read_exact(source, prefix_bytes, header_bytes)
  let text = @utf8.decode(bytes[:]) catch { _ => raise Utf8 }
  let layout = { header_offset: prefix_bytes, data_offset, file_size, }
  parse_header(text, layout, limits)
}
