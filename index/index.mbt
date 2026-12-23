///|
/// Index errors. Every variant names the tensor, shard, or field that
/// identifies the failure.
#derive(Eq, @debug.Debug)
pub(all) suberror IndexError {
  Source(@source.ReadError)
  Limit(resource~ : String, actual~ : UInt64, maximum~ : UInt64)
  Utf8
  /// position is a UTF-16 code unit index within the index text.
  Json(position~ : Int32, reason~ : String)
  DuplicateKey(position~ : Int32, key~ : String)
  InvalidIndex(field~ : String, reason~ : String)
  UnsafeShardName(tensor~ : String, shard~ : String, reason~ : String)
  /// The resolver has no source for a shard the index maps.
  MissingShard(tensor~ : String, shard~ : String)
  /// The resolver refused to open a shard the index maps.
  UnresolvedShard(tensor~ : String, shard~ : String, reason~ : String)
  /// The index maps a tensor that the shard header does not contain.
  MissingFromShard(tensor~ : String, shard~ : String)
  /// A shard header contains a tensor that the index does not map.
  MissingFromIndex(tensor~ : String, shard~ : String)
  /// A shard header contains a tensor that the index maps to another shard.
  ShardMismatch(tensor~ : String, shard~ : String, mapped_to~ : String)
  TotalSizeMismatch(declared~ : UInt64, actual~ : UInt64)
}

///|
// An index is a JSON document, so it shares the header size ceiling.
let index_ceiling : UInt64 = 100_000_000UL

///|
/// Structure limits applied while parsing a shard index.
#derive(Eq, @debug.Debug)
pub(all) struct IndexLimits {
  max_index_bytes : UInt64
  max_entries : UInt64
}

///|
pub fn IndexLimits::default() -> IndexLimits {
  { max_index_bytes: index_ceiling, max_entries: 1_000_000UL, }
}

///|
/// A validated Hugging Face style index: tensor name to shard file name, and
/// the declared payload total.
pub struct ShardIndex {
  priv weight_map : Map[String, String]
  priv total_size : UInt64
}

///|
/// Returns the validated shard file name that holds the tensor.
pub fn ShardIndex::shard_of(self : ShardIndex, tensor : String) -> String? {
  self.weight_map.get(tensor)
}

///|
/// Iterates over the tensor to shard entries in index order.
pub fn ShardIndex::iter_entries(self : ShardIndex) -> Iter[(String, String)] {
  self.weight_map.iter()
}

///|
/// Returns the distinct shard names in first appearance order.
pub fn ShardIndex::shard_names(self : ShardIndex) -> Array[String] {
  let names = []
  let seen = Map([])
  for _, shard in self.weight_map {
    if !seen.contains(shard) {
      seen[shard] = true
      names.push(shard)
    }
  }
  names
}

///|
pub fn ShardIndex::total_size(self : ShardIndex) -> UInt64 {
  self.total_size
}

///|
pub fn ShardIndex::tensor_count(self : ShardIndex) -> UInt64 {
  self.weight_map.length().to_uint64()
}

///|
/// Returns why a shard name is unsafe, or None when it is a plain file name.
/// A resolver only ever receives names that passed this check.
fn unsafe_shard_reason(name : String) -> String? {
  let length = name.length()
  if length == 0 {
    return Some("empty shard name")
  }
  for index in 0..<length {
    if name.get(index).unwrap_or(0) is (0..<=0x1f | 0x7f..<=0x9f) {
      return Some("control character in shard name")
    }
  }
  let first = name.get(0).unwrap_or(0)
  if first == 0x2f || first == 0x5c {
    return Some("absolute path")
  }
  let second = name.get(1).unwrap_or(0)
  if second == 0x3a &&
    ((first >= 0x41 && first <= 0x5a) || (first >= 0x61 && first <= 0x7a)) {
    return Some("drive letter")
  }
  for index in 0..<length {
    let unit = name.get(index).unwrap_or(0)
    if unit == 0x2f || unit == 0x5c {
      return Some("path separator")
    }
    if unit == 0x3a {
      return Some("colon in shard name")
    }
  }
  if name == "." || name == ".." {
    return Some("path traversal")
  }
  // Windows opens these names as a different file than the name suggests.
  let last = name.get(length - 1).unwrap_or(0)
  if last == 0x2e || last == 0x20 {
    return Some("trailing dot or space in shard name")
  }
  let base = name[:name.find_code_unit(0x2e).unwrap_or(length)].trim_end(
    chars=" ",
  )
  // The longest reserved device stem is CONOUT$.
  if base.length() > 7 {
    return None
  }
  let stem = base.to_owned().to_lower()
  if stem == "con" ||
    stem == "prn" ||
    stem == "aux" ||
    stem == "nul" ||
    stem == "conin$" ||
    stem == "conout$" {
    return Some("reserved device name")
  }
  if stem.length() == 4 && (stem.has_prefix("com") || stem.has_prefix("lpt")) {
    let digit = stem.get(3).unwrap_or(0)
    // Windows also recognizes the Latin-1 superscripts ¹, ² and ³.
    if digit is (0x31..<=0x39 | 0x00b9 | 0x00b2 | 0x00b3) {
      return Some("reserved device name")
    }
  }
  None
}

///|
fn enforce_limit(
  resource : String,
  actual : UInt64,
  maximum : UInt64,
) -> Unit raise IndexError {
  if actual > maximum {
    raise Limit(resource~, actual~, maximum~)
  }
}

///|
fn read_exact(
  source : &@source.ByteSource,
  offset : UInt64,
  requested : UInt64,
) -> Bytes raise IndexError {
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
/// Reads and validates one index document. Performs no shard reads.
pub fn parse_index(
  source : &@source.ByteSource,
  limits~ : IndexLimits = IndexLimits::default(),
  budget~ : @format.ReadBudget = @format.ReadBudget::default(),
) -> ShardIndex raise IndexError {
  let size = match source.size() {
    Ok(size) => size
    Err(error) => raise Source(error)
  }
  enforce_limit("index bytes", size, limits.max_index_bytes.min(index_ceiling))
  enforce_limit("range bytes", size, budget.max_range_bytes)
  enforce_limit("total bytes", size, budget.max_total_bytes)
  let bytes = read_exact(source, 0UL, size)
  // An index is a standalone JSON document, so a leading byte order mark is
  // dropped instead of being treated as content.
  let text = @utf8.decode(bytes[:], ignore_bom=true) catch { _ => raise Utf8 }
  parse_index_text(text, limits)
}
