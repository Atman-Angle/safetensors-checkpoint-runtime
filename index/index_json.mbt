///|
// Read the index schema directly so entry limits, duplicate keys and unsafe
// shard names are checked before the next value is collected. The core JSON
// parser handles string escapes and Unicode scalar validation per token.
priv struct IndexParser {
  text : String
  mut position : Int32
}

///|
let max_uint64 : UInt64 = 0xffff_ffff_ffff_ffffUL

///|
let max_metadata_depth : Int32 = 32

///|
fn IndexParser::peek(self : IndexParser) -> UInt16 {
  self.text.get(self.position).unwrap_or(0)
}

///|
fn IndexParser::skip_whitespace(self : IndexParser) -> Unit {
  while self.peek() is (0x20 | 0x09 | 0x0a | 0x0d) {
    self.position += 1
  }
}

///|
fn IndexParser::take(self : IndexParser, token : UInt16) -> Bool {
  self.skip_whitespace()
  if self.peek() == token {
    self.position += 1
    true
  } else {
    false
  }
}

///|
fn IndexParser::expect(
  self : IndexParser,
  token : UInt16,
  reason : String,
) -> Unit raise IndexError {
  if !self.take(token) {
    raise Json(position=self.position, reason~)
  }
}

///|
fn IndexParser::string(self : IndexParser) -> String raise IndexError {
  self.skip_whitespace()
  let start = self.position
  self.expect(0x22, "expected a JSON string")
  while self.position < self.text.length() {
    match self.peek() {
      0x22 => {
        self.position += 1
        let token = self.text[start:self.position]
        let parsed = @json.parse(token) catch {
          error => raise Json(position=start, reason=error.to_string())
        }
        guard parsed is String(value) else {
          raise Json(position=start, reason="expected a JSON string")
        }
        return value
      }
      0x5c => {
        self.position += 1
        if self.position == self.text.length() {
          break
        }
      }
      _ => ()
    }
    self.position += 1
  }
  raise Json(position=start, reason="unterminated JSON string")
}

///|
fn IndexParser::number_digits(self : IndexParser) -> Unit raise IndexError {
  if !(self.peek() is (0x30..<=0x39)) {
    raise Json(position=self.position, reason="expected a digit in JSON number")
  }
  while self.peek() is (0x30..<=0x39) {
    self.position += 1
  }
}

///|
fn IndexParser::check_leading_zero(self : IndexParser) -> Unit raise IndexError {
  if self.peek() == 0x30 &&
    self.text.get(self.position + 1) is Some(0x30..<=0x39) {
    raise Json(position=self.position, reason="leading zero in JSON number")
  }
}

///|
/// Reads an unsigned JSON integer and rejects every other number form.
fn IndexParser::unsigned(
  self : IndexParser,
  field : String,
) -> UInt64 raise IndexError {
  self.skip_whitespace()
  let negative = self.peek() == 0x2d
  if negative {
    self.position += 1
  }
  if !(self.peek() is (0x30..<=0x39)) {
    if negative || !(self.peek() is (0x22 | 0x5b | 0x7b | 0x74 | 0x66 | 0x6e)) {
      raise Json(position=self.position, reason="expected a JSON value")
    }
    raise InvalidIndex(field~, reason="expected an unsigned JSON integer")
  }
  self.check_leading_zero()
  let mut value = 0UL
  let mut overflow = false
  while self.peek() is (0x30..<=0x39) {
    let digit = (self.peek() - 0x30).to_uint64()
    if value > (max_uint64 - digit) / 10UL {
      overflow = true
    } else if !overflow {
      value = value * 10UL + digit
    }
    self.position += 1
  }
  let fraction = self.peek() == 0x2e
  if fraction {
    self.position += 1
    self.number_digits()
  }
  let exponent = self.peek() is (0x45 | 0x65)
  if exponent {
    self.position += 1
    if self.peek() is (0x2b | 0x2d) {
      self.position += 1
    }
    self.number_digits()
  }
  if negative || fraction || exponent {
    raise InvalidIndex(field~, reason="expected an unsigned JSON integer")
  }
  if overflow {
    raise InvalidIndex(field~, reason="value exceeds UInt64")
  }
  value
}

///|
/// Validates a JSON number without keeping it.
fn IndexParser::number(self : IndexParser) -> Unit raise IndexError {
  self.skip_whitespace()
  if self.peek() == 0x2d {
    self.position += 1
  }
  self.check_leading_zero()
  self.number_digits()
  if self.peek() == 0x2e {
    self.position += 1
    self.number_digits()
  }
  if self.peek() is (0x45 | 0x65) {
    self.position += 1
    if self.peek() is (0x2b | 0x2d) {
      self.position += 1
    }
    self.number_digits()
  }
}

///|
fn IndexParser::literal(
  self : IndexParser,
  word : String,
) -> Unit raise IndexError {
  let start = self.position
  let mut offset = 0
  while offset < word.length() {
    if self.text.get(start + offset) != word.get(offset) {
      raise Json(position=start, reason="expected a JSON literal")
    }
    offset += 1
  }
  self.position = start + offset
}

///|
/// Validates and discards a JSON value that carries no index semantics.
fn IndexParser::skip_value(
  self : IndexParser,
  depth : Int32,
) -> Unit raise IndexError {
  self.skip_whitespace()
  match self.peek() {
    0x22 => self.string() |> ignore
    0x7b => {
      if depth >= max_metadata_depth {
        raise Limit(
          resource="metadata depth",
          actual=depth.to_uint64() + 1UL,
          maximum=max_metadata_depth.to_uint64(),
        )
      }
      self.position += 1
      if !self.take(0x7d) {
        let seen = Map([])
        while true {
          self.skip_whitespace()
          let position = self.position
          let key = self.string()
          if seen.contains(key) {
            raise DuplicateKey(position~, key~)
          }
          seen[key] = true
          self.expect(0x3a, "expected ':' after an object key")
          self.skip_value(depth + 1)
          if self.take(0x7d) {
            break
          }
          self.expect(0x2c, "expected ',' between object members")
        }
      }
    }
    0x5b => {
      if depth >= max_metadata_depth {
        raise Limit(
          resource="metadata depth",
          actual=depth.to_uint64() + 1UL,
          maximum=max_metadata_depth.to_uint64(),
        )
      }
      self.position += 1
      if !self.take(0x5d) {
        while true {
          self.skip_value(depth + 1)
          if self.take(0x5d) {
            break
          }
          self.expect(0x2c, "expected ',' between array elements")
        }
      }
    }
    0x74 => self.literal("true")
    0x66 => self.literal("false")
    0x6e => self.literal("null")
    0x2d | 0x30..<=0x39 => self.number()
    _ => raise Json(position=self.position, reason="expected a JSON value")
  }
}

///|
/// Reads the metadata object and returns its declared total_size.
fn IndexParser::metadata(self : IndexParser) -> UInt64 raise IndexError {
  self.expect(0x7b, "expected a metadata object")
  let seen = Map([])
  let mut total_size = None
  if !self.take(0x7d) {
    while true {
      self.skip_whitespace()
      let position = self.position
      let key = self.string()
      if seen.contains(key) {
        raise DuplicateKey(position~, key~)
      }
      seen[key] = true
      self.expect(0x3a, "expected ':' after a metadata key")
      if key == "total_size" {
        total_size = Some(self.unsigned("total_size"))
      } else {
        self.skip_value(0)
      }
      if self.take(0x7d) {
        break
      }
      self.expect(0x2c, "expected ',' between metadata fields")
    }
  }
  guard total_size is Some(total_size) else {
    raise InvalidIndex(field="total_size", reason="required field")
  }
  total_size
}

///|
/// Reads the weight_map object and validates every shard name.
fn IndexParser::weight_map(
  self : IndexParser,
  limits : IndexLimits,
) -> Map[String, String] raise IndexError {
  self.expect(0x7b, "expected a weight_map object")
  let weight_map = Map([])
  if !self.take(0x7d) {
    while true {
      self.skip_whitespace()
      let position = self.position
      if self.peek() != 0x22 {
        raise Json(position~, reason="expected a JSON string")
      }
      enforce_limit(
        "index entries",
        weight_map.length().to_uint64() + 1UL,
        limits.max_entries,
      )
      let tensor = self.string()
      if weight_map.contains(tensor) {
        raise DuplicateKey(position~, key=tensor)
      }
      self.expect(0x3a, "expected ':' after a weight_map key")
      let shard = self.string()
      if unsafe_shard_reason(shard) is Some(reason) {
        raise UnsafeShardName(tensor~, shard~, reason~)
      }
      weight_map[tensor] = shard
      if self.take(0x7d) {
        break
      }
      self.expect(0x2c, "expected ',' between weight_map entries")
    }
  }
  weight_map
}

///|
fn parse_index_text(
  text : String,
  limits : IndexLimits,
) -> ShardIndex raise IndexError {
  let parser = { text, position: 0, }
  parser.skip_whitespace()
  if parser.peek() != 0x7b {
    raise InvalidIndex(field="index", reason="index must begin with '{'")
  }
  parser.position += 1
  let mut total_size = None
  let mut weight_map = None
  if !parser.take(0x7d) {
    while true {
      parser.skip_whitespace()
      let position = parser.position
      let key = parser.string()
      if (key == "metadata" && total_size is Some(_)) ||
        (key == "weight_map" && weight_map is Some(_)) {
        raise DuplicateKey(position~, key~)
      }
      parser.expect(0x3a, "expected ':' after an index key")
      match key {
        "metadata" => total_size = Some(parser.metadata())
        "weight_map" => weight_map = Some(parser.weight_map(limits))
        _ => raise InvalidIndex(field=key, reason="unknown index field")
      }
      if parser.take(0x7d) {
        break
      }
      parser.expect(0x2c, "expected ',' between index fields")
    }
  }
  // A standalone JSON document may be padded with insignificant whitespace.
  parser.skip_whitespace()
  if parser.position != text.length() {
    raise Json(
      position=parser.position,
      reason="trailing content after the index",
    )
  }
  guard total_size is Some(total_size) else {
    raise InvalidIndex(field="metadata", reason="required field")
  }
  guard weight_map is Some(weight_map) else {
    raise InvalidIndex(field="weight_map", reason="required field")
  }
  { weight_map, total_size, }
}
