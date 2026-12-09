///|
// Read the fixed header schema directly so rank and tensor-count limits can be
// checked before collecting the next value. The core JSON parser handles
// string escapes and Unicode scalar validation for each string token.
priv struct HeaderParser {
  text : String
  mut position : Int32
}

///|
fn HeaderParser::peek(self : HeaderParser) -> UInt16 {
  self.text.get(self.position).unwrap_or(0)
}

///|
fn HeaderParser::skip_whitespace(self : HeaderParser) -> Unit {
  while self.peek() is (0x20 | 0x09 | 0x0a | 0x0d) {
    self.position += 1
  }
}

///|
fn HeaderParser::take(self : HeaderParser, token : UInt16) -> Bool {
  self.skip_whitespace()
  if self.peek() == token {
    self.position += 1
    true
  } else {
    false
  }
}

///|
fn HeaderParser::expect(
  self : HeaderParser,
  token : UInt16,
  reason : String,
) -> Unit raise FormatError {
  if !self.take(token) {
    raise Json(position=self.position, reason~)
  }
}

///|
fn HeaderParser::string(self : HeaderParser) -> String raise FormatError {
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
fn HeaderParser::number_digits(self : HeaderParser) -> Unit raise FormatError {
  if !(self.peek() is (0x30..<=0x39)) {
    raise Json(position=self.position, reason="expected a digit in JSON number")
  }
  while self.peek() is (0x30..<=0x39) {
    self.position += 1
  }
}

///|
fn HeaderParser::unsigned(
  self : HeaderParser,
  tensor : String,
  field : String,
) -> UInt64 raise FormatError {
  self.skip_whitespace()
  let negative = self.peek() == 0x2d
  if negative {
    self.position += 1
  }
  if !(self.peek() is (0x30..<=0x39)) {
    if negative || !(self.peek() is (0x22 | 0x5b | 0x7b | 0x74 | 0x66 | 0x6e)) {
      raise Json(position=self.position, reason="expected a JSON value")
    }
    raise InvalidHeader(
      tensor=Some(tensor),
      field~,
      reason="expected an unsigned JSON integer",
    )
  }
  let start = self.position
  if self.peek() == 0x30 && self.text.get(start + 1) is Some(0x30..<=0x39) {
    raise Json(position=start, reason="leading zero in JSON number")
  }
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
    raise InvalidHeader(
      tensor=Some(tensor),
      field~,
      reason="expected an unsigned JSON integer",
    )
  }
  if overflow {
    let reason = if field == "shape" {
      "shape dimension exceeds UInt64"
    } else {
      "data offset exceeds UInt64"
    }
    raise InvalidLayout(tensor=Some(tensor), offset=None, reason~)
  }
  value
}

///|
fn HeaderParser::metadata(
  self : HeaderParser,
) -> Map[String, String] raise FormatError {
  self.expect(0x7b, "expected a metadata object")
  let metadata = Map([])
  if !self.take(0x7d) {
    while true {
      self.skip_whitespace()
      let position = self.position
      let key = self.string()
      if metadata.contains(key) {
        raise DuplicateKey(position~, key~, tensor=None)
      }
      self.expect(0x3a, "expected ':' after a metadata key")
      metadata[key] = self.string()
      if self.take(0x7d) {
        break
      }
      self.expect(0x2c, "expected ',' between metadata fields")
    }
  }
  metadata
}

///|
fn HeaderParser::dimensions(
  self : HeaderParser,
  tensor : String,
  limits : Limits,
) -> Array[UInt64] raise FormatError {
  self.expect(0x5b, "expected a shape array")
  let dimensions = []
  if !self.take(0x5d) {
    while true {
      enforce_limit(
        "rank",
        dimensions.length().to_uint64() + 1UL,
        limits.max_rank,
        tensor~,
      )
      let dimension = self.unsigned(tensor, "shape")
      enforce_limit("dimension", dimension, limits.max_dimension, tensor~)
      dimensions.push(dimension)
      if self.take(0x5d) {
        break
      }
      self.expect(0x2c, "expected ',' between dimensions")
    }
  }
  dimensions
}

///|
fn HeaderParser::offsets(
  self : HeaderParser,
  tensor : String,
) -> (UInt64, UInt64) raise FormatError {
  self.expect(0x5b, "expected a data_offsets array")
  let start = self.unsigned(tensor, "data_offsets")
  self.expect(0x2c, "expected two data offsets")
  let end = self.unsigned(tensor, "data_offsets")
  self.expect(0x5d, "expected the end of data_offsets")
  (start, end)
}

///|
fn HeaderParser::tensor(
  self : HeaderParser,
  name : String,
  layout : FileLayout,
  limits : Limits,
) -> TensorSpec raise FormatError {
  self.expect(0x7b, "expected a tensor object")
  let mut dtype = None
  let mut dimensions = None
  let mut offsets = None
  if !self.take(0x7d) {
    while true {
      self.skip_whitespace()
      let position = self.position
      let key = self.string()
      self.expect(0x3a, "expected ':' after a tensor field")
      match key {
        "dtype" if dtype is None =>
          dtype = Some(DType::from_code(self.string()))
        "shape" if dimensions is None =>
          dimensions = Some(self.dimensions(name, limits))
        "data_offsets" if offsets is None => offsets = Some(self.offsets(name))
        "dtype" | "shape" | "data_offsets" =>
          raise DuplicateKey(position~, key~, tensor=Some(name))
        _ =>
          raise InvalidHeader(
            tensor=Some(name),
            field=key,
            reason="unknown tensor field",
          )
      }
      if self.take(0x7d) {
        break
      }
      self.expect(0x2c, "expected ',' between tensor fields")
    }
  }
  guard dtype is Some(dtype) else {
    raise InvalidHeader(
      tensor=Some(name),
      field="dtype",
      reason="required field",
    )
  }
  guard dimensions is Some(dimensions) else {
    raise InvalidHeader(
      tensor=Some(name),
      field="shape",
      reason="required field",
    )
  }
  guard offsets is Some((start, end)) else {
    raise InvalidHeader(
      tensor=Some(name),
      field="data_offsets",
      reason="required field",
    )
  }
  make_tensor(name, dtype, dimensions, start, end, layout, limits)
}

///|
fn parse_header(
  text : String,
  layout : FileLayout,
  limits : Limits,
) -> Header raise FormatError {
  let parser = { text, position: 0, }
  if parser.peek() != 0x7b {
    raise InvalidHeader(
      tensor=None,
      field="header",
      reason="header must begin with '{'",
    )
  }
  parser.position += 1
  let tensors = Map([])
  let mut attributes = None
  if !parser.take(0x7d) {
    while true {
      parser.skip_whitespace()
      let position = parser.position
      let name = parser.string()
      if tensors.contains(name) ||
        (name == "__metadata__" && attributes is Some(_)) {
        raise DuplicateKey(position~, key=name, tensor=None)
      }
      parser.expect(0x3a, "expected ':' after a header key")
      if name == "__metadata__" {
        attributes = Some(parser.metadata())
      } else {
        enforce_limit(
          "tensors",
          tensors.length().to_uint64() + 1UL,
          limits.max_tensors,
        )
        tensors[name] = parser.tensor(name, layout, limits)
      }
      if parser.take(0x7d) {
        break
      }
      parser.expect(0x2c, "expected ',' between header fields")
    }
  }
  while parser.peek() == 0x20 {
    parser.position += 1
  }
  if parser.position != text.length() {
    raise Json(
      position=parser.position,
      reason="expected only space padding after the header",
    )
  }
  validate_layout(tensors, layout)
  { layout, tensors, attributes: attributes.unwrap_or(Map([])), }
}
