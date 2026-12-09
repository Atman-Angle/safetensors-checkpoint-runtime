///|
fn element_count(
  name : String,
  dimensions : Array[UInt64],
  offset : UInt64,
  maximum : UInt64,
) -> UInt64 raise FormatError {
  // Every dimension has already been validated. A zero anywhere makes the
  // mathematical product zero, even when an earlier partial product overflows.
  if dimensions.contains(0UL) {
    return 0UL
  }
  let mut count = 1UL
  for dimension in dimensions {
    if count > max_uint64 / dimension {
      raise InvalidLayout(
        tensor=Some(name),
        offset=Some(offset),
        reason="shape product exceeds UInt64",
      )
    }
    count *= dimension
  }
  enforce_limit("elements", count, maximum, tensor=name)
  count
}

///|
fn make_tensor(
  name : String,
  dtype : DType,
  dimensions : Array[UInt64],
  start : UInt64,
  end : UInt64,
  layout : FileLayout,
  limits : Limits,
) -> TensorSpec raise FormatError {
  let element_count = element_count(
    name,
    dimensions,
    start,
    limits.max_elements,
  )
  let tensor = Some(name)
  if start > end {
    raise InvalidLayout(
      tensor~,
      offset=Some(start),
      reason="reversed data offsets",
    )
  }
  if end > layout.file_size - layout.data_offset {
    raise InvalidLayout(
      tensor~,
      offset=Some(end),
      reason="data offset exceeds payload size",
    )
  }
  let byte_length = end - start
  if element_count == 0UL && byte_length != 0UL {
    raise InvalidLayout(
      tensor~,
      offset=Some(start),
      reason="empty tensor must occupy zero bytes",
    )
  }
  if dtype.bit_width() is Some(width) {
    // Compute bytes without first overflowing an intermediate count of bits.
    let groups = element_count / 8UL
    let remaining_bits = element_count % 8UL * width
    let remaining_bytes = remaining_bits / 8UL
    if remaining_bits % 8UL != 0 {
      raise InvalidLayout(
        tensor~,
        offset=Some(start),
        reason="tensor is not byte aligned",
      )
    }
    if groups > (max_uint64 - remaining_bytes) / width {
      raise InvalidLayout(
        tensor~,
        offset=Some(start),
        reason="tensor byte length exceeds UInt64",
      )
    }
    if groups * width + remaining_bytes != byte_length {
      raise InvalidLayout(
        tensor~,
        offset=Some(start),
        reason="offset length does not match dtype and shape",
      )
    }
  }
  { name, dtype, dimensions, data_offset: start, byte_length, element_count, }
}

///|
fn validate_layout(
  tensors : Map[String, TensorSpec],
  layout : FileLayout,
) -> Unit raise FormatError {
  let ordered = []
  for _, tensor in tensors {
    ordered.push(tensor)
  }
  // At a shared start, zero-length tensors arrive before the nonempty range.
  ordered.sort_by((a, b) => {
    let by_start = a.data_offset.compare(b.data_offset)
    if by_start == 0 {
      a.byte_length.compare(b.byte_length)
    } else {
      by_start
    }
  })
  let mut cursor = 0UL
  for tensor in ordered {
    if tensor.data_offset != cursor {
      let reason = if tensor.data_offset < cursor {
        "overlapping data offsets"
      } else {
        "gap before tensor"
      }
      raise InvalidLayout(
        tensor=Some(tensor.name),
        offset=Some(tensor.data_offset),
        reason~,
      )
    }
    cursor += tensor.byte_length
  }
  if cursor != layout.file_size - layout.data_offset {
    raise InvalidLayout(
      tensor=None,
      offset=Some(cursor),
      reason="trailing payload bytes",
    )
  }
}
