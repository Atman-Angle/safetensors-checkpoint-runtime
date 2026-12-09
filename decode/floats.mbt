///|
#derive(Eq, @debug.Debug)
pub(all) enum DecodeError {
  DType(@format.DecodeError)
  ByteLength(actual~ : Int32, element_bytes~ : Int32)
  Destination(required~ : Int32, capacity~ : Int32)
}

///|
fn uint16_le(bytes : BytesView, offset : Int32) -> UInt32 {
  bytes[offset].to_uint() | (bytes[offset + 1].to_uint() << 8)
}

///|
fn f32_bits(bytes : BytesView, offset : Int32) -> UInt32 {
  uint16_le(bytes, offset) | (uint16_le(bytes, offset + 2) << 16)
}

///|
fn bf16_bits(bytes : BytesView, offset : Int32) -> UInt32 {
  uint16_le(bytes, offset) << 16
}

///|
fn f16_bits(bytes : BytesView, offset : Int32) -> UInt32 {
  let word = uint16_le(bytes, offset)
  let sign = (word & 0x8000U) << 16
  let exponent = (word >> 10) & 0x1fU
  let fraction = word & 0x03ffU
  match exponent {
    0U if fraction == 0U => sign
    0U => {
      // Normalize the subnormal's leading 1, then remove it from the fraction.
      let shift = fraction.clz() - 21
      let exponent32 = (113 - shift).reinterpret_as_uint()
      sign | (exponent32 << 23) | (((fraction << shift) & 0x03ffU) << 13)
    }
    31U => sign | 0x7f80_0000U | (fraction << 13)
    _ => sign | ((exponent + 112U) << 23) | (fraction << 13)
  }
}

///|
/// Converts little-endian F32, F16, or BF16 into caller-owned Float storage.
/// Returns the count written and leaves the destination suffix intact.
/// Finite values, signed zeros, and infinities widen exactly. NaNs retain
/// their classification across backends. All input checks precede writes.
pub fn decode_into(
  dtype : @format.DType,
  bytes : BytesView,
  destination : FixedArray[Float],
) -> Result[Int32, DecodeError] {
  let (width, word_bits) = match dtype {
    F32 => (4, f32_bits)
    F16 => (2, f16_bits)
    BF16 => (2, bf16_bits)
    Unknown(code) => return Err(DType(@format.UnknownDType(code)))
    _ => return Err(DType(@format.UnsupportedDecode(dtype)))
  }
  let length = bytes.length()
  if length % width != 0 {
    return Err(ByteLength(actual=length, element_bytes=width))
  }
  let required = length / width
  let capacity = destination.length()
  if capacity < required {
    return Err(Destination(required~, capacity~))
  }
  for index in 0..<required {
    destination[index] = Float::reinterpret_from_uint(
      word_bits(bytes, index * width),
    )
  }
  Ok(required)
}
