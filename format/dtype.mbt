///|
/// SafeTensors dtype codes recognized for layout validation.
#derive(Eq, @debug.Debug)
pub(all) enum DType {
  BOOL
  U8
  I8
  U16
  I16
  U32
  I32
  U64
  I64
  F16
  BF16
  F32
  F64
  C64
  F8_E4M3
  F8_E5M2
  F8_E8M0
  F6_E2M3
  F6_E3M2
  F4
  Unknown(String)
}

///|
pub fn DType::from_code(code : String) -> DType {
  match code {
    "BOOL" => BOOL
    "U8" => U8
    "I8" => I8
    "U16" => U16
    "I16" => I16
    "U32" => U32
    "I32" => I32
    "U64" => U64
    "I64" => I64
    "F16" => F16
    "BF16" => BF16
    "F32" => F32
    "F64" => F64
    "C64" => C64
    "F8_E4M3" => F8_E4M3
    "F8_E5M2" => F8_E5M2
    "F8_E8M0" => F8_E8M0
    "F6_E2M3" => F6_E2M3
    "F6_E3M2" => F6_E3M2
    "F4" => F4
    _ => Unknown(code)
  }
}

///|
/// The width in bits, including packed dtypes. Unknown codes have no width.
pub fn DType::bit_width(self : DType) -> UInt64? {
  match self {
    BOOL | U8 | I8 | F8_E4M3 | F8_E5M2 | F8_E8M0 => Some(8UL)
    U16 | I16 | F16 | BF16 => Some(16UL)
    U32 | I32 | F32 => Some(32UL)
    U64 | I64 | F64 | C64 => Some(64UL)
    F6_E2M3 | F6_E3M2 => Some(6UL)
    F4 => Some(4UL)
    Unknown(_) => None
  }
}

///|
#derive(Eq, @debug.Debug)
pub(all) enum DecodeError {
  UnknownDType(String)
  UnsupportedDecode(DType)
}

///|
/// Checks the format's dtype policy for numeric decoding.
pub fn DType::check_numeric_dtype(self : DType) -> Result[Unit, DecodeError] {
  match self {
    F16 | BF16 | F32 => Ok(())
    Unknown(code) => Err(UnknownDType(code))
    _ => Err(UnsupportedDecode(self))
  }
}

///|
/// Returns the exact code used in the SafeTensors header.
pub fn DType::code(self : DType) -> String {
  match self {
    BOOL => "BOOL"
    U8 => "U8"
    I8 => "I8"
    U16 => "U16"
    I16 => "I16"
    U32 => "U32"
    I32 => "I32"
    U64 => "U64"
    I64 => "I64"
    F16 => "F16"
    BF16 => "BF16"
    F32 => "F32"
    F64 => "F64"
    C64 => "C64"
    F8_E4M3 => "F8_E4M3"
    F8_E5M2 => "F8_E5M2"
    F8_E8M0 => "F8_E8M0"
    F6_E2M3 => "F6_E2M3"
    F6_E3M2 => "F6_E3M2"
    F4 => "F4"
    Unknown(code) => code
  }
}
