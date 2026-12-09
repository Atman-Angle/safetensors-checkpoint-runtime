///|
fn comparable_word(value : Float) -> UInt32 {
  if value.is_nan() {
    0x7fc0_0000U
  } else {
    value.reinterpret_as_uint()
  }
}

///|
fn assert_checkpoint_values(
  name : String,
  dtype : @format.DType,
  expected : Array[UInt32],
) -> Unit raise {
  let checkpoint = @runtime.Checkpoint::open(
    @source.BytesSource::new(float_checkpoint()),
  )
  let spec = checkpoint.tensor(name)
  assert_eq(spec.dtype, dtype)
  assert_eq(spec.shape(), [17UL])
  assert_eq(spec.element_count, 17UL)
  let raw = checkpoint.read_raw(name)
  let output = FixedArray::make(expected.length() + 1, (42.0 : Float))
  assert_eq(
    @decode.decode_into(spec.dtype, raw[:], output),
    Ok(expected.length()),
  )
  for index in 0..<expected.length() {
    assert_eq(comparable_word(output[index]), expected[index])
  }
  assert_eq(output[expected.length()], (42.0 : Float))
}

///|
test "C-03 F32 matches NumPy word for word from a checkpoint" {
  assert_checkpoint_values("f32", F32, f32_reference())
}

///|
test "C-04 F16 and BF16 samples match NumPy including signed zeros, NaNs and infinities" {
  assert_checkpoint_values("f16", F16, f16_reference())
  assert_checkpoint_values("bf16", BF16, bf16_reference())
}

///|
fn check_all_16bit_words(
  dtype : @format.DType,
  checksums : Array[UInt32],
) -> Unit raise {
  let output = FixedArray::make(256, (0.0 : Float))
  assert_eq(checksums.length(), 256)
  for upper in 0..<256 {
    let input = Array::makei(512, index => {
      if index % 2 == 0 {
        (index / 2).to_byte()
      } else {
        upper.to_byte()
      }
    })
    let raw = Bytes::from_array(input[:])
    assert_eq(@decode.decode_into(dtype, raw[:], output), Ok(256))
    let mut checksum = 2166136261U
    for value in output {
      checksum = (checksum ^ comparable_word(value)) * 16777619U
    }
    assert_eq(checksum, checksums[upper], msg="dtype upper byte \{upper}")
  }
}

///|
test "C-04 all F16 and BF16 bit patterns match NumPy block checksums" {
  check_all_16bit_words(F16, f16_checksums())
  check_all_16bit_words(BF16, bf16_checksums())
}

///|
test "C-05 known and unknown dtypes are readable with distinct decode statuses" {
  let header = b"{\"integer\":{\"dtype\":\"I16\",\"shape\":[1],\"data_offsets\":[0,2]}," +
    b"\"future\":{\"dtype\":\"FUTURE_24\",\"shape\":[1],\"data_offsets\":[2,5]}}"
  let prefix = Array::makei(8, index => {
    (header.length().to_uint64() >> (index * 8)).to_byte()
  })
  let bytes = Bytes::from_array(prefix[:]) + header + b"\x34\x12\xab\xcd\xef"
  let checkpoint = @runtime.Checkpoint::open(@source.BytesSource::new(bytes))
  let output = FixedArray::make(1, (42.0 : Float))
  let integer = checkpoint.read_raw("integer")
  assert_eq(integer, b"\x34\x12")
  assert_eq(
    @decode.decode_into(checkpoint.tensor("integer").dtype, integer[:], output),
    Err(DType(UnsupportedDecode(I16))),
  )
  let future = checkpoint.read_raw("future")
  assert_eq(future, b"\xab\xcd\xef")
  assert_eq(
    @decode.decode_into(checkpoint.tensor("future").dtype, future[:], output),
    Err(DType(UnknownDType("FUTURE_24"))),
  )
  assert_eq(output[0], (42.0 : Float))
}

///|
test "decoder checks byte alignment and capacity before writing, and accepts empty input" {
  let output = FixedArray::make(1, (42.0 : Float))
  let bytes = b"\xff\x00\x00\x80\x3f\x00"
  assert_eq(@decode.decode_into(F32, bytes[1:5], output), Ok(1))
  assert_eq(output[0], (1.0 : Float))
  assert_eq(
    @decode.decode_into(F32, bytes[1:], output),
    Err(ByteLength(actual=5, element_bytes=4)),
  )
  assert_eq(
    @decode.decode_into(BF16, bytes[1:5], output),
    Err(Destination(required=2, capacity=1)),
  )
  assert_eq(@decode.decode_into(F16, bytes[:0], output), Ok(0))
  assert_eq(output[0], (1.0 : Float))
}
