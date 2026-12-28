///|
test "A-01 to A-05 Native file ranges, direct buffer reads and preflight errors" {
  let source : &@source.ByteSource = FileSource::open(
    "fixtures/single-file/reference.safetensors",
  )
  assert_true(source.size() is Ok(248UL))
  assert_true(source.read_range(232UL, 4UL) is Ok(b"\x00\x00\xa0\x3f"))
  assert_true(source.read_range(248UL, 0UL) is Ok(b""))
  assert_true(
    source.read_range(248UL, 1UL)
    is Err(Io(offset=248UL, requested=1UL, size=248UL, ..)),
  )
  let destination : FixedArray[Byte] = [b'\xa5', b'\xa5', b'\xa5']
  assert_true(
    source.read_range_into(236UL, 4UL, destination)
    is Err(Destination(offset=236UL, required=4UL, capacity=3UL)),
  )
  assert_eq(destination, [b'\xa5', b'\xa5', b'\xa5'])
  assert_true(
    source.read_range_into(236UL, 2UL, destination)
    is Ok({ range_reads: 1UL, requested_bytes: 2UL, returned_bytes: 2UL, }),
  )
  assert_eq(destination, [b'\x01', b'\x00', b'\xa5'])
  assert_true(
    source.read_range_into(248UL, 0UL, destination)
    is Ok({ range_reads: 0UL, requested_bytes: 0UL, returned_bytes: 0UL, }),
  )
}

///|
test "native transfer statuses preserve incomplete read and snapshot errors" {
  let offset = Some(9UL)
  let requested = 16UL
  let size = 32UL
  assert_eq(
    transfer_result(5, [size, 8UL], offset~, requested~, size~),
    Err(@source.ShortRead(offset=9UL, requested~, returned=8UL)),
  )
  assert_eq(
    transfer_result(3, [size, 8UL], offset~, requested~, size~),
    Err(@source.Io(offset=9UL, requested~, size~, reason="file read failed")),
  )
  for returned in [0UL, requested] {
    assert_eq(
      transfer_result(3, [size, returned], offset~, requested~, size~),
      Err(@source.Io(offset=9UL, requested~, size~, reason="file read failed")),
    )
  }
  assert_eq(
    transfer_result(4, [31UL, 8UL], offset~, requested~, size~),
    Err(
      @source.SourceChanged(
        offset~,
        expected_size=size,
        observed_size=31UL,
        returned=8UL,
      ),
    ),
  )
}
