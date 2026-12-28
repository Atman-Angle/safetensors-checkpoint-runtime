///|
suberror CliError {
  Failure(Json)
}

///|
fn issue(
  category : String,
  code : String,
  message : String,
  fields~ : Map[String, Json] = Map([]),
) -> Json {
  fields["category"] = @json.to_json(category)
  fields["code"] = @json.to_json(code)
  fields["message"] = @json.to_json(message)
  Json::object(fields)
}

///|
fn file_error(path : String, error : @native.OpenError) -> Json {
  let (code, message) = match error {
    FileMissing => ("file_missing", "file does not exist")
    NotRegularFile =>
      ("not_regular_file", "expected a regular file without a link")
    FileIo => ("open_failed", "could not open file")
  }
  issue("Io", code, message, fields={ "file": @json.to_json(path) })
}

///|
fn read_error(error : @source.ReadError) -> Json {
  match error {
    Io(offset~, requested~, size~, reason~) =>
      issue("Io", "read_failed", reason, fields={
        "offset": @json.to_json(offset),
        "requested": @json.to_json(requested),
        "size": @json.to_json(size),
      })
    ShortRead(offset~, requested~, returned~) =>
      issue(
        "ShortRead",
        "short_read",
        "file returned fewer bytes than requested",
        fields={
          "offset": @json.to_json(offset),
          "requested": @json.to_json(requested),
          "returned": @json.to_json(returned),
        },
      )
    Destination(offset~, required~, capacity~) =>
      issue(
        "Destination",
        "destination_too_small",
        "destination is too small",
        fields={
          "offset": @json.to_json(offset),
          "required": @json.to_json(required),
          "capacity": @json.to_json(capacity),
        },
      )
    SourceChanged(offset~, expected_size~, observed_size~, returned~) =>
      issue("SourceChanged", "source_changed", "file changed during reading", fields={
        "offset": optional_json(offset),
        "expected_size": @json.to_json(expected_size),
        "observed_size": @json.to_json(observed_size),
        "returned": @json.to_json(returned),
      })
  }
}

///|
fn located(error : Json, name : String, value : Json) -> Json {
  if error is Object(fields) {
    fields[name] = value
  }
  error
}

///|
fn limit_error(resource : String, actual : UInt64, maximum : UInt64) -> Json {
  issue("Limit", "limit_exceeded", "resource exceeds its limit", fields={
    "field": @json.to_json(resource),
    "actual": @json.to_json(actual),
    "maximum": @json.to_json(maximum),
  })
}

///|
fn format_error(error : @format.FormatError) -> Json {
  match error {
    Source(error) => read_error(error)
    Limit(resource~, actual~, maximum~, tensor~) =>
      located(
        limit_error(resource, actual, maximum),
        "tensor",
        optional_json(tensor),
      )
    Utf8 =>
      issue("Utf8", "invalid_utf8", "header is not valid UTF-8", fields={
        "field": @json.to_json("header"),
      })
    Json(position~, reason~) =>
      issue("Json", "invalid_json", reason, fields={
        "field": @json.to_json("header"),
        "position": @json.to_json(position),
      })
    DuplicateKey(position~, key~, tensor~) =>
      issue("Json", "duplicate_key", "duplicate header key", fields={
        "position": @json.to_json(position),
        "field": @json.to_json(key),
        "tensor": optional_json(tensor),
      })
    InvalidHeader(tensor~, field~, reason~) =>
      issue("Header", "invalid_header", reason, fields={
        "field": @json.to_json(field),
        "tensor": optional_json(tensor),
      })
    InvalidLayout(tensor~, offset~, reason~) =>
      issue("Layout", "invalid_layout", reason, fields={
        "offset": optional_json(offset),
        "tensor": optional_json(tensor),
      })
  }
}

///|
fn index_location(
  code : String,
  message : String,
  tensor : String,
  shard : String,
) -> Json {
  issue("Index", code, message, fields={
    "tensor": @json.to_json(tensor),
    "shard": @json.to_json(shard),
  })
}

///|
fn index_error(error : @index.IndexError) -> Json {
  match error {
    Source(error) => read_error(error)
    Limit(resource~, actual~, maximum~) =>
      limit_error(resource, actual, maximum)
    Utf8 =>
      issue("Utf8", "invalid_utf8", "index is not valid UTF-8", fields={
        "field": @json.to_json("index"),
      })
    Json(position~, reason~) =>
      issue("Json", "invalid_json", reason, fields={
        "field": @json.to_json("index"),
        "position": @json.to_json(position),
      })
    DuplicateKey(position~, key~) =>
      issue("Index", "duplicate_key", "duplicate index key", fields={
        "position": @json.to_json(position),
        "field": @json.to_json(key),
      })
    InvalidIndex(field~, reason~) =>
      issue("Index", "invalid_index", reason, fields={
        "field": @json.to_json(field),
      })
    UnsafeShardName(tensor~, shard~, reason~) =>
      index_location("unsafe_shard_name", reason, tensor, shard)
    MissingShard(tensor~, shard~) =>
      index_location(
        "missing_shard", "referenced shard is missing", tensor, shard,
      )
    UnresolvedShard(tensor~, shard~, reason~) =>
      index_location("unresolved_shard", reason, tensor, shard)
    MissingFromShard(tensor~, shard~) =>
      index_location(
        "missing_from_shard", "mapped tensor is absent from the shard", tensor, shard,
      )
    MissingFromIndex(tensor~, shard~) =>
      index_location(
        "missing_from_index", "shard tensor is absent from the index", tensor, shard,
      )
    ShardMismatch(tensor~, shard~, mapped_to~) =>
      located(
        index_location(
          "shard_mismatch", "tensor maps to a different shard", tensor, shard,
        ),
        "mapped_to",
        @json.to_json(mapped_to),
      )
    TotalSizeMismatch(declared~, actual~) =>
      issue(
        "Index",
        "total_size_mismatch",
        "declared and mapped payload totals differ",
        fields={
          "field": @json.to_json("total_size"),
          "declared": @json.to_json(declared),
          "actual": @json.to_json(actual),
        },
      )
  }
}

///|
fn shard_error(error : @shard.ShardError, index_path : String) -> Json {
  match error {
    Index(error) => index_error(error)
    ShardFormat(shard~, tensor~, error~) => {
      let diagnostic = format_error(error)
      // The format parser can locate a different tensor in this shard.
      if diagnostic is Object(fields) &&
        !(fields.get("tensor") is Some(String(_))) {
        ignore(located(diagnostic, "tensor", @json.to_json(tensor)))
      }
      ignore(located(diagnostic, "shard", @json.to_json(shard)))
      located(
        diagnostic,
        "file",
        @json.to_json(
          @native.sibling_path(index_path, diagnostic_prefix(shard)),
        ),
      )
    }
    TensorNotFound(tensor~) =>
      issue("Index", "tensor_not_found", "tensor is absent from the index", fields={
        "tensor": @json.to_json(tensor),
      })
    Payload(shard~, tensor~, ..) =>
      index_location(
        "payload_read_failed", "could not read tensor payload", tensor, shard,
      )
  }
}

///|
fn[T : @json.ToJson] optional_json(value : T?) -> Json {
  match value {
    None => Json::null()
    Some(value) => @json.to_json(value)
  }
}

///|
// Error fields can contain untrusted metadata much larger than a useful
// diagnostic. Preserve the category, byte coordinates, and text prefix.
fn diagnostic_prefix(value : String) -> String {
  let maximum = 1024
  guard value.get(maximum) is Some(unit) else { return value }
  let end = if unit >= 0xdc00 && unit <= 0xdfff { maximum - 1 } else { maximum }
  value[:end].to_owned()
}

///|
fn bound_diagnostic(error : Json) -> Unit {
  if error is Object(fields) {
    let mut truncated = false
    for key in ["field", "message", "tensor", "shard", "mapped_to", "file"] {
      if fields.get(key) is Some(String(value)) {
        let prefix = diagnostic_prefix(value)
        if prefix.length() < value.length() {
          fields[key] = @json.to_json(prefix)
          truncated = true
        }
      }
    }
    if truncated {
      fields["truncated"] = @json.to_json(true)
    }
  }
}
