///|
suberror OutputError {
  OutputFailed
}

///|
extern "C" fn init_output() -> Bool = "st_cli_init_output"

///|
#borrow(text, utf8)
extern "C" fn write_stdout_or_stderr(
  text : String,
  utf8 : Bytes,
  to_stderr : Bool,
) -> Bool = "st_cli_write_line"

///|
extern "C" fn flush_output(to_stderr : Bool) -> Bool = "st_cli_flush_output"

///|
fn emit_line(text : String, to_stderr~ : Bool = false) -> Bool {
  write_stdout_or_stderr(text, @utf8.encode(text[:]), to_stderr)
}

///|
fn write_line(
  text : String,
  to_stderr~ : Bool = false,
) -> Unit raise OutputError {
  guard emit_line(text, to_stderr~) else { raise OutputFailed }
}
