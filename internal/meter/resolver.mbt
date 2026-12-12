///|
pub(all) struct LocalResolver {
  index_path : String
  meter : Meter
}

///|
#warnings("-result_error_return")
pub impl @shard.ShardResolver for LocalResolver with fn open_shard(self, name) {
  let path = @native.sibling_path(self.index_path, name)
  try @native.FileSource::open(path) catch {
    FileMissing => Err(@shard.Missing(shard=name))
    NotRegularFile =>
      Err(
        @shard.Failed(
          shard=name,
          reason="shard must be a regular file without a link",
        ),
      )
    FileIo => Err(@shard.Failed(shard=name, reason="could not open shard"))
  } noraise {
    source => Ok(self.meter.watch(source, shard=name))
  }
}
