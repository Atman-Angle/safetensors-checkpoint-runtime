# 用 MoonBit 读取 SafeTensors 权重

想先看文件里有哪些张量，可以直接跑第一节。要在自己的程序里读数值，按第二节建立一个独立项目。两条路径都只需 MoonBit 工具链和 Native 编译环境，无需 Python、GPU 或模型服务。下文使用 Windows 或 Linux 上的 PowerShell 7，工具链版本为 MoonBit 0.1.20261218（`moonc v1.0.0-rc3+59b6157b9`）。编译器与标准库的固定下载地址和校验值见 [CI 安装脚本](../.github/install-moon.ps1)。

## 1. 用 CLI 检查文件

在工作目录中执行以下命令。仓库自带几百字节的小样本。

```powershell
git clone https://github.com/Atman-Angle/safetensors-checkpoint-runtime.git
Set-Location safetensors-checkpoint-runtime
moon build cli --target native --target-dir target/moon --deny-warn
$cli = './target/moon/native/debug/build/cli/cli.exe'
& $cli inspect fixtures/acceptance/single.safetensors
```

固定的工具链在 Windows 和 Linux 上都生成 `cli.exe`。你应看到三个张量。`scalar` 是 F32 标量，`bf16` 是长度为 3 的向量，`matrix` 是 2×2 的 F16 矩阵。两次读取共返回 192 字节，`payload_bytes` 为 0。

分片模型请传入索引，保持分片与索引在同一目录。下面把 JSON 转成 PowerShell 对象。

```powershell
$r = & $cli inspect fixtures/acceptance/model.safetensors.index.json --json | ConvertFrom-Json
$r.tensors | Format-Table name,dtype,shape,byte_length,shard
$r.read_stats
$r.read_trace
```

`matrix` 位于 `weights-01.safetensors`，占 8 字节。`data_offset` 相对于该分片的数据区，`read_trace` 里的偏移则从文件开头算起。JSON 中尺寸和字节数用十进制字符串表示。完整检查会读索引和两个分片头，共 346 字节。确认 `ok` 为真、`payload_bytes` 和 `unclassified_bytes` 均为 `"0"` 且 `truncated` 为假后，再用轨迹判断是否只读了元数据。

### 载入前检查模型契约

把需要的张量名、类型和形状写进 UTF-8 JSON。标量的形状写成 `[]`。

```json
{"required":[{"name":"matrix","dtype":"F16","shape":[2,2]}]}
```

默认允许额外张量。若要求完全一致，可用 `--extra reject`。下面先检查仓库的完整契约，再故意传错。

```powershell
$file = 'fixtures/acceptance/single.safetensors'
& $cli check-contract $file fixtures/acceptance/contract.json --extra reject --json
$LASTEXITCODE
& $cli check-contract $file fixtures/acceptance/contract-mismatch.json --json
$LASTEXITCODE
```

首次应返回 0。第二次应返回 1，`report` 中 `missing` 指向 `absent`，`dtype_mismatches` 和 `shape_mismatches` 分别指出 `matrix` 实际为 F16 和 [2,2]。脚本中也要检查 `error`，文件损坏、I/O 和预算错误同样返回 1。参数错误返回 2。

## 2. 在独立项目读取一个矩阵

接着从仓库根目录执行。下面会在相邻位置新建空目录，复制测试数据，并从 [Mooncakes](https://mooncakes.io/docs/Atman-Angle/safetensors-checkpoint-runtime) 安装库。请选择没有父级 `moon.work` 的位置。

```powershell
& {
  $ErrorActionPreference = 'Stop'
  New-Item -ItemType Directory -Path ../weight-demo -ErrorAction Stop
  Copy-Item -LiteralPath fixtures/acceptance/single.safetensors -Destination ../weight-demo/
  Set-Location ../weight-demo
  'name = "demo/weights"' | Set-Content -Encoding utf8 moon.mod
  'version = "0.1.0"' | Add-Content -Encoding utf8 moon.mod
  moon add Atman-Angle/safetensors-checkpoint-runtime@0.1.4
}
```

在 `weight-demo` 中新建 `moon.pkg`。

```text
import {
  "Atman-Angle/safetensors-checkpoint-runtime/native",
  "Atman-Angle/safetensors-checkpoint-runtime/runtime",
  "Atman-Angle/safetensors-checkpoint-runtime/decode",
  "moonbitlang/core/debug",
  "moonbitlang/core/env",
}
supported_targets = "native"
pkgtype(kind: "executable")
```

同目录新建 `main.mbt`。先核对类型和形状，再分配输出，避免文件声明的未知尺寸直接决定内存用量。

```moonbit
///|
fn read_matrix() -> Unit raise {
  let file = @native.FileSource::open("single.safetensors")
  let ck = @runtime.Checkpoint::open(file)
  let spec = ck.tensor("matrix")
  guard spec.dtype == F16 && spec.shape() == [2UL, 2UL] else {
    fail("expected F16 [2,2]")
  }
  let raw = ck.read_raw("matrix")
  let out = FixedArray::make(4, (0.0 : Float))
  guard @decode.decode_into(spec.dtype, raw[:], out) is Ok(4) else {
    fail("decode failed")
  }
  for x in out {
    println(x)
  }
}

///|
fn main {
  read_matrix() catch {
    e => {
      eprintln(@debug.to_string(e))
      @env.exit(1)
    }
  }
}
```

```powershell
moon run . --target native --deny-warn
```

输出按行展开，依次是 `1`、`-2`、`0.5`、`0`（源数据是负零）。把两个 `"matrix"` 都改为 `"absent"` 可验证错误路径。查找失败时程序应返回 1，不应继续解码。

### 自定义 ShardResolver

下面的 Native 测试使用 MoonBit rc3（moonc v1.0.0-rc3+59b6157b9）和 Mooncakes 0.1.4。从仓库根目录执行，选择没有父级 `moon.work` 的新目录。索引和两片权重来自[小型样本](../fixtures/acceptance/)，无需下载模型。

```powershell
New-Item -ItemType Directory ../shard-demo -ErrorAction Stop
Copy-Item -LiteralPath fixtures/acceptance/model.safetensors.index.json,fixtures/acceptance/weights-01.safetensors,fixtures/acceptance/weights-02.safetensors -Destination ../shard-demo/
Set-Location ../shard-demo
New-Item -ItemType Directory blocked.safe
'name = "demo/shards"' | Set-Content -Encoding utf8 moon.mod
'version = "0.1.0"' | Add-Content -Encoding utf8 moon.mod
moon add Atman-Angle/safetensors-checkpoint-runtime@0.1.4
```

在同一目录写入 `moon.pkg`。

```text
import {
  "Atman-Angle/safetensors-checkpoint-runtime/native",
  "Atman-Angle/safetensors-checkpoint-runtime/source",
  "Atman-Angle/safetensors-checkpoint-runtime/index",
  "Atman-Angle/safetensors-checkpoint-runtime/shard",
} for "test"
supported_targets = "native"
```

再写入 `resolver_test.mbt`。rc3 在严格模式下对返回错误类型的 `Result` 报 E0078，公开 trait 要求这一返回类型，因此只给这一个实现加局部标注。

```moonbit
///|
struct Reader {
  path : String
  opened : Array[String]
}

///|
#warnings("-result_error_return")
impl @shard.ShardResolver for Reader with fn open_shard(self, name) {
  self.opened.push(name)
  try @native.FileSource::open(@native.sibling_path(self.path, name)) catch {
    FileMissing => Err(@shard.Missing(shard=name))
    NotRegularFile | FileIo => Err(@shard.Failed(shard=name, reason="cannot open regular file"))
  } noraise {
    file => Ok(file)
  }
}

///|
test "lazy shards" {
  let reader : Reader = { path: "model.safetensors.index.json", opened: [] }
  let ck = @shard.ShardedCheckpoint::open(@native.FileSource::open(reader.path), reader)
  assert_eq(reader.opened, [])
  assert_eq(ck.read_raw("scalar"), b"\x00\x00\xa0\x3f")
  assert_eq(reader.opened, ["weights-01.safetensors"])
  assert_eq(ck.read_raw("scalar"), b"\x00\x00\xa0\x3f")
  assert_eq(reader.opened, ["weights-01.safetensors"])
  assert_eq(ck.read_raw("bf16"), b"\x80\x3f\x20\xc0\x01\x00")
  assert_eq(reader.opened, ["weights-01.safetensors", "weights-02.safetensors"])
}

///|
test "missing and unsafe names" {
  let reader : Reader = { path: "model.safetensors.index.json", opened: [] }
  let unsafe_index = @source.BytesSource::new(
    b"{\"metadata\":{\"total_size\":1},\"weight_map\":{\"x\":\"../bad\"}}",
  )
  let rejected = Ok(@shard.ShardedCheckpoint::open(unsafe_index, reader)) catch {
    error => Err(error)
  }
  assert_true(rejected is Err(@shard.Index(@index.UnsafeShardName(tensor="x", shard="../bad", ..))))
  assert_eq(reader.opened, [])
  let index = @source.BytesSource::new(
    b"{\"metadata\":{\"total_size\":1},\"weight_map\":{\"x\":\"absent.safe\"}}",
  )
  let ck = @shard.ShardedCheckpoint::open(index, reader)
  let result = Ok(ck.read_raw("x")) catch { error => Err(error) }
  assert_true(result is Err(@shard.Index(@index.MissingShard(tensor="x", shard="absent.safe"))))
  assert_eq(reader.opened, ["absent.safe"])
  let blocked = @source.BytesSource::new(
    b"{\"metadata\":{\"total_size\":1},\"weight_map\":{\"x\":\"blocked.safe\"}}",
  )
  let other = @shard.ShardedCheckpoint::open(blocked, reader)
  let denied = Ok(other.read_raw("x")) catch { error => Err(error) }
  assert_true(denied is Err(@shard.Index(@index.UnresolvedShard(tensor="x", shard="blocked.safe", ..))))
}
```

在 `shard-demo` 运行以下命令。

```powershell
moon check --target native --deny-warn
moon test --target native --deny-warn
```

应有两项测试通过。打开索引时调用次数为 0，首次读取 `scalar` 得到 `00 00 a0 3f`，默认缓存命中时再读仍只打开过第一片。读取 `bf16` 才打开第二片。索引解析先拒绝不安全文件名，resolver 只收到已验证的普通文件名。保持索引和分片来自同一个不可变版本，每次打开都返回独立字节源。测试还用目录 `blocked.safe` 模拟非普通文件。仅文件不存在时返回 `Missing`，权限、链接或其他 I/O 错误返回 `Failed`。

在仓库根目录运行 `python -B fixtures/check_install.py` 可自动提取上面两个文件，分别验证发布包和本地源码。

## 3. 换成自己的模型

- **单文件**。先用 `inspect` 确认名称、类型、形状。同步修改路径、两处名称、形状和输出长度。`read_raw` 返回整个目标张量，默认单次读取上限为 100,000,000 字节。大张量请先核算原始字节、解码输出和运行时开销。参见[读取与解码](../README.md#raw-reads-and-numeric-decoding)。
- **分片**。增加 `Atman-Angle/safetensors-checkpoint-runtime/shard` 导入。参考[完整示例的 Reader 和 run](../fixtures/lyric_forward/main.mbt.in)，用 `FileSource` 打开索引，将实现 `ShardResolver` 的对象传给 `ShardedCheckpoint::open`。之后仍用 `tensor` 和 `read_raw`。示例的缓存上限和网络结构仅针对 Lyric。生产代码应区分缺失、权限和其他 I/O 错误。完整清点请用 `inspect`，按名读取只需目标分片。
- **内存或 JS**。导入 `Atman-Angle/safetensors-checkpoint-runtime/source`，传入 `Bytes` 类型的 `data`。用 `@source.BytesSource::new(data)` 代替本地文件，移除 Native 导入和目标限制。参见[跨后端安装测试](../fixtures/check_install.py)。
- **排错**。遇到 `SourceChanged` 时丢弃本次结果，从稳定的同一版本重新打开全部文件。请用普通文件，避免符号链接。遇到未知类型时可按原始字节处理，不要猜测位宽。遇到 `Limit` 时先核实文件来源和具体超限字段。

## 4. 验证真实模型（可选）

回到仓库根目录。只想验证按名读取时，按[文件对照步骤](validation.md#from-file-offsets-to-values)下载固定版本的 Lyric-135M 并与 Python 比较。想确认权重能用于计算时，按[完整前向步骤](validation.md#full-forward-pass)建立独立 Python 环境并执行 `run.py`。两步可共用同一份约 269 MB 的模型。

前向示例使用 Mooncakes 0.1.4 读取五个分片的全部 272 个 BF16 张量。检查两组输入各 196,608 个输出值，要求最大绝对误差不超过 0.001，且每个位置的最高分词元一致。成功后查看 `target/lyric-forward/results.json`。此示例使用固定词元，不包含分词或文本生成。

[英文 API 与 CLI 参考](../README.md) · [验收记录与真实模型复现](validation.md)
