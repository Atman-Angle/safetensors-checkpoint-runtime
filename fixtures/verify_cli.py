"""Verify CLI behavior through the Native executable and Python's JSON parser."""

import argparse
import json
import mmap
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
VALID = ROOT / "fixtures" / "acceptance"
INVALID = ROOT / "fixtures" / "single-file"


def invoke(cli, *args, status=0, machine=True, cwd=ROOT):
    command = [str(cli), *(str(arg) for arg in args)]
    if machine:
        command.append("--json")
    result = subprocess.run(
        command, cwd=cwd, capture_output=True, text=True,
        encoding="utf-8", errors="strict", timeout=15, check=False,
    )
    assert result.returncode == status, (command, result)
    assert "PRIVATE_PAYLOAD_SENTINEL" not in result.stdout + result.stderr, command
    if not machine:
        return result.stdout, result.stderr
    assert not result.stderr, (command, result.stderr)
    assert len(result.stdout.splitlines()) == 1, (command, result.stdout)
    report = json.loads(result.stdout)
    assert report["schema_version"] == 1
    assert report["ok"] is (status == 0)
    assert report["read_stats"]["payload_bytes"] == "0"
    trace = report["read_trace"]
    assert not trace["truncated"] and trace["unclassified_bytes"] == "0"
    ranges = trace["ranges"]
    assert len(ranges) == int(report["read_stats"]["range_reads"])
    for field in ("requested", "returned"):
        assert sum(int(r[field]) for r in ranges) == int(report["read_stats"][field + "_bytes"])
    if status == 0:
        assert report["error"] is None
    else:
        assert report["error"]["category"]
        assert report["error"]["code"]
    return report


def data_offset(path):
    with path.open("rb") as stream:
        return 8 + int.from_bytes(stream.read(8), "little")


def check_ranges(report, *expected):
    actual = report["read_trace"]["ranges"]
    assert actual == [
        {"shard": shard, "offset": str(start), "requested": str(n), "returned": str(n)}
        for shard, start, n in expected
    ], actual


def header_ranges(path, shard=None):
    return [(shard, 0, 8), (shard, 8, data_offset(path) - 8)]


def metadata_ranges(path):
    if path.suffix != ".json":
        return header_ranges(path)
    ranges = [(None, 0, path.stat().st_size)]
    for shard in dict.fromkeys(json.loads(path.read_bytes())["weight_map"].values()):
        ranges.extend(header_ranges(path.with_name(shard), shard))
    return ranges


def check_stats(report, *, reads, size):
    assert report["read_stats"] == {
        "range_reads": str(reads), "requested_bytes": str(size),
        "returned_bytes": str(size), "payload_bytes": "0",
    }, report


def check_error(report, category, code):
    issue = report["error"]
    assert (issue["category"], issue["code"]) == (category, code), report
    assert report["checkpoint"] or issue.get("field"), report
    assert any(key in issue for key in ("file", "field", "shard", "offset")), report
    assert "tensors" not in report, report


def inspect(cli):
    single = VALID / "single.safetensors"
    index = VALID / "model.safetensors.index.json"
    stdout, stderr = invoke(cli, "inspect", single, machine=False)
    assert not stderr and 'tensor "scalar" dtype="F32" shape=[]' in stdout
    assert 'tensor "matrix" dtype="F16" shape=[2,2]' in stdout
    assert 'read statistics' in stdout and '"payload_bytes":"0"' in stdout
    print("F-01 PASS: text reports names, dtype codes, shapes and metadata I/O")
    single_report = invoke(cli, "inspect", single)
    assert single_report["kind"] == "single"
    assert single_report["total_size"] == "18"
    assert [tensor["name"] for tensor in single_report["tensors"]] == ["scalar", "bf16", "matrix"]
    assert single_report["tensors"][2] == {
        "name": "matrix", "dtype": "F16", "shape": ["2", "2"], "data_offset": "10",
        "byte_length": "8", "element_count": "4", "shard": None,
    }
    check_stats(single_report, reads=2, size=data_offset(single))
    check_ranges(single_report, *metadata_ranges(single))
    large = invoke(cli, "inspect", INVALID / "large_empty.safetensors")
    assert large["tensors"][0]["shape"] == ["18446744073709551615", "2", "0"]
    unknown = invoke(cli, "inspect", INVALID / "unknown_dtype.safetensors")
    assert unknown["tensors"][0]["dtype"] == "FUTURE_24"
    sharded = invoke(cli, "inspect", index)
    assert sharded["kind"] == "sharded" and sharded["shard_count"] == "2"
    assert sharded["total_size"] == "18"
    assert {x["name"]: x["shard"] for x in sharded["tensors"]} == {
        "scalar": "weights-01.safetensors", "matrix": "weights-01.safetensors",
        "bf16": "weights-02.safetensors",
    }
    size = index.stat().st_size
    size += sum(data_offset(VALID / name) for name in ("weights-01.safetensors", "weights-02.safetensors"))
    check_stats(sharded, reads=5, size=size)
    check_ranges(sharded, *metadata_ranges(index))
    missing = VALID / "missing.index.json"
    failed = invoke(cli, "inspect", missing, status=1)
    check_ranges(failed, (None, 0, missing.stat().st_size),
                 *header_ranges(VALID / "weights-01.safetensors", "weights-01.safetensors"))
    assert invoke(cli, "inspect", index) == sharded
    print("F-02 PASS: stable JSON schema, exact UInt64 values and sharded inventory")


def check_contract(cli):
    normal = VALID / "contract.json"
    wrong = VALID / "contract-mismatch.json"
    for path in [VALID / "single.safetensors", VALID / "model.safetensors.index.json"]:
        passed = invoke(cli, "check-contract", path, normal)
        assert passed["report"] == {
            key: [] for key in ("missing", "dtype_mismatches", "shape_mismatches",
                                "extra_warnings", "extra_errors")
        }
        failed = invoke(cli, "check-contract", path, wrong, "--extra", "reject", status=1)
        check_ranges(passed, *metadata_ranges(path))
        check_ranges(failed, *metadata_ranges(path))
        check_error(failed, "Contract", "contract_mismatch")
        report = failed["report"]
        assert report["missing"] == [{"entry": 0, "name": "absent", "dtype": "F32", "shape": []}]
        expect_shard = "weights-01.safetensors" if path.suffix == ".json" else None
        assert report["dtype_mismatches"] == [{
            "entry": 1, "name": "matrix", "shard": expect_shard, "expected": "BF16", "actual": "F16"
        }]
        assert report["shape_mismatches"] == [{
            "entry": 1, "name": "matrix", "shard": expect_shard, "expected": ["4"], "actual": ["2", "2"]
        }]
        assert {x["name"] for x in report["extra_errors"]} == {"scalar", "bf16"}
        assert report["extra_warnings"] == []
        stdout, stderr = invoke(cli, "check-contract", path, wrong, status=1, machine=False)
        assert "dtype_mismatches" in stdout and "extra_errors" not in stdout
        assert "contract_mismatch" in stderr

    warned = invoke(
        cli, "check-contract", INVALID / "reference.safetensors",
        VALID / "uint64-contract.json", "--extra", "warn", status=1,
    )
    assert {item["name"] for item in warned["report"]["extra_warnings"]} == {
        "scalar", "empty", "matrix",
    }
    assert warned["report"]["extra_errors"] == []
    stdout, stderr = invoke(cli, "check-contract", VALID / "single.safetensors", normal, machine=False)
    assert stdout.startswith("OK ") and not stderr
    invoke(cli, "check-contract", INVALID / "large_empty.safetensors", VALID / "uint64-contract.json")
    print("F-03 PASS: both commands, result codes, typed report entries and exact contract dimensions")


def diagnostics(cli):
    cases = [
        (INVALID / "truncated_prefix.safetensors", "Header", "invalid_header"),
        (INVALID / "truncated_header.safetensors", "Header", "invalid_header"),
        (INVALID / "invalid_json.safetensors", "Json", "invalid_json"),
        (INVALID / "invalid_utf8.safetensors", "Utf8", "invalid_utf8"),
        (INVALID / "duplicate_tensor.safetensors", "Json", "duplicate_key"),
        (INVALID / "dimension_overflow.safetensors", "Layout", "invalid_layout"),
        (INVALID / "shape_overflow.safetensors", "Layout", "invalid_layout"),
        (INVALID / "out_of_bounds.safetensors", "Layout", "invalid_layout"),
        (VALID / "private-payload.safetensors", "Layout", "invalid_layout"),
        (VALID / "traversal.index.json", "Index", "unsafe_shard_name"),
        (VALID / "missing.index.json", "Index", "missing_shard"),
    ]
    contract = VALID / "contract.json"
    for command in ("inspect", "check-contract"):
        for path, category, code in cases:
            args = [command, path]
            if command == "check-contract":
                args.append(contract)
            first = invoke(cli, *args, status=1)
            check_error(first, category, code)
            assert invoke(cli, *args, status=1) == first
            if path.name in ("dimension_overflow.safetensors", "shape_overflow.safetensors"):
                assert first["error"]["tensor"] and "field" not in first["error"]
        good = [command, VALID / "single.safetensors"]
        if command == "check-contract":
            good.append(contract)
        invoke(cli, *good)

    path = VALID / "control-name.safetensors"
    stdout, stderr = invoke(cli, "inspect", path, machine=False)
    assert "\x1b" not in stdout and "\u009b" not in stdout and "\u202e" not in stdout
    assert "name\\n" in stdout and not stderr
    assert invoke(cli, "inspect", path)["tensors"][0]["name"] == "name\n\x1b\u009b\u202e\u2028"
    check_error(invoke(cli, "inspect", VALID / "absent.safetensors", status=1), "Io", "file_missing")
    check_error(invoke(cli, "inspect", VALID, status=1), "Io", "not_regular_file")
    check_error(invoke(cli, "inspect", "--bad", status=2), "Usage", "invalid_arguments")

    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        copied = directory / "张 😀.safetensors"
        shutil.copyfile(VALID / "single.safetensors", copied)
        invoke(cli, "inspect", copied)
        if os.name == "nt":
            with copied.open("r+b") as stream, mmap.mmap(stream.fileno(), 0) as mapped:
                assert len(mapped) == copied.stat().st_size
                result = invoke(cli, "inspect", copied, status=1)
                check_error(result, "Io", "open_failed")
                check_stats(result, reads=0, size=0)
            invoke(cli, "inspect", copied)
        mistaken = invoke(cli, "check-contract", copied, copied, status=1)
        check_error(mistaken, "Contract", "invalid_contract")
        assert mistaken["error"]["message"] == "expected a UTF-8 JSON contract"
        check_stats(mistaken, reads=0, size=0)
        mislabeled = directory / "weights.json"
        shutil.copyfile(copied, mislabeled)
        for path, options in [(mislabeled, []), (copied, ["--kind", "sharded"])]:
            for args in [("inspect", path), ("check-contract", path, contract)]:
                report = invoke(cli, *args, *options, status=1)
                check_error(report, "Index", "invalid_index")
                assert report["error"]["field"] == "index"
                assert report["read_trace"]["ranges"] == [{
                    "shard": None, "offset": "0", "requested": str(path.stat().st_size),
                    "returned": "8",
                }]
        invoke(cli, "inspect", mislabeled, "--kind", "single")
        limited = invoke(cli, "inspect", mislabeled, "--max-index-bytes", 1, status=1)
        check_error(limited, "Limit", "limit_exceeded")
        check_stats(limited, reads=0, size=0)
        compatible = directory / "only-extras.json"
        compatible.write_text('{"required":[]}', encoding="utf-8")
        for path in (copied, VALID / "model.safetensors.index.json"):
            warned = invoke(cli, "check-contract", path, compatible, "--extra", "warn")
            assert {item["name"] for item in warned["report"]["extra_warnings"]} == {
                "scalar", "matrix", "bf16",
            }
            assert warned["report"]["extra_errors"] == []
        # Enforce duplicate-key and strict UInt64 parsing for the contract itself.
        user_contract = directory / "invalid.json"
        for raw in (
            '{"required":[],"required":[]}',
            '{"required":[{"name":"x","dtype":"U8","shape":[18446744073709551616]}]}',
            '{"required":[{"name":"x","dtype":"U8","shape":[1e0]}]}',
        ):
            user_contract.write_text(raw, encoding="utf-8")
            result = invoke(cli, "check-contract", copied, user_contract, status=1)
            check_error(result, "Contract", "invalid_contract")
            check_stats(result, reads=0, size=0)

        malformed = directory / "invalid-metadata.index.json"
        malformed.write_text(
            '{"metadata":{"total_size":0,"extra":[{"n":-01.5}]},"weight_map":{"x":"absent"}}',
            encoding="utf-8",
        )
        for args in [("inspect", malformed), ("check-contract", malformed, contract)]:
            report = invoke(cli, *args, status=1)
            check_error(report, "Json", "invalid_json")
            assert report["error"]["position"] == malformed.read_text().index("01.5")
            check_ranges(report, (None, 0, malformed.stat().st_size))

        duplicate = directory / "large-duplicate.safetensors"
        name = "x" * 1023 + "😀" + "y" * 8000
        key = json.dumps(name)
        spec = '{"dtype":"U8","shape":[0],"data_offsets":[0,0]}'
        header = f"{{{key}:{spec},{key}:{spec}}}".encode()
        duplicate.write_bytes(len(header).to_bytes(8, "little") + header)
        bounded = invoke(cli, "inspect", duplicate, status=1)
        check_error(bounded, "Json", "duplicate_key")
        assert bounded["error"]["field"] == "x" * 1023
        assert bounded["error"]["truncated"] is True

        # The index must not follow a link to a regular file outside its directory.
        index_dir = directory / "index"
        index_dir.mkdir()
        link = index_dir / "linked.safetensors"
        try:
            link.symlink_to(copied)
        except OSError as error:
            if getattr(error, "winerror", None) != 1314:
                raise
            print("F-04 symlink case SKIP: Windows denies symlink creation (1314)")
        else:
            index = index_dir / "model.index.json"
            index.write_text('{"metadata":{"total_size":18},"weight_map":{"scalar":"linked.safetensors"}}',
                             encoding="utf-8")
            link_cases = [
                ("inspect", index),
                ("check-contract", index, VALID / "contract.json"),
            ]
            for args in link_cases:
                report = invoke(cli, *args, status=1)
                check_error(report, "Index", "unresolved_shard")
                assert report["error"]["shard"] == link.name
                check_stats(report, reads=1, size=index.stat().st_size)
            print("F-04 symlink case PASS: both commands rejected the linked shard")
    print(f"F-04/P-03 PASS: {len(cases) * 2} repeatable input diagnostics plus usage, contract and Unicode checks")


def limits(cli):
    single = VALID / "single.safetensors"
    offset = data_offset(single)
    cases = [
        ("--max-header-bytes", str(offset - 9), "header bytes", 8),
        ("--max-tensors", "2", "tensors", offset),
        ("--max-rank", "1", "rank", offset),
        ("--max-elements", "2", "elements", offset),
        ("--max-range-bytes", str(offset - 9), "range bytes", 8),
        ("--max-total-bytes", str(offset - 1), "total bytes", 8),
    ]
    for option, limit, resource, read in cases:
        output = invoke(cli, "inspect", single, option, limit, status=1)
        check_error(output, "Limit", "limit_exceeded")
        assert output["error"]["field"] == resource
        check_ranges(output, *header_ranges(single)[:1 if read == 8 else 2])
        check_stats(output, reads=1 if read == 8 else 2, size=read)
    index = VALID / "model.safetensors.index.json"
    size = index.stat().st_size
    output = invoke(cli, "inspect", index, "--max-total-bytes", str(size), status=1)
    check_error(output, "Limit", "limit_exceeded")
    check_ranges(output, (None, 0, size))
    check_stats(output, reads=1, size=size)
    assert output["error"]["shard"] == "weights-01.safetensors"
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        output_path = directory / "output-budget.safetensors"
        large_dtype = "CUSTOM_" + "x" * 65000
        header = json.dumps({"x": {"dtype": large_dtype, "shape": [1], "data_offsets": [0, 1]}})
        output_path.write_bytes(len(header).to_bytes(8, "little") + header.encode() + bytes(1))
        contract = directory / "repeated.json"
        requirement = {"name": "x", "dtype": "U8", "shape": [1]}
        contract.write_text(json.dumps({"required": [requirement] * 2}), encoding="utf-8")
        small = invoke(cli, "check-contract", output_path, contract, status=1)
        assert len(small["report"]["dtype_mismatches"]) == 2
        contract.write_text(json.dumps({"required": [requirement] * 24}), encoding="utf-8")
        bounded = invoke(cli, "check-contract", output_path, contract, status=1)
        check_error(bounded, "Limit", "limit_exceeded")
        assert "report" not in bounded and bounded["error"]["field"] == "report bytes"
        check_stats(bounded, reads=2, size=data_offset(output_path))
        assert bounded["error"]["maximum"] == "8388608"
        stdout, stderr = invoke(cli, "check-contract", output_path, contract, status=1, machine=False)
        assert "dtype_mismatches" not in stdout and "limit_exceeded" in stderr

        index = directory / "multi.index.json"
        second = directory / "second.safe"
        second.write_bytes((VALID / "weights-02.safetensors").read_bytes())
        for name, shard, total, code, options in [
            ("bf16", "absent.safe", 7, "missing_shard", []),
            ("wrong", second.name, 7, "missing_from_shard", []),
            ("bf16", second.name, 8, "total_size_mismatch", []),
            ("bf16", second.name, 8, "limit_exceeded", ["--allow-larger-declared-total"]),
            ("bf16", second.name, 7, "limit_exceeded", []),
        ]:
            index.write_text(json.dumps({"metadata": {"total_size": total},
                                         "weight_map": {"x": output_path.name, name: shard}}),
                             encoding="utf-8")
            args = ("check-contract", index, contract)
            report = invoke(cli, *args, *options, status=1)
            assert "report" not in report and report["error"]["code"] == code
            prefix = [(None, 0, index.stat().st_size), *header_ranges(output_path, output_path.name)]
            check_ranges(report, *prefix, *([] if shard != second.name else header_ranges(second, shard)))
            if code == "limit_exceeded":
                assert report["error"]["field"] == "report bytes"
                budget = index.stat().st_size + data_offset(output_path)
                short = invoke(cli, *args, "--max-total-bytes", str(budget), status=1)
                check_error(short, "Limit", "limit_exceeded")
                assert short["error"]["field"] == "total bytes" and "report" not in short
                assert (short["error"]["tensor"], short["error"]["shard"]) == (name, shard)
                check_ranges(short, *prefix)
    print("P-04 PASS: six structural/I/O limits, shared shard budget and bounded report output")


def output_failures(cli):
    single = VALID / "single.safetensors"
    for path in ("missing.safe", "x" * 5000):
        result = subprocess.run(
            [cli, "inspect", path], stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, timeout=15,
        )
        assert result.returncode == 1, result
        summary, diagnostic, stats = result.stdout.decode("utf8").splitlines()
        assert summary == f'Failed "{path}"', summary
        assert diagnostic.startswith("error ") and json.loads(diagnostic[6:])["category"] == "Io"
        assert stats.startswith("read statistics "), stats
    print("CLI merged streams PASS: complete summary before diagnostic")
    for args in [("inspect", single, "--json"), ("inspect", single), ("--help",)]:
        read_fd, write_fd = os.pipe()
        os.close(read_fd)
        with os.fdopen(write_fd, "wb") as output:
            result = subprocess.run(
                [cli, *args], stdout=output, stderr=subprocess.PIPE, timeout=15,
            )
        assert result.returncode == 1, (args, result)
        assert b"could not write CLI output" in result.stderr, result

    read_fd, write_fd = os.pipe()
    os.close(read_fd)
    with os.fdopen(write_fd, "wb") as output:
        result = subprocess.run(
            [cli, "inspect"], stdout=subprocess.PIPE, stderr=output, timeout=15,
        )
    assert result.returncode == 1, result
    print("CLI output failure PASS: closed stdout and stderr return status 1")

    # A long escaped path makes the diagnostic exceed the platform's atomic
    # stderr write bound. Concurrent processes must each emit one whole line.
    long_path = "\u0080" * 1024
    with tempfile.TemporaryDirectory() as tmp:
        stderr_path = Path(tmp) / "shared-stderr.log"
        with stderr_path.open("wb") as shared_stderr:
            children = [
                subprocess.Popen(
                    [str(cli), "inspect", long_path],
                    stdout=subprocess.DEVNULL,
                    stderr=shared_stderr,
                )
                for _ in range(16)
            ]
            results = [child.wait(timeout=15) for child in children]
        lines = stderr_path.read_bytes().splitlines()
        expected = b"error: diagnostic too large"
        assert results == [1] * 16, results
        assert lines == [expected] * 16, lines
    print("CLI concurrent stderr PASS: oversized diagnostics remain whole lines")


def main():
    if not __debug__:
        raise RuntimeError("run with Python assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="path to the built Native CLI")
    args = parser.parse_args()
    cli = args.binary.resolve(strict=True)
    inspect(cli)
    check_contract(cli)
    diagnostics(cli)
    limits(cli)
    output_failures(cli)


if __name__ == "__main__":
    main()
