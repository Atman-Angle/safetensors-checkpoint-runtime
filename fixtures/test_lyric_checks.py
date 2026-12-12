"""Negative controls for the real-model oracle. No download required."""
import hashlib
from io import BytesIO
import unittest

from check_lyric import check_frames, check_inventory


class OracleTests(unittest.TestCase):
    def test_metadata(self):
        spec = dict(name="w", shard="a", dtype="BF16", shape=["2"],
                    element_count="2", byte_length="4", data_offset="8")
        check_inventory({"tensors": [spec.copy()]}, {"w": spec})
        for key, wrong in dict(dtype="F16", shape=["1", "2"], element_count="1",
                               byte_length="2", data_offset="0", shard="b").items():
            with self.subTest(key=key), self.assertRaises(AssertionError):
                check_inventory({"tensors": [{**spec, key: wrong}]}, {"w": spec})

    def test_content(self):
        offsets = {"w": ("a", 8, 4)}
        hashes = {"w": hashlib.sha256(b"abcd").hexdigest()}

        def check(data):
            return check_frames(BytesIO(data), {"w": "a"}, offsets, hashes)

        prefix = (4).to_bytes(4, "little")
        self.assertEqual(check(prefix + b"abcd"), hashes)
        for wrong in [prefix + b"abce", prefix + b"abc", (3).to_bytes(4, "little") + b"abcd"]:
            with self.subTest(frame=wrong), self.assertRaises(AssertionError):
                check(wrong)


if __name__ == "__main__":
    unittest.main()
