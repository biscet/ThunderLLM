import hashlib
import io
import struct
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import swift_prepare as swift
else:
    import swift_prepare as swift

try:
    from gguf import GGUFWriter
except ImportError:
    GGUFWriter = None


class SelectionTests(unittest.TestCase):
    def test_v7_selection_and_little_endian_alignment(self):
        tokens = ["alphabet"] * 248_320
        # GGUF stores byte-encoded token strings. These spell Я, ё and 中.
        tokens[110_000:110_003] = ["Ð¯", "Ñĳ", "ä¸Ń"]
        tokens[147_999:148_008] = ["abcd", "abcd", "abcde", "123456", "Ð", "ä¸Ń", "", "Ġabc", "Ġabcd"]
        expected = [*range(95_744 + 25), 110_000, 110_001, 148_000, 148_002,
                    148_003, 148_005, 148_006, *range(246_720, 248_320)]
        result = swift.draft_ids(tokens)
        self.assertEqual(len(result) % 128, 0)
        self.assertEqual(result, struct.pack(f"<{len(expected)}i", *expected))

    def test_reject_incompatible_vocabulary(self):
        with self.assertRaises(ValueError):
            swift.draft_ids(["x"])
        with self.assertRaises(ValueError):
            swift.draft_ids(["x"] * 248_320)

    def test_template_insertion(self):
        before, after = "prefix\n", "\nsuffix\n"
        result = swift.russian_template(before + swift.ORDER + after)
        self.assertEqual(result, (before + swift.GUIDANCE + swift.ORDER + after).encode())
        self.assertEqual(hashlib.sha256(swift.GUIDANCE.encode()).hexdigest(),
                         "26e1b8ff6310fd1341e9746439ff44775960ea75ea0ccc30c08434d03772856f")
        for invalid in ("", swift.ORDER * 2, result.decode()):
            with self.assertRaises(ValueError):
                swift.russian_template(invalid)


@unittest.skipUnless(GGUFWriter, "Install the local reader with pip install -e ./gguf-py")
class PrepareTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.model = Path(folder.name) / "fixture.gguf"
        self.ids = self.model.with_suffix(".bin")
        self.template = self.model.with_suffix(".jinja")
        # Exercise the actual reader and writer without a model or a large metadata array.
        bounds = patch.multiple(swift, VOCAB_SIZE=64, PREFIX_END=16, ASCII_START=32, TAIL_START=60)
        bounds.start()
        self.addCleanup(bounds.stop)

    def write_model(self, template=None, arch="qwen4exp"):
        writer = GGUFWriter(self.model, arch)
        try:
            writer.add_token_list(["alphabet"] * 64)
            if template is not None:
                writer.add_chat_template(template)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
        finally:
            writer.close()

    def test_cli_writes_both_outputs_silently(self):
        self.write_model(swift.ORDER)
        original = self.model.read_bytes()
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            swift.main(["--model", str(self.model), "--draft-ids", str(self.ids),
                        "--ru-template", str(self.template)])
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(self.model.read_bytes(), original)
        self.assertEqual(self.ids.read_bytes(), struct.pack("<32i", *range(28), *range(60, 64)))
        self.assertEqual(self.template.read_bytes(), (swift.GUIDANCE + swift.ORDER).encode())

    def test_template_optional(self):
        self.write_model()
        with self.assertRaises(ValueError):
            swift.prepare(self.model, self.ids, self.template)
        self.assertFalse(self.ids.exists())
        swift.prepare(self.model, self.ids)
        self.assertTrue(self.ids.exists())
        self.assertFalse(self.template.exists())

    def test_refuse_collisions(self):
        self.write_model(swift.ORDER)
        with self.assertRaises(ValueError):
            swift.prepare(self.model, self.ids, self.ids)
        self.template.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            swift.prepare(self.model, self.ids, self.template)
        self.assertEqual(self.template.read_bytes(), b"keep")
        self.assertFalse(self.ids.exists())
        self.ids.write_bytes(b"original")
        with self.assertRaises(FileExistsError):
            swift.prepare(self.model, self.ids)
        self.assertEqual(self.ids.read_bytes(), b"original")

    def test_failed_second_write_removes_only_new_output(self):
        self.write_model(swift.ORDER)
        with self.assertRaises(FileNotFoundError):
            swift.prepare(self.model, self.ids, self.template.parent / "missing" / "new.jinja")
        self.assertFalse(self.ids.exists())
        self.assertTrue(self.model.exists())

    def test_other_architectures(self):
        self.write_model(arch="llama")
        with self.assertRaises(ValueError):
            swift.prepare(self.model, self.ids)
        self.assertFalse(self.ids.exists())


if __name__ == "__main__":
    unittest.main()
