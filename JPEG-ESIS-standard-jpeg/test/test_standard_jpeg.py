from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.standard_jpeg import CoefficientWriter, read_coefficients
from fused_progressive import _jpeg_tables, recover_experiment, run_experiment


class StandardJpegTests(unittest.TestCase):
    def test_scan_preserves_dc_differences_zrl_and_last_ac(self):
        # Two MCUs exercise negative and positive eleven-bit DC differences,
        # the 16-zero marker and the implicit end at AC position 63.
        tables = _jpeg_tables(1)
        shape = (7, 9, 3)
        session = "e5649cd2-85f3-4199-a55f-b8156a5af4fd"
        with TemporaryDirectory() as directory:
            path = Path(directory) / "shadow.jpeg"
            writer = CoefficientWriter(shape, tables, session, 1)
            expected = []
            for index, dc in enumerate((-1024, 1023, 0, 1023, -1024, 0)):
                tokens = [(0xF0, "")] * 3 + [(0xEA, "1111111111")] if index % 2 else []
                writer.add_block(dc, tokens + [(0, "")], b"a" * 22000)
                expected.append((index % 3, dc, tokens))
            writer.write(path)
            with Image.open(path) as image:
                self.assertEqual(image.size, (9, 7))
                image.load()
            blocks, metadata = read_coefficients(path, shape, tables, session, 1)
            self.assertEqual(list(blocks), expected)
            self.assertEqual(metadata, b"a" * 132000)
            with self.assertRaisesRegex(ValueError, "ID"):
                read_coefficients(path, shape, tables, session, 2)

    def test_same_jpeg_files_support_preview_and_reconstruction(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "odd.png"
            image = Image.new("RGB", (13, 9))
            image.putdata([(i * 43 % 256, i * 77 % 256, i * 121 % 256) for i in range(117)])
            image.save(source)
            for encrypt_rle, encrypt_dc in [(False, False), (True, True)]:
                with self.subTest(encrypt_rle=encrypt_rle, encrypt_dc=encrypt_dc):
                    root = base / f"run-{int(encrypt_rle)}"
                    _, report = run_experiment(
                        2, 4, 4, 6, 8, source, output_dir=root,
                        encrypt_rle=encrypt_rle, encrypt_dc=encrypt_dc,
                        alpha=0.7, ac_band_ends=[10, 32, 63],
                    )
                    files = sorted((root / "shares").iterdir())
                    self.assertEqual(len(files), 8)
                    for file in files:
                        self.assertEqual(file.suffix, ".jpeg")
                        with Image.open(file) as share:
                            self.assertEqual((share.format, share.size), ("JPEG", (13, 9)))
                            share.load()
                    self.assertEqual([row["ac_prefix"] for row in report["results"]], [10, 32, 63])
                    self.assertTrue(all(row["coefficient_exact"] for row in report["results"]))
                    self.assertEqual(report["results"][-1]["mse_to_compressed_reference"], 0)
                    with self.assertRaisesRegex(ValueError, "基础授权"):
                        recover_experiment(root, [1, 5, 6, 7, 8])


if __name__ == "__main__":
    unittest.main()
