import unittest
from unittest.mock import patch

from training.handwritten.precision import native_bf16, precision_flags


class PrecisionFlagsTest(unittest.TestCase):
    def test_fp16_without_bf16(self) -> None:
        self.assertEqual(precision_flags(False), {"bf16": False, "fp16": True})

    def test_bf16_when_supported(self) -> None:
        self.assertEqual(precision_flags(True), {"bf16": True, "fp16": False})


class NativeBf16Test(unittest.TestCase):
    def test_turing_is_not_native_bf16(self) -> None:
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.get_device_capability", return_value=(7, 5)),
        ):
            self.assertFalse(native_bf16())

    def test_ampere_is_native_bf16(self) -> None:
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.get_device_capability", return_value=(8, 0)),
        ):
            self.assertTrue(native_bf16())

    def test_no_cuda_is_not_native_bf16(self) -> None:
        with patch("torch.cuda.is_available", return_value=False):
            self.assertFalse(native_bf16())


if __name__ == "__main__":
    unittest.main()
