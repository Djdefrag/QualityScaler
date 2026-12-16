"""Tests of GPU naming, VRAM rounding and the per-vendor defaults."""

from unittest import TestCase

from commonCore.gpu import GPU


class GpuNameTests(TestCase):

    def test_names_lose_the_vendor_filler(self) -> None:
        expected = {
            "NVIDIA GeForce RTX 5060 Ti":     "RTX 5060 Ti",
            "AMD Radeon RX 7800 XT":          "RX 7800 XT",
            "AMD Radeon(TM) Graphics":        "Radeon Graphics",
            "Intel(R) Arc(TM) A770 Graphics": "Arc A770 Graphics",
            "Intel(R) UHD Graphics 770":      "UHD Graphics 770",
            "":                               "",
        }
        for raw_name, short_name in expected.items():
            self.assertEqual(GPU._shorten_name(raw_name), short_name, raw_name)


class GpuRegistryTests(TestCase):

    def setUp(self) -> None:
        self.previous = GPU.detected
        self.addCleanup(setattr, GPU, "detected", self.previous)
        GPU.detected = [
            GPU("RTX 5060 Ti", 15.7, 0, GPU.VENDOR_NVIDIA),
            GPU("Radeon Graphics", 0.5, 1, GPU.VENDOR_AMD),
            GPU("Arc A770", 16.0, 2, GPU.VENDOR_INTEL),
            GPU("Unknown", 4.0, 3),
        ]

    def test_vram_is_rounded_to_the_nearest_gb_with_a_minimum_of_one(self) -> None:
        self.assertEqual(GPU.vram_for("RTX 5060 Ti"), 16)
        self.assertEqual(GPU.vram_for("Radeon Graphics"), 1)
        self.assertEqual(GPU.max_vram(), 16)
        self.assertIsNone(GPU.vram_for("Missing"))

    def test_hardware_codec_follows_the_vendor(self) -> None:
        self.assertEqual(GPU.codec_for("RTX 5060 Ti"), "h264_nvenc")
        self.assertEqual(GPU.codec_for("Radeon Graphics"), "h264_amf")
        self.assertEqual(GPU.codec_for("Arc A770"), "h264_qsv")
        self.assertIsNone(GPU.codec_for("Unknown"))

    def test_device_id_falls_back_to_the_first_gpu(self) -> None:
        self.assertEqual(GPU.device_id_for("Arc A770"), "2")
        self.assertEqual(GPU.device_id_for("Missing"), "0")

    def test_without_gpus_the_app_uses_placeholders(self) -> None:
        GPU.detected = []
        self.assertEqual(GPU.menu_list(), [GPU.NO_GPU])
        self.assertEqual(GPU.default(), GPU.NO_GPU)
        self.assertEqual(GPU.device_id_for(GPU.NO_GPU), GPU.AUTO)
        self.assertIsNone(GPU.max_vram())
        self.assertIsNone(GPU.codec_for(GPU.NO_GPU))
