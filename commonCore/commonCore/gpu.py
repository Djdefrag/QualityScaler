"""GPU detection and per-vendor defaults."""

# Standard library imports
import sys

from dataclasses import dataclass

from typing import (
    ClassVar,
    Optional,
)


@dataclass
class GPU:
    # Domain model + registry for the system GPUs and their dedicated VRAM.
    name:      str    # short, readable display name, e.g. "RTX 5060 Ti"
    vram_gb:   float  # dedicated VRAM in GB
    device_id: int    # DirectML device_id (position among hardware adapters)
    vendor_id: int = 0  # PCI vendor id (0x10DE NVIDIA, 0x1002 AMD, 0x8086 Intel); 0 when unknown

    # Internal value that lets DirectML pick the best adapter; never shown in the menu.
    AUTO:   ClassVar[str] = "Auto"
    # Placeholder shown in the dropdown when no GPU could be detected.
    NO_GPU: ClassVar[str] = "No GPU found"

    # PCI vendor IDs, used to auto-pick the matching hardware video encoder.
    VENDOR_NVIDIA: ClassVar[int] = 0x10DE
    VENDOR_AMD:    ClassVar[int] = 0x1002
    VENDOR_INTEL:  ClassVar[int] = 0x8086

    # Filled once at startup via GPU.detect(), ordered by device_id.
    detected: ClassVar[list["GPU"]] = []

    @property
    def vram_limit(self) -> int:
        # Rounded because drivers report slightly less than the advertised VRAM, e.g. 15.7 GB on 16 GB cards.
        return max(1, round(self.vram_gb))

    @property
    def hardware_codec(self) -> Optional[str]:
        # Preferred H.264 hardware encoder for this GPU's vendor, or None if unknown.
        return {
            self.VENDOR_NVIDIA: "h264_nvenc",
            self.VENDOR_AMD:    "h264_amf",
            self.VENDOR_INTEL:  "h264_qsv",
        }.get(self.vendor_id)


    # PUBLIC REGISTRY API

    @classmethod
    def detect(cls) -> None:
        # Populate the registry with the GPUs found on this system.
        cls.detected = cls._enumerate()

    @classmethod
    def find(cls, name: str) -> Optional["GPU"]:
        return next((gpu for gpu in cls.detected if gpu.name == name), None)

    @classmethod
    def menu_list(cls) -> list[str]:
        # Dropdown options: every detected GPU by name, or the "No GPU found" placeholder.
        return [gpu.name for gpu in cls.detected] if cls.detected else [cls.NO_GPU]

    @classmethod
    def default(cls) -> str:
        # First detected GPU name, or the "No GPU found" placeholder.
        return cls.detected[0].name if cls.detected else cls.NO_GPU

    @classmethod
    def device_id_for(cls, selected: str) -> str:
        # DirectML device_id of a GPU name; "Auto" when there are no GPUs or the name is unknown.
        if not cls.detected:
            return cls.AUTO
        gpu = cls.find(selected)
        return str(gpu.device_id) if gpu is not None else str(cls.detected[0].device_id)

    @classmethod
    def vram_for(cls, selected: str) -> Optional[int]:
        # Dedicated VRAM (GB, rounded) for the selected GPU, or None if unknown.
        if not cls.detected:
            return None
        gpu = cls.find(selected)
        return gpu.vram_limit if gpu is not None else None

    @classmethod
    def max_vram(cls) -> Optional[int]:
        # Highest rounded VRAM among detected GPUs, or None when no GPU was found.
        return max((gpu.vram_limit for gpu in cls.detected), default=None)

    @classmethod
    def codec_for(cls, selected: str) -> Optional[str]:
        # Hardware H.264 encoder for the selected GPU's vendor, or None if unknown.
        if not cls.detected:
            return None
        gpu = cls.find(selected)
        return gpu.hardware_codec if gpu is not None else None


    # NAME HELPER

    @staticmethod
    def _shorten_name(raw_name: str) -> str:
        # Short GPU label without vendor filler, e.g. "NVIDIA GeForce RTX 5060 Ti" -> "RTX 5060 Ti".
        if not raw_name:
            return raw_name

        cleaned = raw_name
        for marker in ("(R)", "(TM)", "(C)", "\u00ae", "\u2122", "\u00a9"):
            cleaned = cleaned.replace(marker, " ")

        GENERIC_WORDS = {"GRAPHICS", "SERIES", "FAMILY"}

        def _strip_words(text: str, words: set) -> str:
            return " ".join(t for t in text.split() if t.upper() not in words).strip()

        # First pass: drop vendor names and sub-brands (including "Radeon")
        primary = _strip_words(cleaned, {"NVIDIA", "GEFORCE", "AMD", "INTEL", "CORPORATION", "ADVANCED", "MICRO", "DEVICES", "RADEON"})

        # If only generic words survived (e.g. integrated "Radeon Graphics"), keep the sub-brand
        if not primary or all(token.upper() in GENERIC_WORDS for token in primary.split()):
            primary = _strip_words(cleaned, {"NVIDIA", "GEFORCE", "AMD", "INTEL", "CORPORATION", "ADVANCED", "MICRO", "DEVICES"})

        return primary if primary else raw_name.strip()


    # LOW-LEVEL DETECTION

    @staticmethod
    def _enumerate() -> list["GPU"]:
        # Hardware DXGI adapters with their dedicated VRAM; device_id is the DirectML device_id.

        if sys.platform != "win32":
            return []

        import ctypes

        class _LUID(ctypes.Structure):
            _fields_ = [("LowPart", ctypes.c_uint32), ("HighPart", ctypes.c_int32)]

        class _GUID(ctypes.Structure):
            _fields_ = [
                ("Data1", ctypes.c_uint32),
                ("Data2", ctypes.c_uint16),
                ("Data3", ctypes.c_uint16),
                ("Data4", ctypes.c_ubyte * 8),
            ]

        class _DXGI_ADAPTER_DESC1(ctypes.Structure):
            _fields_ = [
                ("Description",           ctypes.c_wchar * 128),
                ("VendorId",              ctypes.c_uint),
                ("DeviceId",              ctypes.c_uint),
                ("SubSysId",              ctypes.c_uint),
                ("Revision",              ctypes.c_uint),
                ("DedicatedVideoMemory",  ctypes.c_size_t),
                ("DedicatedSystemMemory", ctypes.c_size_t),
                ("SharedSystemMemory",    ctypes.c_size_t),
                ("AdapterLuid",           _LUID),
                ("Flags",                 ctypes.c_uint),
            ]

        DXGI_ADAPTER_FLAG_SOFTWARE = 2
        IID_IDXGIFactory1 = _GUID(
            0x770aae78, 0xf26f, 0x4dba,
            (ctypes.c_ubyte * 8)(0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87)
        )

        def _com_method(obj_ptr, index, restype, argtypes):
            vtable    = ctypes.cast(obj_ptr, ctypes.POINTER(ctypes.c_void_p))[0]
            func_addr = ctypes.cast(vtable, ctypes.POINTER(ctypes.c_void_p))[index]
            return ctypes.WINFUNCTYPE(restype, *argtypes)(func_addr)

        gpus:       list["GPU"]    = []
        seen_names: dict[str, int] = {}

        try:
            factory = ctypes.c_void_p()
            hr = ctypes.windll.dxgi.CreateDXGIFactory1(ctypes.byref(IID_IDXGIFactory1), ctypes.byref(factory))
            if hr != 0 or not factory.value:
                return []

            # IDXGIFactory1::EnumAdapters1 -> vtable index 12 ; IUnknown::Release -> index 2
            EnumAdapters1  = _com_method(factory, 12, ctypes.c_int32, [ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)])
            FactoryRelease = _com_method(factory, 2,  ctypes.c_ulong, [ctypes.c_void_p])

            try:
                adapter_index  = 0
                hardware_index = 0
                while True:
                    adapter = ctypes.c_void_p()
                    if EnumAdapters1(factory, adapter_index, ctypes.byref(adapter)) != 0:
                        break

                    # IDXGIAdapter1::GetDesc1 -> vtable index 10 ; IUnknown::Release -> index 2
                    desc           = _DXGI_ADAPTER_DESC1()
                    GetDesc1       = _com_method(adapter, 10, ctypes.c_int32, [ctypes.c_void_p, ctypes.POINTER(_DXGI_ADAPTER_DESC1)])
                    AdapterRelease = _com_method(adapter, 2,  ctypes.c_ulong, [ctypes.c_void_p])
                    try:
                        if GetDesc1(adapter, ctypes.byref(desc)) == 0 and not (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE):
                            # Software adapters (WARP / Microsoft Basic Render Driver) are skipped
                            vram_gb      = round(desc.DedicatedVideoMemory / (1024 ** 3), 1)
                            display_name = GPU._shorten_name(desc.Description)

                            # Disambiguate identical GPUs (e.g. two "RTX 5060 Ti" -> add " (2)")
                            if display_name in seen_names:
                                seen_names[display_name] += 1
                                display_name = f"{display_name} ({seen_names[display_name]})"
                            else:
                                seen_names[display_name] = 1

                            gpus.append(GPU(name=display_name, vram_gb=vram_gb, device_id=hardware_index, vendor_id=desc.VendorId))
                            hardware_index += 1
                    finally:
                        AdapterRelease(adapter)
                    adapter_index += 1
            finally:
                FactoryRelease(factory)

        except Exception as exception:
            print(f"[commonCore] GPU detection failed: {exception}")
            return []

        return gpus
