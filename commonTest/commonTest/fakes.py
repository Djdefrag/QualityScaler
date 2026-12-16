"""Test doubles for the AI engines: a nearest-neighbour ONNX session."""

from types import SimpleNamespace

import numpy


def nearest_upscale(array: numpy.ndarray, factor: int) -> numpy.ndarray:
    """Reference upscale on the two spatial axes (height, width), whatever the channel layout."""
    return numpy.repeat(numpy.repeat(array, factor, axis=0), factor, axis=1)


class FakeInferenceSession:
    """ONNX session stand-in: nearest-neighbour upscale of an NCHW tensor."""

    def __init__(self, factor: int = 2) -> None:
        self.factor = factor
        self.calls = 0

    def get_inputs(self) -> list:
        return [SimpleNamespace(name="input")]

    def run(self, _outputs, onnx_input: dict) -> list:
        self.calls += 1
        tensor = onnx_input["input"]
        return [numpy.repeat(numpy.repeat(tensor, self.factor, axis=2), self.factor, axis=3)]
