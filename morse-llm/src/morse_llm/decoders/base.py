"""Abstract decoder interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class DecodeResult:
    text: str
    latency_s: float
    metadata: dict[str, Any] = field(default_factory=dict)


class Decoder(ABC):
    name: str = "decoder"

    @abstractmethod
    def decode_file(self, audio_path: str) -> DecodeResult:
        ...
