"""Bit-packed distinction indicators for large pressure-signature libraries."""

import numpy as np


class PackedDistinctions:
    def __init__(self, bits, sensor_count):
        self.bits = bits
        self.sensor_count = sensor_count
        self.shape = (*bits.shape[:3], sensor_count)
        self.ndim = 4

    @classmethod
    def from_features(cls, detected, amplitude, duration):
        from .burst_scenarios import separability_tensor

        scenarios, events, sensors = detected.shape
        bits = np.empty((scenarios, events, events, (sensors + 7) // 8), np.uint8)
        for s in range(scenarios):
            for start in range(0, sensors, 32):
                ix = (slice(s, s + 1), slice(None), slice(start, start + 32))
                indicators = separability_tensor(
                    detected[ix], amplitude[ix], duration[ix]
                )[0]
                block = np.packbits(indicators, axis=-1, bitorder="little")
                bits[s, :, :, start // 8 : start // 8 + block.shape[-1]] = block
        return cls(bits, sensors)

    def __len__(self):
        return len(self.bits)

    def __getitem__(self, key):
        if isinstance(key, tuple):
            return np.unpackbits(
                self.bits[key], axis=-1, count=self.sensor_count, bitorder="little"
            ).view(bool)
        if isinstance(key, (int, np.integer)):
            return np.unpackbits(
                self.bits[key], axis=-1, count=self.sensor_count, bitorder="little"
            ).view(bool)
        # Contiguous subsets can share the packed data.
        if (
            isinstance(key, (list, np.ndarray))
            and len(key)
            and np.array_equal(key, np.arange(key[0], key[0] + len(key)))
        ):
            key = slice(key[0], key[0] + len(key))
        return PackedDistinctions(self.bits[key], self.sensor_count)

    def distinguished(self, chosen):
        mask = np.zeros(self.sensor_count, dtype=np.uint8)
        mask[chosen] = 1
        selected = np.packbits(mask, bitorder="little")
        pairs = np.empty(self.bits.shape[:3], dtype=bool)
        for i, block in enumerate(self.bits):
            pairs[i] = np.bitwise_and(block, selected).any(axis=-1)
            np.fill_diagonal(pairs[i], True)
        return pairs


def library_distinctions(detected, amplitude, duration):
    """Keep small arrays dense and pack large arrays once, before optimization."""
    from .burst_scenarios import separability_tensor

    scenarios, events, sensors = detected.shape
    if scenarios * events * events * sensors >= 512 * 1024**2:
        return PackedDistinctions.from_features(detected, amplitude, duration)
    return separability_tensor(detected, amplitude, duration)
