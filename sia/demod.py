"""Mode S / ADS-B demodulator: raw IQ samples -> CRC-verified frames.

Signal facts this code relies on (1090 MHz Mode S downlink):
  * Time is divided into 0.5 us "chips". Each data bit is 2 chips:
    pulse in the first chip = 1, pulse in the second chip = 0.
  * Every frame starts with a 16-chip (8 us) preamble with pulses in
    chips 0, 2, 7 and 9, and silence in the other chips.
  * 112 data bits (224 chips) follow. The last 24 bits are a CRC; for ADS-B
    (DF17/18) the CRC remainder over the whole frame is zero.

We sample at `rate` samples per second, so one chip is k = rate / 2e6 samples.
Working in chip energies (the sum of k consecutive samples) makes the code the
same for any sample rate, and tolerant of pulses that straddle sample edges.
"""
import numpy as np

PREAMBLE_CHIPS = 16
LONG_BITS = 112
FRAME_CHIPS = PREAMBLE_CHIPS + 2 * LONG_BITS        # 240 chips = 120 us
HIGH = [0, 2, 7, 9]                                 # preamble pulse chips
LOW = [1, 3, 4, 5, 6, 8, 10, 11, 12, 13, 14, 15]    # preamble quiet chips
CRC_POLY = 0xFFF409                                 # Mode S generator polynomial
FULL_SCALE = 2048.0                                 # bladeRF SC16 Q11 full scale

# CRC table: the CRC contribution of each byte value.
_TABLE = []
for _b in range(256):
    _c = _b << 16
    for _ in range(8):
        _c = ((_c << 1) ^ CRC_POLY) if _c & 0x800000 else (_c << 1)
    _TABLE.append(_c & 0xFFFFFF)


def crc_remainder(frame: bytes) -> int:
    """Mode S CRC-24 over the whole frame. 0 means the frame is intact (DF17/18)."""
    crc = 0
    for byte in frame[:-3]:
        crc = ((crc << 8) & 0xFFFFFF) ^ _TABLE[((crc >> 16) ^ byte) & 0xFF]
    return crc ^ int.from_bytes(frame[-3:], "big")


def magnitude(iq_int16: np.ndarray) -> np.ndarray:
    """Interleaved int16 I,Q -> amplitude per sample."""
    iq = iq_int16.astype(np.float32)
    return np.hypot(iq[0::2], iq[1::2])


def chip_energy(m: np.ndarray, k: int) -> np.ndarray:
    """e[i] = sum of the k samples starting at i (one chip's worth of signal)."""
    c = np.concatenate([[0.0], np.cumsum(m, dtype=np.float64)])
    return (c[k:] - c[:-k]).astype(np.float32)


def find_preambles(e: np.ndarray, k: int, min_snr: float = 3.0) -> np.ndarray:
    """Sample offsets where the preamble pattern stands out from the noise.

    For each offset: mean energy of the 4 pulse chips vs the 12 quiet chips.
    Keep offsets where pulses are well above both the quiet chips and the
    noise floor, then keep only the best-scoring offset in each cluster
    (that is the sample phase that lines up best with the real pulses).
    """
    n = e.size - FRAME_CHIPS * k
    if n <= 0:
        return np.empty(0, dtype=np.int64)
    high = sum(e[c * k:c * k + n] for c in HIGH) / len(HIGH)
    low = sum(e[c * k:c * k + n] for c in LOW) / len(LOW)
    noise = np.median(e)
    score = high / (low + noise)
    cand = np.nonzero((score > 1.5) & (high > noise * min_snr))[0]
    # Non-maximum suppression: within one chip of each other, keep the best.
    keep, last = [], -10 * k
    for i in cand:
        if i - last <= k and keep:
            if score[i] > score[keep[-1]]:
                keep[-1] = i
        else:
            keep.append(i)
        last = i
    return np.asarray(keep, dtype=np.int64)


def bits_at(e: np.ndarray, start: int, k: int, nbits: int = LONG_BITS) -> np.ndarray:
    """Data bits after a preamble at `start`: first chip vs second chip energy."""
    base = start + PREAMBLE_CHIPS * k
    idx = base + np.arange(nbits) * 2 * k
    return (e[idx] > e[idx + k]).astype(np.uint8)


def demodulate(m: np.ndarray, rate: float = 2e6, t0: float = 0.0):
    """Yield (timestamp_s, hex_frame, rssi_dbfs) for every CRC-valid DF17/18 frame.

    t0 is the wall-clock time (UNIX seconds) of sample 0 in this buffer.
    """
    k = int(round(rate / 2e6))
    e = chip_energy(m, k)
    last_end = -1
    for i in find_preambles(e, k):
        if i < last_end:                            # inside a frame already decoded
            continue
        for j in (i, i - 1, i + 1):                 # small timing nudge if needed
            if j < 0 or j + FRAME_CHIPS * k > e.size:
                continue
            bits = bits_at(e, j, k)
            df = int("".join(map(str, bits[:5])), 2)
            if df not in (17, 18):                  # only ADS-B has a checkable CRC
                continue
            frame = np.packbits(bits).tobytes()
            if crc_remainder(frame) != 0:
                continue
            # RSSI: mean amplitude of the pulse chip in each bit, vs full scale.
            idx = j + PREAMBLE_CHIPS * k + np.arange(LONG_BITS) * 2 * k
            pulse = np.maximum(e[idx], e[idx + k]) / k
            rssi = 20 * np.log10(max(float(pulse.mean()), 1e-9) / FULL_SCALE)
            last_end = j + FRAME_CHIPS * k
            yield t0 + j / rate, frame.hex(), round(rssi, 1)
            break
