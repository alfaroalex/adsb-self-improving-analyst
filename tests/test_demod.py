"""Demodulator checks on synthetic signals: modulate a known ADS-B frame, add noise, decode it."""
import numpy as np

from sia import demod

# Textbook DF17 identification message (ICAO 4840D6, callsign KLM1023).
KNOWN = "8d4840d6202cc371c32ce0576098"


def envelope(hex_frame: str, per_chip: int, amp: float) -> np.ndarray:
    """Amplitude a receiver would see: preamble + PPM data bits, `per_chip` samples per 0.5 us."""
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(hex_frame), dtype=np.uint8))
    pre = np.zeros(16)
    pre[demod.HIGH] = 1
    chips = np.concatenate([pre, np.column_stack([bits, 1 - bits]).ravel()])
    return np.repeat(chips, per_chip) * amp


def sampled(hex_frame, k, amp, offset_fine=0, fine=4):
    """Render at `fine` x the target rate, shift by `offset_fine` fine steps, then
    average down. This puts pulse edges between samples, as real signals do."""
    env = envelope(hex_frame, k * fine, amp)
    env = np.concatenate([np.zeros(offset_fine), env, np.zeros(fine * 4)])
    n = env.size // fine * fine
    return env[:n].reshape(-1, fine).mean(axis=1)


def to_iq(env, noise, rng):
    phase = rng.uniform(0, 2 * np.pi)
    i = env * np.cos(phase) + rng.normal(0, noise, env.size)
    q = env * np.sin(phase) + rng.normal(0, noise, env.size)
    return np.column_stack([i, q]).ravel().astype(np.int16)


def test_crc_known_frame():
    assert demod.crc_remainder(bytes.fromhex(KNOWN)) == 0
    bad = bytearray.fromhex(KNOWN)
    bad[5] ^= 0x10
    assert demod.crc_remainder(bytes(bad)) != 0


def run(rate, offsets):
    rng = np.random.default_rng(1)
    k = int(rate / 2e6)
    gap = np.zeros(400 * k)
    parts = [gap]
    for off in offsets:
        parts += [sampled(KNOWN, k, 600, off), gap]
    m = demod.magnitude(to_iq(np.concatenate(parts), 40, rng))
    return list(demod.demodulate(m, rate=rate, t0=1000.0))


def test_2msps_phase_limit():
    """At 2 MS/s a pulse that starts exactly half a sample late smears evenly over
    two chips, so 1s and 0s look alike. That is why capture runs at 4 MS/s."""
    assert [f[1] for f in run(2e6, offsets=[0, 1, 3])] == [KNOWN] * 3   # 0, 1/4, 3/4 sample
    assert run(2e6, offsets=[2]) == []                                  # 1/2 sample: lost


def test_4msps_any_phase():
    frames = run(4e6, offsets=[0, 2, 5])
    assert [f[1] for f in frames] == [KNOWN] * 3
    assert abs(frames[0][0] - (1000.0 + 800 / 4e6)) < 1e-6
