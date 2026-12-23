# Capture: bladeRF → verified ADS-B frames

**Code:** `sia/demod.py`, `sia/capture.py`, `scripts/capture.ps1` · **Tests:** `tests/test_demod.py`, `tests/test_capture.py`

## What it does
The bladeRF 2.0 micro (xA4) is tuned to 1090 MHz and streams raw IQ samples at 4 MS/s into Python
through libbladeRF's synchronous API (called with `ctypes`, no extra bindings). For every 1-second
block the demodulator:

1. converts IQ to amplitude,
2. sums amplitude over each 0.5 µs "chip" (2 samples at 4 MS/s),
3. finds the Mode S preamble: pulses in chips 0, 2, 7, 9 and quiet chips between them,
4. reads 112 bits (pulse in first chip = 1, second chip = 0),
5. keeps the frame only if it is DF17/18 (ADS-B) and its CRC-24 remainder is zero.

Each verified frame is written as `(UTC time, hex, RSSI)` into a new Parquet file every minute.

## Two antennas (`capture.channels: [1, 2]`)
Both receive ports stream at once: RX1 has the Wi-Fi whip, RX2 the log-periodic (LPDA) pointed out
the window. The two ports share one sample clock, so the same transmission decodes at the same
instant on each. `merge_channels` keeps one row per transmission, with the strength on each port
(`rssi_rx1`, `rssi_rx2`, NULL where a port missed it) and the stronger as `rssi_dbfs`.

| | Measured |
|---|---|
| USB load | 2 ports × 4 MS/s × 4 bytes = 32 MB/s; 30 s of samples arrived in 30.00 s on a USB 2.0 link |
| CPU | 0.38 s to decode both ports per 1 s of samples |
| First 1,025 frames | RX2 decoded 1,019, RX1 131; on frames both heard RX2 was 14.4 dB stronger; farthest RX2-only frame 80 km, farthest RX1 frame 24 km |

8-bit samples (`sample_format: sc8`) would halve the USB load, but this FPGA build rejects them
(`sync_rx: Invalid operation or parameter`), so the capture uses 16-bit.

**Why two:** diversity (keep whichever port decoded the frame), and the data to compare antennas.
**Next step (not built):** the two ports are phase-coherent, which is what angle-of-arrival needs.
The bearing from the phase difference, compared with the position an aircraft *claims*, is a
standard ADS-B spoofing check. It needs phase calibration between ports and antennas half a
wavelength (13.8 cm) apart.

## Staying up
`scripts/capture.ps1` runs the capture in a loop. Inside it: if the bladeRF disappears (unplugged,
USB reset) the capture saves its buffer and reopens the device every 5 s; if no samples arrive for
15 s (a USB stall inside libusb that Python cannot interrupt) it saves and exits, and the wrapper
restarts it 3 s later, which resets the device.

## Why it is built this way
- **Own demodulator, not readsb:** readsb is Linux-only and the bladeRF is on Windows. Writing the
  demodulator (≈120 lines) also means every step from samples to verified bits can be explained.
- **4 MS/s, not 2:** at 2 MS/s a pulse that starts half a sample late smears evenly across two
  chips and 1s look like 0s. `test_2msps_phase_limit` demonstrates this with a synthetic signal.
- **Only CRC-verified DF17/18:** ADS-B is the only Mode S format whose CRC can be checked without
  already knowing the aircraft address, so every stored frame is provably intact.
- **One Parquet file per minute:** a crash loses at most a minute, and every file is valid on its own.
- **Reader thread + queue:** USB reads never wait on processing; the stats line shows the queue
  depth (0 = keeping up in real time).

## If asked
- *Sensitivity?* The first antenna was a Wi-Fi (2.4/5 GHz) whip, poorly matched at 1090 MHz
  (about 30 km range). The LPDA on RX2 covers 400 MHz–8 GHz and adds directional gain (80 km). The system does not depend on
  volume: a few hours of traffic is enough data for every part of the pipeline.
- *Gain?* 60 dB manual gain. Tested at 30/45/60 dB: 0, 2 and 2 aircraft in 5 s, with the most
  frames at 60. Strong nearby aircraft occasionally reach full scale; PPM still decodes because
  each bit compares two chips of the same frame.
- *Receive only?* Yes. Nothing is transmitted.
- *Timestamps?* Wall clock at the end of each 1 s block minus its duration, plus the sample
  offset: millisecond-level accuracy, plenty for event times (not for multilateration).
