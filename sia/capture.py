"""Live ADS-B capture: bladeRF -> demodulator -> one Parquet file of frames per minute.

Run:  python -m sia.capture              (until Ctrl+C)
      python -m sia.capture --minutes 10

Two threads:
  * reader:  pulls 1-second blocks of IQ samples from the bladeRF (libbladeRF's
             synchronous API, called through ctypes) and puts them on a queue.
  * main:    demodulates each block and buffers (time, hex frame, RSSI) rows,
             writing them to data/frames/YYYYMMDD/HHMMSS.parquet every minute.

Two antennas (capture.channels: [1, 2]): both receive ports sample on the same
clock, so a frame heard on both decodes at the same instant. merge_channels keeps
one row per transmission with the RSSI seen on each port: receive diversity, and
the starting point for angle-of-arrival work later. Two 16-bit channels at 4 MS/s
are 32 MB/s, measured to keep up on a USB 2.0 link (8-bit sc8 would halve that, but
this FPGA build rejects it).
The queue decouples USB reads from processing, so a slow block never makes the
radio drop samples; the stats line reports the queue depth to prove we keep up.
"""
import argparse
import ctypes as C
import os
import queue
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from sia import config, demod

def rx_channel(port: int) -> int:
    return (port - 1) << 1          # BLADERF_CHANNEL_RX(n): RX1 -> 0, RX2 -> 2


LAYOUT = {1: 0, 2: 2}               # BLADERF_RX_X1, BLADERF_RX_X2 (by number of channels)
FORMATS = {                         # name -> (BLADERF_FORMAT_*, numpy dtype, scale to 2048 full scale)
    "sc16": (0, np.int16, 1),       # SC16_Q11: int16 I, int16 Q, full scale 2048
    "sc8": (3, np.int8, 16),        # SC8_Q7:   int8 I, int8 Q, full scale 128
}
GAIN_MGC = 1                        # BLADERF_GAIN_MGC: manual gain control


class BladeRF:
    """The handful of libbladeRF calls we need, wrapped so errors raise."""

    def __init__(self, dll_path: str, device: str = ""):
        self.lib = C.CDLL(dll_path)
        self.lib.bladerf_strerror.restype = C.c_char_p
        self.dev = C.c_void_p()
        self._check(self.lib.bladerf_open(C.byref(self.dev), device.encode() or None), "open")

    def _check(self, rc: int, what: str):
        if rc < 0:
            raise RuntimeError(f"bladerf {what}: {self.lib.bladerf_strerror(rc).decode()}")

    def configure(self, fpga: str, freq: int, rate: int, bw: int, gain: int,
                  ports: list[int] = (1,), fmt: str = "sc16"):
        lib, d = self.lib, self.dev
        if lib.bladerf_is_fpga_configured(d) != 1:            # FPGA is lost on power cycle
            self._check(lib.bladerf_load_fpga(d, fpga.encode()), "load_fpga")
        self.chans = [rx_channel(p) for p in ports]
        self.fmt_id, self.dtype, self.scale = FORMATS[fmt]
        actual = C.c_uint32()
        for ch in self.chans:                                   # each port is tuned and gained on its own
            self._check(lib.bladerf_set_frequency(d, ch, C.c_uint64(freq)), "set_frequency")
            self._check(lib.bladerf_set_sample_rate(d, ch, C.c_uint32(rate), C.byref(actual)), "set_sample_rate")
            self._check(lib.bladerf_set_bandwidth(d, ch, C.c_uint32(bw), C.byref(C.c_uint32())), "set_bandwidth")
            self._check(lib.bladerf_set_gain_mode(d, ch, GAIN_MGC), "set_gain_mode")
            self._check(lib.bladerf_set_gain(d, ch, gain), "set_gain")
        # 32 buffers of 32768 samples, 16 USB transfers in flight, 3 s timeout.
        self._check(lib.bladerf_sync_config(d, LAYOUT[len(self.chans)], self.fmt_id, 32, 32768, 16, 3000),
                    "sync_config")
        for ch in self.chans:
            self._check(lib.bladerf_enable_module(d, ch, True), "enable_module")
        return actual.value

    def usb_speed(self) -> str:
        """USB link speed: USB 3 SuperSpeed is what the bladeRF 2.0 is built for."""
        return {1: "USB 2.0 High Speed", 2: "USB 3 SuperSpeed"}.get(self.lib.bladerf_device_speed(self.dev), "unknown")

    def read(self, n: int) -> list[np.ndarray]:
        """Block until n complex samples per channel arrive. Returns one interleaved
        int16 I,Q array per channel, scaled so full scale is 2048 whatever the format."""
        k = len(self.chans)
        buf = np.empty(2 * n * k, dtype=self.dtype)
        # With two channels libbladeRF interleaves them sample by sample (I1 Q1 I2 Q2 ...)
        # and counts samples across both, hence n * k.
        self._check(self.lib.bladerf_sync_rx(self.dev, buf.ctypes.data_as(C.c_void_p), n * k, None, 5000), "sync_rx")
        return split_channels(buf, k, self.scale)

    def close(self):
        for ch in getattr(self, "chans", [0]):
            self.lib.bladerf_enable_module(self.dev, ch, False)
        self.lib.bladerf_close(self.dev)


def split_channels(buf: np.ndarray, k: int, scale: int = 1) -> list[np.ndarray]:
    """I1 Q1 I2 Q2 I1 Q1 ... -> [I1 Q1 I1 Q1 ..., I2 Q2 I2 Q2 ...] as int16 at 2048 full scale."""
    pairs = buf.reshape(-1, k, 2)
    return [(pairs[:, c, :].astype(np.int16) * scale).reshape(-1) for c in range(k)]


def merge_channels(per_channel: list[list[tuple]], window_s: float = 20e-6) -> list[tuple]:
    """Combine frames decoded on each port. The same transmission heard on both ports
    decodes within a sample or two of the same instant; keep it once, with the RSSI
    each port saw (None where a port missed it). Row: (ts, hex, rssi_best, rssi_per_port)."""
    k = len(per_channel)
    tagged = sorted(((ts, hexmsg, rssi, c) for c, frames in enumerate(per_channel)
                     for ts, hexmsg, rssi in frames), key=lambda r: (r[1], r[0]))
    rows: list[tuple] = []
    for ts, hexmsg, rssi, c in tagged:
        last = rows[-1] if rows else None
        if last and last[1] == hexmsg and ts - last[0] < window_s and last[3][c] is None:
            last[3][c] = rssi
            rows[-1] = (last[0], hexmsg, max(last[2], rssi), last[3])
        else:
            per = [None] * k
            per[c] = rssi
            rows.append((ts, hexmsg, rssi, per))
    rows.sort(key=lambda r: r[0])
    return rows


def reader(radio: BladeRF, rate: int, q: queue.Queue, stop: threading.Event):
    try:
        while not stop.is_set():
            block = radio.read(rate)                # one second of samples, per channel
            t_end = time.time()                     # wall clock when the block completed
            q.put((t_end - 1.0, block))
    except Exception as e:  # noqa: BLE001  (USB unplugged, device reset: hand it to main)
        q.put((None, e))


def open_radio(cfg: dict, gain: int):
    """Open and configure the bladeRF, retrying every 5 s until it is there.
    This is what lets the recording survive a cable swap or a USB reset."""
    while True:
        try:
            radio = BladeRF(cfg["dll"], cfg["device"])
            rate = radio.configure(cfg["fpga"], cfg["frequency_hz"], cfg["sample_rate"], cfg["bandwidth_hz"], gain,
                                   cfg.get("channels", [1]), cfg.get("sample_format", "sc16"))
            return radio, rate
        except Exception as e:  # noqa: BLE001
            print(f"{datetime.now():%H:%M:%S}  bladeRF not available ({e}); retrying in 5 s", flush=True)
            time.sleep(5)


def write_parquet(rows: list, out_dir: Path, ports: list[int] = (1,)) -> Path | None:
    """rows: (ts, hex, rssi_best, [rssi per port]). Writes rssi_dbfs plus one
    rssi_rx<port> column per port (null where that port did not decode the frame)."""
    if not rows:
        return None
    t = datetime.fromtimestamp(rows[0][0], tz=timezone.utc)
    path = out_dir / t.strftime("%Y%m%d") / f"{t.strftime('%H%M%S')}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    ts, hexes, rssi, per = zip(*rows)
    cols = {
        "ts": pa.array([int(x * 1e6) for x in ts], pa.timestamp("us", tz="UTC")),
        "hex": pa.array(hexes, pa.string()),
        "rssi_dbfs": pa.array(rssi, pa.float32()),
    }
    for i, port in enumerate(ports):
        cols[f"rssi_rx{port}"] = pa.array([p[i] for p in per], pa.float32())
    table = pa.table(cols)
    pq.write_table(table, path)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--minutes", type=float, default=0, help="stop after this long (0 = run until Ctrl+C)")
    ap.add_argument("--gain", type=int, help="override capture.gain_db")
    args = ap.parse_args()
    cfg = config.load()["capture"]
    gain = args.gain if args.gain is not None else cfg["gain_db"]
    out_dir = config.ROOT / cfg["out_dir"]

    ports = cfg.get("channels", [1])
    radio, rate = open_radio(cfg, gain)
    print(f"capturing at {cfg['frequency_hz'] / 1e6:.0f} MHz, {rate / 1e6:.1f} MS/s, gain {gain} dB, "
          f"ports {'+'.join(f'RX{p}' for p in ports)}, {cfg.get('sample_format', 'sc16')}, "
          f"{radio.usb_speed()} -> {out_dir}")

    q: queue.Queue = queue.Queue(maxsize=30)
    stop = threading.Event()
    threading.Thread(target=reader, args=(radio, rate, q, stop), daemon=True).start()

    rows, seen, peak = [], set(), [0.0] * len(ports)
    heard = [0] * len(ports)                         # frames each port decoded this minute
    started = last_flush = time.time()
    total = 0
    try:
        while not args.minutes or time.time() - started < args.minutes * 60:
            try:
                t0, block = q.get(timeout=15)
            except queue.Empty:
                # A USB stall can hang inside libusb, past libbladeRF's own timeout, where no
                # Python code can interrupt it. Save what we have and exit with code 3:
                # scripts/capture.ps1 restarts the process, which resets the device cleanly.
                print(f"{datetime.now():%H:%M:%S}  no samples for 15 s (USB stall); saving and exiting for restart",
                      flush=True)
                write_parquet(rows, out_dir, ports)
                os._exit(3)
            if t0 is None:                          # the reader lost the device
                print(f"{datetime.now():%H:%M:%S}  lost the bladeRF ({block}); saving and reconnecting", flush=True)
                write_parquet(rows, out_dir, ports)
                total += len(rows)
                rows, seen = [], set()
                try:
                    radio.close()
                except Exception:  # noqa: BLE001  (already gone)
                    pass
                radio, rate = open_radio(cfg, gain)
                stop = threading.Event()
                threading.Thread(target=reader, args=(radio, rate, q, stop), daemon=True).start()
                print(f"{datetime.now():%H:%M:%S}  reconnected ({radio.usb_speed()}), capturing again", flush=True)
                continue
            per_channel = []
            for c, iq in enumerate(block):
                m = demod.magnitude(iq)
                peak[c] = max(peak[c], float(m.max()))
                per_channel.append(list(demod.demodulate(m, rate=rate, t0=t0)))
                heard[c] += len(per_channel[-1])
            for row in merge_channels(per_channel):
                rows.append(row)
                seen.add(row[1][2:8])
            if time.time() - last_flush >= cfg["flush_seconds"]:
                total += len(rows)
                path = write_parquet(rows, out_dir, ports)
                # A nearby aircraft can hit full scale; PPM still decodes because each
                # bit compares two chips. Flag it so sustained clipping is noticed.
                clip = "  (peak at full scale)" if max(peak) > 0.95 * demod.FULL_SCALE else ""
                per_port = "  ".join(f"RX{p} {n:4d} @{20 * np.log10(max(pk, 1) / 2048):5.1f}"
                                     for p, n, pk in zip(ports, heard, peak)) if len(ports) > 1 else \
                    f"peak {20 * np.log10(max(peak[0], 1) / 2048):5.1f} dBFS"
                print(f"{datetime.now():%H:%M:%S}  frames/min {len(rows):5d}  aircraft {len(seen):3d}  "
                      f"total {total:7d}  queue {q.qsize():2d}  {per_port}"
                      f"  -> {path.name if path else '-'}{clip}", flush=True)
                rows, seen, last_flush = [], set(), time.time()
                peak, heard = [0.0] * len(ports), [0] * len(ports)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        write_parquet(rows, out_dir, ports)
        try:
            radio.close()
        except Exception:  # noqa: BLE001
            pass
        print("stopped")


if __name__ == "__main__":
    main()
