"""Two-channel helpers: de-interleaving and merging frames heard on both ports."""
import numpy as np

from sia.capture import merge_channels, split_channels


def test_split_channels_deinterleaves_and_scales():
    buf = np.array([1, 2, 10, 20, 3, 4, 30, 40], dtype=np.int8)   # I1 Q1 I2 Q2 I1 Q1 I2 Q2
    rx1, rx2 = split_channels(buf, 2, scale=16)
    assert rx1.tolist() == [16, 32, 48, 64]
    assert rx2.tolist() == [160, 320, 480, 640]
    assert rx1.dtype == np.int16


def test_single_channel_passes_through():
    buf = np.arange(6, dtype=np.int16)
    (only,) = split_channels(buf, 1)
    assert only.tolist() == [0, 1, 2, 3, 4, 5]


def test_merge_keeps_one_row_per_transmission():
    rx1 = [(1.0, "8DABC", -20.0), (2.0, "8DXYZ", -25.0)]
    rx2 = [(1.0 + 0.25e-6, "8DABC", -12.0), (3.0, "8DQQQ", -18.0)]
    rows = merge_channels([rx1, rx2])
    assert [r[1] for r in rows] == ["8DABC", "8DXYZ", "8DQQQ"]       # time order
    abc = rows[0]
    assert abc[2] == -12.0 and abc[3] == [-20.0, -12.0]             # best RSSI, both ports
    assert rows[1][3] == [-25.0, None] and rows[2][3] == [None, -18.0]


def test_identical_message_later_is_a_new_row():
    # Aircraft repeat identical messages; only near-simultaneous copies are the same one.
    rows = merge_channels([[(1.0, "8DABC", -20.0)], [(1.5, "8DABC", -21.0)]])
    assert len(rows) == 2
