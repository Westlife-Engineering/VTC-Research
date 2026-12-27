"""Self-contained synthetic samples. Never import the live GPU bindings."""
import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from health import Health, HealthError, verify, COUNTERS, THERMAL


UUID = "GPU-synthetic"
PID = os.getpid()


def fake_device():
    nv = Mock(NVML_TEMPERATURE_GPU=0, NVML_CLOCK_SM=1, NVML_CLOCK_MEM=2,
              NVMLError_NotSupported=NotImplementedError, NVMLError_FunctionNotFound=AttributeError)
    nv.nvmlDeviceGetUUID.return_value = UUID.encode()
    nv.nvmlDeviceGetComputeRunningProcesses.return_value = [SimpleNamespace(pid=PID)]
    nv.nvmlDeviceGetGraphicsRunningProcesses.return_value = []
    nv.nvmlDeviceGetIndex.return_value = 1
    nv.nvmlDeviceGetTemperature.return_value = 77
    nv.nvmlDeviceGetMemoryInfo.return_value = SimpleNamespace(used=1 << 34)
    nv.nvmlDeviceGetClockInfo.return_value = 1710
    nv.nvmlDeviceGetPowerUsage.return_value = 340000
    nv.nvmlDeviceGetEnforcedPowerLimit.return_value = 350000
    nv.nvmlDeviceGetUtilizationRates.return_value = SimpleNamespace(gpu=95)
    nv.nvmlDeviceGetCurrentClocksThrottleReasons.return_value = 4
    return nv


def synthetic(nv=None):
    reader = Mock(side_effect=[dict.fromkeys(COUNTERS, 75), dict(dict.fromkeys(COUNTERS, 75), sw_power_cap=95)])
    with Health(UUID, PID, nv=nv or fake_device(), counter_reader=reader) as h:
        rows = [h.sample(counters=True), h.sample(), h.sample(), h.sample(), h.sample(), h.sample(counters=True)]
    if reader.call_count != 2:
        raise AssertionError("counter query inside a request")
    return json.loads(json.dumps(rows, allow_nan=False))


class HealthTests(unittest.TestCase):
    def test_ordinary_cap(self):
        nv = fake_device()
        stats = verify(synthetic(nv), UUID, PID, expected_requests=2)
        self.assertEqual(stats["status"], "accepted")
        self.assertEqual(stats["sw_cap_samples"], 6)
        self.assertEqual(stats["delta_us"]["sw_power_cap"], 20)
        self.assertEqual(stats["max_memory_sampled"], 1 << 34)
        nv.nvmlShutdown.assert_called_once()

    def test_foreign_pid(self):
        for name in ("Compute", "Graphics"):
            nv = fake_device()
            getattr(nv, f"nvmlDeviceGet{name}RunningProcesses").return_value = [SimpleNamespace(pid=PID+1)]
            with self.assertRaises(HealthError):
                synthetic(nv)
            nv.nvmlShutdown.assert_called_once()
        for key, value in [("pid", PID+1), ("uuid", "GPU-other"), ("pids", [PID, PID+1]),
                           ("graphics_pids", [PID+1]), ("compute_pids", []), ("index", 3)]:
            rows = synthetic()
            rows[2][key] = value
            with self.subTest(key=key), self.assertRaises(HealthError):
                verify(rows, UUID, PID)

    def test_thermal(self):
        for bit in (8, 32, 64, 128):
            rows = synthetic()
            rows[1]["reasons"] |= bit
            with self.subTest(bit=bit), self.assertRaises(HealthError) as err:
                verify(rows, UUID, PID)
            self.assertEqual(err.exception.summary["first_flag"], 1)

    def test_delta_or_reset(self):
        for key, step in [(k, 1) for k in THERMAL] + [("sw_power_cap", -1)]:
            rows = synthetic()
            rows[-1]["counters"][key] = rows[0]["counters"][key] + step
            with self.subTest(key=key), self.assertRaises(HealthError) as err:
                verify(rows, UUID, PID)
            self.assertEqual(err.exception.summary["delta_us"][key], step)

    def test_missing_fields(self):
        for key in ("power_mw", "temperature", "sm", "memory", "reasons", "utc", "mono_ns", "counters"):
            rows = synthetic()
            del rows[0][key]
            with self.subTest(key=key), self.assertRaises(HealthError):
                verify(rows, UUID, PID)
        nv = fake_device()
        nv.nvmlDeviceGetGraphicsRunningProcesses.side_effect = NotImplementedError
        nv.nvmlDeviceGetUtilizationRates.side_effect = NotImplementedError
        stats = verify(synthetic(nv), UUID, PID)
        self.assertEqual(stats["optional_missing"], {"graphics_pids": 6, "utilization": 6})
        nv.nvmlDeviceGetTemperature.side_effect = NotImplementedError
        with self.assertRaises(HealthError):
            synthetic(nv)

    def test_missing_or_reordered(self):
        rows = synthetic()
        for variant in ([], rows[:2], rows[:-1], rows[:2]+rows[4:], rows[::-1], rows+rows):
            with self.assertRaises(HealthError):
                verify(variant, UUID, PID)
        with self.assertRaises(HealthError):
            verify(rows, UUID, PID, expected_requests=3)
        rows[2]["mono_ns"] = rows[1]["mono_ns"]
        with self.assertRaises(HealthError):
            verify(rows, UUID, PID)


if __name__ == "__main__":
    unittest.main()
