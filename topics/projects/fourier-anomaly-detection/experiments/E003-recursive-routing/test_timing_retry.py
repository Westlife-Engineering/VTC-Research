"""Replay genuine hardware rejections, including interval-only counter changes."""
import unittest
from health import HealthError,verify,THERMAL
from test_health import synthetic,UUID,PID
from timing_retry import hardware,fail_on_flag


class Rejection(unittest.TestCase):
    def test_measured(self):
        for flag in (*THERMAL,"instant"):
            data=synthetic()
            if flag=="instant":data[2]["reasons"]|=32
            else:data[-1]["counters"][flag]+=10
            with self.assertRaises(HealthError) as error:verify(data,UUID,PID)
            failure=error.exception.summary
            hardware(failure,data,2)
            with self.assertRaises(AssertionError):hardware(failure,data,3)
            data[1]["compute_pids"].append(123456)
            with self.assertRaises(AssertionError):hardware(failure,data,2)

    def test_excluded(self):
        data=synthetic()
        ok=verify(data,UUID,PID)
        with self.assertRaises(AssertionError):hardware(ok,data,2)
        data[-1]["counters"][THERMAL[1]]-=1
        with self.assertRaises(HealthError) as error:verify(data,UUID,PID)
        with self.assertRaises(AssertionError):hardware(error.exception.summary,data,2)

    def test_interrupted(self):
        data=synthetic()[:3]
        data[-1]["reasons"]=1100
        with self.assertRaises(HealthError) as error:fail_on_flag(data[-1])
        failure=error.exception.summary
        hardware(failure,data,2)
        data[-1]["reasons"]=4
        with self.assertRaises(AssertionError):hardware(failure,data,2)
