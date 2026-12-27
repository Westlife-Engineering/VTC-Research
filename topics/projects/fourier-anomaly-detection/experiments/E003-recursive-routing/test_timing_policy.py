"""Both policies are checked against the same synthetic requests."""
import unittest
from health import verify, HealthError
from test_health import synthetic, UUID, PID

class Policy(unittest.TestCase):
    def test_event_evidence(self):
        for bit in (8,32,64,72,128):
            x=synthetic()
            x[2]["reasons"] |= bit
            x[-1]["counters"]["hw_thermal_slowdown"] += 1
            r=verify(x,UUID,PID,expected_requests=2,policy="paired-events-v1")
            self.assertEqual((r["status"],r["first_flag"],r["flags"],r["thermal_delta"]),("accepted",2,1,True))
            with self.assertRaises(HealthError):
                verify(x,UUID,PID)

    def test_integrity(self):
        for k,v in (("pid",PID+1),("compute_pids",[]),("seq",1000),("uuid","other")):
            x=synthetic()
            x[2][k]=v
            with self.assertRaises(HealthError):
                verify(x,UUID,PID,policy="paired-events-v1")
        x=synthetic()
        with self.assertRaises(HealthError):
            verify(x,UUID,PID,policy="typo")
        x[-1]["counters"]["hw_thermal_slowdown"] -= 1
        with self.assertRaises(HealthError):
            verify(x,UUID,PID,policy="paired-events-v1")
