import unittest
from lt.timing_brief import replay, telemetry


class TimingBrief(unittest.TestCase):
    def test_device_sampling(self):
        meta = dict(visible="uuid", active_pid=12)
        c = {"power.draw":"180", "temperature.gpu":"70", "clocks.current.sm":"1500",
             "clocks.current.memory":"9500"}
        data = [dict(progress=v, index=0, pids=[12], name="3090", uuid="uuid", wall_ns=i, conditions=c)
                for i,v in enumerate([0] + [16*3*i for i in range(37)])]
        self.assertEqual(telemetry(data,meta,0,3)["checked"],38)
        for mutate in (dict(progress=-1), dict(index=1), dict(pids=[12,24]), dict(wall_ns=1),
                       dict(uuid="other")):
            mixed = data.copy()
            mixed[6] = dict(data[6], **mutate)
            with self.assertRaises(ValueError):
                telemetry(mixed,meta,0,3)

    def test_records(self):
        row = dict(field="vis", group_id="g", view_id="v", support_view_ids=["s"],
                   questions=dict(vis=dict(question_id="q", answer="A")))
        data = [dict(qid="q", repeat=i, arm="a", index=0, order=0, group_id="g",
                     view="v", reference="s", field="vis", answer="A", generated=1, kr=[16],
                     kextra=0, kq=64, input_length=95, baseline_bytes=100, peak_bytes=110,
                     peak_reserved=112, elapsed_ns=3000000, first_id=32, pred="A", options=[1,2],
                     layout=[dict(idx=list(range(k))) for k in (16,64)], positions="p") for i in range(-1,3)]
        records,timings = replay([row],[row],["a"],data)
        self.assertEqual(len(records["a"]),3)
        self.assertEqual(timings["q",2,"a"],3)
        for mutate in (dict(repeat=3), dict(answer="B"), dict(kq=16), dict(positions="z"),
                       dict(peak_reserved=30), dict(first_id=33), dict(order=1)):
            with self.assertRaises(ValueError):
                replay([row],[row],["a"],[*data[:-1],dict(data[-1], **mutate)])
        for invalid in (data[:-1], data+[data[-1]]):
            with self.assertRaises(ValueError):
                replay([row],[row],["a"],invalid)
