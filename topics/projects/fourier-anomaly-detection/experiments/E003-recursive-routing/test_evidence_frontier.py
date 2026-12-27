"""Shape and cohort checks. Standalone synthetic values only."""
from unittest import TestCase
from unittest.mock import patch

import evidence_frontier as ledger
from evidence_frontier import f


def fixed():
    return (228,447,20,44,439,5)


class Scope(TestCase):
    def test_resolution(self):
        q=dict.fromkeys({f.P,f.M}|ledger.RESOLUTION|ledger.SMALL_BANK,fixed())
        for a in ledger.RESOLUTION:
            with self.subTest(method=a):
                out=ledger.compact_cost(a,q)
                g=a in ("r122_match","r122_fraction","r122_cross")
                keys=576 if a=="r122_cross" else 484
                t=161 if a=="r122_fraction" else 192
                self.assertEqual(out["k"],t)
                self.assertEqual(out["lm_layer_rows"],28*(37+t))
                self.assertEqual(out["vision_layer_rows"],32*44*44)
                self.assertEqual(out["bank_features_B32"],2*32*keys*(3584+int(g)*3*1280))
                self.assertEqual(out["retrieval_MAC32"],32*keys*(484*3584+int(g)*3*1936*1280))
        for a in ledger.GATE_ONLY:
            with self.assertRaises(AssertionError):
                ledger.compact_cost(a,q)

    def test_reduced(self):
        for a in ledger.SMALL_BANK:
            out=ledger.compact_cost(a,{a:fixed(),f.P:fixed(),f.M:fixed()})
            self.assertEqual(out["bank_features_B32"],16*576*3584*2)
            self.assertEqual(out["retrieval_MAC32"],16*576*576*3584)
            self.assertEqual((out["branches"],out["h_real"],out["middle_8_16_24"]),(1,0,"---"))

    def test_representations(self):
        q=dict.fromkeys({f.P,f.M}|ledger.ROTATE|ledger.TEMPLATE,fixed())
        for a in ledger.ROTATE:
            r=ledger.cost(a,q,{})
            self.assertEqual((r["bank_features_B32"],r["h_real"],r["branches"]),(32*576*3584*2,1,1))
        for a in ledger.TEMPLATE:
            r=ledger.cost(a,q,{})
            gated=a[-1] not in "LH"
            self.assertEqual(r["template_bytes"],192*8*(1+gated))
            self.assertEqual(r["bank_features_B32"],273678336 if gated else 0)
        for a in ledger.DIAG:
            with self.assertRaises(AssertionError):
                ledger.cost(a,q,{})

    def test_measurement_is_not_the_whole_sample(self):
        group=set(ledger.NORMAL_MATCH)|ledger.VARIABLE|{"r94_11",ledger.PARENT,"b109_short","ag_random_16","r35_j_local","Full"}
        costs={k:1 for k in ("resident_all_products","peak_gpu","transfer_mean","p50_ms","p95_ms")}
        clocks={a:costs for a in group}
        q=dict.fromkeys(group,fixed())
        logs=[]
        meta=[]
        for a in group:
            priority=a in ledger.VARIABLE
            k=(132 if priority else 576 if a=="Full" else ledger.NORMAL_MATCH.get(a,72 if a=="b109_short" else 192))
            hist="72x100|192x100" if priority else f"{k}x200"
            logs.append(dict(arm=a,pool="latency_A",dataset="mixed",gate="all",k72=100 if priority else 0,
                             k192=100 if priority else 0,k_avg=k,distribution=hist))
            meta.append(dict(arm=a,quality_id=a,k=120 if priority else k,h_real=2,branches=1,actions=1,p61_guard=1))
        def run():
            tables=dict(candidates=meta,measured=[])
            with patch.object(f,"timing",return_value=(clocks,q)),patch.object(f,"source",return_value=logs):
                ledger.add_online_budget({},q,tables,{},"TA07")
            return tables["measured"]
        for item in run():
            if item["arm"] in ledger.VARIABLE:
                self.assertEqual((item["k"],item["k_latency_A"]),(120,132))
                self.assertEqual(item["schedule_latency_A"],"72x100|192x100")
        next(r for r in logs if r["arm"] in ledger.VARIABLE)["k192"]=99
        with self.assertRaises(AssertionError):
            run()
