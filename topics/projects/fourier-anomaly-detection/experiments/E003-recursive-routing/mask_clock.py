"""TA10. Each arm makes one complete Online request, including a fresh tower and upload."""
from mask_plan import ARMS, BASE, base, mode
from mask_reuse import mask_mode
from online import Online


class MaskOnline:
    def __init__(self, arms, products, k, extensions):
        assert arms == ARMS and k == 192
        self.raw = Online(BASE, products, k, extensions)
        self.resident = {a: self.raw.resident[base(a)] for a in arms}
        self.meta = {a: self.raw.meta[base(a)] for a in arms}
        self.execution_payload_bytes = self.raw.execution_payload_bytes

    def request(self, host, rgb, product, arm):
        policy, model = mode(arm), base(arm)
        if policy == "native":
            return self.raw.request(host, rgb, product, model), None
        with mask_mode(host, policy) as receipt:
            response = self.raw.request(host, rgb, product, model)
        return response, receipt

    def describe(self, response, product, arm):
        original, receipt = response
        row = self.raw.describe(original, product, base(arm))
        assert "mask_record" not in row
        return dict(row, mask_record=receipt)
