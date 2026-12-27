"""One RGB request per call. Both policies restore the original instance before return."""
from online import Online
from packed_plan import ARMS, BASE, EXT, QUALITY, base
from mask_reuse import mask_mode
from packed_window import packed_mode


class PackedOnline:
    def __init__(self,arms,products,k,extensions):
        assert arms == ARMS and k == 192 and extensions == EXT
        self.raw = Online(BASE,products,k,extensions)
        self.resident = {a:self.raw.resident[base(a)] for a in arms}
        self.meta = {a:self.raw.meta[base(a)] for a in arms}
        self.execution_payload_bytes = self.raw.execution_payload_bytes

    def request(self,host,rgb,product,arm,*,audit=False):
        scope = packed_mode(host,audit=audit) if arm in QUALITY else mask_mode(host,"reuse",audit=audit)
        with scope as receipt:
            response = self.raw.request(host,rgb,product,base(arm))
        return response,receipt

    def describe(self,response,product,arm):
        data,receipt = response
        d = self.raw.describe(data,product,base(arm))
        assert "mask_record" not in d
        return dict(d,mask_record=receipt)
