"""DINO22d. Keep the exact single-image encoder dimensions for the 280 pass."""
import torch
from flow.batch import Double, main


class Overlap(Double):
    def __init__(self,tower,side):
        self.split = side==280
        if self.split:
            self.alt = torch.cuda.Stream()
        super().__init__(tower,side)

    def encode(self):
        if not self.split:
            return super().encode()

        def one(i):
            x = self.tower.normalize(self.rgb[i])
            return self.tower.forward(x,self.side,(12,))[12]

        current = torch.cuda.current_stream()
        self.alt.wait_stream(current)
        with torch.cuda.stream(self.alt):
            second = one(1)
        first = one(0)
        current.wait_stream(self.alt)
        return first,second


if __name__=="__main__":
    main(Overlap)
