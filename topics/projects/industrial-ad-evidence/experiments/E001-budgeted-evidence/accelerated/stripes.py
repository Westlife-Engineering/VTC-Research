"""Parallel calls to the same PIL resize operation for integral output strips."""
from concurrent.futures import ThreadPoolExecutor
from PIL import Image


class Stripes:
    def __init__(self,n):
        if n not in (2,4):
            raise ValueError(n)
        self.n=n
        self.executor=ThreadPoolExecutor(max_workers=n,thread_name_prefix="PIL-stripe")

    def close(self):
        self.executor.shutdown(wait=True)

    def __call__(self,im,side):
        if im.mode!="RGB" or im.size!=(1024,1024) or side not in (392,672):
            raise ValueError("only decoded E001 1024x1024 RGB to 392 or 672 is verified")
        step=1024//self.n
        height=side//self.n
        parts=[self.executor.submit(im.resize,(side,height),Image.Resampling.BICUBIC,(0,i*step,1024,(i+1)*step))
               for i in range(self.n)]
        result=Image.new("RGB",(side,side))
        for i,future in enumerate(parts):
            result.paste(future.result(),(0,i*height))
        return result
