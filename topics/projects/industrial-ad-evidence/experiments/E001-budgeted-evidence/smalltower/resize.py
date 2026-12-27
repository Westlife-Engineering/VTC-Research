"""DINO3b. Validate the CPU path independently on every touched RGB."""
from PIL import Image
from accelerated.stripes import Stripes
from common import expired,save,sha
from contrast.score import P
from evidence.verify import groups
from roles.data import load_rgb
from scorecard import parents,read,table

SIZES=(280,336,392,504,588,672,784,896)


class Tiles(Stripes):
    def __call__(self,im,side):
        assert self.n==4 and im.mode=="RGB" and im.size==(1024,1024) and side in SIZES
        h=side//self.n
        tasks=[self.executor.submit(im.resize,(side,h),Image.Resampling.BICUBIC,(0,i*256,1024,(i+1)*256))
               for i in range(self.n)]
        result=Image.new("RGB",(side,side))
        for i,task in enumerate(tasks):
            result.paste(task.result(),(0,i*h))
        return result


def main():
    out=[]
    pool=Tiles(4)
    curves=parents()[0]
    try:
        for p in P:
            rows,h,_,ref=groups(p)
            assert read(curves,p+".json")["ids"]==[x["id"] for x in rows+h]
            for r in ref+rows+h:
                expired()
                im=load_rgb(r)
                for side in SIZES:
                    a=pool(im,side).tobytes()
                    b=im.resize((side,side),Image.Resampling.BICUBIC).tobytes()
                    out.append(dict(id=r["id"],product=p,side=side,equal=int(a==b),strip=sha(a),original=sha(b)))
            print(p,len(out),sum(x["equal"] for x in out))
    finally:
        pool.close()
    table("checks.csv",out)
    unequal={k:sum(1-x["equal"] for x in out if x["side"]==k) for k in SIZES}
    save("summary.json",dict(curves=curves,n=len(out),sizes=SIZES,unequal=unequal,
                              usable=[s for s in SIZES if not unequal[s]],workers=4))


if __name__=="__main__":
    main()
