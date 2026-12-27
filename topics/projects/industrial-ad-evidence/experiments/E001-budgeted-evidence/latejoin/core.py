"""PS. Independently write a question prefix, then join each image at the same word boundary."""
import torch

WINDOWS = ("full","mean","none","F1","F4","F16","Fq","Fh","M1","M4","M16","Mq","early","spread")


def indices(n,key):
    assert n>=16 and key in WINDOWS
    q = n//4
    if key=="none":
        return ()
    if key=="early":
        return tuple(range(q))
    if key=="spread":
        return tuple((2*j+1)*n//(2*q) for j in range(q))
    k = n if key in ("full","mean") else {"1":1,"4":4,"16":16,"q":q,"h":n//2}[key[1:]]
    return tuple(range(n-k,n))


def mask(like,pre,k,front,n,visible):
    assert 0<=pre<=pre+k<=front and n>0
    m = like.new_zeros((1,1,n,front+n))
    negative = torch.finfo(like.dtype).min
    m[:,:,:,front:] = like.new_full((n,n),negative).triu(1)
    if k and len(visible)!=n:
        m[:,:,:,pre:pre+k] = negative
        if visible:
            m[:,:,list(visible),pre:pre+k] = 0
    return m


def join(image,blind,count):
    # 'blind' includes exactly the post-image text keys, with the original gapped rotations.
    def splice(v,u):
        assert v.ndim==u.ndim==4 and v.shape[0]==1 and u.shape[0]==2
        assert 0<=count<=u.shape[2] and (v.shape[1],v.shape[3])==(u.shape[1],u.shape[3])
        source = v.expand(2,-1,-1,-1)
        return torch.cat((source,u[:,:,:count].to(v.device)),2) if count else source
    return tuple(tuple(splice(v,u) for v,u in zip(x,y,strict=True)) for x,y in zip(image,blind,strict=True))


def upto(image,pre):
    return tuple(tuple(x[:,:,:pre].expand(2,-1,-1,-1) for x in kv) for kv in image)


def distance(current,reference):
    a = max(abs(x-y) for u,v in zip(current["scores"],reference["scores"],strict=True)
                    for x,y in zip(u[:4],v[:4],strict=True))
    return dict(max_error=a,same=sum(x==y for x,y in zip(current["top"],reference["top"],strict=True)))
