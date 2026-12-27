"""Q6 mock model. Standalone child. Read only RGB packets after restriction."""
import ctypes
import errno
import json
import os
import socket
import sys
import numpy as np

SIZE = 1024*1024*3


def restrict():
    # Additional process hygiene for this CPU demonstration. Not a trusted OS boundary.
    c = ctypes
    lib = c.CDLL("libseccomp.so.2")
    lib.seccomp_init.argtypes = (c.c_uint32,)
    lib.seccomp_init.restype = c.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = (c.c_char_p,)
    lib.seccomp_rule_add.argtypes = (c.c_void_p,c.c_uint32,c.c_int,c.c_uint)
    lib.seccomp_load.argtypes = (c.c_void_p,)
    lib.seccomp_release.argtypes = (c.c_void_p,)
    context = lib.seccomp_init(0x00050000 | errno.EPERM)
    if not context:
        raise RuntimeError("cannot initialize filter")
    for name in ("read write close exit exit_group brk mmap mprotect mremap munmap madvise futex "
                 "rt_sigaction rt_sigreturn rt_sigprocmask clock_gettime getpid gettid sched_yield").split():
        number = lib.seccomp_syscall_resolve_name(name.encode())
        if number<0 or lib.seccomp_rule_add(context,0x7fff0000,number,0)!=0:
            raise RuntimeError("cannot install allowlist")
    if lib.seccomp_load(context)!=0:
        raise RuntimeError("filter failed")
    lib.seccomp_release(context)
    for probe in (lambda:os.open("/dev/null",os.O_RDONLY),socket.socket):
        try:
            probe()
        except PermissionError as exc:
            if exc.errno==errno.EPERM:
                continue
        raise RuntimeError("capability probe failed")


def field(raw,n):
    side = 1024//n
    arr = np.frombuffer(raw,np.uint8).reshape(n,side,1024,3).sum(1,dtype=np.uint32)
    return arr.reshape(n,n,side,3).sum(2,dtype=np.uint32)/(side**2)


def measure(raw,bank):
    dist = field(raw,bank.shape[1])-bank
    return float(np.max(np.min(np.mean(dist*dist,axis=-1),axis=0)))


def dual(raw,banks):
    return [measure(raw,b) for b in banks]


def dec(x,y):
    return min(x+1.5,max(x-1.5,.5*(x+y)))


def gate(x,t):
    return x-1.5<=t<x+1.5


def decision(x,y,t):
    if gate(x,t):
        return dec(x,y)>t
    return x>t


def respond(payload):
    print(json.dumps(payload,allow_nan=False,separators=(",",":")),flush=True)


def pull(allow_end=False):
    # The parent sends precisely one image per request. No name, ID, EXIF or label.
    data = sys.stdin.buffer.read(SIZE)
    if not data and allow_end:
        return None
    if len(data)!=SIZE:
        raise ValueError("short RGB packet")
    return data


def main():
    mode, = sys.argv[1:]
    if mode not in ("fixed","adaptive","oracle"):
        raise ValueError("unknown schedule")
    restrict()
    respond(dict(open_denied=True,socket_denied=True))
    # Every worker has one anonymous product. No query count is supplied.
    ref = [pull() for _ in range(8)]
    banks = [np.stack([field(r,n) for r in ref]) for n in (8,16)]
    del ref
    train = np.asarray([dual(pull(),banks) for _ in range(16)])
    mu,sd = train.mean(0),train.std(0).clip(min=1e-8)
    hist = np.asarray([dual(pull(),banks) for _ in range(16)])
    proposal = (hist-mu)/sd
    cuts = [float(proposal[:,1].max()),float(max(dec(x,y) for x,y in proposal))]
    respond(dict(train=train.tolist(),history=hist.tolist(),cuts=cuts))
    while True:
        raw = pull(True)
        if raw is None:
            return
        if mode=="fixed":
            y = float((measure(raw,banks[1])-mu[1])/sd[1])
            respond(dict(y=y,alert=y>cuts[0]))
        else:
            x = float((measure(raw,banks[0])-mu[0])/sd[0])
            call = gate(x,cuts[1])
            y = float((measure(raw,banks[1])-mu[1])/sd[1]) if call or mode=="oracle" else None
            alert = dec(x,y)>cuts[1] if mode=="oracle" else decision(x,y,cuts[1])
            respond(dict(x=x,y=y,call=call,alert=bool(alert)))


if __name__=="__main__":
    main()
