"""Independent diagnostics for the timing of the first reference transfer."""
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
from time import perf_counter_ns

from PIL import Image
import torch

from .data import read_member
from .score_io import check


def read_query(row):
    """Open the selected ZIP member for each request. The OS file cache is untouched."""
    begin = perf_counter_ns()
    raw = read_member(row['image'])
    middle = perf_counter_ns()
    with Image.open(BytesIO(raw)) as image:
        check(image.format=='JPEG' and image.size==(1024,1024), 'image source')
        rgb = image.convert('RGB')
    end = perf_counter_ns()
    return (rgb,None), dict(source_bytes=len(raw),read_ns=middle-begin,jpeg_ns=end-middle)


def verify_query(image,row):
    # The compressed-byte check belongs to the reader. The RGB check is outside the timer.
    check(sha256(b'1024x1024\n'+image.tobytes()).hexdigest()==row['rgb_sha256'],'changed image')


MARKS = ('start','copy_start','copy_done','vision','block_start','block_done','ready','joined')
MAIN = ('start','vision','block_start','block_done','ready','joined')


def windows(events, host, late):
    """Time windows may contain idle gaps. Their intersection is not kernel occupancy."""
    check(set(events)==set(host)==set(MARKS), 'missing events')
    order = list(MAIN)
    pos = 3 if late else 1
    order[pos:pos] = ['copy_start','copy_done']
    check(all(host[a]<=host[b] for a,b in zip(order,order[1:])), 'wrong submission order')
    check(all(events[a]<=events[b]+.005 for a,b in zip(MAIN,MAIN[1:]))
          and 0<=events['copy_start']<=events['copy_done']<=events['joined']+.005,'bad stream order')
    lo,hi = events['copy_start'],events['copy_done']
    intersection = max(0.,min(hi,events['block_done'])-max(lo,events['block_start']))
    return dict(copy_span=hi-lo, before_blocks=max(0.,min(hi,events['block_start'])-lo),
                in_blocks=intersection, after_blocks=max(0.,hi-max(lo,events['block_done'])),
                wait_tail=events['joined']-events['ready'], submit=host['copy_done']-host['copy_start'],
                to_vision=host['vision'], to_first_block=host['block_start'], to_ready=host['ready'],
                blocks=events['block_done']-events['block_start'], join=events['joined'])


class TransferTrace:
    """Dedicated diagnostic process only. No in-request synchronize for these markers."""
    def __init__(self):
        self.events = {k:torch.cuda.Event(enable_timing=True) for k in MARKS}
        for event in self.events.values():
            event.record()
        torch.cuda.synchronize()

    def begin(self, stream):
        self.wall = {}
        self.mark('start')
        stream.wait_event(self.events['start'])

    def mark(self, key, stream=None):
        check(key not in self.wall,'duplicate event')
        self.wall[key] = perf_counter_ns()
        self.events[key].record(stream)

    def finish(self, late):
        # Greedy output has synchronized all streams, including the joined transport.
        events = {k:self.events['start'].elapsed_time(e) for k,e in self.events.items()}
        host = {k:(v-self.wall['start'])/1e6 for k,v in self.wall.items()}
        windows(events,host,late)
        return dict(events=events,host=host)


def inspect_query(encode, host, image, arm, lib, product, stream, trace):
    """Issue one transfer before input processing or at entry to the first ViT block."""
    from .request_legacy import prefetch
    late = arm.get('tower',False)
    check(trace is not None or late, 'use the regular uninstrumented early path')
    if trace:
        trace.begin(stream)
    ready = []

    def issue():
        check(not ready,'duplicate prefetch')
        if trace:
            trace.mark('copy_start',stream)
        ready.append(prefetch(lib,product,arm['route'],stream))
        if trace:
            trace.mark('copy_done',stream)

    def entered(*_):
        if trace:
            trace.mark('block_start')
        if late:
            issue()

    if not late:
        issue()
    with ExitStack() as stack:
        if trace:
            # Hook return values must never replace a model input or an activation.
            def at_vision(*_):
                trace.mark('vision')
            def after_blocks(*_):
                trace.mark('block_done')
            stack.callback(host.vi.register_forward_pre_hook(at_vision).remove)
            stack.callback(host.vi.blocks[-1].register_forward_hook(after_blocks).remove)
        stack.callback(host.vi.blocks[0].register_forward_pre_hook(entered).remove)
        query = encode(host,image)
    check(len(ready)==1,'prefetch not submitted')
    staged,payload = ready[0]
    if trace:
        trace.mark('ready')
    main = torch.cuda.current_stream()
    main.wait_stream(stream)
    if trace:
        trace.mark('joined')
    for tensor in payload.values():
        tensor.record_stream(main)
    return query,staged,payload
