"""Keep the P5 producer in tmux until every preceding test shard has an owner."""
from pathlib import Path
import sys
import time
from context import BASE, END, install
from common6 import require

sys.path.insert(0,str(BASE/'challengers'))
install()
from challenger_fleet import all_assigned, main, fleet, live
from process import run


def handoff():
    print('checking the last primary assignments',time.time(),flush=True)
    while not all_assigned():
        require(time.time()<END and not list(main.FAILED.glob('*.json*')),'inspect primary queue')
        live(main)
        live(fleet)
        time.sleep(.8)
    print('all primary tests assigned',time.time(),flush=True)
    run('formal')


if __name__=='__main__':
    require(Path.cwd()==BASE/'challengers','run from challengers')
    handoff()
