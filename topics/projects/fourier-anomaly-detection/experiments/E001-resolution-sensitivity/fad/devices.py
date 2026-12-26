"""One-shot allocation on gpu41. Never reserve a device or evict a user."""
import csv
import os
import socket
import subprocess


def query(kind, fields):
    buf = subprocess.check_output(['nvidia-smi', f'--query-{kind}={fields}', '--format=csv,noheader,nounits'],
                                  text=True, timeout=20)
    return [[cell.strip() for cell in row] for row in csv.reader(buf.splitlines()) if row]


def processes():
    owners = {}
    for uuid, pid in query('compute-apps', 'gpu_uuid,pid'):
        owners.setdefault(uuid, []).append(int(pid))
    return owners


def idle_cards():
    if socket.gethostname().split('.')[0] != 'gpu41':
        raise RuntimeError('E001 is authorized on gpu41 only')
    cards = query('gpu', 'index,uuid,name,memory.total,memory.used,utilization.gpu,driver_version')
    busy = processes()
    return [dict(index=int(index), uuid=uuid, name=name, total_mib=int(total), used_mib=int(used),
                 utilization=int(util), driver=driver)
            for index, uuid, name, total, used, util, driver in cards
            if uuid not in busy and name == 'NVIDIA GeForce RTX 3090' and int(total) >= 24000
            and int(used) < 512 and int(util) == 0]


def exclusive(uuid):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != uuid:
        raise RuntimeError('Device visibility differs from the recorded allocation')
    other = set(processes().get(uuid, ())) - {os.getpid()}
    if other:
        raise RuntimeError(f'{uuid} in use by other processes {sorted(other)}. Discard this attempt.')
