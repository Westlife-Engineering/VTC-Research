"""The CPU standby and its single-use timing grant, without device or signal access."""
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from lt import serial_timing as bridge
from lt.locks import digest
from lt.worker import wait_for_timing_card


class Handoff(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.cfg = dict(action='timing',label='test',source_dir=str(self.directory))
        self.config = self.directory/'config.json'
        self.config.write_text(json.dumps(self.cfg))
        self.state = dict(uuid='GPU-example',pids=[],mem=3,util=0)
        self.request = self.directory/'request.json'
        self.ready = self.directory/'cpu_ready'
        self.child = MagicMock(pid=os.getpid(),args=['python','-B','-m','lt.worker',str(self.directory)])
        self.child.poll.return_value = None
        self.active = (self.child,3.0,self.directory,self.cfg)

    def grant(self, gpu=4, **overrides):
        with patch('lt.dispatch.event'):
            bridge.grant(self.active,gpu,{**self.state,**overrides},self.state['uuid'],5.0)

    def standby(self, line=b'begin\n', initialized=False):
        with patch.object(sys,'argv',['worker',str(self.directory)]), \
             patch.object(sys,'stdin',SimpleNamespace(buffer=io.BytesIO(line))), \
             patch.dict(os.environ,CUDA_VISIBLE_DEVICES=self.state['uuid']), \
             patch('torch.cuda.is_initialized',return_value=initialized), \
             patch('torch.cuda.init') as init, \
             patch('torch.cuda.device_count',return_value=1), \
             patch('torch.zeros') as zeros, patch('torch.cuda.empty_cache') as clear:
            self.init, self.zeros, self.clear = init, zeros, clear
            zeros.return_value.item.return_value = 0
            wait_for_timing_card()

    def test_return_buffer(self):
        limit = bridge.RETURN_BY-bridge.d.TIMEOUT-120
        with patch('time.time',return_value=limit-1):
            bridge.check_time()
        with patch('time.time',return_value=limit), self.assertRaises(RuntimeError):
            bridge.check_time()

    def test_only_the_four_supervisor_and_always_resume(self):
        before,after = ('pane',1,'4'),('pane',2,'4')
        with patch.object(bridge,'supervisor') as info, patch.object(bridge,'wait_pane') as wait, \
             patch.object(bridge,'pane_worker',return_value=after[:2]), patch.object(bridge.d,'proc') as proc, \
             patch.object(bridge.d,'command') as cmd, patch.object(bridge.d,'event'):
            info.return_value = ('pane',1,'2,3,4,5')
            with self.assertRaisesRegex(RuntimeError,'supervisor state'), bridge.pause_single_supervisor():
                self.fail('unexpected mask accepted')
            cmd.assert_not_called()
            info.side_effect = [before,before,after]
            wait.return_value = after[1]
            proc.side_effect = lambda pid: None if pid==1 else wait.call_args.args[1]
            with self.assertRaisesRegex(RuntimeError,'cancel handoff'), bridge.pause_single_supervisor():
                raise RuntimeError('cancel handoff')
            self.assertIn('GPUS=4 ',cmd.call_args_list[0].args[-1])
            cmd.assert_called_with('tmux','send-keys','-t','pane','Enter')
            wait.assert_called_with('pane',['bash',str(bridge.d.SH),'run'])

    def test_launch_standby_uses_cpu_gate(self):
        with patch.object(bridge.d,'owned_card',return_value=True), patch('subprocess.Popen') as popen:
            with self.assertRaises(RuntimeError):
                bridge.preload(2,self.state,(self.directory,self.cfg))
            popen.assert_not_called()
            p,_,_,_ = bridge.preload(4,self.state,(self.directory,self.cfg))
            self.assertIs(p,popen.return_value)
            self.assertEqual(popen.call_args.kwargs['env']['LT_TIMING_WAIT'],'1')
            self.assertEqual(popen.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'],self.state['uuid'])
            self.assertEqual(popen.call_args.kwargs['stdin'],bridge.subprocess.PIPE)

    def test_scoped_requests(self):
        self.assertTrue(bridge.timing_job(self.cfg))
        self.assertTrue(bridge.timing_job(dict(action='prepare',label='T13b',suite='bank_build')))
        for cfg in [dict(action='train'),dict(action='prepare'),dict(action='prepare',label='T13b'),
                    dict(action='prepare',label='T17',suite='bank_build')]:
            self.assertFalse(bridge.timing_job(cfg))

    def test_no_grant_until_ready_and_free(self):
        with self.assertRaises(RuntimeError):
            self.grant()
        self.ready.touch()
        for change in [dict(gpu=0),dict(gpu=1),dict(gpu=2),dict(gpu=3),dict(gpu=5),dict(gpu=6),
                       dict(gpu=7),dict(gpu=8),dict(uuid='GPU-other'),
                       dict(pids=[1]),dict(mem=500),dict(util=6)]:
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                self.grant(**change)
        self.child.poll.return_value = 1
        with self.assertRaises(RuntimeError):
            self.grant()
        self.assertFalse(self.request.exists())
        self.child.stdin.write.assert_not_called()

    def test_grant_and_standby_are_single_use(self):
        self.ready.touch()
        self.grant()
        self.child.stdin.write.assert_called_once_with(b'begin\n')
        self.child.stdin.close.assert_called_once_with()
        with self.assertRaises(FileExistsError):
            self.grant()
        r = json.loads(self.request.read_bytes())
        self.assertEqual(r['config_sha256'],digest(self.config))
        self.assertEqual(r['cpu_preflight_s'],2)
        self.assertEqual(r['worker_pid'],os.getpid())
        self.ready.unlink()  # stand in for a fresh child process
        self.standby()
        self.init.assert_called_once_with()
        self.zeros.assert_called_once()
        self.clear.assert_called_once_with()
        with self.assertRaises(FileExistsError):
            self.standby()
        self.init.assert_not_called()

    def test_cancelled_or_invalid_child_never_opens_cuda(self):
        for line in [b'',b'go\n',b'begin']:
            with self.subTest(line=line), self.assertRaisesRegex(RuntimeError,'cancelled'):
                self.standby(line=line)
            self.init.assert_not_called()
            self.zeros.assert_not_called()
            self.ready.unlink()
        with self.assertRaisesRegex(RuntimeError,'preflight'):
            self.standby(initialized=True)
        self.init.assert_not_called()
        self.assertFalse(self.ready.exists())
        self.ready.touch()
        self.grant()
        good = json.loads(self.request.read_bytes())
        for change in [dict(gpu=0),dict(gpu=1),dict(gpu=2),dict(gpu=3),dict(gpu=5),dict(gpu=6),
                       dict(gpu=7),dict(worker_pid=0),dict(config_sha256='wrong'),
                       dict(state=dict(self.state,uuid='GPU-mismatch')),dict(state=dict(self.state,pids=[1]))]:
            self.ready.unlink()
            self.request.write_text(json.dumps({**good,**change}))
            with self.subTest(change=change), self.assertRaisesRegex(RuntimeError,'handoff'):
                self.standby()
            self.init.assert_not_called()


if __name__=='__main__':
    unittest.main()
