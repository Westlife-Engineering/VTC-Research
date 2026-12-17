"""Read-only E006 verification when the archive commit has moved HEAD past the plan.

The historical runner checks HEAD == PLAN. Verify the actual archive and its plan
ancestor separately here. Retain all design, source and evidence checks, including
the unmodified historical program in the signed-off source inventory.
"""
import contextlib
import os
import subprocess
import sys

import common6 as c

RELEASE = '55bd214e2da6c9d7160c7112dad287d0527753b81e1d1bae556334c23a165341'
ORIGINAL = '47026a6af064fda6d5d800f7ed628df8965f6eab7313c5c766703bed0a287902'
TREE = '1b5d721fcdd4297b16a1cacbc1e8f07ac6bafeb9'


def git(*args):
    return subprocess.check_output(['git', *args], cwd=c.ROOT)


def verify_base():
    c.require(c.hashfile(c.HERE/'common6.py') == ORIGINAL, 'historical program changed')
    execution = c.HERE/'results/execution.json'
    c.require(c.hashfile(execution) == RELEASE, 'unexpected E006 archive')
    head = git('rev-parse', 'HEAD').decode().strip()
    git('merge-base', '--is-ancestor', c.PLAN, head)
    c.require(git('rev-parse', c.PLAN+'^{tree}').decode().strip() == TREE, 'plan tree')
    if head != c.PLAN:
        # An archive checkout must contain the exact execution record and implementation.
        c.require(git('show', head+':'+execution.relative_to(c.ROOT).as_posix()) ==
                  execution.read_bytes(), 'archive commit differs from receipt')
        rel = c.HERE.relative_to(c.ROOT)
        git('diff', '--quiet', head, '--', *[str(rel/x) for x in (
            '*.py', '*.cpp', '*.sh', 'experts')],
            ':(exclude)'+str(rel/'extension'))
    for name in ('PLAN.md', 'IMPLEMENTATION.md', 'matrix.csv', 'industrial.csv'):
        path = c.HERE/name
        c.require(git('show', c.PLAN+':'+str(path.relative_to(c.ROOT))) == path.read_bytes(),
                  'original design changed')
    for manifest, cwd in ((c.run_dir('preflight')/'design.sha256', c.ROOT),
                          (c.SNAP/'sha256.txt', c.SNAP)):
        subprocess.run(['sha256sum', '-c', '--quiet', manifest], cwd=cwd, check=True)
    c.require(c.hashfile(c.SNAP/'sha256.txt') == c.load(c.SNAP/'accepted.json')['sha256'],
              'snapshot list')
    c.require(c.hashfile(c.SNAP/'shared/engine.py') == c.ENGINE, 'SDPA patch drift')
    return c.digest(dict(plan=c.PLAN, sdpa=c.hashfile(c.SNAP/'sha256.txt'), e005=c.p.version(),
                         grid=[c.hashfile(c.HERE/f) for f in ('matrix.csv','industrial.csv')],
                         inputs=c.hashfile(c.p.LOCK)))


def install():
    """Adapt only the checkout attestation in this process, before importing the caller."""
    import contract6
    import audit_public6
    base = verify_base()
    c.require(base == c.load(contract6.LOCK)['spec']['base'], 'base does not match original seal')
    with contextlib.redirect_stdout(sys.stderr):
        audit_public6.verify_manifest()
    c.plan_check = contract6.plan_check = verify_base
    return contract6.check()


def main():
    c.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    c.require(len(sys.argv) >= 2, 'expected check, history, verify, rebuild, crosscheck or case')
    action = sys.argv[1]
    print('Verified archive', git('rev-parse', 'HEAD').decode().strip(),
          'plan', c.PLAN, 'stamp', install(), file=sys.stderr)
    if action in ('verify','rebuild','history'):
        import close6
        if action == 'history':
            close6.history()
        else:
            close6.synthesize(verify=True, rebuild=action=='rebuild')
    elif action in ('case','crosscheck'):
        import runpy
        del sys.argv[1]
        runpy.run_module(action+'6', run_name='__main__')
    else:
        c.require(action == 'check', 'unsupported command')


if __name__ == '__main__':
    main()
