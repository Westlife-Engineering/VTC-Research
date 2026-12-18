"""Streaming CSV and immutable publication for the P20d receipts."""
from contextlib import contextmanager
import csv
import filecmp
import gzip
import io
import os

from ap_trace import ensure


class Table:
    def __init__(self, fp, fields=None):
        self.fp = fp
        self.writer = None
        self.rows = 0
        if fields:
            self.header(fields)

    def header(self, fields):
        self.writer = csv.DictWriter(self.fp, fields, lineterminator="\n")
        self.writer.writeheader()

    def write(self, value):
        if self.writer is None:
            self.header(tuple(value))
        ensure(set(value) == set(self.writer.fieldnames), "inconsistent CSV columns")
        self.writer.writerow(value)
        self.rows += 1


@contextmanager
def table(path, fields=None):
    if path.suffix == ".gz":
        with (path.open("xb") as disk,
              gzip.GzipFile(fileobj=disk, filename="", mode="wb", mtime=0, compresslevel=3) as zipped,
              io.TextIOWrapper(zipped, encoding="utf-8", newline="") as stream):
            yield Table(stream, fields)
    else:
        with path.open("x", encoding="utf-8", newline="") as stream:
            yield Table(stream, fields)


def publish(files, verify):
    """Check every existing file before adding any output. Put the receipt last."""
    filecmp.clear_cache()
    for scratch, dest in files:
        if verify or os.path.lexists(dest):
            ensure(dest.is_file() and not dest.is_symlink() and filecmp.cmp(scratch, dest, shallow=False),
                   f"byte verification failed for {dest}")
    if verify:
        return
    for scratch, dest in files:
        dest.parent.mkdir(parents=True, exist_ok=True)
        scratch.chmod(0o400)
        try:
            os.link(scratch, dest)
        except FileExistsError:
            ensure(dest.is_file() and not dest.is_symlink() and filecmp.cmp(scratch, dest, shallow=False),
                   f"parallel publication differs for {dest}")
