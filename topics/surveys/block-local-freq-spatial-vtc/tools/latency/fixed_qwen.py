"""Make a checked copy of the pinned, locally adapted S2Prune source for latency."""
import argparse
import difflib
from pathlib import Path


def adapt(source):
    def replace(old, new, text):
        if text.count(old) != 1:
            raise ValueError(f'Unexpected upstream source near {old!r}')
        return text.replace(old, new, 1)

    source = replace('    dataset: str,\n) -> Tuple[str, int]:',
                     '    dataset: str,\n    fixed_length: bool = False,\n    probe=None,\n) -> Tuple[str, int]:', source)
    source = replace('    generated = []\n',
                     '    if probe is not None:\n        probe["logits_finite"] = bool(torch.isfinite(logits).all())\n    generated = []\n', source)
    first = source.index('        if token_id in stop_token_ids:')
    last = source.index('        embedding = model.get_input_embeddings()', first)
    stops = source[first:last].rstrip()
    pinned_stop = (
        '        if fixed_length:\n'
        '            if len(generated) == int(max_new_tokens):\n'
        '                return generated\n'
        '        else:\n'
        + '\n'.join('    ' + line if line else line for line in stops.splitlines())
        + '\n\n'
    )
    return source[:first] + pinned_stop + source[last:]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    original = args.input.read_text()
    updated = adapt(original)
    args.output.write_text(updated)
    print(''.join(difflib.unified_diff(original.splitlines(True), updated.splitlines(True),
                                     'quality/s2prune/qwen.py', 'latency/s2prune/qwen.py')), end='')
