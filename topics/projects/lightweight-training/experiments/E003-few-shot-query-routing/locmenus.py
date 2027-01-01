"""Deterministic training-only controls for the order of the localization menu."""

from collections import Counter, defaultdict
from hashlib import sha256
import json

from lt import data_build, score_io
from lt.score_io import check


MODES = ('fixed_letter', 'cross_letter')
CHOICES = data_build.LOC | data_build.NEG


def _json_sha(value):
    payload = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                         allow_nan=False)
    return sha256(payload.encode('utf-8')).hexdigest()


def _menu(question):
    return tuple(question['option_ids'][letter] for letter in question['letters'])


def _render(row, menu, truth):
    rendered = dict(row, questions={})
    data_build.render(rendered, 'loc', CHOICES, menu, truth)
    question = rendered['questions']['loc']
    score_io.validate_question(row, 'loc', question)
    return question


def transform(train, mode):
    """Return new rows and JSON evidence for the supplied ordered training rows.

    For the 96-step control, pass ``engine.panel(engine.TRAIN)[:768]`` so both
    recipients and donors are drawn from those same 768 rows. Untouched row
    values and questions are shared. The inputs themselves are never mutated.
    """
    check(mode in MODES, f'unknown localization menu mode {mode!r}')
    check(bool(train) and all(row.get('role') == 'train' for row in train),
          'localization menu control requires nonempty training-only rows')
    groups = [row['group_id'] for row in train]
    views = [row['view_id'] for row in train]
    questions = [row['questions']['loc'] for row in train]
    qids = [question['question_id'] for question in questions]
    for ids in (groups, views, qids):
        check(all(map(score_io.identifier, ids)) and len(set(ids)) == len(train),
              'localization menu control requires unique group, view and localization question IDs')
    menus = [_menu(question) for question in questions]
    ties = [sha256(group.encode('utf-8')).hexdigest() for group in groups]
    buckets = defaultdict(list)
    for i, (row, question) in enumerate(zip(train, questions, strict=True)):
        score_io.validate_question(row, 'loc', question)
        truth = question['semantic_answer']
        check(row['loc'] == truth, f'localization truth drift {qids[i]}')
        canonical = _render(row, menus[i], truth)
        check(all(question[key] == value for key, value in canonical.items()),
              f'localization question differs from E001 rendering {qids[i]}')
        stratum = (truth, question['answer']) if mode == 'fixed_letter' else (truth,)
        buckets[stratum].append(i)

    keys = menus if mode == 'fixed_letter' else [question['answer'] for question in questions]
    donors = [None] * len(train)
    strata = []
    # Equal keys are contiguous in sorted order. A half rotation cannot pair
    # equal keys if neither circular offset is shorter than the longest block.
    for stratum, indices in sorted(buckets.items()):
        ordered = sorted(indices, key=lambda i: (keys[i], ties[i], groups[i]))
        shift = len(ordered) // 2
        largest = max(Counter(keys[i] for i in ordered).values())
        check(largest <= shift, f'localization menu control infeasible for {mode} {stratum}: '
                                f'largest key count {largest} in {len(ordered)} rows')
        rotated = ordered[shift:] + ordered[:shift]
        for i, donor in zip(ordered, rotated, strict=True):
            check(i != donor and keys[i] != keys[donor], f'localization menu fixed point {qids[i]}')
            donors[i] = donor
        strata.append(dict(key=list(stratum), count=len(ordered), shift=shift, largest_key_count=largest))
    check(set(donors) == set(range(len(train))), 'localization menu donors must be a permutation')

    transformed, records = [], []
    old_menus, new_menus = defaultdict(Counter), defaultdict(Counter)
    old_letters, new_letters = defaultdict(Counter), defaultdict(Counter)
    for i, donor in enumerate(donors):
        row, old = train[i], questions[i]
        truth = old['semantic_answer']
        after = dict(old, **_render(row, menus[donor], truth))
        after_menu = _menu(after)
        old_letter, new_letter = old['answer'], after['answer']
        check(after['question_id'] == qids[i] and after['semantic_answer'] == truth
              and questions[donor]['semantic_answer'] == truth, f'localization identity drift {qids[i]}')
        check(after_menu == menus[donor] and after_menu != menus[i] and after['prompt'] != old['prompt']
              and new_letter == questions[donor]['answer']
              and (new_letter != old_letter) == (mode == 'cross_letter'),
              f'localization menu change violates {mode} for {qids[i]}')
        transformed.append(dict(row, questions=dict(row['questions'], loc=after)))
        old_menus[truth][menus[i]] += 1
        new_menus[truth][after_menu] += 1
        old_letters[truth][old_letter] += 1
        new_letters[truth][new_letter] += 1
        records.append(dict(index=i, group_id=groups[i], view_id=views[i], question_id=qids[i], truth=truth,
                            donor_index=donor, donor_group_id=groups[donor], donor_view_id=views[donor],
                            donor_question_id=qids[donor], old_letter=old_letter, new_letter=new_letter,
                            old_menu_sha256=_json_sha(menus[i]), new_menu_sha256=_json_sha(after_menu),
                            old_prompt_sha256=sha256(old['prompt'].encode('utf-8')).hexdigest(),
                            new_prompt_sha256=sha256(after['prompt'].encode('utf-8')).hexdigest()))
    check(old_menus == new_menus and old_letters == new_letters, 'localization menu multiset drift')
    by_truth = {
        truth: dict(count=sum(counts.values()), distinct_menus=len(counts),
                    menu_multiset_sha256=_json_sha(sorted(counts.items())),
                    correct_letter_counts=dict(sorted(old_letters[truth].items())))
        for truth, counts in sorted(old_menus.items())
    }
    evidence = dict(
        schema='e003-locmenus-v1', mode=mode, count=len(train),
        menu_changes=sum(record['old_menu_sha256'] != record['new_menu_sha256'] for record in records),
        letter_changes=sum(record['old_letter'] != record['new_letter'] for record in records),
        by_truth=by_truth, strata=strata, rows=records,
        mapping_sha256=_json_sha(records),
        input_sha256=_json_sha(train), output_sha256=_json_sha(transformed),
        method=dict(
            partition=['truth', 'correct_letter'] if mode == 'fixed_letter' else ['truth'],
            sort=['ordered_semantic_menu' if mode == 'fixed_letter' else 'correct_letter',
                  'sha256(utf8(group_id))', 'group_id'],
            donor_index='(sorted_index + floor(stratum_count / 2)) % stratum_count',
            json_hash='SHA-256 of UTF-8 JSON with sorted keys, compact separators and ensure_ascii=False',
            menu_hash='JSON hash of option_ids in letter order',
            prompt_hash='SHA-256 of UTF-8 prompt',
            multiset_hash='JSON hash of lexicographically sorted [menu, count] entries',
        ),
    )
    return transformed, evidence
