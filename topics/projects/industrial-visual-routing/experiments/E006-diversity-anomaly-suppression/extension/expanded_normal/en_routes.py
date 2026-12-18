"""Apply frozen E006 selectors with one entire source image removed."""
from time import perf_counter

import numpy as np
import torch

import cross_routes
import en_d1
import extra_routes
import features6
import routes
from bank_response import drop
from common6 import HISTORY, SELECTORS, STUDY, digest, require
from contract6 import packet, unpack
from design import ADDED, MATCH, NEW, SHARED
from inference import distinct_rows
from response_plan import ARMS as P1

ORIGINAL = tuple(row['id'] for row in STUDY if row['id'] != 'D')
ENDPOINTS = ORIGINAL + ADDED
FRESH = tuple(a for a in ENDPOINTS if a not in P1)
SHORT = ('MVTec', 'toothbrush')
SHORT_ARM = 'I_12'
require(len(ORIGINAL) == 58 and len(ENDPOINTS) == len(set(ENDPOINTS)) == 213
        and len(FRESH) == 191 and set(P1) <= set(ORIGINAL), 'P16 grid identity')


def missing(dataset, category):
    if (dataset, category) == SHORT:
        return {SHORT_ARM: dict(reason='insufficient_distinct_reference_images',
                                required=12, available=11)}
    return {}


def response_arms(dataset, category):
    return tuple(a for a in FRESH if a not in missing(dataset, category))


def held_features(merger, blocks, bank, held):
    """Bind the query to its saved raster rows and remove those rows from all bank inputs."""
    require(torch.equal(merger, bank.merger[held * 576:(held + 1) * 576]), 'held merger')
    require(tuple(blocks) == features6.BLOCKS, 'feature taps')
    for block in features6.BLOCKS:
        expected = bank.layers[block][held * 2304:(held + 1) * 2304]
        require(torch.equal(features6.normalize(blocks[block]), expected),
                f'held block {block} or raster order')
    unit = features6.normalize(merger)
    reduced = drop(bank.unit, held, 576)
    first = int(held == 0)
    maps = {}
    for block in features6.BLOCKS:
        reduced_layer = drop(bank.layers[block], held, 2304)
        maps[block], reference = features6.patch_scores(blocks[block], reduced_layer, block == 16)
        if block == 16:
            ref16 = reference
        del reduced_layer
    template = bank.merger[first * 576:(first + 1) * 576]
    return unit, reduced, maps, ref16, template


def nested_a(unit, reduced, a0):
    """Use the archived PCA and local standardization definitions on the outer LOO bank."""
    center, basis, spectrum, orthogonality = features6.fit_pca(reduced)
    a4 = features6.pca_scores(unit, center.to(unit.device), basis.to(unit.device))
    inner = features6.loo_distances(reduced)
    a5 = {}
    windows = {}
    for side in features6.WINDOWS:
        pair = features6.local_stats(inner, side).to(unit.device)
        a5[side] = (a0 - pair[0]) / pair[1].clamp_min(1.e-6)
        windows[str(side)] = features6.tensor_hash(pair)
    return a4, a5, dict(pca_center=features6.tensor_hash(center),
                        pca_basis=features6.tensor_hash(basis), pca_spectrum=features6.tensor_hash(spectrum),
                        pca_orthogonality=orthogonality, inner_loo=features6.tensor_hash(inner),
                        local_windows=windows)


def short_distinct(unit, reduced):
    """The same stable per-image reduction as inference.distinct_rows, with 11 images."""
    require(len(reduced) == 11 * 576, 'only the 11-image short bank')
    distances = torch.cat([1. - (unit @ b.T).clamp_(-1., 1.)
                           for b in reduced.split(features6.BANK_BLOCK)], dim=1)
    best, rows = distances.view(len(unit), 11, 576).min(dim=2)
    images = best.argsort(dim=1, stable=True)
    return (images * 576 + rows.gather(1, images)).contiguous()


def short_axes(*, x, bank, indices, a0, sim, a16, ref16, distinct):
    """Archived single-axis formulas on the short bank, with I_12 omitted.

    Reuse the original accumulation, trajectory and rank helpers. The full-bank
    entry requires 12 different normal images even for arms that use fewer.
    """
    gram, distance, anomaly = routes._image_scores(sim, a0)
    x = routes._feature_tensor(x, 'x', routes.CELLS, unit=True)
    require(len(bank) == 11 * 576 and bank.dtype == torch.float32 and bank.device == x.device,
            'wrong short bank')
    indices = extra_routes._index_tensor(indices, 1024, x, bank, 'indices')
    distinct = extra_routes._index_tensor(distinct, 11, x, bank, 'distinct')
    require(x.device.type != 'cuda' or not torch.backends.cuda.matmul.allow_tf32,
            'TF32 would change short-bank selection')
    middle = routes._as_float(a16, (routes.CELLS,), 'block-16 anomaly')
    reference = routes._as_float(ref16, (routes.CELLS,), 'block-16 reference similarity')
    f32 = np.float32
    budget = routes.BUDGET
    specs = {a: v for a, v in {**extra_routes.GRID, **extra_routes.ANCHORS}.items() if a != SHORT_ARM}
    names = {v: a for a, v in specs.items()}
    orders = {}
    diagnostics = {}

    def finish(family, value, order, residual=0, steps=0, rank=0):
        a = names[family, value]
        orders[a] = order
        diagnostics[a] = dict(small_residual_fallback_cells=residual,
                              rank_scale_fallback_steps=steps, rank_scale_fallback=rank)

    def residual_arm(family, value, mean, scale=1):
        residual, fallback = extra_routes._residual_distance(x, mean, scale)
        order, _, steps, _ = routes._trajectory(gram, distance, anomaly, k=budget, residual=residual)
        finish(family, value, order, residual=fallback, steps=steps)

    with torch.autocast(device_type=x.device.type, enabled=False):
        counts = {value for family, value in names if family == 'K'}
        for count, mean in extra_routes._nearest_means(x, bank, indices, counts):
            residual_arm('K', count, mean)
            if count == 10:
                for scale in extra_routes._GROUPS['T']:
                    residual_arm('T', scale, mean, scale)
        residual_arm('G', 1, bank.mean(dim=0))
        for count, mean in extra_routes._nearest_means(x, bank, distinct, {5, 10}):
            residual_arm('I', count, mean)
    percentile = routes._percentile(anomaly)
    sorted_a0 = np.sort(anomaly, kind='stable')
    ranks0, ranks16 = routes._ranks_twice(anomaly), routes._ranks_twice(middle)
    for family, value in names:
        if family == 'P':
            raw = middle if value == 0 else middle * (f32(1 - value) + f32(value) * reference)
            finish(family, value, routes._stable_top(raw, budget))
        elif family == 'W':
            weight = f32(1) + f32(value) * (percentile - f32(.5))
            order, _, steps, _ = routes._trajectory(gram, distance, anomaly, k=budget, diversity_weight=weight)
            finish(family, value, order, steps=steps)
        elif family == 'L':
            beta = routes._progress('linear_max', value, budget)
            finish(family, value, routes._trajectory(gram, distance, anomaly, k=budget, beta=beta)[0])
        elif family == 'M':
            raw = extra_routes._rank_mix(ranks0, ranks16, value)
            scaled, fallback = routes._rank_scale(raw, sorted_a0, anomaly)
            finish(family, value, routes._trajectory(gram, distance, scaled, k=budget)[0], rank=fallback)
    return {a: orders[a] for a in specs}, {a: diagnostics[a] for a in specs}


def route(merger, blocks, bank, held, prior, short):
    start = perf_counter()
    x, reduced, layer, ref16, template = held_features(merger, blocks, bank, held)
    require(len(reduced) == (11 if short else 31) * 576, 'unexpected reference count')
    a0, dist, idx = features6.stable_neighbors(x, reduced, k=1024)
    gram = x @ x.T
    maps = {'a0': a0, **{f'a2_block{n}': v for n, v in layer.items()}, 'ref16': ref16}
    for key, value in prior['maps'].items():
        np.testing.assert_array_equal(unpack(value), maps[key].cpu().numpy(), err_msg=key)
    distinct = short_distinct(x, reduced) if short else distinct_rows(x, reduced)
    require(torch.equal(distinct[:, 0], idx[:, 0])
            and (distinct // 576).sort(dim=1).values.diff(dim=1).ge(1).all().item(),
            'distinct-image row identity')
    search = perf_counter()
    a4, a5, nested = nested_a(x, reduced, a0)
    fit = perf_counter()
    old = routes.select_e005(sim=gram, a0=a0, methods=tuple(a for a in HISTORY if a != 'D'))
    native = routes.select_routes(sim=gram, a0=a0, merger=merger, first_merger=template,
                                  unit_merger=x, nn_distances=dist[:, :20], nn_indices=idx[:, :20],
                                  unit_bank=reduced, layer_anomaly=layer, reference16=ref16,
                                  patches16=blocks[16].view(576, 4, -1), a4=a4, a5=a5,
                                  config_ids=SELECTORS)
    old.update(native.orders)
    args = dict(x=x, bank=reduced, indices=idx, a0=a0, sim=gram, a16=layer[16], ref16=ref16)
    axes, one = (short_axes if short else extra_routes.select)(**args, distinct=distinct)
    factor, two = cross_routes.select(**args, a24=layer[24], specs={**NEW, **MATCH})
    for a in SHARED:
        for candidate in (axes, factor):
            if a in candidate:
                np.testing.assert_array_equal(candidate[a], old[a], err_msg=a)
    for a in P1:
        require(old[a].tolist() == prior['outputs'][a]['selection_order'], f'P1 trajectory drift {a}')
    for a, spec in NEW.items():
        if spec['c'] == 'rank':
            require(two[a]['max_step_candidate_mass_error'] <= 1.e-9, f'coverage mass drift {a}')
    merged = {**axes, **factor}
    absent = {SHORT_ARM} if short else set()
    orders = {a: (old[a] if a in old else merged[a]) for a in ENDPOINTS if a not in absent}
    diagnostics = {**native.diagnostics, **{a: one[a] if a in one else two[a]
                                           for a in ADDED if a not in absent}}
    evidence = dict(maps={k: packet(v.cpu().numpy()) for k, v in maps.items()},
                    native_maps={a: digest(packet(v)) for a, v in native.anomalies.items()},
                    a4_maps={str(k): packet(v.cpu().numpy()) for k, v in a4.items()},
                    a5_maps={str(k): packet(v.cpu().numpy()) for k, v in a5.items()},
                    gram=features6.tensor_hash(gram), loo_bank=features6.tensor_hash(reduced),
                    d1=en_d1.capture(x, reduced, gram, idx, dist),
                    nearest_indices=features6.tensor_hash(idx),
                    nearest_distances=features6.tensor_hash(dist),
                    distinct_indices=features6.tensor_hash(distinct),
                    shared_orders=digest({a: old[a].tolist() for a in SHARED}), nested=nested)
    timings = dict(search=search - start, nested_fit=fit - search, selection=perf_counter() - fit)
    return orders, diagnostics, evidence, timings
