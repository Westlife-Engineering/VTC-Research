"""Call pinned upstream inference paths with a fixed generated-token count."""
from contextlib import ExitStack, nullcontext
from functools import wraps
import importlib.util
from pathlib import Path

import torch


def wrap(stack, obj, attr, extra):
    """Restore inherited methods as inherited when the instrumentation is removed."""
    original = getattr(obj, attr)
    in_instance = attr in vars(obj)

    @wraps(original)
    def instrumented(*args, **kwargs):
        return extra(original, args, kwargs)

    setattr(obj, attr, instrumented)
    if in_instance:
        stack.callback(setattr, obj, attr, original)
    else:
        stack.callback(delattr, obj, attr)


def cache_tensors(cache):
    if hasattr(cache, 'key_cache'):
        return list(zip(cache.key_cache, cache.value_cache))
    return [(layer.keys, layer.values) for layer in cache.layers]


def inspect_cache(cache, text):
    tensors = cache_tensors(cache)
    assert all(k.shape == v.shape and k.device == v.device and k.dtype == v.dtype for k, v in tensors)
    return {
        'kv_lengths': [int(k.shape[-2]) for k, _ in tensors],
        'kv_devices': sorted({str(k.device) for k, _ in tensors}),
        'kv_dtypes': sorted({str(k.dtype) for k, _ in tensors}),
        'kv_bytes': sum(k.nbytes + v.nbytes for k, v in tensors),
        'visual_kv_bytes': sum((k.shape[-2] - text) * k.shape[-3] * k.shape[-1] * k.element_size() * 2
                               for k, _ in tensors),
    }


def textvqa_prompt():
    import yaml
    from lmms_eval.tasks.textvqa import utils

    task_file = Path(utils.__file__).with_name('_default_template_textvqa_yaml')
    config = yaml.load(task_file.read_text(), Loader=yaml.BaseLoader)
    options = config['lmms_eval_specific_kwargs']['default']
    assert options['ocr'] == 'false'
    options['ocr'] = False
    return utils.textvqa_doc_to_text, options


class Bifocal:
    def __init__(self, budget):
        import bifocal.llava as impl
        from bifocal.models.llava_bifocal import LlavaBifocal
        from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
        from llava.mm_utils import tokenizer_image_token

        self.impl = impl
        self.image_token = DEFAULT_IMAGE_TOKEN
        self.image_index = IMAGE_TOKEN_INDEX
        self.tokenize = tokenizer_image_token
        self.doc_to_text, self.prompt_options = textvqa_prompt()
        path = Path.home() / 'vtc-assets/models-by-rev/liuhaotian/llava-v1.5-7b@4481d270cc22'
        self.plugin = LlavaBifocal(pretrained=str(path), budget=budget)
        self.model = self.plugin.model
        self.decoder = self.model.get_model()
        self.tower = self.model.get_vision_tower()
        self.budget = budget

    def run(self, sample, image, length, trace=None, probe=False):
        with trace.span('preprocess') if trace else nullcontext():
            context = self.doc_to_text(sample, self.prompt_options)
            pixels = self.plugin._images([image])
            question = f'{self.image_token}\n{context}'
            prompt = self.plugin._prompt(question).get_prompt()
            ids = self.tokenize(prompt, self.plugin.tokenizer, self.image_index,
                                return_tensors='pt').unsqueeze(0).to(self.plugin.device)
            pad = self.plugin.tokenizer.pad_token_id
            if pad is None:
                pad = self.plugin.tokenizer.eos_token_id
            mask = ids.ne(pad)
            self.plugin._set_query(context)
        self.input_ids = ids
        self.input_mask = mask
        try:
            output = self.model.generate(
                ids, attention_mask=mask, pad_token_id=pad,
                images=pixels, image_sizes=[image.size], do_sample=False,
                num_beams=1, max_new_tokens=length, eos_token_id=None, use_cache=True,
                return_dict_in_generate=probe, output_logits=probe,
            )
        finally:
            self.plugin._clear_query()

        if not probe:
            return output
        seq = output.sequences
        text = int((mask & ids.ne(self.image_index)).sum())
        result = inspect_cache(output.past_key_values, text)
        stage1, stage2 = ((576, 576) if self.budget == 576 else
                          (self.plugin.bifocal.stage1_tokens, self.plugin.bifocal.stage2_tokens))
        assert result['kv_lengths'] == [text + stage1] * 16 + [text + stage2] * 16, result
        result.update(text_tokens=text, visual_lengths=[stage1] * 16 + [stage2] * 16,
                      logits_finite=bool(torch.isfinite(output.logits[0]).all()),
                      attn_backend=self.decoder.config._attn_implementation,
                      vision_backend=('released explicit bmm/softmax' if self.budget != 576 else
                                      self.tower.vision_tower.config._attn_implementation),
                      stage2_capture_layer=(15 if self.budget != 576 else None),
                      dtype=str(self.model.dtype), device_map=str(getattr(self.model, 'hf_device_map', None)),
                      prompt=prompt, generated_ids=seq[0].tolist())
        return result

    def instrument(self, stack, trace):
        trace.edge_start(stack, self.tower, 'forward')
        trace.first_end(stack, self.model.lm_head, 'forward')
        if trace.mode == 'multi-prefill':
            trace.first_span(stack, self.decoder, 'forward', 'prefill')
        if trace.mode != 'segments':
            return
        trace.named(stack, self.tower.vision_tower, 'forward', 'vision')
        trace.first_span(stack, self.model.lm_head, 'forward', 'head')
        trace.named(stack, self.decoder.mm_projector, 'forward', 'projection',
                    unless_inside='stage1')
        trace.named(stack, self.impl, 'select_tokens', 'stage1')
        trace.first_span(stack, self.decoder, 'forward', 'prefill')
        trace.first_span(stack, self.decoder.layers[15], 'forward', 'layer15')
        trace.named(stack, self.impl.modeling_llama, '_prune_visual_tokens', 'stage2')
        trace.decode_start(stack, self.decoder, 'forward')

    def text_length(self):
        return int((self.input_mask & self.input_ids.ne(self.image_index)).sum())

    def tokens(self, output):
        return output[0].tolist()

    def decode(self, ids):
        return self.plugin.tokenizer.decode(ids, skip_special_tokens=True).strip()

    def score(self, sample, answer):
        from lmms_eval.tasks.textvqa.utils import textvqa_process_results

        row = {'question_id': sample['id'], 'answers': list(sample['answer'])}
        return float(textvqa_process_results(row, [answer])['exact_match'])


def load_fixed_qwen(path):
    spec = importlib.util.spec_from_file_location('s2prune.latency_qwen', path)
    from sys import modules
    module = importlib.util.module_from_spec(spec)
    modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class S2Prune:
    def __init__(self, budget, fixed_source, backend='eager'):
        from s2prune.data import default_instruction, format_prompt

        self.qwen = load_fixed_qwen(fixed_source)
        self.instruction = default_instruction('POPE')
        self.format_prompt = format_prompt
        path = Path.home() / 'vtc-assets/block-local-official/Qwen2.5-VL-7B-Instruct'
        self.model, self.processor, self.tokenizer = self.qwen.load_model(
            str(path), attention_implementation=backend)
        self.decoder = self.qwen._language_model(self.model)
        self.tower = self.qwen._visual_tower(self.model)
        self.budget = budget
        self.grid = {576: None, 192: 9, 128: 8, 64: 5, 32: 4}[budget]

    def run(self, sample, image, length, trace=None, probe=False):
        prompt = self.format_prompt(sample, 'POPE', self.instruction)
        prepared = self.qwen.prepare_input(self.model, self.processor, prompt, image)
        layer_lengths = []
        if probe:
            with ExitStack() as hooks:
                def record_length(_layer, args):
                    layer_lengths.append(args[0].shape[1])

                for layer in self.decoder.layers:
                    hooks.callback(layer.register_forward_pre_hook(record_length).remove)
                prefill = self.qwen.s2prune_prefill(self.model, prepared, self.budget, self.grid)
        else:
            prefill = self.qwen.s2prune_prefill(self.model, prepared, self.budget, self.grid)
        self.text_tokens = prefill.full_sequence_length - 576
        result = {}
        if probe:
            text = prefill.full_sequence_length - 576
            result = inspect_cache(prefill.cache, text)
            assert prefill.pruned_sequence_length == text + self.budget
            assert result['kv_lengths'] == [text + self.budget] * 28, result
            sel = prefill.selection
            indices = sel.selected_indices.tolist() if sel is not None else list(range(576))
            assert len(indices) == len(set(indices)) == self.budget and indices == sorted(indices)
            assert indices[0] >= 0 and indices[-1] < 576
            source_is_visual = prepared.input_ids[0] == self.model.config.image_token_id
            selected_positions = source_is_visual.nonzero().flatten()[indices]
            keep = torch.cat((selected_positions, (~source_is_visual).nonzero().flatten())).sort().values
            assert torch.equal(prefill.position_ids, prepared.position_ids.index_select(2, keep))
            quotas = sel.region_budgets if sel is not None else None
            assert quotas is None or (sum(quotas) == self.budget and len(quotas) == self.grid ** 2)
            visual_lengths = [length - text for length in layer_lengths]
            assert visual_lengths == [576] + [self.budget] * 27
            assert prepared.image_grid_thw.tolist() == [[1, 48, 48]]
            result.update(text_tokens=text, visual_lengths=visual_lengths, region_budgets=quotas,
                          selected_indices=indices, dtype=str(self.model.dtype),
                          attn_backend=self.model.config._attn_implementation,
                          vision_backend=self.tower.config._attn_implementation,
                          device_map=str(getattr(self.model, 'hf_device_map', self.model.device)),
                          image_grid=prepared.image_grid_thw.tolist(), prompt=prompt)
        output = self.qwen.greedy_decode(
            self.model, self.tokenizer, prefill, prepared.eos_token_id,
            length, 'POPE', fixed_length=True, probe=result if probe else None,
        )
        return dict(result, generated_ids=output) if probe else output

    def instrument(self, stack, trace):
        trace.edge_start(stack, self.tower, 'forward')
        trace.first_end(stack, self.model.lm_head, 'forward')
        if trace.mode in ('multi-prefill', 'segments'):
            trace.named(stack, self.qwen, 's2prune_prefill', 'prefill')
        if trace.mode != 'segments':
            return
        trace.named(stack, self.tower, 'forward', 'vision')
        trace.first_span(stack, self.model.lm_head, 'forward', 'head')
        trace.named(stack, self.tower.merger, 'forward', 'projection')
        trace.named(stack, self.qwen, 'select_s2prune_tokens', 'allocation_selection')
        trace.first_span(stack, self.decoder.layers[0], 'forward', 'layer0')
        if self.budget != 576:
            trace.first_start(stack, self.decoder.layers[1], 'forward', 'layer1_start')
        trace.decode_start(stack, self.model, 'forward', skip=0)

    def text_length(self):
        return self.text_tokens

    def tokens(self, output):
        return output

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=True).strip()

    def score(self, sample, answer):
        from s2prune.metrics import score_sample

        _, score = score_sample(answer, sample, 'POPE')
        return float(score)

