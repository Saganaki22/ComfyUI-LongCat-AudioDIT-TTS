"""Offline lifecycle tests for the optional NAR step graph. No CUDA device needed."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("comfy.model_patcher")
from longcat_plugin.nodes import cuda_graphs as cg


@pytest.mark.parametrize("flag", ["novram", "disable_cuda_graphs"])
def test_respect_comfy_policy(monkeypatch, flag):
    monkeypatch.setattr(torch.version, "cuda", "test")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cg.args, "novram", False, raising=False)
    monkeypatch.setattr(cg.args, "disable_cuda_graphs", False, raising=False)
    assert cg.supported(torch.device("cuda:1"))
    assert not cg.supported(torch.device("cpu"))
    monkeypatch.setattr(cg.args, flag, True)
    assert not cg.supported(torch.device("cuda:1"))


def test_quantized_addresses_include_scales_and_buffers():
    data, scale, buf = torch.zeros(8, dtype=torch.int8), torch.ones(2), torch.zeros(1)
    weight = SimpleNamespace(_qdata=data, _params=SimpleNamespace(scale=scale))
    module = SimpleNamespace(parameters=lambda: [weight], buffers=lambda: [buf])
    before = cg._addresses(module, data.device)
    assert before == (data.data_ptr(), scale.data_ptr(), buf.data_ptr())
    weight._params.scale = scale.clone()
    assert cg._addresses(module, data.device) != before
    weight._params.scale = torch.ones(2, device="meta")
    assert cg._addresses(module, data.device) is None


def test_replay_updates_all_inputs_owns_output_and_replaces_old_shape(monkeypatch):
    cache, stream = cg.StepGraph(), Mock()
    captures = []

    def capture(module, current, xs):
        cache.stream = current
        cache.inputs = [x.clone() for x in xs]
        cache.output = module(*xs)
        cache.graph = Mock()
        cache.graph.replay.side_effect = lambda: cache.output.copy_(module(*cache.inputs))
        captures.append(cache.graph)

    monkeypatch.setattr(cache, "_capture", capture)

    def run(n, value, dtype=torch.float32):
        xs = [torch.full((n,), value, dtype=dtype) for _ in range(7)]
        return cache._step(lambda *args: sum(args), stream, *xs)

    predicted = run(3, 1)
    assert run(3, 2).tolist() == [14] * 3
    assert predicted.tolist() == [7] * 3
    assert len(captures) == 1
    assert run(4, 3).tolist() == [21] * 4
    assert run(4, 4, torch.float64).dtype == torch.float64
    assert len(captures) == 3
    cache.set_resident(False)
    for graph in captures:
        graph.reset.assert_called_once()
    assert cache.inputs is cache.output is cache.graph is None


def test_failed_capture_disables_retries_but_preserves_inference(monkeypatch):
    cache = cg.StepGraph()
    capture = Mock(side_effect=RuntimeError("capture unsupported"))
    monkeypatch.setattr(cache, "_capture", capture)
    for n in (2, 5):
        assert cache._step(torch.neg, None, torch.tensor(n)).item() == -n
    capture.assert_called_once()
    assert cache.failed and cache.graph is None


@pytest.mark.parametrize("error", [torch.OutOfMemoryError, KeyboardInterrupt])
def test_failed_warmup_joins_stream_and_propagates(monkeypatch, error):
    cache, warmup, caller = cg.StepGraph(), Mock(), Mock()
    monkeypatch.setattr(torch.cuda, "Stream", lambda: warmup)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    with pytest.raises(error):
        cache._step(Mock(side_effect=error()), caller, torch.zeros(1))
    caller.wait_stream.assert_called_once_with(warmup)
    assert cache.graph is None


def test_uncertain_replay_is_never_retried():
    cache, module = cg.StepGraph(), Mock()
    x = torch.tensor([1.0])
    cache.inputs, cache.stream, cache.graph = (x.clone(),), Mock(), Mock()
    cache.signature = ((x.shape, x.dtype, x.device),)
    cache.graph.replay.side_effect = RuntimeError("replay failed")
    with pytest.raises(RuntimeError, match="replay failed"):
        cache._step(module, cache.stream, x)
    module.assert_not_called()
    assert cache.failed and cache.graph is None


def test_real_unload_invalidates_graph_but_reacquisition_does_not(monkeypatch):
    graph = cg.StepGraph()
    graph.set_resident(True)
    graph.graph, graph.stream = Mock(), Mock()
    monkeypatch.setattr(cg.ModelPatcher, "unpatch_model", Mock())
    monkeypatch.setattr(cg.ModelPatcher, "partially_unload", Mock())
    patcher = cg.GraphModelPatcher.__new__(cg.GraphModelPatcher)
    patcher.model = SimpleNamespace(generator=SimpleNamespace(step_graph=graph))
    patcher.unpatch_model(unpatch_weights=False)
    assert graph.resident and graph.graph is not None
    patcher.partially_unload(torch.device("cpu"), 1024)
    assert not graph.resident and graph.graph is None
    graph.set_resident(True)
    patcher.unpatch_model()
    assert not graph.resident


def test_clear_releases_static_tensors_even_on_async_error():
    cache = cg.StepGraph()
    cache.inputs, cache.output, cache.graph, cache.stream = (torch.ones(1),), torch.ones(1), Mock(), Mock()
    cache.stream.synchronize.side_effect = RuntimeError("async error")
    with pytest.raises(RuntimeError, match="async error"):
        cache.clear()
    assert cache.inputs is cache.output is cache.graph is cache.stream is None
