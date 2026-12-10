"""Deep-learning tensors (PyTorch, JAX, CuPy, TensorFlow) as inputs: converted once, same results as NumPy."""

import numpy as np
import pytest

import evalsuite as es
from evalsuite.core.exceptions import InputValidationError
from evalsuite.core.validation import from_tensor

Y = np.array([0, 1, 1, 0, 1, 0, 1, 1])
P = np.array([0.1, 0.8, 0.6, 0.3, 0.9, 0.4, 0.2, 0.7])


def _fake(module, payload, **methods):
    cls = type("Tensor", (), {"__module__": module, **methods})
    obj = cls()
    obj.payload = payload
    return obj


class _Dtype:
    def __init__(self, name):
        self.name = name

    def __str__(self):
        return self.name


def _torch_like(arr, dtype="torch.float32"):
    calls = []

    def detach(self):
        calls.append("detach")
        return self

    def cpu(self):
        calls.append("cpu")
        return self

    def numpy(self):
        return np.asarray(self.payload)

    def float_(self):
        calls.append("float")
        self.dtype = _Dtype("torch.float32")
        return self

    t = _fake("torch", arr, detach=detach, cpu=cpu, numpy=numpy, float=float_)
    t.dtype = _Dtype(dtype)
    return t, calls


def test_torch_like_tensors_on_any_device():
    t, calls = _torch_like(P)
    assert np.array_equal(from_tensor(t, "y_prob"), P) and calls == ["detach", "cpu"]
    b, calls = _torch_like(P, "torch.bfloat16")
    from_tensor(b, "y_prob")
    assert calls == ["detach", "float", "cpu"]
    ty, _ = _torch_like(Y)
    tp, _ = _torch_like(P)
    assert float(es.roc_auc(ty, tp)) == float(es.roc_auc(Y, P))


def test_cupy_and_tensorflow_like():
    c = _fake("cupy._core.core", P, get=lambda self: np.asarray(self.payload))
    assert np.array_equal(from_tensor(c, "x"), P)
    tf = _fake("tensorflow.python.framework.ops", P, __array__=lambda self, *a, **k: np.asarray(self.payload))
    assert np.array_equal(from_tensor(tf, "x"), P)


def test_other_objects_untouched_and_errors_are_clean():
    for x in ([1, 2], (1, 2), P):
        assert from_tensor(x, "x") is x

    def boom(self):
        raise RuntimeError("device lost")

    with pytest.raises(InputValidationError, match="could not read the torch tensor"):
        es.accuracy(_fake("torch", Y, detach=boom), Y)


def test_real_jax_and_torch_when_installed():
    jnp = pytest.importorskip("jax.numpy")
    assert float(es.f1(jnp.asarray(Y), jnp.asarray((P > 0.5).astype(int)))) == float(
        es.f1(Y, (P > 0.5).astype(int))
    )
    torch = pytest.importorskip("torch")
    assert float(es.roc_auc(torch.tensor(Y), torch.tensor(P, dtype=torch.bfloat16))) == pytest.approx(
        float(es.roc_auc(Y, P)), abs=0.05
    )
