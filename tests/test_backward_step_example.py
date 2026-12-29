"""Keep the teaching example's forward pass, gradients and SGD update honest."""

import subprocess
import sys

import pytest

from examples.backward_step import run_step


EXPECTED = {
    "prediction": 7.0,
    "error": 2.0,
    "loss": 4.0,
    "weight_gradient": 8.0,
    "bias_gradient": 4.0,
    "weight_after_step": 2.2,
    "bias_after_step": 0.6,
}


def test_one_step():
    assert run_step() == pytest.approx(EXPECTED, abs=1e-12)


def test_command_and_optional_graph(tmp_path):
    graph = tmp_path / "step.dot"
    result = subprocess.run(
        [sys.executable, "-m", "examples.backward_step", "--dot", str(graph)],
        check=True, capture_output=True, text=True,
    )
    for name, value in EXPECTED.items():
        assert f"{name}: {value:.6g}\n" in result.stdout
    dot = graph.read_text(encoding="utf-8")
    assert dot.startswith("digraph stdgrad {")
    assert all(name in dot for name in ("weight", "bias", "prediction", "error", "loss"))
    assert "grad=8" in dot and "grad=4" in dot
    # The snapshot must precede the optimizer update.
    assert "value=3" in dot and "value=1" in dot


def test_matches_pytorch():
    torch = pytest.importorskip("torch", minversion="2.0")
    x = torch.tensor(2.0, dtype=torch.float64)
    target = torch.tensor(5.0, dtype=torch.float64)
    weight = torch.tensor(3.0, dtype=torch.float64, requires_grad=True)
    bias = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.SGD([weight, bias], lr=0.1)
    optimizer.zero_grad()
    prediction = x * weight + bias
    error = prediction - target
    loss = error ** 2
    loss.backward()
    reference = {
        "prediction": prediction.item(),
        "error": error.item(),
        "loss": loss.item(),
        "weight_gradient": weight.grad.item(),
        "bias_gradient": bias.grad.item(),
    }
    optimizer.step()
    reference["weight_after_step"] = weight.item()
    reference["bias_after_step"] = bias.item()
    assert run_step() == pytest.approx(reference, rel=1e-12, abs=1e-12)
