"""Follow a scalar prediction through backward() and one SGD update.

Run from the checkout: python -m examples.backward_step [--dot graph.dot]
"""

import argparse
from pathlib import Path

import stdgrad as sg


def run_step(dot_path: Path | None = None) -> dict[str, float]:
    """Return snapshots of the forward values, gradients, and updated parameters."""
    x = sg.Tensor(2.0)
    target = sg.Tensor(5.0)
    weight = sg.Tensor(3.0, requires_grad=True)
    bias = sg.Tensor(1.0, requires_grad=True)
    optimizer = sg.SGD([weight, bias], lr=0.1)

    optimizer.zero_grad()
    product = x * weight
    prediction = product + bias
    error = prediction - target
    loss = error ** 2
    loss.backward()

    # Capture the graph before step() changes the parameter values. Rendering
    # the DOT file requires Graphviz, but writing it does not.
    if dot_path is not None:
        names = {x: "x", target: "target", weight: "weight", bias: "bias",
                 product: "product", prediction: "prediction", error: "error", loss: "loss"}
        dot_path.write_text(sg.to_dot(loss, names=names), encoding="utf-8")

    assert weight.grad is not None and bias.grad is not None
    values = {
        "prediction": prediction.item(),
        "error": error.item(),
        "loss": loss.item(),
        "weight_gradient": weight.grad.item(),
        "bias_gradient": bias.grad.item(),
    }
    optimizer.step()
    values["weight_after_step"] = weight.item()
    values["bias_after_step"] = bias.item()
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dot", type=Path, help="write the graph before the optimizer update")
    args = parser.parse_args()
    for name, value in run_step(args.dot).items():
        print(f"{name}: {value:.6g}")
    if args.dot is not None:
        print(f"Graph written to {args.dot}")


if __name__ == "__main__":
    main()
