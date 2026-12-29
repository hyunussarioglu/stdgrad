# Inside `loss.backward()`

You already know how to train a model with PyTorch. What happens between
calling `loss.backward()` and updating its parameters? Follow one scalar
prediction through StdGrad, then compare the same update in PyTorch.

This lesson uses a single example, not a batch. Its loss is the squared
error for that one example; a batch mean introduces an additional reduction.

## Run the example

The script is in the checkout (the wheel installs the library, not the
examples). From the repository root, after [installing from source](https://github.com/hyunussarioglu/stdgrad#install-from-source), run:

```console
python -m examples.backward_step
```

It requires StdGrad but no third-party runtime dependencies. The output is:

```text
prediction: 7
error: 2
loss: 4
weight_gradient: 8
bias_gradient: 4
weight_after_step: 2.2
bias_after_step: 0.6
```

The complete [example source](https://github.com/hyunussarioglu/stdgrad/blob/main/examples/backward_step.py)
is short enough to follow alongside the output. The initial values are fixed,
so no random seed is needed.

## Forward: build the computation

The input `x = 2` and target `y = 5` are constants. The trainable scalar
weight `w = 3` and bias `b = 1` have `requires_grad=True`.

| Operation | Calculation | Value |
| --- | --- | --- |
| Product | `x * w` = `2 * 3` | 6 |
| Prediction | `x * w + b` = `6 + 1` | 7 |
| Error | `prediction - y` = `7 - 5` | 2 |
| Loss | `error ** 2` = `2 ** 2` | 4 |

As these operations execute, StdGrad records the input tensors and a local
backward rule for results that require gradients. It records a computation
graph, not a numerical derivative of the whole model in advance.

## Backward: apply the chain rule

`loss.backward()` seeds the single-element loss with `dL/dL = 1`, then
visits recorded operations in reverse dependency order. Each local rule
multiplies the gradient arriving from its output by its own derivative:

| Step | Local rule | Gradient |
| --- | --- | --- |
| Loss to error | `dL/derror = 2 * error` | 4 |
| Error to prediction | `derror/dprediction = 1` | 4 |
| Prediction to bias | `dprediction/db = 1` | 4 |
| Prediction to product | `dprediction/dproduct = 1` | 4 |
| Product to weight | `dproduct/dw = x = 2` | 8 |

For example, `dL/dw = 4 * 1 * 1 * 2 = 8`. After backward,
`weight.grad.item()` is `8` and `bias.grad.item()` is `4`. Neither the
input nor the target requests a gradient. The values of `w` and `b` have
not changed yet.

If several paths lead to a tensor, their contributions are added. See the
[shared-bias graph example](https://github.com/hyunussarioglu/stdgrad/blob/main/examples/autograd_graph.py)
for a case where this happens.

### Read the implementation

In [`stdgrad/engine.py`](https://github.com/hyunussarioglu/stdgrad/blob/main/stdgrad/engine.py):

1. Find `Tensor._record` to see how an operation attaches its inputs and
   backward rule to a result.
2. Find `Tensor.pow`, `Tensor.sub`, `Tensor.add`, and `Tensor.mul` to see
   the local rules for this example. Multiplication also handles broadcasting;
   here all values are scalars.
3. Find `Tensor.backward` to see the single-value seed, dependency traversal,
   and rule execution. `Tensor._accumulate_grad` adds contributions.

These are implementation details, not a promise that PyTorch constructs
its graph in exactly the same way. The mathematical gradients are what we
compare below.

## Update: SGD uses the gradients

With learning rate `0.1` and no momentum, `optimizer.step()` subtracts
`learning_rate * gradient` from each parameter:

- `w = 3 - 0.1 * 8 = 2.2`
- `b = 1 - 0.1 * 4 = 0.6`

`backward()` computes gradients; `step()` changes parameters. In a training
loop, clear parameter gradients with `optimizer.zero_grad()` before the next
backward pass: leaf gradients accumulate across backward calls. To evaluate
a new loss after the update, run a **new forward pass**; the old loss is the
one computed with the old parameters.

## Inspect the graph

From the checkout, add `--dot` to write a graph after backward but **before**
the optimizer changes the weights:

```console
python -m examples.backward_step --dot step.dot
```

The DOT text includes tensor names, values and available gradients. Writing
it needs no extra package. To render it as an SVG, install the separate
[Graphviz](https://graphviz.org/download/) command-line tool, then run:

```console
dot -Tsvg step.dot -o step.svg
```

Open `step.svg` in a browser. For larger graphs and more display options,
see [`to_dot`](tensors.md#to_dot).

## Compare with PyTorch

PyTorch is **optional** and is needed only for this comparison. Run the
following after installing PyTorch separately in your environment:

```python
import torch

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
print(prediction.item(), error.item(), loss.item())  # 7.0 2.0 4.0
print(weight.grad.item(), bias.grad.item())          # 8.0 4.0
optimizer.step()
print(weight.item(), bias.item())                    # approximately 2.2 0.6
```

The numbers agree up to floating-point rounding; the repository's optional
PyTorch test checks the same values with float64 and a tolerance. PyTorch
does not normally retain `.grad` on non-leaf intermediates unless asked;
this comparison reads gradients only from the two leaf parameters.

## Try it yourself

Change `x` from `2` to `3` in both examples. Before running them, calculate
how that changes the prediction, loss and gradients. Then compare both
outputs. Restore `x = 2` when finished so the included test continues to
check the documented example.
