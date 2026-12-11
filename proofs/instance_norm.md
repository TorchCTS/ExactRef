# instance_norm: proof

`exactref.instance_norm(x, running_mean, running_var, weight, bias,
use_input_stats, momentum, eps)` normalizes each sample's channel over its
own positions (dimensions 2 and on). This file proves that its reference
outputs are the exact values rounded once, and that `tolerance()` bounds
every implementation of its model and of batch_norm's methods.

PyTorch computes instance_norm as batch_norm on the input viewed as (1, N C,
...), with the weight, the bias, and the running statistics repeated N times
(`Normalization.cpp`, `instance_norm`); its running statistics are then the
mean over the samples of the view's updated ones.

## The reference outputs

- **output**: batch_norm's on the view (`batch_norm.md`): each (sample,
  channel) row's own mean and variance with `use_input_stats`, the running
  statistics without. The view's row is exactly the sample's channel, so
  the value is instance normalization's, rounded once.
- **running_mean** and **running_var** (with `use_input_stats` and running
  statistics given): the mean over the N samples of `(1 - momentum) r_c +
  momentum s_nc`, s_nc the row's mean or unbiased variance:

      ((1 - momentum) r_c n N + momentum sum_n S1_nc) / (n N),
      ((1 - momentum) r_c n (n - 1) N + momentum sum_n T_nc) / (n (n - 1) N),

  fractions of exact dyadics rounded once (`norm_running_reference` with
  `group` = N over the channel's rows taken together). A channel with a value
  that is not finite among its rows' elements or its statistic is NaN.

## The model

batch_norm's model on the view, so every bound of `batch_norm.md` holds as
stated there, with n the positions of one sample's channel; the running
statistics are `mean`'s model over the samples of batch_norm's running
updates on the view (each an operation of this library, so the chain's
bounds hold). The methods are batch_norm's, including `cuda_tree` and `cudnn`
(`batch_norm.md`), on the view: PyTorch hands batch_norm a contiguous view
with N = 1, which reaches `kernel_NCHW` or `singleread` under cuDNN and the
statistics kernel's N = 1 tree under PyTorch's own. `cudnn` takes `use_input_stats` only,
as `batch_norm.md` says: cuDNN's evaluation kernel is not mapped. Neither
method takes `use_input_stats` for an input of 2**31 - 1 elements or more,
where PyTorch runs its general kernels (`batch_norm.md`).

## The backward

- **grad_x** is batch_norm's on the view (reference and model).
- **grad_weight**: with `use_input_stats`, the sum over the samples of
  each row's square root, `group_norm.md`'s with one channel to a group (the
  weight-gradient kernel with a column of the channel's positions); without,
  the channel's single root over all its N rows, batch_norm's per-row form
  on the channel's elements taken together. The model is the sum over the
  samples of the view's weight gradients (`sum`'s model).
- **grad_bias**: the exact sum of g over the samples and positions; the model
  is the sum over the samples of the view's bias gradients.
