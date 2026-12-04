"""CPU optimizer adapters for the frozen stabilizer experiment."""

from __future__ import annotations

import math
from collections import ChainMap
from time import perf_counter

import torch


NS_STEPS = 5
NS_COEFFICIENTS = (3.4445, -4.775, 2.0315)
NS_EPS = 1e-7
MOMENTUM = 0.95
WEIGHT_DECAY = 0.0


def newton_schulz_fp32(matrix):
    """Torch Muon's quintic recurrence with FP32 BLAS and FP32 normalization."""
    if matrix.ndim != 2 or matrix.dtype != torch.float32:
        raise ValueError("Newton–Schulz requires a two-dimensional FP32 matrix")
    a, b, c = NS_COEFFICIENTS
    transpose = matrix.shape[0] > matrix.shape[1]
    update = matrix.T if transpose else matrix
    update = update / torch.linalg.vector_norm(update).clamp_min(NS_EPS)
    for _ in range(NS_STEPS):
        gram = update @ update.T
        polynomial = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        update = torch.addmm(update, polynomial, update, beta=a)
    return update.T if transpose else update


class AdafactorEngine:
    def __init__(self, groups):
        self.optimizer = torch.optim.Adafactor(
            [{"params": parameters} for parameters in groups], weight_decay=WEIGHT_DECAY, foreach=False,
        )
        self.param_groups = self.optimizer.param_groups
        self.state = self.optimizer.state
        self.steps = 0
        self.before_step = None

    def prepare(self, lr):
        # Native rho is min(lr, step**-0.5). Scaling the capped rate scales
        # only the applied update and leaves the factor estimates untouched.
        capped_lr = min(lr, (self.steps + 1)**-0.5)
        for group in self.param_groups:
            group["lr"] = capped_lr

    def step(self):
        if self.before_step is not None:
            self.before_step()
        self.optimizer.step()
        self.steps += 1


class MuonAdamWEngine:
    def __init__(self, groups, matrix_parameters):
        matrix_ids = {id(parameter) for parameter in matrix_parameters}
        self.matrix_parameters = tuple(matrix_parameters)
        self.momentum = tuple(torch.zeros_like(parameter) for parameter in matrix_parameters)
        self.param_groups = [{"params": list(group), "lr": 0.0} for group in groups]
        self.lr_factors = tuple(0.2 * math.sqrt(max(parameter.shape)) for parameter in matrix_parameters)
        self.layer_ids = {id(parameter): index for index, group in enumerate(groups) for parameter in group}
        self.adamw = torch.optim.AdamW(
            [{"params": [parameter for parameter in group if id(parameter) not in matrix_ids]}
             for group in groups],
            weight_decay=WEIGHT_DECAY, foreach=False, fused=False,
        )
        self.state = ChainMap({parameter: {"momentum_buffer": buffer}
                               for parameter, buffer in zip(self.matrix_parameters, self.momentum, strict=True)},
                              self.adamw.state)
        self.before_step = None

    def prepare(self, lr):
        for group in self.param_groups:
            group["lr"] = lr

    @torch.no_grad()
    def step(self, lr=None, scales=None, *, fsd_position=None):
        if fsd_position not in (None, "pre", "post"):
            raise ValueError("FSD position must be pre or post")
        if self.before_step is not None:
            self.before_step()
        if lr is not None:
            self.prepare(lr)
        base_lrs = tuple(group["lr"] for group in self.param_groups)
        if scales is None:
            scales = (1.0,) * len(self.param_groups)
        adam_scales = scales if fsd_position is None else (1.0,) * len(scales)
        for group, base_lr, scale in zip(self.adamw.param_groups, base_lrs, adam_scales, strict=True):
            group["lr"] = base_lr * scale
        self.adamw.step()

        gradients = tuple(parameter.grad for parameter in self.matrix_parameters)
        matrix_scales = tuple(scales[self.layer_ids[id(parameter)]] for parameter in self.matrix_parameters)
        if fsd_position == "pre":
            gradients = torch._foreach_mul(gradients, matrix_scales)

        torch._foreach_lerp_(self.momentum, gradients, 1.0 - MOMENTUM)
        nesterov_updates = torch._foreach_lerp(gradients, self.momentum, MOMENTUM)
        for parameter, direction, lr_factor, scale in zip(
            self.matrix_parameters, nesterov_updates, self.lr_factors, matrix_scales, strict=True,
        ):
            update = newton_schulz_fp32(direction)
            if fsd_position == "pre":
                scale = 1.0
            parameter.add_(update, alpha=-base_lrs[self.layer_ids[id(parameter)]] * lr_factor * scale)


@torch.no_grad()
def check_muon_engine():
    """Compare five iterations to a direct polynomial, and hybrid steps to Torch."""
    generator = torch.Generator().manual_seed(31313)
    recurrence_errors, native_errors, momentum_errors, adamw_errors = [], [], [], []
    sample = torch.randn((12, 19), generator=generator)
    for raw in (sample, sample.T, torch.zeros_like(sample)):
        matrix = raw if raw.shape[0] <= raw.shape[1] else raw.T
        reference = matrix.double() / matrix.double().norm().clamp_min(NS_EPS)
        a, b, c = NS_COEFFICIENTS
        for _ in range(NS_STEPS):
            gram = reference @ reference.T
            reference = a * reference + b * (gram @ reference) + c * (gram @ gram @ reference)
        if raw.shape[0] > raw.shape[1]:
            reference = reference.T
        recurrence_errors.append((newton_schulz_fp32(raw) - reference).abs().max().item())

    matrix = torch.nn.Parameter(torch.randn((32, 64), generator=generator))
    vector = torch.nn.Parameter(torch.randn((32,), generator=generator))
    reference_matrix = torch.nn.Parameter(matrix.detach().clone())
    reference_vector = torch.nn.Parameter(vector.detach().clone())
    optimizer = MuonAdamWEngine(((matrix, vector),), (matrix,))
    lr = 0.025
    muon = torch.optim.Muon([reference_matrix], lr=lr, weight_decay=WEIGHT_DECAY,
                           ns_steps=NS_STEPS, adjust_lr_fn="match_rms_adamw")
    adamw = torch.optim.AdamW([reference_vector], lr=lr, weight_decay=WEIGHT_DECAY, foreach=False, fused=False)
    for _ in range(3):
        matrix.grad = torch.randn(matrix.shape, generator=generator)
        vector.grad = torch.randn(vector.shape, generator=generator)
        reference_matrix.grad = matrix.grad.clone()
        reference_vector.grad = vector.grad.clone()
        fp32_before, native_before = matrix.clone(), reference_matrix.clone()
        optimizer.step(lr, (1.0,))
        muon.step()
        adamw.step()
        native_delta = reference_matrix - native_before
        native_errors.append(((matrix - fp32_before - native_delta).norm() / native_delta.norm()).item())
        momentum_errors.append((optimizer.momentum[0] - muon.state[reference_matrix]["momentum_buffer"])
                               .abs().max().item())
        adamw_errors.append((vector - reference_vector).abs().max().item())

    pre_matrix = torch.nn.Parameter(torch.zeros_like(matrix))
    post_matrix = torch.nn.Parameter(torch.zeros_like(matrix))
    pre = MuonAdamWEngine(((pre_matrix,),), (pre_matrix,))
    post = MuonAdamWEngine(((post_matrix,),), (post_matrix,))
    first_grad = torch.randn(matrix.shape, generator=generator)
    second_grad = torch.randn(matrix.shape, generator=generator)
    second_scale = 0.2
    for parameter in (pre_matrix, post_matrix):
        parameter.grad = first_grad.clone()
    pre.step(lr, (1.0,), fsd_position="pre")
    post.step(lr, (1.0,), fsd_position="post")
    post_before = post_matrix.clone()
    for parameter in (pre_matrix, post_matrix):
        parameter.grad = second_grad.clone()
    expected_post_momentum = post.momentum[0].lerp(second_grad, 1.0 - MOMENTUM)
    expected_pre_momentum = pre.momentum[0].lerp(second_grad * second_scale, 1.0 - MOMENTUM)
    expected_post = post_before.add(newton_schulz_fp32(second_grad.lerp(expected_post_momentum, MOMENTUM)),
                                    alpha=-lr * post.lr_factors[0] * second_scale)
    pre.step(lr, (second_scale,), fsd_position="pre")
    post.step(lr, (second_scale,), fsd_position="post")
    fsd_passed = (torch.equal(pre.momentum[0], expected_pre_momentum)
                  and torch.equal(post.momentum[0], expected_post_momentum)
                  and torch.equal(post_matrix, expected_post) and not torch.equal(pre_matrix, post_matrix))
    return {
        "passed": (max(recurrence_errors) < 1e-4 and max(native_errors) < 0.10
                   and max(momentum_errors) == max(adamw_errors) == 0.0 and fsd_passed),
        "ns_steps": NS_STEPS, "ns_coefficients": NS_COEFFICIENTS, "ns_eps": NS_EPS,
        "momentum": MOMENTUM, "nesterov": True, "weight_decay": WEIGHT_DECAY,
        "ns_precision": "FP32 CPU BLAS", "native_reference_precision": "BF16 CPU",
        "max_recurrence_abs_error_vs_fp64": max(recurrence_errors),
        "max_parameter_delta_relative_error_vs_native_bf16": max(native_errors),
        "max_momentum_abs_error_vs_native": max(momentum_errors),
        "max_adamw_abs_error_vs_native": max(adamw_errors), "actual_fsd_positions_passed": fsd_passed,
    }


def measure_muon_threads():
    """Measure candidate thread counts using a fixed 4×128 model matrix workload."""
    generator = torch.Generator().manual_seed(31314)
    matrices = tuple(torch.randn(shape, generator=generator) for _ in range(4)
                     for shape in ((384, 128), (128, 128), (256, 128), (256, 128), (128, 256)))
    timings = {}
    for threads in (1, 2, 4):
        torch.set_num_threads(threads)
        for matrix in matrices:
            newton_schulz_fp32(matrix)
        started = perf_counter()
        for _ in range(5):
            for matrix in matrices:
                newton_schulz_fp32(matrix)
        timings[str(threads)] = (perf_counter() - started) * 200.0
    return timings
