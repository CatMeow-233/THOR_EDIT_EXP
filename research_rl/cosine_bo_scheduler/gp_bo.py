"""Pure-PyTorch exact Matérn-5/2 ARD Gaussian Process Trust-Region Bayesian Optimizer."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from time import perf_counter
from typing import Literal

import torch

_SQRT5 = math.sqrt(5.0)
_SQRT2 = math.sqrt(2.0)
_INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)


@dataclass(frozen=True)
class HyperparamPoint:
    """Physical hyperparameter configuration controlled online by the GP-BO engine."""

    lr_mult: float = 1.0
    clip_norm: float = 1.0
    wd_scale: float = 1.0

    def as_dict(self) -> dict[str, float]:
        return {
            "lr_mult": float(self.lr_mult),
            "clip_norm": float(self.clip_norm),
            "wd_scale": float(self.wd_scale),
        }


@dataclass(frozen=True)
class HyperparamBounds:
    """Box bounds for the 3D online hyperparameter search space."""

    lr_mult_min: float = 0.15
    lr_mult_max: float = 3.50
    clip_norm_min: float = 0.20
    clip_norm_max: float = 5.00
    wd_scale_min: float = 0.00
    wd_scale_max: float = 3.00

    def __post_init__(self) -> None:
        if not (0.0 < self.lr_mult_min < self.lr_mult_max):
            raise ValueError("lr_mult bounds must satisfy 0 < min < max")
        if not (0.0 < self.clip_norm_min < self.clip_norm_max):
            raise ValueError("clip_norm bounds must satisfy 0 < min < max")
        if not (0.0 <= self.wd_scale_min < self.wd_scale_max):
            raise ValueError("wd_scale bounds must satisfy 0 <= min < max")

    def to_unit(self, point: HyperparamPoint) -> list[float]:
        """Map physical hyperparameters -> [0, 1]^3 via [log(lr_mult), log(clip_norm), log1p(wd_scale)]."""
        l_lr = math.log(min(max(point.lr_mult, self.lr_mult_min), self.lr_mult_max))
        l_lr_lo, l_lr_hi = math.log(self.lr_mult_min), math.log(self.lr_mult_max)
        u0 = (l_lr - l_lr_lo) / (l_lr_hi - l_lr_lo)

        l_cl = math.log(min(max(point.clip_norm, self.clip_norm_min), self.clip_norm_max))
        l_cl_lo, l_cl_hi = math.log(self.clip_norm_min), math.log(self.clip_norm_max)
        u1 = (l_cl - l_cl_lo) / (l_cl_hi - l_cl_lo)

        l_wd = math.log1p(min(max(point.wd_scale, self.wd_scale_min), self.wd_scale_max))
        l_wd_lo, l_wd_hi = math.log1p(self.wd_scale_min), math.log1p(self.wd_scale_max)
        u2 = (l_wd - l_wd_lo) / (l_wd_hi - l_wd_lo)

        return [
            min(max(u0, 0.0), 1.0),
            min(max(u1, 0.0), 1.0),
            min(max(u2, 0.0), 1.0),
        ]

    def from_unit(self, u: list[float] | tuple[float, float, float] | torch.Tensor) -> HyperparamPoint:
        """Inverse map [0, 1]^3 -> physical HyperparamPoint."""
        vals = u.detach().cpu().tolist() if isinstance(u, torch.Tensor) else list(u)
        u0 = min(max(float(vals[0]), 0.0), 1.0)
        u1 = min(max(float(vals[1]), 0.0), 1.0)
        u2 = min(max(float(vals[2]), 0.0), 1.0)

        l_lr_lo, l_lr_hi = math.log(self.lr_mult_min), math.log(self.lr_mult_max)
        lr_mult = math.exp(l_lr_lo + u0 * (l_lr_hi - l_lr_lo))

        l_cl_lo, l_cl_hi = math.log(self.clip_norm_min), math.log(self.clip_norm_max)
        clip_norm = math.exp(l_cl_lo + u1 * (l_cl_hi - l_cl_lo))

        l_wd_lo, l_wd_hi = math.log1p(self.wd_scale_min), math.log1p(self.wd_scale_max)
        wd_scale = max(0.0, math.expm1(l_wd_lo + u2 * (l_wd_hi - l_wd_lo)))

        return HyperparamPoint(
            lr_mult=min(max(lr_mult, self.lr_mult_min), self.lr_mult_max),
            clip_norm=min(max(clip_norm, self.clip_norm_min), self.clip_norm_max),
            wd_scale=min(max(wd_scale, self.wd_scale_min), self.wd_scale_max),
        )


@dataclass(frozen=True)
class BOSuggestion:
    """Result of one GP posterior fit + trust-region acquisition maximization."""

    point: HyperparamPoint
    unit_x: tuple[float, float, float]
    ei_max: float
    ei_pos_max: float
    ucb_max: float
    pred_mean: float
    pred_std: float
    tr_radius: float
    bo_overhead_ms: float
    acquisition: str
    num_observations: int


def matern52_ard_kernel(
    x1: torch.Tensor,
    x2: torch.Tensor,
    lengthscales: torch.Tensor,
    signal_var: float,
) -> torch.Tensor:
    """Exact Matérn-5/2 ARD covariance matrix K(x1, x2) in float64 on CPU."""
    inv_ell = 1.0 / lengthscales.clamp_min(1e-6)
    diff = (x1.unsqueeze(1) - x2.unsqueeze(0)) * inv_ell.view(1, 1, -1)
    r2 = (diff * diff).sum(dim=-1).clamp_min(0.0)
    r = torch.where(r2 > 0.0, torch.sqrt(r2), torch.zeros_like(r2))
    s5r = _SQRT5 * r
    return signal_var * (1.0 + s5r + (5.0 / 3.0) * r2) * torch.exp(-s5r)


def normal_pdf(z: torch.Tensor) -> torch.Tensor:
    return _INV_SQRT2PI * torch.exp(-0.5 * z * z)


def normal_cdf(z: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(z / _SQRT2))


def expected_improvement(
    mean: torch.Tensor,
    std: torch.Tensor,
    best_y: float,
    xi: float = 0.0,
) -> torch.Tensor:
    """Exact analytical Expected Improvement EI(x) = E[max(0, f(x) - best_y - xi)]."""
    safe_std = std.clamp_min(1e-12)
    improvement = mean - best_y - xi
    z = improvement / safe_std
    ei = improvement * normal_cdf(z) + safe_std * normal_pdf(z)
    zero_std_ei = improvement.clamp_min(0.0)
    return torch.where(std > 1e-12, ei, zero_std_ei).clamp_min(0.0)


def compute_window_utility(
    prev_val_loss: float,
    curr_val_loss: float,
    window_wall_sec: float,
    *,
    max_grad_norm: float | None = None,
    clip_norm: float = 1.0,
    spike_penalty_weight: float = 1.0,
    grad_explosion_threshold: float = 50.0,
    grad_penalty_weight: float = 0.05,
    nonfinite_penalty: float = -2.5,
    utility_clip: float = 2.5,
) -> tuple[float, float, bool]:
    """Compute online wall-clock validation utility with stability penalty.

    Returns (utility, stability_penalty, is_unstable).
    """
    del clip_norm  # Clipping is a control input; penalize only true gradient explosions.
    if not (math.isfinite(prev_val_loss) and math.isfinite(curr_val_loss)):
        return float(nonfinite_penalty), float(abs(nonfinite_penalty)), True
    if max_grad_norm is not None and not math.isfinite(max_grad_norm):
        return float(nonfinite_penalty), float(abs(nonfinite_penalty)), True

    wall = max(float(window_wall_sec), 1e-3)
    raw_rate = (prev_val_loss - curr_val_loss) / wall

    penalty = 0.0
    is_unstable = False
    if curr_val_loss > prev_val_loss:
        delta = curr_val_loss - prev_val_loss
        if delta > 0.05:
            penalty += spike_penalty_weight * delta / wall
        if delta > 0.20 or curr_val_loss > prev_val_loss * 1.12:
            is_unstable = True

    if max_grad_norm is not None and max_grad_norm > grad_explosion_threshold:
        penalty += grad_penalty_weight * math.log1p(max_grad_norm - grad_explosion_threshold)
        if max_grad_norm > grad_explosion_threshold * 5.0:
            is_unstable = True

    utility = max(-utility_clip, min(utility_clip, raw_rate - penalty))
    return float(utility), float(penalty), is_unstable


@dataclass
class GPBOConfig:
    """Configuration for OnlineTrustRegionGPBO."""

    bounds: HyperparamBounds = field(default_factory=HyperparamBounds)
    lengthscales: tuple[float, float, float] = (0.30, 0.45, 0.45)
    signal_var: float = 0.5
    noise_var: float = 1e-3
    recency_noise_growth: float = 0.10
    acquisition: Literal["ei", "ucb"] = "ei"
    xi: float = 0.005
    ucb_beta: float = 1.5
    tr_init: float = 0.25
    tr_min: float = 0.08
    tr_max: float = 0.65
    tr_expand: float = 1.35
    tr_shrink: float = 0.60
    success_tolerance: int = 2
    failure_tolerance: int = 2
    n_candidates: int = 128
    max_observations: int = 48
    empirical_bayes_mll: bool = True
    seed: int = 0


class OnlineTrustRegionGPBO:
    """Exact Matérn-5/2 ARD GP with dynamic TuRBO trust region on CPU float64 (< 2 ms/call)."""

    def __init__(self, config: GPBOConfig | None = None) -> None:
        self.config = config or GPBOConfig()
        self.bounds = self.config.bounds
        self._x_obs: list[list[float]] = []
        self._y_obs: list[float] = []
        self._unstable_flags: list[bool] = []
        self._tr_radius: float = float(self.config.tr_init)
        self._success_streak: int = 0
        self._failure_streak: int = 0
        self._best_utility: float = -math.inf
        self._best_unit_x: list[float] = self.bounds.to_unit(HyperparamPoint())
        self._suggest_counter: int = 0

        # Fitted GP hyperparameters (updated via lightweight MLL grid when enabled).
        self._lengthscales = torch.tensor(self.config.lengthscales, dtype=torch.float64)
        self._signal_var = float(self.config.signal_var)
        self._noise_var = float(self.config.noise_var)

        # Cached Cholesky factorization state.
        self._chol_L: torch.Tensor | None = None
        self._alpha: torch.Tensor | None = None
        self._x_tensor: torch.Tensor | None = None
        self._y_mean: float = 0.0

    @property
    def num_observations(self) -> int:
        return len(self._x_obs)

    @property
    def tr_radius(self) -> float:
        return self._tr_radius

    @property
    def best_utility(self) -> float:
        return self._best_utility

    @property
    def best_point(self) -> HyperparamPoint:
        return self.bounds.from_unit(self._best_unit_x)

    def _safe_cholesky(self, k_mat: torch.Tensor) -> torch.Tensor:
        n = k_mat.shape[0]
        eye = torch.eye(n, dtype=torch.float64)
        for jitter in (0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
            cand = k_mat if jitter == 0.0 else k_mat + jitter * eye
            L, info = torch.linalg.cholesky_ex(cand)
            if int(info.item()) == 0 and torch.isfinite(L).all():
                return L
        # Ultra-safe PSD projection fallback via symmetric eigendecomposition.
        evals, evecs = torch.linalg.eigh(0.5 * (k_mat + k_mat.T))
        evals = evals.clamp_min(1e-4)
        rebuilt = (evecs * evals.unsqueeze(0)) @ evecs.T
        L, _ = torch.linalg.cholesky_ex(rebuilt + 1e-4 * eye)
        return L

    def _noise_diag(self, n: int, base_noise: float) -> torch.Tensor:
        if n <= 1 or self.config.recency_noise_growth <= 0.0:
            return torch.full((n,), max(base_noise, 1e-6), dtype=torch.float64)
        ages = torch.arange(n - 1, -1, -1, dtype=torch.float64)
        return max(base_noise, 1e-6) * (1.0 + self.config.recency_noise_growth * ages)

    def _log_marginal_likelihood(
        self,
        X: torch.Tensor,
        y_centered: torch.Tensor,
        lengthscales: torch.Tensor,
        signal_var: float,
        noise_var: float,
    ) -> tuple[float, torch.Tensor, torch.Tensor]:
        n = X.shape[0]
        K = matern52_ard_kernel(X, X, lengthscales, signal_var)
        K = K + torch.diag(self._noise_diag(n, noise_var))
        L = self._safe_cholesky(K)
        alpha = torch.cholesky_solve(y_centered.unsqueeze(1), L).squeeze(1)
        data_fit = -0.5 * float(torch.dot(y_centered, alpha).item())
        complexity = -float(torch.log(torch.diagonal(L).clamp_min(1e-12)).sum().item())
        const = -0.5 * n * math.log(2.0 * math.pi)
        return data_fit + complexity + const, L, alpha

    def _fit_gp(self) -> None:
        if not self._x_obs:
            self._chol_L = None
            self._alpha = None
            self._x_tensor = None
            return

        X = torch.tensor(self._x_obs, dtype=torch.float64)
        y = torch.tensor(self._y_obs, dtype=torch.float64)
        y_mean = float(y.mean().item())
        y_centered = y - y_mean
        # Cap empirical signal variance so a single catastrophic outlier does not blow up EI uncertainty.
        y_var = min(float(y_centered.var(unbiased=False).item()) if y.numel() > 1 else 0.25, 1.0)
        base_ell = torch.tensor(self.config.lengthscales, dtype=torch.float64)

        if self.config.empirical_bayes_mll and X.shape[0] >= 4:
            best_lml = -math.inf
            best_state: tuple[torch.Tensor, float, float, torch.Tensor, torch.Tensor] | None = None
            sig_base = max(y_var, 1e-3)
            for ell_scale in (0.65, 1.0, 1.6):
                ell = (base_ell * ell_scale).clamp(0.08, 2.0)
                for sig_mult in (0.5, 1.0, 1.5):
                    sig_var = min(max(sig_base * sig_mult, 1e-4), 1.0)
                    n_var = max(self.config.noise_var, 0.02 * sig_var)
                    lml, L, alpha = self._log_marginal_likelihood(X, y_centered, ell, sig_var, n_var)
                    if math.isfinite(lml) and lml > best_lml:
                        best_lml = lml
                        best_state = (ell, sig_var, n_var, L, alpha)
            if best_state is not None:
                self._lengthscales, self._signal_var, self._noise_var, self._chol_L, self._alpha = best_state
                self._x_tensor = X
                self._y_mean = y_mean
                return

        sig_var = min(max(y_var, float(self.config.signal_var) * 0.25, 1e-3), 1.0)
        n_var = max(float(self.config.noise_var), 1e-6)
        _, L, alpha = self._log_marginal_likelihood(X, y_centered, base_ell, sig_var, n_var)
        self._lengthscales = base_ell
        self._signal_var = sig_var
        self._noise_var = n_var
        self._chol_L = L
        self._alpha = alpha
        self._x_tensor = X
        self._y_mean = y_mean

    def observe(
        self,
        point: HyperparamPoint,
        utility: float,
        *,
        is_unstable: bool = False,
    ) -> float:
        """Record one (hyperparam, utility) observation and update trust region radius.

        Non-finite utilities are safely sanitized to a strong finite penalty.
        """
        if not math.isfinite(utility):
            sanitized = -2.5
            is_unstable = True
        else:
            sanitized = max(-2.5, min(2.5, float(utility)))

        u = self.bounds.to_unit(point)
        self._x_obs.append(u)
        self._y_obs.append(sanitized)
        self._unstable_flags.append(bool(is_unstable))

        if len(self._x_obs) > self.config.max_observations:
            # Keep the global best point plus the most recent observations.
            best_idx = max(range(len(self._y_obs)), key=lambda i: self._y_obs[i])
            keep_recent = self.config.max_observations - 1
            start = len(self._x_obs) - keep_recent
            indices = sorted({best_idx, *range(start, len(self._x_obs))})
            self._x_obs = [self._x_obs[i] for i in indices]
            self._y_obs = [self._y_obs[i] for i in indices]
            self._unstable_flags = [self._unstable_flags[i] for i in indices]

        if is_unstable:
            self._failure_streak += 1
            self._success_streak = 0
            self._tr_radius = max(self.config.tr_min, self._tr_radius * self.config.tr_shrink)
        elif sanitized > self._best_utility + 1e-6:
            self._best_utility = sanitized
            self._best_unit_x = list(u)
            self._success_streak += 1
            self._failure_streak = 0
            if self._success_streak >= self.config.success_tolerance:
                self._tr_radius = min(self.config.tr_max, self._tr_radius * self.config.tr_expand)
                self._success_streak = 0
        else:
            self._failure_streak += 1
            self._success_streak = 0
            if self._failure_streak >= self.config.failure_tolerance:
                self._tr_radius = max(self.config.tr_min, self._tr_radius * self.config.tr_shrink)
                self._failure_streak = 0

        self._fit_gp()
        return sanitized

    def predict(self, unit_points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return GP posterior (mean, std) at unit-cube points (M, 3)."""
        X_cand = unit_points.to(dtype=torch.float64, device="cpu")
        if X_cand.ndim == 1:
            X_cand = X_cand.unsqueeze(0)
        m = X_cand.shape[0]
        if self._chol_L is None or self._alpha is None or self._x_tensor is None:
            mean = torch.zeros(m, dtype=torch.float64)
            std = torch.full((m,), math.sqrt(max(self._signal_var, 1e-6)), dtype=torch.float64)
            return mean, std

        K_star = matern52_ard_kernel(X_cand, self._x_tensor, self._lengthscales, self._signal_var)
        mean = self._y_mean + K_star @ self._alpha
        v = torch.linalg.solve_triangular(self._chol_L, K_star.T, upper=False)
        var = (self._signal_var - (v * v).sum(dim=0)).clamp_min(1e-12)
        return mean, torch.sqrt(var)

    def _trust_region_center(self) -> torch.Tensor:
        if not self._y_obs:
            return torch.tensor(self._best_unit_x, dtype=torch.float64)
        # If every observation so far was unstable or strongly negative, bias center toward safer lower LR.
        if all(self._unstable_flags) or max(self._y_obs) < -0.5:
            safe = self.bounds.to_unit(HyperparamPoint(lr_mult=0.25, clip_norm=0.5, wd_scale=1.2))
            return torch.tensor(safe, dtype=torch.float64)
        return torch.tensor(self._best_unit_x, dtype=torch.float64)

    def _generate_candidates(self, center: torch.Tensor) -> torch.Tensor:
        r = self._tr_radius
        lo = (center - r).clamp(0.0, 1.0)
        hi = (center + r).clamp(0.0, 1.0)
        sobol = torch.quasirandom.SobolEngine(
            dimension=3,
            scramble=True,
            seed=self.config.seed * 1009 + self._suggest_counter + 17,
        )
        raw = sobol.draw(self.config.n_candidates).to(dtype=torch.float64)
        cands = lo.unsqueeze(0) + raw * (hi - lo).unsqueeze(0)

        # Add center + 6 axial perturbations + conservative safety anchor inside the trust region.
        extras = [center.unsqueeze(0)]
        step = 0.35 * r
        for d in range(3):
            for sgn in (-1.0, 1.0):
                pt = center.clone()
                pt[d] = (pt[d] + sgn * step).clamp(0.0, 1.0)
                extras.append(pt.unsqueeze(0))
        safe_anchor = torch.tensor(
            self.bounds.to_unit(HyperparamPoint(lr_mult=0.25, clip_norm=0.6, wd_scale=1.2)),
            dtype=torch.float64,
        )
        safe_in_tr = torch.minimum(torch.maximum(safe_anchor, lo), hi)
        extras.append(safe_in_tr.unsqueeze(0))
        return torch.cat([cands, *extras], dim=0)

    def suggest(self, *, acquisition: Literal["ei", "ucb"] | None = None) -> BOSuggestion:
        """Maximize EI or UCB inside the dynamic trust region and return next hyperparameters + EI metrics."""
        started = perf_counter()
        acq = acquisition or self.config.acquisition
        if acq not in ("ei", "ucb"):
            raise ValueError(f"Unsupported acquisition function: {acq}")

        center = self._trust_region_center()
        candidates = self._generate_candidates(center)
        mean, std = self.predict(candidates)

        y_best = max(self._y_obs) if self._y_obs else 0.0
        ei_inc = expected_improvement(mean, std, best_y=y_best, xi=self.config.xi)
        ei_pos = expected_improvement(mean, std, best_y=0.0, xi=0.0)
        ucb = mean + self.config.ucb_beta * std

        scores = ei_inc if acq == "ei" else ucb
        # If incumbent EI is nearly flat everywhere (e.g., all recent utilities lower than an early spike),
        # fall back to ranking by positive-gain EI + small UCB tie-breaker so we still choose the best point.
        if acq == "ei" and float(ei_inc.max().item()) < 1e-7:
            scores = ei_pos + 1e-4 * ucb

        best_idx = int(torch.argmax(scores).item())
        chosen_u = candidates[best_idx]
        chosen_point = self.bounds.from_unit(chosen_u)
        self._suggest_counter += 1
        elapsed_ms = (perf_counter() - started) * 1000.0

        return BOSuggestion(
            point=chosen_point,
            unit_x=(float(chosen_u[0].item()), float(chosen_u[1].item()), float(chosen_u[2].item())),
            ei_max=float(ei_inc.max().item()),
            ei_pos_max=float(ei_pos.max().item()),
            ucb_max=float(ucb.max().item()),
            pred_mean=float(mean[best_idx].item()),
            pred_std=float(std[best_idx].item()),
            tr_radius=float(self._tr_radius),
            bo_overhead_ms=elapsed_ms,
            acquisition=acq,
            num_observations=self.num_observations,
        )

    def state_dict(self) -> dict[str, object]:
        return {
            "seed": self.config.seed,
            "x_obs": [list(row) for row in self._x_obs],
            "y_obs": list(self._y_obs),
            "unstable_flags": list(self._unstable_flags),
            "tr_radius": self._tr_radius,
            "success_streak": self._success_streak,
            "failure_streak": self._failure_streak,
            "best_utility": self._best_utility if math.isfinite(self._best_utility) else None,
            "best_unit_x": list(self._best_unit_x),
            "suggest_counter": self._suggest_counter,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        if "seed" in state:
            self.config.seed = int(state["seed"])  # type: ignore[arg-type]
        self._x_obs = [list(map(float, row)) for row in state["x_obs"]]  # type: ignore[index]
        self._y_obs = [float(v) for v in state["y_obs"]]  # type: ignore[index]
        self._unstable_flags = [bool(v) for v in state["unstable_flags"]]  # type: ignore[index]
        self._tr_radius = float(state["tr_radius"])  # type: ignore[arg-type]
        self._success_streak = int(state["success_streak"])  # type: ignore[arg-type]
        self._failure_streak = int(state["failure_streak"])  # type: ignore[arg-type]
        raw_best = state["best_utility"]
        self._best_utility = -math.inf if raw_best is None else float(raw_best)  # type: ignore[arg-type]
        self._best_unit_x = [float(v) for v in state["best_unit_x"]]  # type: ignore[index]
        self._suggest_counter = int(state["suggest_counter"])  # type: ignore[arg-type]
        self._fit_gp()
