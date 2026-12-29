# -*- coding: utf-8 -*-
"""
model_search.py
===============

"Backtracking" model search (model selection) with an information
criterion (BIC / AIC / AICc).

Algorithm
---------
The model is a weighted average of radial kernels (nodes, see
`velocity_model`): each node has a normalized position (x', y', z'),
radius R (m) and amplitudes (Vp, Vp/Vs, Vp/Rho). The position and radius
of a node never change after its creation; only the AMPLITUDES are
optimized (Levenberg-Marquardt, the only optimizer).

  1. Start from the initial model.
  2. Optimize the amplitudes of the nodes already present (LM) and
     compute the criterion C0.
  Then, for `iter_max` iterations:
  3. ADD a node at random position and radius (amplitudes equal to the
     current field at its centre).
  4. Optimize ONLY the amplitudes, of ALL the nodes (LM).
  5. If the criterion is LOWER than that of the preceding model, accept
     the new model; otherwise accept it with Metropolis probability
     exp(-Delta/(2T)) (T = `temperature`; T = 0: never); if rejected,
     restore the preceding one.
  6. REMOVE a random node, which cannot be a node of the initial model
     (vertices included) nor the node just added in step 3.
  7. Optimize ONLY the amplitudes, of ALL the nodes (LM).
  8. Same acceptance rule as step 5.
  9. Go back to step 3.

If a move is not feasible (no removable node, invalid model after the
move, `k_max` exceeded, ...) the step is skipped.

The sigma_D of each dataset remains fixed at the value of the
configuration file. The hypocentres are relocated at every optimization
cycle (they are not counted in the parameters: they are the same for all
models, so they cancel out in the criterion differences).

Criteria (n = number of valid data, k = number of model parameters):
    BIC  = k ln n - 2 ln L
    AIC  = 2k - 2 ln L
    AICc = AIC + 2k(k+1)/(n-k-1)
with ln L = `log_probability()` (fixed sigma_D: -2 ln L = chi2 + constant).

Parameters counted in k: the amplitudes of all the nodes (Vp, Vp/Vs,
Vp/Rho according to `inversion_mode`).
"""

from __future__ import annotations

import copy
import os
import time
from typing import Callable, List, Optional, Union

import numpy as np

from inversion import (Inversion,
                       VERBOSE_NONE, VERBOSE_LOW, VERBOSE_MEDIUM, VERBOSE_HIGH, VERBOSE_HIGHEST,
                       verbose_at_least)
from parallel import effective_n_jobs, pmap
from velocity_model import N_CORNERS
from version import __version__

CRITERIA = ("bic", "aic", "aicc")


class ModelSearch(Inversion):
    """Model search with backtracking and information criterion.

    Specific parameters (the others are those of `Inversion`):

    iter_max : int
        Number of iterations (each = one addition move + one removal
        move, each with its own LM optimization of the amplitudes and its
        own acceptance).
    criterion : {'bic', 'aic', 'aicc'}
    k_max : int
        Maximum number of model parameters: the additions that exceed
        it are not feasible.
    temperature : float
        T >= 0. With T = 0 (default) only a strictly lower criterion is
        accepted; with T > 0 a worsening Delta is also accepted with
        probability exp(-Delta / (2 T)) (Metropolis).
    max_iter_lm : int
        Maximum Levenberg-Marquardt iterations for each cycle.
    lm_lambda0 : float
        Initial LM damping.
    lm_ftol : float
        LM stops when the relative reduction of the chi2 is lower.
    lm_max_rel_step : float
        Maximum change of an amplitude per iteration, relative to its
        scale (|v| with a minimum per type).
    log_file : str, optional
        Text log file of the search (None = no log).
    max_iter_optimization : int
        (from `Inversion`) maximum localization -> optimization cycles.
    """

    def __init__(self, forward, parameterization: str, use_seismic: bool,
                 use_gravity: bool, *, iter_max: int = 100,
                 criterion: str = "bic", k_max: int = 200,
                 temperature: float = 0.0,
                 max_iter_lm: int = 10, lm_lambda0: float = 1.0e-2,
                 lm_ftol: float = 1.0e-4, lm_max_rel_step: float = 0.5,
                 log_file: Optional[str] = None, **kwargs):
        super().__init__(forward, parameterization, use_seismic, use_gravity, **kwargs)
        # : text log file of the search (None = no log)
        self.log_file = log_file
        if criterion.lower() not in CRITERIA:
            raise ValueError(f"criterion must be one of {CRITERIA}, not {criterion!r}")
        self.iter_max = int(iter_max)
        self.criterion = criterion.lower()
        self.k_max = int(k_max)
        self.temperature = float(temperature)
        self.max_iter_lm = int(max_iter_lm)
        self.lm_lambda0 = float(lm_lambda0)
        self.lm_ftol = float(lm_ftol)
        self.lm_max_rel_step = float(lm_max_rel_step)
        self.history: List[dict] = []
        self._fwd_current = False
        # : number (1-based) of the node added in the current iteration and
        # : still in the model (None if the addition was not feasible or was
        # : rejected): it is not a candidate for the removal that follows
        self._last_new_node: Optional[int] = None

    # ------------------------------------------------------------------
    # parameter count, criterion
    # ------------------------------------------------------------------

    def n_params(self) -> int:
        """k: number of amplitudes of the current model."""
        return len(self._build_coeff_params())

    def _k_limit(self) -> int:
        """Maximum number of parameters allowed: `k_max`, but never more than the
        number of data (with k > n the model is underdetermined)."""
        n = self.n_data()
        return min(self.k_max, n) if n > 0 else self.k_max

    def n_data(self) -> int:
        obs, calc, sigma_i, sigma_D = self._residuals()
        valid = (np.isfinite(obs) & np.isfinite(calc) & np.isfinite(sigma_i)
                 & (sigma_i > 0) & (sigma_D > 0))
        return int(valid.sum())

    def criterion_value(self, log_p: float, k: int, n: int) -> float:
        if not np.isfinite(log_p) or n <= 0:
            return float("inf")
        m2ll = -2.0 * log_p
        if self.criterion == "bic":
            return k * np.log(n) + m2ll
        aic = 2.0 * k + m2ll
        if self.criterion == "aic":
            return aic
        if n - k - 1 <= 0:
            return float("inf")
        return aic + 2.0 * k * (k + 1.0) / (n - k - 1.0)

    def evaluate(self) -> dict:
        """(log_p, reduced chi2, k, n, criterion) of the current model (the
        forward must be up to date)."""
        log_p = self.log_probability()
        k, n = self.n_params(), self.n_data()
        return dict(log_p=log_p, chi2_rid=self.reduced_chi2(), k=k, n=n,
                    crit=self.criterion_value(log_p, k, n))

    # ------------------------------------------------------------------
    # model utilities (copy/swap without recomputing the forward)
    # ------------------------------------------------------------------

    def _set_model(self, vm) -> None:
        self.forward.velocity_model = vm
        for _kind, registry in self._active_registries():
            for name in registry.names():
                registry[name].velocity_model = vm

    # ------------------------------------------------------------------
    # moves
    # ------------------------------------------------------------------

    def _node_text(self, j: int) -> str:
        """Description of node j: normalized and real position, radius and
        amplitudes."""
        x, y, z, R, vp, vpvs, vprho = (a[j - 1] for a in self.model.getNodes())
        cx, cy, cz = (a[j - 1] for a in self.model.getNodeCenters())
        return (f"node {j}: x'={x:.3f} y'={y:.3f} z'={z:.3f} (x={cx:.0f} y={cy:.0f} z={cz:.0f} m), "
                f"R={R:.0f} m, Vp={vp:.0f} m/s, Vp/Vs={vpvs:.3f}, Vp/Rho={vprho:.3f}")

    def _move_add_node(self) -> Optional[str]:
        """Adds a node with random centre (uniform in x', y', z') and
        random radius (log-uniform between 5% of the model thickness and
        30% of the largest linear dimension). The amplitudes are those of
        the current field at the centre. Returns None if the model is not
        valid or exceeds `k_max`."""
        vm = self.model
        lo = max(0.05 * (vm.zmax - vm.min_topo_z()), self.min_radius)
        hi = max(0.3 * self._max_dimension(), lo)
        for _ in range(20):
            x, y, z = (float(v) for v in self.rng.uniform(0.0, 1.0, 3))
            R = float(np.exp(self.rng.uniform(np.log(lo), np.log(hi))))
            j = vm.addNode(x, y, z, R)
            if self.n_params() > self._k_limit():
                return None
            if self.check_model_limits()[0]:
                self._last_new_node = j
                return "new " + self._node_text(j)
            vm.removeNode(j)
        return None

    def _move_remove_node(self) -> Optional[str]:
        """Removes a random node among the removable ones (see
        `Inversion._removable_nodes`) except the one just added; if the model
        without that node is not valid it tries another one. Returns None if
        there is none."""
        candidates = [j for j in self._removable_nodes() if j != self._last_new_node]
        for j in self.rng.permutation(candidates):
            j = int(j)
            text = self._node_text(j)
            backup = copy.deepcopy(self.model)
            self.model.removeNode(j)
            if self.check_model_limits()[0]:
                return "removed " + text
            self._set_model(backup)
        return None

    def _apply_move(self, phase: str) -> Optional[str]:
        """Applies an 'add' or 'remove' move to the current model.
        Returns the description, or None if it is not feasible (the
        model is then unchanged)."""
        backup = copy.deepcopy(self.model)
        desc = self._move_add_node() if phase == "add" else self._move_remove_node()
        if desc is None:
            self._set_model(backup)   # the forward was not touched
        return desc

    # ------------------------------------------------------------------
    # Levenberg-Marquardt optimization of the amplitudes
    # ------------------------------------------------------------------

    _FLOORS = {"vp": 1.0, "vpvs": 1e-3, "vprho": 1e-3}

    def _t_scale(self, p) -> float:
        """Natural scale of an amplitude: |value| with a minimum per type."""
        return max(abs(self._get_coeff_value(p)), self._FLOORS.get(p.attr, self.fd_abs_floor))

    def _t_fd_delta(self, p) -> float:
        """Finite-difference step: `fd_rel_step` of the value, but at least 1% of the
        scale (for the parameters that start from zero)."""
        return max(self.fd_rel_step * abs(self._get_coeff_value(p)), 0.01 * self._t_scale(p))

    def _wresid(self, valid: np.ndarray, sigma_tot: np.ndarray,
                d_obs: np.ndarray) -> Optional[np.ndarray]:
        _, calc, _, _ = self._residuals()
        c = calc[valid]
        if not np.all(np.isfinite(c)):
            return None
        return (c - d_obs) / sigma_tot

    def _forward_all(self, verbose=VERBOSE_NONE) -> None:
        self._recompute_forward(True, True, verbose=verbose)
        self._fwd_current = True

    def _data_setup(self):
        obs, calc, sigma_i, sigma_D, is_grav = self._residuals(with_kind=True)
        valid = (np.isfinite(obs) & np.isfinite(calc) & np.isfinite(sigma_i)
                 & (sigma_i > 0) & (sigma_D > 0))
        return valid, (sigma_D * sigma_i)[valid], obs[valid], calc[valid], is_grav[valid]

    def _jacobian(self, plist, valid, sigma_tot, calc0, grav_v, verbose) -> np.ndarray:
        """Weighted Jacobian by forward finite differences, one column per amplitude.
        Vp changes the seismic and the gravimetric data, Vp/Vs only the seismic ones,
        Vp/Rho only the gravimetric ones: the forward is recomputed accordingly."""
        hi = verbose_at_least(verbose, VERBOSE_HIGH)
        n_par = effective_n_jobs(self.n_jobs, len(plist))
        parallel_used = n_par > 1

        def one_column(jp):
            p = plist[jp]
            delta = self._t_fd_delta(p)
            self._perturb_coeff(p, delta)
            ns = p.attr in ("vp", "vpvs")
            ng = p.attr in ("vp", "vprho")
            self._recompute_forward(ns, ng)
            _, calc1, _, _ = self._residuals()
            col = (calc1[valid] - calc0) / delta
            self._perturb_coeff(p, -delta)
            if not ng:
                col[grav_v] = 0.0
            if not ns:
                col[~grav_v] = 0.0
            return np.nan_to_num(col / sigma_tot, nan=0.0, posinf=0.0, neginf=0.0)

        def report(k, n, jp):
            if hi:
                print(f"    derivative {k}/{n} completed", flush=True)

        if hi:
            par = f", {n_par} processes" if parallel_used else ""
            print(f"  LM: Jacobian, {len(plist)} derivatives over {calc0.size} data{par}")
        cols = pmap(one_column, range(len(plist)), self.n_jobs,
                    progress=report if parallel_used else None)
        self._fwd_current = False  # (serial) the forward remained on the last derivative
        return np.column_stack(cols) if cols else np.zeros((calc0.size, 0))

    def _lm(self, verbose, label: str = "") -> None:
        """Levenberg-Marquardt on the amplitudes of all the nodes (hypocentres
        and geometry fixed). Scaled variables (scale = |value| with a minimum
        per type); Marquardt damping lam*diag(J^T J); the change of an amplitude
        per iteration is limited to `lm_max_rel_step` times its scale."""
        med = verbose_at_least(verbose, VERBOSE_MEDIUM)
        tag = f" [{label}]" if label else ""
        if not self._fwd_current:
            self._forward_all(verbose)
        valid, sigma_tot, d_obs, calc0, grav_v = self._data_setup()
        if not valid.any():
            return
        r0 = (calc0 - d_obs) / sigma_tot
        f0 = float(r0 @ r0)
        lam = self.lm_lambda0
        need_J = True
        for it in range(self.max_iter_lm):
            plist = self._build_coeff_params()
            if not plist:
                return
            if need_J:
                J = self._jacobian(plist, valid, sigma_tot, calc0, grav_v, verbose)
                need_J = False
            scales = np.array([self._t_scale(p) for p in plist])
            Js = J * scales[None, :]
            A = Js.T @ Js
            g = Js.T @ r0
            dA = np.diag(A).copy()
            if dA.max() <= 0:
                break
            D = np.maximum(dA, 1e-9 * dA.max())
            accepted = False
            for _try in range(8):
                try:
                    ds = np.linalg.solve(A + lam * np.diag(D), -g)
                except np.linalg.LinAlgError:
                    lam *= 10.0
                    continue
                ds = np.clip(ds, -self.lm_max_rel_step, self.lm_max_rel_step)
                delta = ds * scales
                for p, dl in zip(plist, delta):
                    if dl != 0.0:
                        self._perturb_coeff(p, float(dl))
                f1 = float("inf")
                if self.check_model_limits()[0]:
                    self._forward_all()
                    r1 = self._wresid(valid, sigma_tot, d_obs)
                    if r1 is not None:
                        f1 = float(r1 @ r1)
                if f1 < f0:
                    accepted = True
                    break
                for p, dl in zip(plist, delta):  # reject
                    if dl != 0.0:
                        self._perturb_coeff(p, -float(dl))
                self._fwd_current = False
                lam *= 4.0
            if not accepted:
                break
            rel = (f0 - f1) / max(f0, 1e-300)
            if med:
                print(f"  LM{tag} it={it}: chi2 {f0:.6g} -> {f1:.6g} (lam={lam:.2g})")
            f0, r0 = f1, r1
            calc0 = r1 * sigma_tot + d_obs
            lam = max(lam / 3.0, 1e-7)
            need_J = True
            if rel < self.lm_ftol:
                break
        if not self._fwd_current:
            self._forward_all(verbose)

    def optimize_all(self, verbose: Union[bool, str] = False, label: str = "") -> bool:
        """Cycles (at most `max_iter_optimization`) of hypocentre localization
        + LM optimization of the amplitudes. Returns False if the
        localization fails (model to be treated as invalid)."""
        med = verbose_at_least(verbose, VERBOSE_MEDIUM)
        if verbose_at_least(verbose, VERBOSE_HIGHEST):
            print(f"  optimization {label}")
            print(self.describe_parameters())
        self._forward_all(verbose)
        f_prev = None
        for cyc in range(self.max_iter_optimization):
            try:
                self._locate_all()
            except (RuntimeError, KeyError, ValueError) as exc:
                self.invalid_reason = f"localization failed: {exc}"
                return False
            lab = f"{label} cycle {cyc + 1}".strip()
            self._lm(verbose, lab)
            chi = self.reduced_chi2()
            if med:
                print(f"  optimization {lab}: chi2_red={chi:.5g}")
            if not self.use_seismic:
                break
            if f_prev is not None and abs(f_prev - chi) <= self.linearized_tol * max(chi, 1e-300):
                break
            f_prev = chi
        if self.use_seismic:
            try:
                self._locate_all()
            except (RuntimeError, KeyError, ValueError) as exc:
                self.invalid_reason = f"localization failed: {exc}"
                return False
        return True

    # ------------------------------------------------------------------
    # main cycle
    # ------------------------------------------------------------------

    # -- text log -----------------------------------------------------------
    def _model_counts(self) -> dict:
        """Number of nodes of the model."""
        return dict(nodes=self.model.getNNodes())

    def _fmt_state(self, ev: dict, counts: dict) -> List[str]:
        crit = self.criterion.upper()
        return [
            f"nodes = {counts['nodes']:<4d} ({N_CORNERS} vertices + {counts['nodes'] - N_CORNERS} free)",
            f"chi2_rid = {ev['chi2_rid']:<12.5g} logprob = {ev['log_p']:<14.8g} "
            f"k = {ev['k']:<4d} n = {ev['n']:<6d} {crit} = {ev['crit']:.8g}"]

    def search(self, verbose: Union[bool, str] = VERBOSE_LOW,
               on_model: Optional[Callable[["ModelSearch", dict], None]] = None) -> None:
        """Runs the search. `on_model(self, rec)` is called for each
        evaluated model (even if later rejected), with the model under
        examination still in force: it is used to save best-fit / minimum
        criterion. `rec` has: iteration, phase, move, desc, k, n, log_p,
        chi2_rid, crit, accepted (whether the model was accepted)."""
        low = verbose_at_least(verbose, VERBOSE_LOW)
        t_start = time.time()
        ok0, reason0 = self.check_model_limits()
        if not ok0:
            raise ValueError(f"the initial model is not valid: {reason0}")

        logf = open(self.log_file, "w", encoding="utf-8") if self.log_file else None
        W = 78

        def L(text: str = "") -> None:
            if logf is not None:
                logf.write(text + "\n")
                logf.flush()

        crit_name = self.criterion.upper()
        if logf is not None:
            L("=" * W)
            L(f"NIGHT {__version__} - model search log")
            L(f"  started on {time.strftime('%Y-%m-%d %H:%M:%S')}")
            L(f"  criterion = {crit_name}   iter_max = {self.iter_max}   optimizer = LM (amplitudes only)   temperature = {self.temperature:g}")
            L(f"  kernel = {self.model.kernel}   initial nodes (never removed) = {self.n_initial}")
            L("  symbols:  >>  step     OK  accepted     XX  rejected     ->  result")
            L("=" * W)

        def emit(rec: dict) -> None:
            self.log_p = rec["log_p"]
            self.save_model(extra_attrs=dict(
                k=rec["k"], n_data=rec["n"], criterion_name=self.criterion,
                criterion=rec["crit"], accepted=int(rec["accepted"]),
                iteration=rec["iteration"], move=f"{rec['phase']}:{rec['move']}"))
            self.history.append(rec)
            if on_model is not None:
                on_model(self, rec)

        if not self.optimize_all(verbose, "initial model"):
            raise RuntimeError(f"initial optimization failed: {self.invalid_reason}")
        ev = self.evaluate()
        cur = dict(ev, iteration=0, phase="init", move="init", desc="initial model",
                   accepted=True)
        emit(cur)
        self.log_p = ev["log_p"]
        cur["counts"] = self._model_counts()
        if logf is not None:
            L()
            L("ITERATION 0  (initial model)")
            L("   model:")
            for ln in self._fmt_state(ev, cur["counts"]):
                L("      " + ln)
            L("   " + "-" * (W - 3))
        if low:
            print(f"Initial model: k={ev['k']}, n={ev['n']}, log_p={ev['log_p']:.6g}, "
                  f"chi2_red={ev['chi2_rid']:.4g}, {self.criterion.upper()}={ev['crit']:.6g}")

        for it in range(1, self.iter_max + 1):
            self.iteration = it
            if logf is not None:
                L()
                L(f"ITERATION {it}")
                L("   current model:")
                for ln in self._fmt_state(cur, cur["counts"]):
                    L("      " + ln)
            self._last_new_node = None
            for phase in ("add", "remove"):
                t0 = time.time()
                snap = self._snapshot()
                desc = self._apply_move(phase)
                tag = "ADDITION" if phase == "add" else "REMOVAL"
                if desc is None:
                    os.remove(snap["path"])
                    if low:
                        print(f"iter {it} [{phase}]: no feasible move")
                    if logf is not None:
                        L()
                        L(f"   >> {tag}")
                        L("      no feasible move (no removable node, invalid model "
                          "or k > k_max): model unchanged")
                    continue
                self._fwd_current = False
                if self.optimize_all(verbose, f"iter {it} {phase}"):
                    ev = self.evaluate()
                else:
                    ev = dict(log_p=float("-inf"), chi2_rid=float("nan"),
                              k=self.n_params(), n=0, crit=float("inf"))
                # values of the added node AFTER the optimization (before any restoration)
                final = (self._node_text(self._last_new_node)
                         if phase == "add" and np.isfinite(ev["crit"]) else None)
                delta = ev["crit"] - cur["crit"]
                if not np.isfinite(ev["crit"]):
                    accept, why = False, ("invalid model or optimization failed"
                                          + (f" ({self.invalid_reason})" if self.invalid_reason else ""))
                elif delta < 0.0:
                    accept, why = True, f"{crit_name} decreases ({delta:+.5g})"
                elif self.temperature > 0.0:
                    p_met = float(np.exp(-delta / (2.0 * self.temperature)))
                    u = float(self.rng.uniform())
                    accept = bool(u < p_met)
                    why = (f"{crit_name} does not improve ({delta:+.5g}); Metropolis test: "
                           f"p={p_met:.3g}, u={u:.3g} -> " + ("passes" if accept else "does not pass"))
                else:
                    accept, why = False, f"{crit_name} does not improve ({delta:+.5g}) and temperature = 0"
                new_counts = self._model_counts()
                rec = dict(ev, iteration=it, phase=phase, move="node", desc=desc,
                           accepted=accept, counts=new_counts)
                if logf is not None:
                    L()
                    L(f"   >> {tag}")
                    L(f"      move:    {desc}")
                    if final is not None:
                        L(f"      after optimization:  {final}")
                    if np.isfinite(ev["crit"]):
                        L("      -> model tried:")
                        for ln in self._fmt_state(ev, new_counts):
                            L("            " + ln)
                        L(f"            Δ{crit_name} = {delta:+.6g}   (current model: {cur['crit']:.8g})")
                    else:
                        L("      -> model tried: NOT VALID")
                    L(f"      {'OK  ACCEPTED ' if accept else 'XX  REJECTED '} : {why}")

                if np.isfinite(ev["crit"]):
                    emit(rec)
                else:
                    self.history.append(rec)
                if accept:
                    cur = rec
                    self.n_accepted += 1
                    os.remove(snap["path"])
                else:
                    self._restore(snap)
                    self._fwd_current = True
                    if phase == "add":
                        self._last_new_node = None      # the node no longer exists
                self.log_p = cur["log_p"]
                rec["final"] = final
                if final is not None and not verbose_at_least(verbose, VERBOSE_HIGHEST):
                    # mode < highest: only the optimized values (no rows of initial values)
                    header = f"{final} (optimized values)"
                elif final is not None:
                    header = f"{desc}\n    optimized values: {final}"
                else:
                    header = desc
                if low:
                    print(f"iter {it}/{self.iter_max} [{phase}] {header}\n"
                          f"    k={ev['k']} log_p={ev['log_p']:.6g} chi2_red={ev['chi2_rid']:.4g} "
                          f"{self.criterion.upper()}={ev['crit']:.6g} (Δ={delta:+.4g}) -> "
                          f"{'ACCEPTED' if accept else 'rejected'}; current: k={cur['k']} "
                          f"{self.criterion.upper()}={cur['crit']:.6g}  [{time.time() - t0:.0f}s]")
            if logf is not None:
                L()
                L(f"   end of iteration {it}: {crit_name} = {cur['crit']:.8g}, k = {cur['k']}, "
                  f"nodes = {cur['counts']['nodes']}")
                L("-" * W)
        if logf is not None:
            L()
            L(f"Search completed: {self.n_accepted} moves accepted, "
              f"{time.time() - t_start:.0f}s total.")
            logf.close()
        if low:
            print(f"\nSearch completed: {self.n_accepted} moves accepted, "
                  f"{time.time() - t_start:.0f}s total. Chain: {self.output_path}")
