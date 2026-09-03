from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import nnls
from .membrane import W_INIT, W_MAX, lif_step_batched, relax_gate as _relax
__all__ = ['TIMING', 'GEOMETRIES', 'AGE_PAIRS', 'DEFAULT_AGE_PAIR', 'MIXTURE', 'DEVICE_CONDITIONS', 'MEMBRANE_RESIDUAL_TOLERANCE', 'STREAM_SEED', 'GEOMETRY_SEED', 'ExactKernel', 'KWWTrace', 'StreamBundle', 'TrialBlockResult', 'named_streams', 'balanced_schedule', 'run_trial_block', 'timing_for', 'evaluation_timing_for', 'DECLARED', 'ETA', 'WINDOW_ARMS', 'ARM_NORMALIZERS', 'DECLARED_WEIGHTS', 'ENDPOINTS', 'GATE_TIERS', 'sign_flip_floor', 'arms_from_fits', 'exact_bank', 'run_role_swap']
DEVICE_CONDITIONS = {'in_rate': 200.0, 'tau_m': 0.02, 'v_th': 1.0, 'sigma': 0.15, 'ltd': 0.6}
MEMBRANE_RESIDUAL_TOLERANCE = 1e-06
TIMING = {'old_event_start_s': 0.0, 'old_event_end_s': 0.3, 'recent_event_start_s': 9.0, 'recent_event_end_s': 9.3, 'reward_s': 10.0, 'event_dur_s': 0.3, 'dt_s': 0.005, 'old_age_at_reward_s': 10.0, 'recent_age_at_reward_s': 1.0}
GEOMETRIES = ('old_informative', 'recent_informative')
AGE_PAIRS = {'g1': {'recent_age_s': 1.0, 'older_age_s': 10.0, 'tuned_exponential_tau_needed_s': 15.847, 'window_arm_r_star_gap': 0.485}, 'g2': {'recent_age_s': 3.0, 'older_age_s': 20.0, 'tuned_exponential_tau_needed_s': 21.37, 'window_arm_r_star_gap': 2.097}}
DEFAULT_AGE_PAIR = 'g1'
EVALUATION_AGE_PAIRS = {'h1': {'recent_age_s': 1.5, 'older_age_s': 11.0, 'placement': 'interpolates between the development pairs on both ages'}, 'h2': {'recent_age_s': 3.5, 'older_age_s': 19.0, 'placement': "mildly extrapolates on the recent age (3.5 against g2's 3.0)"}}
MIXTURE = {'modes': 24, 'log_span': (-3.0, 2.0), 'grid_horizon_s': 60.0, 'grid_step_s': 0.02}

def timing_for(age_pair: str, *, event_dur_s: float=0.3) -> dict:
    if age_pair not in AGE_PAIRS:
        raise ValueError(f'unknown age pair {age_pair!r}')
    recent, older = (AGE_PAIRS[age_pair]['recent_age_s'], AGE_PAIRS[age_pair]['older_age_s'])
    if not 0.0 < recent < older:
        raise ValueError(f'ages must satisfy 0 < recent < older, got {recent} and {older}')
    reward = older
    recent_onset = reward - recent
    if recent_onset < event_dur_s:
        raise ValueError(f'the recent event would overlap the older one at {age_pair}')
    return {'old_event_start_s': 0.0, 'old_event_end_s': event_dur_s, 'recent_event_start_s': recent_onset, 'recent_event_end_s': recent_onset + event_dur_s, 'reward_s': reward, 'event_dur_s': event_dur_s, 'dt_s': TIMING['dt_s'], 'old_age_at_reward_s': older, 'recent_age_at_reward_s': recent, 'age_pair': age_pair}

def evaluation_timing_for(age_pair: str, *, event_dur_s: float=0.3) -> dict:
    if age_pair not in EVALUATION_AGE_PAIRS:
        raise ValueError(f'unknown evaluation age pair {age_pair!r}; expected one of {sorted(EVALUATION_AGE_PAIRS)}')
    block = EVALUATION_AGE_PAIRS[age_pair]
    recent, older = (block['recent_age_s'], block['older_age_s'])
    if not 0.0 < recent < older:
        raise ValueError(f'ages must satisfy 0 < recent < older, got {recent} and {older}')
    reward = older
    recent_onset = reward - recent
    if recent_onset < event_dur_s:
        raise ValueError(f'the recent event would overlap the older one at {age_pair}')
    return {'old_event_start_s': 0.0, 'old_event_end_s': event_dur_s, 'recent_event_start_s': recent_onset, 'recent_event_end_s': recent_onset + event_dur_s, 'reward_s': reward, 'event_dur_s': event_dur_s, 'dt_s': TIMING['dt_s'], 'old_age_at_reward_s': older, 'recent_age_at_reward_s': recent, 'age_pair': age_pair}
STREAM_SEED = {'published': 1049638075, 'reduced': 2815284313}
GEOMETRY_SEED = {'old_informative': 2554526018, 'recent_informative': 2070371314}

@dataclass
class StreamBundle:
    labels: np.random.Generator
    events: np.random.Generator
    explore: np.random.Generator
    init: np.random.Generator
    entropy: int = 0
    PURPOSES = ('labels', 'events', 'explore', 'init')

def named_streams(geometry: str, stream: str) -> StreamBundle:
    if geometry not in GEOMETRIES:
        raise ValueError(f'unknown geometry {geometry!r}')
    if stream not in STREAM_SEED:
        raise ValueError(f'unknown stream {stream!r}; have {sorted(STREAM_SEED)}')
    entropy = STREAM_SEED[stream]
    children = np.random.SeedSequence([entropy, GEOMETRY_SEED[geometry]]).spawn(4)
    return StreamBundle(*(np.random.default_rng(child) for child in children), entropy=entropy)

def balanced_schedule(trials: int, rng: np.random.Generator):
    if trials < 2 or trials % 2:
        raise ValueError(f'balanced schedule needs an even trial count >= 2, got {trials}')
    classes = np.arange(trials) % 2
    actions = classes.copy()
    actions[trials // 2:] = 1 - actions[trials // 2:]
    order = rng.permutation(trials)
    return (classes[order][None, :], actions[order][None, :])

class KWWTrace:

    def __init__(self, batch: int, states: int, actions: int, *, tau_s: float, beta: float, dt: float):
        exponents = np.linspace(*MIXTURE['log_span'], MIXTURE['modes'])
        exponents[int(np.argmin(np.abs(exponents)))] = 0.0
        self.taus = float(tau_s) * 10.0 ** exponents
        lags = np.arange(0.0, MIXTURE['grid_horizon_s'] + 1e-09, MIXTURE['grid_step_s'])
        target = np.exp(-np.power(np.maximum(lags, 1e-12) / float(tau_s), float(beta)))
        basis = np.exp(-lags[:, None] / self.taus[None, :])
        weights, _ = nnls(basis, target)
        total = weights.sum()
        self.weights = weights / total if total > 0 else weights
        self.fit_error = float(np.abs(target - basis @ self.weights).max())
        self.tau_s, self.beta, self.dt = (float(tau_s), float(beta), float(dt))
        self.B, self.S, self.A = (batch, states, actions)
        self.vn = np.zeros((batch, states, actions, self.taus.size))

    def reset(self) -> None:
        self.vn[:] = 0.0

    def step(self, drive):
        decay = np.exp(-self.dt / self.taus)
        self.vn = self.vn * decay + self.dt * np.asarray(drive)[..., None]
        return self.readout()

    def readout(self):
        return np.clip(self.vn @ self.weights, -1.0, 1.0)

class ExactKernel:

    def __init__(self, batch: int, states: int, actions: int, *, tau_s: float, beta: float, dt: float, horizon_s: float=60.0):
        if tau_s <= 0.0 or beta < 0.0:
            raise ValueError(f'need tau > 0 and beta >= 0, got tau={tau_s} beta={beta}')
        self.tau_s, self.beta, self.dt = (float(tau_s), float(beta), float(dt))
        self.horizon_s = float(horizon_s)
        self.B, self.S, self.A = (batch, states, actions)
        self.vn = np.zeros((batch, states, actions, 1))
        self.fit_error = 0.0
        self._deposits: list = []
        self._t = 0.0

    def reset(self) -> None:
        self._deposits = []
        self._t = 0.0

    def q(self, age_s: float) -> float:
        if self.beta == 0.0:
            return 0.0
        return float(np.exp(-(max(float(age_s), 1e-12) / self.tau_s) ** self.beta))

    def step(self, drive):
        drive = np.asarray(drive)
        self._t += self.dt
        if drive.any():
            self._deposits.append((self._t, drive * self.dt))
        if self._deposits:
            cutoff = self._t - self.horizon_s
            self._deposits = [(t, v) for t, v in self._deposits if t > cutoff]
        total = np.zeros((self.B, self.S, self.A))
        for deposited_at, value in self._deposits:
            total += value * self.q(self._t - deposited_at)
        return np.clip(total, -1.0, 1.0)

@dataclass
class TrialBlockResult:
    rewards: np.ndarray
    final_weights: np.ndarray
    membrane_residuals: list = field(default_factory=list)
    clipped_fraction: float = 0.0
    labels: np.ndarray = None
    update_rms: float = 0.0
    eligibility_at_reward: np.ndarray = None
    mixture_error: float = 0.0

def run_trial_block(bank_factory, geometry: str, *, B: int, trials: int, eta: float, eligibility_normalizer: float, streams: StreamBundle, w_max: float=W_MAX, w_init: float=W_INIT, forced_classes=None, forced_actions=None, record_membrane: bool=False, conflict: bool=True, conflict_shift_s: float=0.0, timing: dict | None=None) -> TrialBlockResult:
    if geometry not in GEOMETRIES:
        raise ValueError(f'unknown geometry {geometry!r}')
    timing = TIMING if timing is None else timing
    dt = timing['dt_s']
    reward_t = timing['reward_s']
    dur = timing['event_dur_s']
    old_t = timing['old_event_start_s']
    recent_t = timing['recent_event_start_s']
    if geometry == 'old_informative':
        schedule = [('informative', old_t), ('conflict', recent_t + conflict_shift_s)]
    else:
        schedule = [('conflict', old_t + conflict_shift_s), ('informative', recent_t)]
    if not conflict:
        schedule = [item for item in schedule if item[0] == 'informative']
    schedule.sort(key=lambda item: item[1])
    for (_, first), (_, second) in zip(schedule, schedule[1:]):
        if first + dur > second + 1e-09:
            raise ValueError('event windows overlap')
    if schedule[-1][1] + dur > reward_t + 1e-09:
        raise ValueError('event after reward')
    S, A = (2, 2)
    bank = bank_factory(B, S, A, dt)
    w = np.full((B, S, A), w_init)
    baseline = np.full(B, 1.0 / A)
    bidx = np.arange(B)
    rewards = np.zeros((B, trials))
    drive_buf = np.zeros((B, S, A))
    zero = np.zeros((B, S, A))
    thresh = DEVICE_CONDITIONS['in_rate'] * dt
    residuals, clipped, update_sq = ([], 0, [])
    label_log = np.zeros(trials, dtype=int)
    last_eligibility = None
    for trial in range(trials):
        bank.reset()
        if forced_classes is None:
            cls_ = streams.labels.integers(2, size=B)
        else:
            cls_ = forced_classes[trial].copy()
        label_log[trial] = int(cls_[0])
        spk = np.zeros((B, A))
        tnow = 0.0
        v = np.zeros((B, A))
        first_window = True
        previous_end = 0.0
        for role, onset in schedule:
            _relax(bank, int(round((onset - tnow) / dt)), dt)
            tnow = onset
            informative = role == 'informative'
            line = cls_ if informative else 1 - cls_
            if first_window:
                v = np.zeros((B, A))
                first_window = False
            else:
                v = v * np.exp(-(onset - previous_end) / DEVICE_CONDITIONS['tau_m'])
                if record_membrane:
                    residuals.append(float(np.abs(v).max()))
            wc = w[bidx, line]
            for _ in range(int(round(dur / dt))):
                pv = (streams.events.random(B) < thresh).astype(float)
                charge = wc * pv[:, None]
                v, sp = lif_step_batched(v, charge, dt, streams.explore, tau_m=DEVICE_CONDITIONS['tau_m'], v_th=DEVICE_CONDITIONS['v_th'], noise=DEVICE_CONDITIONS['sigma'])
                if informative:
                    spk += sp
                drive_buf[:] = 0.0
                drive_buf[bidx, line] = pv[:, None] * np.where(sp, 1.0, -DEVICE_CONDITIONS['ltd'])
                bank.step(drive_buf)
            tnow += dur
            previous_end = tnow
        e_rew = _relax(bank, int(round((reward_t - tnow) / dt)), dt)
        last_eligibility = np.array(e_rew, copy=True)
        if forced_actions is None:
            tie = spk.max(1) == spk.min(1)
            chosen = np.argmax(spk, 1)
            chosen[tie] = streams.explore.integers(A, size=int(tie.sum()))
        else:
            chosen = forced_actions[trial].copy()
        reward = (chosen == cls_).astype(float)
        raw = (reward - baseline)[:, None, None] * e_rew
        update_sq.append(float(np.sqrt(np.mean(raw ** 2))))
        proposed = w + eta * raw / eligibility_normalizer
        clipped += int(np.count_nonzero((proposed < 0.0) | (proposed > w_max)))
        w = np.clip(proposed, 0.0, w_max)
        baseline += 0.02 * (reward - baseline)
        rewards[:, trial] = reward
    return TrialBlockResult(rewards=rewards, final_weights=w, membrane_residuals=residuals, clipped_fraction=clipped / max(B * S * A * trials, 1), labels=label_log, update_rms=float(np.sqrt(np.mean(np.square(update_sq)))), eligibility_at_reward=last_eligibility, mixture_error=float(getattr(bank, 'fit_error', 0.0)))
DECLARED = {'lanes': 16, 'trials': 500}
ETA = 0.001
WINDOW_ARMS = {'full_226_full_duration': {'fit': (226.0, 'full_duration_floor')}, 'full_226_window_tail': {'fit': (226.0, 'window_tail_floor')}, 'short_30_window_tail': {'fit': (30.0, 'window_tail_floor')}, 'frozen_exponential': {'tau_s': 19.861465696861224, 'beta': 1.0}, 'no_trace': {'tau_s': 1.0, 'beta': 0.0}}
ARM_NORMALIZERS = {'full_226_full_duration': 0.007740341949100879, 'full_226_window_tail': 0.007743578407550522, 'short_30_window_tail': 0.0077999064202018764, 'frozen_exponential': 0.009158876820264537, 'no_trace': 1.0}
DECLARED_WEIGHTS = {'w_init': 0.7, 'w_max': 1.5}
ENDPOINTS = {'primary': {'name': 'I_window', 'upper': 'short_30_window_tail', 'lower': 'full_226_window_tail', 'predicted': {'h1': '+', 'h2': '+'}}, 'secondary': {'name': 'I_frozen_exponential', 'upper': 'full_226_full_duration', 'lower': 'frozen_exponential', 'predicted': {'h1': '+', 'h2': '-'}}}
GATE_TIERS = {'structural': tuple(WINDOW_ARMS), 'physical': tuple(WINDOW_ARMS), 'primary_behavioural': ('short_30_window_tail', 'full_226_window_tail'), 'secondary_behavioural': ('frozen_exponential',), 'control': ('no_trace',)}
HEADROOM_BAND = (0.55, 0.97)
CLIPPING_LIMIT = 0.05
CHANCE_BAND = (0.45, 0.55)

def sign_flip_floor(lanes: int) -> float:
    return 2.0 / 2 ** lanes

def arms_from_fits() -> dict:
    from .archives import load
    with load('device') as bundle:
        window = bundle['fit_window_s']
        convention = np.asarray(bundle['fit_convention'], dtype=str)
        tau, beta = (bundle['fit_tau_s'], bundle['fit_beta'])
        out = {}
        for arm, spec in WINDOW_ARMS.items():
            if 'fit' not in spec:
                out[arm] = {'tau_s': spec['tau_s'], 'beta': spec['beta']}
                continue
            want_window, want_convention = spec['fit']
            mask = (window == want_window) & (convention == want_convention)
            if not mask.any():
                raise LookupError(f"no fit rows for {arm!r} at {spec['fit']}")
            out[arm] = {'tau_s': float(tau[mask].mean()), 'beta': float(beta[mask].mean())}
    return out

def exact_bank(spec: dict):
    return lambda B, S, A, dt: ExactKernel(B, S, A, tau_s=spec['tau_s'], beta=spec['beta'], dt=dt, horizon_s=60.0)

def run_role_swap(*, lanes: int, trials: int, stream: str, progress=None) -> dict:
    if trials < 2 or trials % 2:
        raise ValueError('trials must be an even integer of at least two')
    budget = {'lanes': int(lanes), 'trials': int(trials)}
    arms = arms_from_fits()
    rows, cells = ([], {})
    for geometry in EVALUATION_AGE_PAIRS:
        timing = evaluation_timing_for(geometry)
        for arm, spec in arms.items():
            if progress is not None:
                progress(f'{geometry}/{arm}')
            eta = 0.0 if spec['beta'] == 0.0 else ETA
            for role in GEOMETRIES:
                result = run_trial_block(exact_bank(spec), role, B=budget['lanes'], trials=budget['trials'], eta=eta, eligibility_normalizer=ARM_NORMALIZERS[arm], streams=named_streams(role, stream), timing=timing, record_membrane=True, **DECLARED_WEIGHTS)
                aulc = result.rewards.mean(axis=1)
                final = result.rewards[:, -budget['trials'] // 10:].mean(axis=1)
                for lane in range(budget['lanes']):
                    rows.append({'geometry': geometry, 'description': arm, 'role': role, 'run': lane, 'aulc': float(aulc[lane]), 'final_reward': float(final[lane]), 'clipped_fraction': float(result.clipped_fraction)})
                cells[arm, geometry, role] = {'aulc': aulc, 'final_mean': float(final.mean()), 'clipped_fraction': float(result.clipped_fraction), 'membrane_residual_max': max(result.membrane_residuals) if result.membrane_residuals else 0.0, 'realisation_error': float(result.mixture_error), 'labels': tuple((int(v) for v in np.asarray(result.labels)))}
    return {'rows': rows, 'gates': role_swap_gates(cells, budget), 'endpoints': role_swap_endpoints(cells, budget), 'protocol': {'lanes': budget['lanes'], 'trials': budget['trials'], 'eta': ETA, 'weights': dict(DECLARED_WEIGHTS), 'normalisers': dict(ARM_NORMALIZERS), 'arms': {a: dict(s) for a, s in arms.items()}}}

def role_swap_gates(cells, budget) -> dict:
    geometries = tuple(EVALUATION_AGE_PAIRS)
    roles = GEOMETRIES
    labels = {}
    for (arm, geometry, role), block in cells.items():
        labels.setdefault((geometry, role), set()).add(block['labels'])
    expected = len(WINDOW_ARMS) * len(geometries) * len(roles)
    structural = {'complete_paired_cells': len(cells) == expected, 'label_identity_across_arms': all((len(v) == 1 for v in labels.values()))}
    physical = {'exact_kernels_only': all((b['realisation_error'] == 0.0 for b in cells.values())), 'membrane_continuity': all((b['membrane_residual_max'] <= MEMBRANE_RESIDUAL_TOLERANCE for b in cells.values()))}
    control = {'no_trace_at_chance': all((CHANCE_BAND[0] <= cells['no_trace', g, r]['final_mean'] <= CHANCE_BAND[1] for g in geometries for r in roles))}

    def behavioural(arms):
        return {'headroom': all((HEADROOM_BAND[0] <= cells[a, g, r]['final_mean'] <= HEADROOM_BAND[1] for a in arms for g in geometries for r in roles)), 'clipping': all((cells[a, g, r]['clipped_fraction'] <= CLIPPING_LIMIT for a in arms for g in geometries for r in roles))}
    primary = behavioural(GATE_TIERS['primary_behavioural'])
    secondary = behavioural(GATE_TIERS['secondary_behavioural'])
    active = tuple((a for a in WINDOW_ARMS if a != 'no_trace'))
    diagnostic = behavioural(active)
    run_is_valid = bool(all(structural.values()) and all(physical.values()) and all(control.values()) and all(primary.values()))
    return {'structural': structural, 'physical': physical, 'control': control, 'primary_behavioural': primary, 'secondary_behavioural': secondary, 'run_is_valid': run_is_valid, 'secondary_is_reportable': bool(run_is_valid and all(secondary.values())), 'tier_arm_sets': {k: list(v) for k, v in GATE_TIERS.items()}, 'non_binding_diagnostic': {'arms': list(active), **diagnostic, 'note': 'reported only; excluded from run_is_valid by design'}}

def role_swap_endpoints(cells, budget) -> dict:
    from .statistics import exact_sign_flip_p
    g = {(arm, geometry): cells[arm, geometry, 'recent_informative']['aulc'] - cells[arm, geometry, 'old_informative']['aulc'] for arm in WINDOW_ARMS for geometry in EVALUATION_AGE_PAIRS}
    out = {}
    for family, block in ENDPOINTS.items():
        per_geometry = {}
        for geometry in EVALUATION_AGE_PAIRS:
            values = g[block['upper'], geometry] - g[block['lower'], geometry]
            observed = '+' if values.mean() > 0 else '-'
            per_geometry[geometry] = {'mean': float(values.mean()), 'sign_flip_p_two_sided': float(exact_sign_flip_p(list(values))), 'sign_flip_floor': sign_flip_floor(budget['lanes']), 'predicted_sign': block['predicted'][geometry], 'observed_sign': observed, 'sign_matches': block['predicted'][geometry] == observed}
        out[family] = {'endpoint': block['name'], 'upper_arm': block['upper'], 'lower_arm': block['lower'], 'per_geometry': per_geometry}
    return out
