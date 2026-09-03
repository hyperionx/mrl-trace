from __future__ import annotations
import numpy as np
from .membrane import LTD_BIAS, TAU_M, V_TH, W_MAX, lif_step_batched, relax_gate_ticks
from .role_swap import KWWTrace
__all__ = ['MODES', 'HYPERPARAMETERS', 'HOMEOSTATIC_STRENGTH', 'DISTRACTOR', 'CONDITIONS', 'DECLARED', 'FINAL_FRACTION', 'GATE_KERNEL', 'decay_only_gate', 'xor_inputs', 'gate_readout', 'train', 'reward_rate', 'run_multilayer']
MODES = ('dfa', 'no_trace')
HYPERPARAMETERS = dict(H=32, D=3.0, eta=0.32, eta_hidden=3.0, fb_scale=2.0, bias_o=0.3, sigma0=0.15, sigma1=0.05)
HOMEOSTATIC_STRENGTH = 0.1
DISTRACTOR = {'t_distract': 2.0, 'distract_dur': 0.3}
CONDITIONS = (('dfa_homeo_dist', 'dfa', HOMEOSTATIC_STRENGTH, True), ('dfa_dist', 'dfa', 0.0, True), ('no_trace_homeo_dist', 'no_trace', HOMEOSTATIC_STRENGTH, True))
DECLARED = {'lanes': 20, 'trials': 2000}
FINAL_FRACTION = 0.1
GATE_KERNEL = {'tau_s': 16.01085496325088, 'beta': 0.6215469546368932}

def decay_only_gate(batch, states, actions, dt):
    return KWWTrace(batch, states, actions, dt=dt, **GATE_KERNEL)

def xor_inputs(rng, batch):
    b0 = rng.integers(2, size=batch)
    b1 = rng.integers(2, size=batch)
    lines = np.zeros((batch, 4))
    index = np.arange(batch)
    lines[index, 0 + b0] = 1.0
    lines[index, 2 + b1] = 1.0
    return (lines, (b0 ^ b1).astype(int))

def gate_readout(bank):
    if hasattr(bank, 'readout'):
        return bank.readout()
    raise TypeError(f'{type(bank).__name__} defines no readout(); an injected gate must expose one')

def reward_rate(rewards, window=200):
    rewards = np.asarray(rewards)
    if rewards.shape[-1] < window:
        return rewards.mean(axis=-1)
    return rewards[..., -window:].mean(axis=-1)

def train(*, gate_factory, mode='dfa', B=20, H=8, D=5.0, trials=2000, dt=0.005, cue_dur=1.0, eta=0.2, eta_hidden=None, in_rate=200.0, ltd=LTD_BIAS, tau_m=TAU_M, v_th=V_TH, sigma0=0.15, sigma1=0.05, fb_scale=1.0, w_scale1=0.6, w_scale2=0.35, w_max=W_MAX, bias_o=0.35, homeo=0.0, homeo_target=0.35, homeo_tau=200.0, t_distract=None, distract_dur=0.3, seed0=0):
    if mode not in MODES:
        raise ValueError(f'unknown mode {mode!r}; have {MODES}')
    rng = np.random.default_rng(seed0)
    F, A = (4, 2)
    eta_h = eta if eta_hidden is None else eta_hidden
    no_trace = mode == 'no_trace'

    def _init(shape, scale):
        return np.clip(scale * rng.standard_normal(shape), -w_max, w_max)
    W1 = _init((B, F, H), w_scale1)
    W2 = _init((B, H, A), w_scale2)
    g1 = gate_factory(B, F, H, dt)
    g_out = gate_factory(B, H, A, dt)
    B_fix = fb_scale * rng.standard_normal((A, H))
    baseline = np.full(B, 1.0 / A)
    bidx = np.arange(B)
    cue = (0.3, 0.3 + cue_dur)
    reward_lag = int(round(D / dt))
    nsteps = int(round(cue[1] / dt)) + 2
    rewards = np.zeros((B, trials))
    act_hidden = np.full((B, H), homeo_target) if homeo > 0 else None
    for tr in range(trials):
        sigma = sigma0 + (sigma1 - sigma0) * tr / trials
        g1.reset()
        g_out.reset()
        lines, correct = xor_inputs(rng, B)
        vh = np.zeros((B, H))
        vo = np.zeros((B, A))
        spk_o = np.zeros((B, A))
        spk_h = np.zeros((B, H))
        for n in range(nsteps):
            t = n * dt
            on = cue[0] <= t < cue[1]
            pre_in = (rng.random((B, F)) < in_rate * dt * lines).astype(float) if on else np.zeros((B, F))
            ch_h = np.einsum('bfh,bf->bh', W1, pre_in)
            vh, sp_h = lif_step_batched(vh, ch_h, dt, rng, tau_m=tau_m, v_th=v_th, noise=sigma)
            spk_h += sp_h
            ch_o = np.einsum('bha,bh->ba', W2, sp_h.astype(float))
            if on:
                ch_o = ch_o + bias_o
            vo, sp_o = lif_step_batched(vo, ch_o, dt, rng, tau_m=tau_m, v_th=v_th, noise=sigma)
            spk_o += sp_o
            if no_trace:
                g1.step(np.zeros((B, F, H)))
                g_out.step(np.zeros((B, H, A)))
            else:
                g1.step(pre_in[:, :, None] * np.where(sp_h, 1.0, -ltd)[:, None, :])
                g_out.step(sp_h.astype(float)[:, :, None] * np.where(sp_o, 1.0, -ltd)[:, None, :])
        if not no_trace:
            stride = 10 if reward_lag > 200 else 1
            if t_distract is None:
                n_coarse, rem = divmod(reward_lag, stride)
                relax_gate_ticks(g_out, n_coarse, stride, rem)
                relax_gate_ticks(g1, n_coarse, stride, rem)
            else:
                i_d0 = min(int(round(t_distract / dt)), reward_lag)
                i_d1 = min(i_d0 + int(round(distract_dur / dt)), reward_lag)
                n0, r0 = divmod(i_d0, stride)
                n1, r1 = divmod(reward_lag - i_d1, stride)
                relax_gate_ticks(g_out, n0, stride, r0)
                relax_gate_ticks(g1, n0, stride, r0)
                for _ in range(i_d1 - i_d0):
                    dfire = (rng.random((B, F)) < in_rate * dt).astype(float)
                    hfire = (rng.random((B, H)) < in_rate * dt).astype(float)
                    g1.step(dfire[:, :, None] * np.where(hfire, 1.0, -ltd)[:, None, :])
                    ofire = (rng.random((B, A)) < in_rate * dt).astype(float)
                    g_out.step(hfire[:, :, None] * np.where(ofire, 1.0, -ltd)[:, None, :])
                relax_gate_ticks(g_out, n1, stride, r1)
                relax_gate_ticks(g1, n1, stride, r1)
            eo_rew = gate_readout(g_out)
            e1_rew = gate_readout(g1)
        else:
            eo_rew = np.zeros_like(gate_readout(g_out))
            e1_rew = np.zeros((B, F, H))
        tie = spk_o.max(1) == spk_o.min(1)
        chosen = np.argmax(spk_o, 1)
        chosen[tie] = rng.integers(A, size=int(tie.sum()))
        reward = (chosen == correct).astype(float)
        adv = reward - baseline
        Lo = adv[:, None, None]
        logits = spk_o - spk_o.mean(1, keepdims=True)
        pol = np.exp(logits - logits.max(1, keepdims=True))
        pol /= pol.sum(1, keepdims=True)
        onehot = np.zeros((B, A))
        onehot[bidx, chosen] = 1.0
        Lh = np.einsum('ah,ba->bh', B_fix, adv[:, None] * (onehot - pol))[:, None, :]
        W2 = np.clip(W2 + eta * Lo * eo_rew, -w_max, w_max)
        dW1 = eta_h * Lh * e1_rew
        if homeo > 0 and act_hidden is not None:
            rate = spk_h / nsteps
            act_hidden += (rate - act_hidden) / homeo_tau
            scale = 1.0 + homeo * (homeo_target - act_hidden)
            dW1 = dW1 + (scale[:, None, :] - 1.0) * W1
        W1 = np.clip(W1 + dW1, -w_max, w_max)
        baseline += 0.02 * (reward - baseline)
        rewards[:, tr] = reward
    return rewards

def run_multilayer(*, lanes: int, trials: int, conditions=CONDITIONS, progress=None) -> dict:
    if trials < 2:
        raise ValueError('trials must be at least two')
    lanes, trials = (int(lanes), int(trials))
    window = max(1, int(round(trials * FINAL_FRACTION)))
    rows, curves, finals = ([], {}, {})
    for label, mode, homeo, distract in conditions:
        if progress is not None:
            progress(label)
        kw = dict(HYPERPARAMETERS)
        kw['homeo'] = homeo
        if distract:
            kw.update(DISTRACTOR)
        rewards = train(gate_factory=decay_only_gate, mode=mode, B=lanes, trials=trials, seed0=0, **kw)
        final = reward_rate(rewards, window=window)
        finals[label] = final
        curves[label] = rewards.mean(0)
        for lane in range(lanes):
            rows.append({'condition': label, 'run': lane, 'final_reward': float(final[lane])})
    return {'rows': rows, 'curves': curves, 'finals': finals, 'protocol': {'lanes': lanes, 'trials': trials, 'final_window': window, 'hyperparameters': dict(HYPERPARAMETERS), 'gate': {'kind': 'decay_only_kww_mode_bank', **GATE_KERNEL}, 'distractor': dict(DISTRACTOR)}}
