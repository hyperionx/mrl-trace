"""Reader-facing figure producers."""
from __future__ import annotations

from . import credit_protocol
from . import external
from . import kernel_origin
from . import learned
from . import measured
from . import multilayer_agent as multilayer_agent_figure
from . import multilayer_results
from . import reliability
from . import three_factor
from . import threshold_witness


def measured_relaxation():
    return measured.figure()


def eligibility_kernel_physics():
    return kernel_origin.figure_subscripted()


def eligibility_origin():
    return kernel_origin.figure_compact()


def kernel_reliability():
    return reliability.figure()


def window_external():
    return external.window_sensitivity_external()


def role_swap_task():
    return credit_protocol.task_figure()


def protocol():
    return credit_protocol.protocol_figure()


def credit_threshold_witness():
    return threshold_witness.figure()


def learned_credit():
    return learned.figure()


def three_factor_physics():
    return three_factor.figure()


def multilayer_agent():
    return multilayer_agent_figure.figure()


def multilayer_homeostasis():
    return multilayer_results.figure()
