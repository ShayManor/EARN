"""Non-learning reference: the analytical prior alone."""
from __future__ import annotations

from rl_sim2real.online.base import OnlineMethod


class PriorOnly(OnlineMethod):
    key = "prior"
    citation = "Pure Pursuit prior (Coulter, 1992)"

    def act(self, obs, a_prior, info):
        return a_prior
