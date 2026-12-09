"""Lap-domain iterative learning control on yaw feedforward, with no neural network.

P-type ILC in the spatial domain, as in Ostafew et al. (IROS 2013) and arXiv:1902.00611: the
feedforward at each track bin is corrected between laps from the previous lap's tracking error.
No published "Phase-ILC (2026)" was found, so results must not cite one.
"""
from __future__ import annotations

import numpy as np

from rl_sim2real.online.base import OnlineMethod


class SpatialILC(OnlineMethod):
    key = "ilc"
    citation = "Spatial-domain P-type ILC (Ostafew et al., IROS 2013; arXiv:1902.00611)"
    BINS = 64
    KP_EY = 0.35
    KP_EPSI = 0.18
    LEAD_BINS = 2
    LIMIT = 0.25

    def begin_run(self, spec, seed):
        super().begin_run(spec, seed)
        self.table = np.zeros(self.BINS)
        self._reset_bins()

    def _reset_bins(self):
        self.sum_ey = np.zeros(self.BINS)
        self.sum_epsi = np.zeros(self.BINS)
        self.count = np.zeros(self.BINS)

    def act(self, obs, a_prior, info):
        b = int(info["s_frac"] * self.BINS) % self.BINS
        if self.training:
            self.sum_ey[b] += info["e_y"]
            self.sum_epsi[b] += info["e_psi"]
            self.count[b] += 1
        a = np.array(a_prior, dtype=np.float64)
        a[-1] = a[-1] + self.table[b]
        return a

    def end_lap(self, summary):
        valid = self.count > 0
        ey, epsi = np.zeros(self.BINS), np.zeros(self.BINS)
        ey[valid] = self.sum_ey[valid] / self.count[valid]
        epsi[valid] = self.sum_epsi[valid] / self.count[valid]
        self.table = np.clip(
            self.table
            - self.KP_EY * np.roll(ey, -self.LEAD_BINS)
            - self.KP_EPSI * np.roll(epsi, -self.LEAD_BINS),
            -self.LIMIT,
            self.LIMIT,
        )
        self._reset_bins()
