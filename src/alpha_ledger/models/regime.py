"""Market regime detector: a two-state Gaussian hidden Markov model on the
market's daily return and log variance.

The leakage trap here is easy to fall into. hmmlearn's ``predict_proba`` runs
the forward-backward algorithm, so the state probability it gives for day t
uses data from *after* t (it is a smoothed estimate). For a trading signal we
need the *filtered* probability, which uses data up to t only. This module
fits the HMM parameters on the training window and then runs its own forward
pass to produce filtered probabilities.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal


def _obs(market: pd.DataFrame) -> np.ndarray:
    return np.column_stack([market["r1"].to_numpy(), np.log(market["var_d"].to_numpy())])


class RegimeHMM:
    def __init__(self, n_states: int = 2, seed: int = 0):
        self.n_states, self.seed = n_states, seed

    def fit(self, market: pd.DataFrame) -> RegimeHMM:
        from hmmlearn.hmm import GaussianHMM

        X = _obs(market.dropna(subset=["r1", "var_d"]))
        self.mu_, self.sd_ = X.mean(0), X.std(0)
        hmm = GaussianHMM(self.n_states, covariance_type="full", n_iter=200, random_state=self.seed)
        hmm.fit((X - self.mu_) / self.sd_)
        self.hmm = hmm
        # Label the state with the higher mean log variance as "high vol".
        self.high_ = int(np.argmax(hmm.means_[:, 1]))
        return self

    def filtered_high_prob(self, market: pd.DataFrame) -> pd.Series:
        """P(high-vol state at t | observations up to t), for each row."""
        m = market.dropna(subset=["r1", "var_d"])
        X = (_obs(m) - self.mu_) / self.sd_
        A, pi = self.hmm.transmat_, self.hmm.startprob_
        dens = np.column_stack(
            [
                multivariate_normal(self.hmm.means_[k], self.hmm.covars_[k]).pdf(X)
                for k in range(self.n_states)
            ]
        )
        alpha = np.zeros_like(dens)
        a = pi * dens[0]
        alpha[0] = a / a.sum()
        for t in range(1, len(X)):
            a = (alpha[t - 1] @ A) * dens[t]
            s = a.sum()
            alpha[t] = a / s if s > 0 else alpha[t - 1] @ A
        return pd.Series(alpha[:, self.high_], index=m.index).reindex(market.index)
