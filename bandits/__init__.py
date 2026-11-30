"""Multi-armed bandits for banner testing (Problem C)."""
from .envs import NoveltyDecay, StationaryBernoulli, WeekendEffect
from .policies import (ABTestThenShip, DiscountedTS, EpsilonDecay, EpsilonGreedy, Oracle,
                       ThompsonSampling, UCB1, Uniform)
from .simulate import SimResult, make_checkpoints, simulate

__all__ = [
    "StationaryBernoulli", "NoveltyDecay", "WeekendEffect",
    "Uniform", "Oracle", "ABTestThenShip", "EpsilonGreedy", "EpsilonDecay", "UCB1",
    "ThompsonSampling", "DiscountedTS", "simulate", "SimResult", "make_checkpoints",
]
