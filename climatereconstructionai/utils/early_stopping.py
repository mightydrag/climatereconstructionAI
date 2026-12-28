import copy

import numpy as np

from .. import config as cfg


class early_stopping():
    def __init__(self) -> None:

        self.lowest_loss = 1e10
        self.global_iter_best = 0
        self.best_model = None

        self.value_index = 0
        self.pat_index = 0

        self.criterion_diff = cfg.early_stopping_delta

        self.relative = True
        self.min_delta = cfg.early_stopping_delta

        self.patience = cfg.early_stopping_patience

        self.patience_ar = np.zeros((self.patience,))

        self.terminate = False
        self.best_loss = False
        # --early-stopping-mode: 'plateau' (default, original criterion: mean
        # relative improvement over the last `patience` checks < delta) or
        # 'best' (no new lowest validation loss for `patience` checks, the
        # usual early stopping of e.g. the Spain intercomparison)
        self.mode = getattr(cfg, "early_stopping_mode", None) or "plateau"
        self.checks_since_best = 0

    def eval_termination(self):
        delta = np.diff(self.patience_ar)

        if self.relative:
            delta = delta / self.patience_ar[1:]

        self.criterion_diff = self.min_delta + (delta).mean()

        if self.criterion_diff > 0:
            self.terminate = True
        else:
            self.terminate = False

    def update_patience_array(self, value):

        self.patience_ar[self.pat_index] = value

        if (self.pat_index + 1) % self.patience == 0:

            self.eval_termination()
            self.pat_index = self.patience - 2
            self.patience_ar = np.roll(self.patience_ar, -1)
        else:
            self.pat_index += 1

    def update_best_iter(self, value, global_iter, model_save=None):
        self.global_iter = global_iter
        if value < self.lowest_loss:
            self.lowest_loss = value
            self.global_iter_best = global_iter
            self.best_loss = True
            if model_save is not None:
                self.best_model = copy.deepcopy(model_save)
        else:
            self.best_loss = False

    STATE = ("lowest_loss", "global_iter_best", "value_index", "pat_index",
             "criterion_diff", "checks_since_best")

    def state_dict(self):
        """Everything except the best model itself (that is in best.pth)."""
        state = {k: getattr(self, k) for k in self.STATE}
        state["patience_ar"] = self.patience_ar.tolist()
        return state

    def load_state_dict(self, state):
        for k in self.STATE:
            setattr(self, k, state[k])
        if len(state["patience_ar"]) == self.patience:
            self.patience_ar = np.array(state["patience_ar"], dtype=float)
        else:       # --early-stopping-patience was changed: count anew
            self.pat_index = 0

    def update(self, value, global_iter, model_save=None):

        self.update_best_iter(value, global_iter, model_save=model_save)
        if self.mode == "best":
            # any lower validation loss counts as a new best (update_best_iter)
            if self.best_loss:
                self.checks_since_best = 0
            else:
                self.checks_since_best += 1
            self.criterion_diff = float(self.checks_since_best)
            self.terminate = self.checks_since_best >= self.patience
        else:
            self.update_patience_array(value)
