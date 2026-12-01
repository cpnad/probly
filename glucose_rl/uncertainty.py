"""Unsicherheitsschätzung mit probly.

Idee: Ein probabilistisches Dynamikmodell sagt für (Beobachtung, Aktion) die
Änderung des CGM-Werts im nächsten Schritt als Normalverteilung (mean, var) voraus.
probly macht daraus ein unsicherheitsbewusstes Modell, entweder als
  - Deep Ensemble (``probly.method.ensemble``) oder
  - MC-Dropout     (``probly.method.dropout``).

Die Vorhersage wird mit ``probly.representer`` in eine Stichprobe von
Verteilungen umgewandelt und mit ``probly.quantification`` zerlegt in
  - aleatorische Unsicherheit (Rauschen in Sensor/Patient, nicht reduzierbar)
  - epistemische Unsicherheit (Modellwissen fehlt, durch mehr Daten reduzierbar)

Die epistemische Unsicherheit steuert dann das RL-Training
(Explorations-Bonus, Sicherheits-Fallback), siehe ``wrappers.py``.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from probly.method import dropout, ensemble
from probly.quantification import SecondOrderVarianceDecomposition, decompose
from probly.representer import representer

from .env import BG_SCALE


@dataclass
class UncertaintyConfig:
    method: str = "ensemble"  # "ensemble" | "dropout"
    num_members: int = 5  # Ensemble-Größe
    dropout_p: float = 0.1
    num_samples: int = 20  # Vorwärtsdurchläufe bei MC-Dropout
    decomposition: str = "variance"  # "variance" | "entropy"
    hidden: int = 64
    lr: float = 1e-3
    batch_size: int = 256
    buffer_size: int = 200_000
    device: str = "cpu"


class GaussianDynamicsNet(nn.Module):
    """Sagt (mean, var) der normierten CGM-Änderung voraus.

    Rückgabe als Tupel (mean, var) -> probly erkennt das als Gauß-Prädiktor.
    """

    def __init__(self, in_dim: int, hidden: int = 64) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.mean = nn.Linear(hidden, 1)
        self.var = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.body(x)
        return self.mean(h), F.softplus(self.var(h)) + 1e-6


class TransitionBuffer:
    """Ringpuffer für (Beobachtung, Aktion) -> CGM-Änderung."""

    def __init__(self, in_dim: int, capacity: int) -> None:
        self.x = np.zeros((capacity, in_dim), dtype=np.float32)
        self.y = np.zeros((capacity, 1), dtype=np.float32)
        self.capacity = capacity
        self.ptr = 0
        self.size = 0

    def add(self, x: np.ndarray, y: float) -> None:
        self.x[self.ptr] = x
        self.y[self.ptr] = y
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        idx = rng.integers(0, self.size, size=n)
        return self.x[idx], self.y[idx]


class UncertaintyEstimator:
    """Kapselt Dynamikmodell, probly-Transformation, Training und Quantifizierung."""

    def __init__(self, obs_dim: int, act_dim: int, cfg: UncertaintyConfig, seed: int = 0) -> None:
        self.cfg = cfg
        self.in_dim = obs_dim + act_dim
        self.device = torch.device(cfg.device)
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        base = GaussianDynamicsNet(self.in_dim, cfg.hidden)
        if cfg.method == "ensemble":
            self.model = ensemble(
                base,
                num_members=cfg.num_members,
                reset_params=True,
                predictor_type="gaussian_distribution_predictor",
            )
            self.representer = representer(self.model)
        elif cfg.method == "dropout":
            self.model = dropout(base, p=cfg.dropout_p, predictor_type="gaussian_distribution_predictor")
            self.representer = representer(self.model, num_samples=cfg.num_samples)
        else:
            hint = difflib.get_close_matches(str(cfg.method), ["ensemble", "dropout"], n=1)
            tip = f" Meintest du {hint[0]!r}?" if hint else ""
            raise ValueError(f"Unbekannte Methode: {cfg.method!r} (erlaubt: 'ensemble', 'dropout').{tip}")

        self.model.to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.lr)
        self.buffer = TransitionBuffer(self.in_dim, cfg.buffer_size)
        self.num_updates = 0
        # Referenzwerte der epistemischen Unsicherheit (für Normierung / Quantil-Schwelle)
        self.epistemic_history: list[float] = []

    # ------------------------------------------------------------------ #
    # Daten
    # ------------------------------------------------------------------ #
    @staticmethod
    def make_input(obs: np.ndarray, action: np.ndarray) -> np.ndarray:
        return np.concatenate([np.asarray(obs, np.float32).ravel(), np.asarray(action, np.float32).ravel()])

    @staticmethod
    def make_target(cgm_before: float, cgm_after: float) -> float:
        return (cgm_after - cgm_before) / BG_SCALE * 10.0  # normierte Änderung, Größenordnung ~1

    def add_transition(self, obs, action, cgm_before: float, cgm_after: float) -> None:
        self.buffer.add(self.make_input(obs, action), self.make_target(cgm_before, cgm_after))

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    def train(self, gradient_steps: int) -> float | None:
        """Trainiert das Dynamikmodell mit Gauß-NLL. Gibt den mittleren Loss zurück."""
        if self.buffer.size < self.cfg.batch_size:
            return None
        self.model.train()
        losses = []
        for _ in range(gradient_steps):
            if self.cfg.method == "ensemble":
                # Jedes Mitglied bekommt einen eigenen Minibatch (Bootstrap-Effekt -> Diversität)
                loss = 0.0
                for member in self.model:
                    x, y = self._batch()
                    mean, var = member(x)
                    loss = loss + F.gaussian_nll_loss(mean, y, var)
                loss = loss / len(self.model)
            else:
                x, y = self._batch()
                mean, var = self.model(x)  # Dropout ist im train()-Modus aktiv
                loss = F.gaussian_nll_loss(mean, y, var)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            losses.append(loss.item())
        self.num_updates += gradient_steps
        self.model.eval()
        return float(np.mean(losses))

    def _batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        x, y = self.buffer.sample(self.cfg.batch_size, self.rng)
        return (
            torch.as_tensor(x, dtype=torch.float32, device=self.device),
            torch.as_tensor(y, dtype=torch.float32, device=self.device),
        )

    @property
    def is_ready(self) -> bool:
        return self.num_updates > 0

    # ------------------------------------------------------------------ #
    # Quantifizierung (probly)
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def quantify(self, x: np.ndarray) -> dict[str, np.ndarray]:
        """Gibt total/aleatorisch/epistemisch für einen Batch von Eingaben (N, in_dim) zurück."""
        xt = torch.as_tensor(np.atleast_2d(x), dtype=torch.float32, device=self.device)
        self.model.eval()
        out = self.representer.represent(xt)
        if self.cfg.decomposition == "variance":
            d = SecondOrderVarianceDecomposition(out)
        else:
            d = decompose(out)
        return {
            "total": d.total.reshape(-1).cpu().numpy(),
            "aleatoric": d.aleatoric.reshape(-1).cpu().numpy(),
            "epistemic": d.epistemic.reshape(-1).cpu().numpy(),
        }

    def quantify_single(self, obs, action) -> dict[str, float]:
        res = self.quantify(self.make_input(obs, action)[None])
        return {k: float(v[0]) for k, v in res.items()}

    def refresh_reference(self, n: int = 2048) -> None:
        """Berechnet die epistemische Unsicherheit auf zufälligen Pufferdaten neu.

        Dient als Referenz für Normierung des Bonus und die Quantil-Schwelle des Fallbacks.
        """
        if self.buffer.size == 0:
            return
        x, _ = self.buffer.sample(min(n, self.buffer.size), self.rng)
        self.epistemic_history = self.quantify(x)["epistemic"].tolist()

    def reference_stats(self, quantile: float) -> tuple[float, float]:
        """(Mittelwert, Quantil) der Referenz-Unsicherheit."""
        if not self.epistemic_history:
            return 1.0, float("inf")
        arr = np.asarray(self.epistemic_history)
        return float(arr.mean()), float(np.quantile(arr, quantile))

    # ------------------------------------------------------------------ #
    def save(self, path: str) -> None:
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "cfg": self.cfg.__dict__,
                "in_dim": self.in_dim,
                "epistemic_history": self.epistemic_history,
            },
            path,
        )

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["state_dict"])
        self.epistemic_history = ckpt.get("epistemic_history", [])
        self.num_updates = max(self.num_updates, 1)
        self.model.eval()
