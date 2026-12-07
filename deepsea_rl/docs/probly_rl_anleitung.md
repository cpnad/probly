# `probly_rl` im eigenen Projekt nutzen

Eine Anleitung für die anderen Teams. `probly_rl` ist ein kleiner Baukasten: probly macht ein Netz unsicher, und
die Unsicherheit greift an einer von drei Stellen in deinen RL-Algorithmus ein. Alle Codebeispiele hier wurden
am 07.12. ausgeführt (mit kleinem Budget), außer wo es dabeisteht.

## Welche Andockstelle passt zu dir?

| Dein Projekt | Andockstelle | In `probly_rl` |
|---|---|---|
| diskrete Aktionen, DQN | **1 Aktionswahl:** dort handeln, wo das Q-Ensemble uneinig ist (UCB, Thompson) | `UncertaintyDQN` |
| beliebiger Algorithmus (PPO, SAC, …) | **2 Belohnung:** Bonus, wo ein Weltmodell unsicher ist | `probly_rl.sb3.WorldModelBonus` (ein Wrapper um die Umgebung) |
| SAC, stufenlose Aktionen | **2b Critic-Unsicherheit** in der Erkundung | `probly_rl.sb3.OptimisticSAC` |
| Fehler beim Erkunden sind teuer (Glukose, Landen, Roboter) | **3 Sicherheit:** bei großer Unsicherheit übernimmt ein bekannter Regler | `fallback=` in `UncertaintyDQN` oder `WorldModelBonus` |

Was wir dazu gemessen haben, steht am Ende unter [Was wir gelernt haben](#was-wir-gelernt-haben).

## Einrichten

`probly_rl` ist ein installierbares Paket (`pyproject.toml` in `deepsea_rl`). Es bringt `probly_contrib` mit, dort
liegen die Aktions-Decider, bis sie in probly selbst sind. Vorher muss probly aus dem Team-Fork installiert sein.

```sh
# 1. probly aus dem Fork (im Hauptordner des Repos)
pip install -e .
# 2. probly_rl, entweder aus dem ausgecheckten Branch deepsea ...
pip install -e "deepsea_rl[sb3]"
# ... oder direkt von GitHub, ohne den Branch auszuchecken:
pip install "probly-rl[sb3] @ git+https://github.com/cpnad/probly.git@deepsea#subdirectory=deepsea_rl"
# 3. Läuft es? (etwa 30 Sekunden)
python -m probly_rl
```

`[sb3]` installiert stable-baselines3 für Andockstelle 2 mit. Wer nur den DQN braucht, lässt es weg. Der
Selbsttest endet mit `probly_rl works`.

## Schnellstart: DQN mit probly auf einer Gymnasium-Umgebung

```python
import gymnasium as gym
from probly_rl import AgentConfig, UncertaintyDQN

env = gym.make("LunarLander-v3")
agent = UncertaintyDQN(
    env,
    eval_env=gym.make("LunarLander-v3"),
    config=AgentConfig.standard(total_steps=50_000),  # empfohlene Einstellung, siehe unten
    seed=0,
)
result = agent.learn()                     # trainiert und bewertet zwischendurch ohne Zufall
print(result.eval_steps, result.eval_returns)

obs, _ = env.reset(seed=1)
action, _ = agent.predict(obs)             # gierige Aktion (Mittel des Ensembles), wie bei stable-baselines3
agent.save("lander.pt")
agent = UncertaintyDQN.load("lander.pt", env)
```

- `AgentConfig.standard()` ist unser Standard: Ensemble aus 5 Q-Netzen mit Prior-Netzen, erst ε-greedy, dann
  Thompson + UCB, dazu Dueling, Prioritized Replay und εz-greedy.
- `learn()` gibt ein `RunResult` zurück, mit Bewertungen (`eval_steps`, `eval_returns`, je Mittel über
  `eval_episodes` Episoden ohne Zufall), Trainingsepisoden (`episode_returns`, `episode_ends`), der mittleren
  Unsicherheit (`sigma_mean`) und der Rechenzeit.
- `learn(steps=...)` trainiert in Teilen weiter, gleiches Ergebnis wie am Stück.

## Eigene Umgebung

Jede Gymnasium-Umgebung mit **diskreten Aktionen** geht direkt. Box-Beobachtungen werden flach gemacht, diskrete
(FrozenLake, Taxi) als One-Hot kodiert. Ohne Gymnasium reicht eine Klasse mit diesen Teilen:

```python
import numpy as np


class MeineUmgebung:
    name = "meine-umgebung"
    obs_dim = 4                 # Länge der Beobachtung
    n_actions = 3
    max_episode_steps = 200

    def reset(self, seed: int) -> np.ndarray:
        self.rng = np.random.default_rng(seed)
        self.t = 0
        return np.zeros(self.obs_dim, np.float32)

    def step(self, action: int):
        self.t += 1
        obs = self.rng.normal(size=self.obs_dim).astype(np.float32)
        reward = float(action == 2)
        terminated, truncated = False, self.t >= self.max_episode_steps
        return obs, reward, terminated, truncated
```

### Stufenlose Aktionen für DQN aufteilen

Hat deine Umgebung stufenlose Aktionen (`Box`), aber nur wenige sinnvolle Werte, legt `DiscretizeActions` sie in
ein Raster. Zum Beispiel SlideStop: Winkel und Tempo in −1 bis 1, 9 × 5 = 45 Schüsse.

```python
import gymnasium as gym
import numpy as np

from probly_rl.wrappers import DiscretizeActions

# SlideStop (nicht ausgeführt, pybullet fehlt hier): ShotEnv aus SlideStop/train_three_vs_three.py
# env = DiscretizeActions(ShotEnv(), [np.linspace(-1, 1, 9), np.linspace(-1, 1, 5)])
env = DiscretizeActions(gym.make("MountainCarContinuous-v0"), 5)   # 5 gleichmäßige Werte je Dimension
```

## Einstellungen automatisch wählen

`probly_rl.auto` schaut sich deine Umgebung kurz an (ein paar Episoden mit Zufallsaktionen, wenige Sekunden) und
wählt danach die Einstellungen, auf Basis des Standards. Zu jeder Wahl steht der Grund dabei:

```python
import gymnasium as gym

from probly_rl import UncertaintyDQN, auto

env = gym.make("LunarLander-v3")
cfg = auto.config(env, total_steps=50_000, verbose=True)   # druckt Messung, Wahl mit Begründung, Hinweise
agent = UncertaintyDQN(env, config=cfg)
```

Es misst die Größe von Beobachtung und Aktionen, die Episodenlänge und wie oft Zufall auf eine deutlich bessere
Belohnung stößt. Daraus folgen Takt des Zielnetzes, Start des Lernens, Puffergröße, Länge der ε-Phase (länger, wenn die Erkundung
schwer ist) und die Zahl der Bewertungsepisoden. Eigene Werte gehen vor: `auto.config(env, 50_000, beta=1.0)`.
Das Netz bleibt beim Standard (128 × 1). Ein großes Netz (256 × 2) war auf der Testreihe insgesamt nicht gesichert
besser, half auf MountainCar und Acrobot und schadete CartPole (T59). Bei großen Beobachtungen schlägt `auto` es
deshalb nur als Hinweis vor. Eine schnelle Suche über mehrere Kandidaten,
zum Beispiel das große Netz, ist als Stufe 2 geplant (T64).

## Die wichtigsten Einstellungen

Alles steht in `AgentConfig` (`probly_rl/config.py`, jedes Feld mit Kommentar). Für den Anfang reichen diese:

| Einstellung | Standard | Was sie macht |
|---|---|---|
| `total_steps` | 10.000 | Budget in Umgebungsschritten |
| `num_members` | 5 | Größe des Ensembles; 1 ergibt einen normalen DQN (zum Vergleich) |
| `prior_scale` | 3.0 | Gewicht der festen Prior-Netze; **nicht abschalten** (siehe unten) |
| `switch_frac` und `eps_decay_frac` | 0.3 | Anteil des Budgets mit ε-greedy, danach UCB bzw. Thompson + UCB |
| `beta` | 2.0 | Gewicht der Unsicherheit in UCB: Q̄ + β·σ |
| `hidden`, `layers` | 128, 1 | Netz; 256 und 2 hilft auf manchen Aufgaben (MountainCar, Acrobot), auf anderen nicht (CartPole, T59): ausprobieren |
| `lr`, `batch_size`, `gamma`, `target_update_steps`, `train_every` | 5e-4, 64, 0.99, 500, 1 | wie bei DQN |

Die Unsicherheitsquelle wählt `uncertainty=`: `"ensemble"` (Standard), `"subensemble"` (ein Rumpf, mehrere
Köpfe) oder `"dropout"` (MC-Dropout). Die Erkundung wählt `explore=`: `"switch"` (Standard: erst ε-greedy, dann
UCB), `"ucb"`, `"eps"`, `"thompson"`.

## Andockstelle 2: Bonus für PPO, SAC und andere

`WorldModelBonus` ist ein Wrapper um die Umgebung. Ein probly-Ensemble lernt, den nächsten Zustand
vorherzusagen. Wo es uneinig ist, gibt es einen Bonus auf die Belohnung. Der Algorithmus bleibt unverändert.

```python
import gymnasium as gym
from stable_baselines3 import PPO

from probly_rl.sb3 import WorldModelBonus

env = WorldModelBonus(gym.make("MountainCar-v0"), beta=0.05, warmup=1_000, decay_steps=50_000, seed=0)
model = PPO("MlpPolicy", env, seed=0).learn(100_000)
env.training = False     # zum Bewerten: kein Bonus, keine neuen Daten
```

`info` enthält je Schritt `bonus`, `sigma` und die ursprüngliche Belohnung `env_reward`.

Für SAC mit stufenlosen Aktionen gibt es Optimistic Actor-Critic. Die Unsicherheit der Critics verschiebt die
Erkundung:

```python
from probly_rl.sb3 import OptimisticSAC

model = OptimisticSAC("MlpPolicy", gym.make("MountainCarContinuous-v0"), policy_kwargs={"n_critics": 2}, seed=0)
model.learn(50_000)
```

## Andockstelle 3: Sicherheits-Fallback

Ein bekannter Regler übernimmt, wenn der Agent zu unsicher ist. Bei `UncertaintyDQN` übergibst du den Regler als
Funktion `Beobachtung -> Aktion`. Er greift, wenn σ der gewählten Aktion über dem `fallback_quantile` der
zuletzt gesehenen σ liegt (Standard 0.9, also in etwa 10 % der Schritte).

> **Was wir gemessen haben (T57, LunarLander, 20 Seeds):** Der Regler hilft vor allem **im Test**
> (`fallback_eval=True`) und vor allem DQN ohne probly (0.96 statt 0.77). Dem Standard schadet er, wenn er nur im
> Training eingreift (−0.07 statt 0.46). Der Fallback nach σ war dort nicht besser als ein zufälliger mit gleicher
> Rate. Außerdem wandert die Schwelle, wenn σ im Training wächst (27.6 % statt 10 % Eingriffe). Prüfe deshalb
> immer gegen `fallback_rule="random"`.

```python
import gymnasium as gym
import numpy as np
from gymnasium.envs.box2d.lunar_lander import heuristic

from probly_rl import AgentConfig, UncertaintyDQN


class _Diskret:  # heuristic() fragt env.unwrapped.continuous
    class unwrapped:
        continuous = False


def regler(obs):
    return int(heuristic(_Diskret, np.asarray(obs, dtype=np.float64)))


agent = UncertaintyDQN(
    gym.make("LunarLander-v3"),
    eval_env=gym.make("LunarLander-v3"),
    config=AgentConfig.standard(total_steps=50_000, fallback_quantile=0.9, fallback_eval=False),
    fallback=regler,
    seed=0,
)
result = agent.learn()
print(result.fallback_steps)    # wie oft der Regler im Training gehandelt hat
```

- `fallback_eval=True` lässt den Regler auch bei der Bewertung eingreifen. `result.fallback_eval_rate` zeigt
  dann, wie oft.
- `fallback_rule="random"` lässt den Regler mit derselben Rate zufällig eingreifen. Das ist die Kontrolle, ob
  die Unsicherheit die richtigen Momente findet. Sie geht auch mit einem einzelnen Netz (`num_members=1`).
- `WorldModelBonus` hat denselben Fallback (`fallback=regler, fallback_quantile=0.95`), dort mit der
  Unsicherheit des Weltmodells.

## Eigene Teile einsetzen

```python
from torch import nn

from probly_rl import UncertaintyDQN

# eigenes Netz: Modul oder Funktion (obs_dim, n_actions) -> Modul; jedes Mitglied bekommt eine frische Kopie
netz = lambda obs_dim, n_actions: nn.Sequential(nn.Linear(obs_dim, 64), nn.ReLU(), nn.Linear(64, n_actions))
agent = UncertaintyDQN(env, net=netz)

# eigene Erkundungsregel: bekommt die probly-Stichprobe der Q-Werte (1, Aktionen, Mitglieder)
def vorsichtig(sample):
    q = sample.tensor
    return (q.mean(-1) - q.std(-1)).argmax(-1)       # LCB: lieber sicher als neugierig

agent = UncertaintyDQN(env, explore=vorsichtig)
```

Eine weitere probly-Methode kommt als Adapter dazu (`probly_rl.adapters.UncertaintyAdapter`, Beispiel im Test
`test_register_custom_adapter_in_a_few_lines` in `tests/test_probly_rl.py`) und wird mit
`register_adapter("name", baue_adapter)` angemeldet.

## Häufige Fehler

| Meldung oder Beobachtung | Ursache und Abhilfe |
|---|---|
| `ModuleNotFoundError: probly_contrib` | Nur den Ordner `probly_rl` kopiert. Besser das Paket installieren (siehe Einrichten). |
| `Only discrete action spaces are supported` | Stufenlose Aktionen: `DiscretizeActions` davor, oder Andockstelle 2 mit PPO/SAC. |
| `Observation space ... is not supported` | Beobachtung als `Dict` oder `Tuple`: vorher `gymnasium.wrappers.FlattenObservation`. |
| Der Agent lernt nichts | Zu wenig Budget, oder die Belohnungen sind sehr groß oder sehr klein. Mit `num_members=1` (normaler DQN) gegenprüfen. Die Voreinstellungen sind auf kleine Netze ausgelegt; für größere Aufgaben `hidden=256, layers=2` ausprobieren. |
| Viel langsamer als DQN | Das Ensemble rechnet 5 Netze. `uncertainty="subensemble"` ist billiger (ein Rumpf, mehrere Köpfe). |
| Die Unsicherheit schadet (z. B. Abstürze beim Landen) | Gezielte Erkundung lohnt nicht, wo Fehler teuer sind. `beta` kleiner oder normaler DQN (`num_members=1`). Ein Regler hilft im Test (Andockstelle 3, `fallback_eval=True`), im Training hat er dem Standard in T57 geschadet. |

## Fair vergleichen

- **Immer gegen dasselbe ohne probly:** `num_members=1` gibt einen normalen DQN mit denselben Einstellungen.
- **Mehrere Seeds.** RL streut stark. Mit 3 Seeds wählt man vor allem Glück (das hat unser Tuning gezeigt, T16).
  Mindestens 10, für eine Aussage eher 20 bis 40.
- **Bewertung ohne Zufall auf festen Startzuständen.** Das macht `learn()` von selbst (`eval_points` Punkte, je
  `eval_episodes` Episoden auf den Seeds 10000 ff.).
- **Mehrere Umgebungen**, normiert und als IQM mit Bootstrap-Intervall zusammengefasst: `deepsea_rl/suite.py`
  macht das für unsere sechs Umgebungen und lässt sich um eigene erweitern (`envs.py`, `REFERENCES` in `suite.py`).

## Was wir gelernt haben

| Befund | Zahl | Protokoll |
|---|---|---|
| Prior-Netze sind nötig. Ohne sie fällt σ zusammen. | Deep Sea 15×15: 22/30 mit, 7/30 ohne | T4 |
| Erst ε-greedy, dann UCB ist robuster als UCB von Anfang an. | Deep Sea 10×10: 28/30 gegen 19/30 (ohne Prior) | T4 |
| Bei DQN wirkt die Unsicherheit besser in der Aktionswahl als als Bonus. | 21/30 gegen 5/30 | T7 |
| Bei PPO wirkt der Bonus. | 9/10 statt 2/10 | T33 |
| Unsicherheit hilft beim Finden seltener Belohnungen. | Deep Sea ab 20×20: DQN 0/40, Standard 32/40 | T12 |
| Bei guten Einstellungen hilft probly weiter, aber weniger. | +0.14 [+0.08, +0.23] | T54 |
| Wo Fehler beim Erkunden teuer sind, schadet Unsicherheit. | LunarLander 0.26 gegen 0.77; der Lander stürzt ab | T54, T56 |
| σ in der Replay-Priorität bringt nichts. | +0.00 [−0.07, +0.08] | T41 |
| Ein β für alle Umgebungen gibt es nicht; die ε-Phase ist der robuste Weg. | – | T25 |

Fragen und Hinweise gern im Branch `deepsea`. Alle Protokolle: `deepsea_rl/docs/versuche/`.
