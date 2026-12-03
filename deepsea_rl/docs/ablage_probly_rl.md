# Vorschlag: Wohin mit `probly_rl`? (T2)

Stand 03.12. Zum Besprechen mit dem Team, spätestens am 21.12. Gehört zu T2 in
[`TODO.md`](../TODO.md) und I25 in [`IDEEN.md`](../IDEEN.md).

**Kurz:** `probly_rl` als eigenes, installierbares Paket auf oberster Ebene des Team-Forks ablegen
(`probly_rl/` neben `src/`, auf `main` des Forks). Die Decider gehen getrennt davon in probly selbst
(T8, Branch `decider-action`). Dann importieren alle Teilprojekte `from probly_rl import UncertaintyDQN`
gleich, und `deepsea_rl` wird ein Nutzer unter mehreren.

## Ausgangslage

| Was | Wo heute |
|---|---|
| `probly_rl` (DQN mit probly-Unsicherheit, Adapter, Replay, `sb3.py` mit `WorldModelBonus` und `OptimisticSAC`) | `deepsea_rl/probly_rl/`, nur auf Branch `deepsea`, etwa 1.100 Zeilen |
| Aktions-Decider (UCB, Thompson, IDS, ...) | Prototyp `deepsea_rl/probly_contrib/`; für probly vorbereitet im Branch `decider-action` |
| Glukose-Teilprojekt | eigener Ordner `glucose_rl/` auf oberster Ebene, Branch `simglucose` |
| RL-Demo der probly-Betreuenden | `experiments/rl_uncertainty/` auf `main` (eigener DQN, eigene Umgebungen) |
| Prüfungen | `deepsea_rl/` ist von Pre-commit und ty ausgenommen (eigene Abhängigkeiten) |

## Geprüft am 03.12.

- **`probly_rl` hängt nicht vom Rest von `deepsea_rl` ab.** Nach dem Kopieren in einen leeren Ordner
  laufen `UncertaintyDQN` mit dem Standard auf `gym.make("CartPole-v1")` und der Import von
  `probly_rl.sb3`. Abhängigkeiten: probly, torch, numpy; gymnasium für `GymnasiumEnv`;
  stable-baselines3 nur für `sb3.py`.
- **Die Decider wechseln von selbst.** `probly_rl/agent.py` importiert sie aus `probly.decider`, wenn es
  sie dort gibt, sonst aus `probly_contrib`. Die Namen im Branch `decider-action` sind dieselben.
- **Die alten Tests hängen an `deepsea_rl`.** `test_probly_rl.py` und `test_sb3.py` nutzen
  `envs.make_env` und `agents`. **Erledigt 03.12. abends:** `tests/test_probly_rl_standalone.py` prüft
  `probly_rl` mit einer eigenen kleinen Umgebung, prüft, dass `probly_rl` nichts aus den Versuchen
  importiert, und startet einen Lauf aus einem Ordner, der nur `probly_rl` enthält.
- **Der Standard ist jetzt eine Zeile.** `AgentConfig.standard()` (Werte in `STANDARD_SETTINGS`);
  `ens_rainbow` nutzt dieselben Werte und rechnet bitgleich wie vorher (CartPole und Deep Sea geprüft).

## Möglichkeiten

| | Ablage | Dafür | Dagegen |
|---|---|---|---|
| A | bleibt in `deepsea_rl/` | keine Arbeit | andere müssten den Deep-Sea-Ordner mitnehmen; liegt nur auf Branch `deepsea` |
| **B** | **`probly_rl/` oben im Fork, eigenes `pyproject.toml`, auf `main`** | **ein Import für alle; wie `glucose_rl/`; Extras für SB3; `deepsea_rl` und `glucose_rl` hängen beide daran** | **Umzug, eigene Tests, jemand pflegt es** |
| C | `experiments/probly_rl/` | passt zur Ordnung von probly (`experiments/rl_uncertainty`) | `experiments/` ist für Demos ohne Paket gedacht; Importe über Pfade |
| D | in probly selbst (`probly.rl`) | ein Paket | Agenten gehören nicht zum Umfang von probly; Prüfungen von probly (ty, Backend-Namen) für RL-Code; dauert. Nur die Decider passen dorthin (T8) |

**Empfehlung: B**, mit den Decidern getrennt in probly (D nur für die Decider).

## Was B bedeutet

1. `deepsea_rl/probly_rl/` nach `probly_rl/probly_rl/` verschieben, dazu `probly_rl/pyproject.toml`
   (Name `probly-rl`, Abhängigkeiten probly, torch, numpy, gymnasium; Extra `sb3` mit
   stable-baselines3). Installation: `pip install -e probly_rl` bzw. `pip install -e "probly_rl[sb3]"`.
2. ~~Eigene Tests mit einer kleinen Umgebung~~ erledigt: `tests/test_probly_rl_standalone.py` wandert
   mit. Die übrigen Tests in `deepsea_rl` bleiben für die Versuche.
3. `deepsea_rl` installiert `probly_rl` aus dem Ordner darüber; vorher und nachher einen Lauf aus T42
   bitgleich nachrechnen.
4. ~~Den Standard als Voreinstellung anbieten~~ erledigt: `AgentConfig.standard()`.
5. `probly_contrib` als Rückfall behalten, bis der Decider-PR in probly ist; danach entfernen.
6. Wie bei `deepsea_rl` vom Pre-commit des Hauptrepos ausnehmen oder eigene Prüfung einrichten.

Was bleibt, ist das Verschieben selbst mit `pyproject.toml` und dem Nachrechnen danach: etwa eine Stunde.

## Fragen an das Team

- Auf welchen Branch kommt es: `main` des Forks (`cpnad/probly`) oder ein gemeinsamer Branch?
- Wer pflegt `probly_rl`, und wie werden Änderungen abgestimmt (PR mit Review)?
- **JaxAtari:** `probly_rl` ist reines torch. Reicht das, oder braucht das Teilprojekt eine JAX-Fassung?
- Aktionen diskret oder stufenlos, welcher Algorithmus? Diskret: `UncertaintyDQN`; stufenlos oder
  PPO/SAC: `WorldModelBonus` und `OptimisticSAC` aus `probly_rl.sb3` (T1 fragt dasselbe).
- Glukose: `WorldModelBonus` kann den eigenen Wrapper ersetzen (T7); Regler-Rate gegen Aktion und
  Gauß-Ausgabe noch offen.
