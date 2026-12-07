# Ideen

Alles, was man noch versuchen oder einbauen könnte, nach Thema. Jede Idee hat eine Nummer (I…) und
nennt ihre Todos (T…) in [`TODO.md`](TODO.md). „Noch kein Todo“ heißt: lohnt sich vielleicht, ist aber
noch nicht eingeplant.

## Ergebnisse absichern

- **I1 Aussagekraft auf 15×15.** Bei 22/30 gegen 18/30 hat der Fisher-Test mit 30 Seeds nur etwa 14 %
  Power. Für 80 % braucht es etwa 200 bis 250 Seeds pro Variante (simuliert). → T5
- **I2 Größeres Budget auf 15×15.** Bootstrapped DQN + Prior steigt am Ende noch. Holt es mit mehr
  Schritten auf? → T10
- **I3 Braucht es den Wechsel ε → UCB mit Prior noch?** `ens_ucb_prior` ist eingebaut, aber noch nicht
  auf 30 Seeds gelaufen. Betrifft genau den Teil, der als neu gilt. → T4
- **I4 Mehrere Karten.** Deep Sea lief bisher immer mit `mapping_seed = 42`. → T9
- **I5 Skalierung.** Deep Sea 20×20 und die Kurve „Schritte bis gelöst“ gegen N, die klassische
  Abbildung für tiefe Exploration. → T12, erledigt (dazu T48, T49, T51)
- **I6 Ablationen.** β, Umschaltzeitpunkt, K, Bootstrap-Masken, Stärke des Priors, eigenes Target pro
  Mitglied. → T15
- **I7 Gleiches Tuning für alle.** Bisher ist keine Variante getuned. → T16, erledigt 05.12.: gleiches Tuning ändert nichts, Standard − DQN bleibt +0.47
- **I8 Regret und IQM.** Kumulierter Regret wie in bsuite, IQM mit Konfidenzintervallen für Returns. → T18
- **I39 Testreihe statt nur Deep Sea.** Der DQN-Baustein soll in vielen Umgebungen funktionieren. Jede
  Verbesserung muss den Gesamtwert über mehrere Umgebungen heben und darf keine deutlich verschlechtern.
  Deep Sea beantwortet nur die Frage nach tiefer Exploration. → T24

## Verstehen und erklären

- **I9 σ mit dem echten Fehler vergleichen.** Q* ist für Deep Sea bekannt. Ist σ dort groß, wo |Q̄ − Q*|
  groß ist? → T11
- **I10 Andere Kodierung der Eingabe.** One-Hot gegen (Zeile, Spalte). Mit Koordinaten verallgemeinern
  die Netze stärker, σ sollte schneller schrumpfen. Noch kein Todo.
- **I11 Bandit-Test vorab.** UCB mit probly-σ auf einem einfachen Banditen mit bekanntem Regret, um σ
  und β zu prüfen. Noch kein Todo.
- **I12 Agent zeigen.** Gespeicherten Agenten abspielen oder eine interaktive Lernkurve mit Besuchen und
  σ im Raster. Speichern geht schon (`agent.save`). Noch kein Todo.

## Methode verbessern

- **I13 Unsicherheit ins Target.** r + γ·max [Q(s′) + β·σ(s′)], damit UCB weiter als einen Schritt
  schaut (Uncertainty Bellman Equation). Der Agent lernt so, wie viel Unbekanntes eine Aktion in
  Zukunft erschließt. → T22
- **I14 n-Schritt-Returns.** Die Belohnung und der Bonus aus I13 kommen schneller am Start an. → T23
- **I15 Adaptiv umschalten, β normalisieren.** Umschalten nach der ersten Belohnung statt fest bei
  30 %, β unabhängig von der Belohnungsskala. Der Glukose-Wrapper normiert σ schon (Mittelwert der
  Referenz-Unsicherheit) und begrenzt es; das lässt sich übernehmen. Voraussetzung dafür, dass eine
  Einstellung in allen Umgebungen passt. → T25
- **I16 Explorations-Bonus auf die Belohnung.** σ als zusätzliche Belohnung statt nur in der
  Aktionswahl. Aus dem Meeting: „Rewardfunktionen anhand von Exploration anbieten“. Der Branch
  `simglucose` hat dafür schon einen Gymnasium-Wrapper. → T7
- **I35 Wo wirkt die Unsicherheit besser?** In der Aktionswahl (UCB) oder als Bonus auf die Belohnung?
  Deep Sea kann das sauber beantworten, im Team gibt es den Vergleich noch nicht. Beim Bonus fließt σ
  über die Returns mehrere Schritte zurück, bei UCB nicht. → T7
- **I37 Den Glukose-Wrapper verallgemeinern.** Er ruft glukose-eigene Funktionen auf. Nötig sind ein
  Schätzer, der für jede Umgebung aus (Zustand, Aktion) den nächsten Zustand vorhersagt, und der
  Fallback-Regler als Parameter. → T7, T26
- **I17 Vielfalt im Ensemble fördern.** Ein Zusatzterm im Loss schiebt die Mitglieder auseinander
  (Repulsive Ensembles). Noch kein Todo.
- **I18 Replay nach Unsicherheit.** Erfahrungen mit großem σ öfter ziehen. Noch kein Todo.
- **I38 Weltmodell mit probly: die Zukunft vorhersagen.** Ein Ensemble lernt aus (s, a) den nächsten
  Zustand und die Belohnung. Nutzen: (a) Uneinigkeit der Modelle als Explorations-Bonus, wie im
  Glukose-Teil; (b) Vorausschauen: jede Aktion ein paar Schritte im Kopf durchspielen; (c) Dyna: aus
  vorgestellten Übergängen zusätzlich lernen. Große Ansätze wie MuZero oder Dreamer sind bis Februar
  zu viel. → T26, T27

### Universeller und schneller (07.12., nach T54, T56 und den neuen Branches)

Der Agent weiß nicht, wann er nicht erkunden sollte (LunarLander, T54/T56). Die Einstellungen wiegen mehr als
probly (T54). Er ist etwa 8-mal so langsam wie DQN. Er schaut nur einen Schritt voraus. Er trennt Rauschen nicht
von Unwissen. Daraus:

- **I51 Erkundung, die sich selbst einstellt.** Ein kleiner Bandit wählt je Episode die Stärke der Erkundung
  (z. B. β ∈ {0, 0.5, 2}, β = 0 heißt dem Mittel folgen) und lernt aus den Returns, welche sich lohnt, wie der
  Meta-Controller in Agent57. Auf LunarLander sollte er die Erkundung herunterdrehen, auf Deep Sea hoch. → T58
  *Geprüft 07.12.: wählt sinnvoll, hilft aber nicht (−0.06, mit Zoo-Einstellungen −0.26).*
- **I52 Bessere Voreinstellungen.** Netz 256×256, Batch 128, Target alle 250 Schritte, Training alle 4 Schritte
  mit 4 Updates, wie im rl-baselines3-zoo für Acrobot und LunarLander, als ein Standard für alle Umgebungen.
  Später vielleicht automatisch nach Größe der Beobachtung und Budget. → T59
  *Geprüft 07.12.: +0.07 nicht gesichert, je nach Aufgabe besser oder schlechter; Kandidat für die Suche in T64.*
- **I53 Ensemble in einem Rechenschritt.** Die Mitglieder als ein Netz mit gestapelten Gewichten
  (`torch.func.stack_module_state` und `vmap`), dazu mehrere Umgebungen parallel wie bei PQN. Erwartet 3- bis
  5-mal schneller. → T60
- **I54 Neugier mit Weitblick.** Ein eigener Wertkopf für die Unsicherheit als Belohnung, getrennt von den echten
  Werten, wie im Atari-Branch (dort erster Schlüssel in Montezuma 7/8). Anders als I13: die echten Werte bleiben
  unverfälscht. → T61
- **I55 Mehr Prüfsteine.** MinAtar (kleine Atari-Spiele, schnell) und MiniGrid (seltene Belohnungen, Labyrinthe)
  in die Testreihe, damit „universell“ belegt ist. → T62
- **I56 Subensemble mit normierter Uneinigkeit.** Unser Subensemble verlor σ, sobald UCB übernahm (T3). Der
  Atari-Branch normiert die Uneinigkeit durch ihre laufende Streuung, dann bremst schrumpfendes σ die Erkundung
  nicht. Mit großen Netzen (I52) wird das Subensemble der billige Weg zu vielen Köpfen. → T63
- Rauschen und Unwissen trennen gibt es schon als I21 (→ T13).

## Unsicherheitsquellen aus probly

- **I19 Subensemble mit mitlernendem Rumpf.** probly's `subensemble` friert den Rumpf ein. Das Meeting
  wünscht „3 Köpfe mit einem Backbone, mit gleichem Modell lernen“, also einen Rumpf, der mitlernt.
  Billiger als ein Ensemble. → T3
  *Eingebaut 02.12.: `train_backbone=True` holt den Rumpf aus probly's eingefrorener Hülle; dazu ein
  fester Prior je Kopf auf der Eingabe (nicht auf dem Rumpf, sonst verändert er sich mit). Darauf kann
  später Q/Q⁺ in getrennten Kopfgruppen aufbauen (I40).*
- **I40 Q und Q⁺ in getrennten Köpfen.** Aus dem Versuch „Blick in die Zukunft“: Der Bonus im Target
  schadet, weil auch die gierige Bewertung auf den optimistischen Werten läuft. Idee: Subensemble mit
  mitlernendem Rumpf und 2K Köpfen; K Köpfe lernen Q (ohne Bonus, für Bewertung und σ), K Köpfe lernen
  Q⁺ (mit Bonus κ·σ, für die Aktionswahl beim Erkunden). → T3, T22
- **I20 Weitere Methoden.** BatchEnsemble, Masksembles, Laplace, SNGP, DDU als Adapter. Frage: Welche
  Methode liefert die nützlichste Unsicherheit pro Rechenzeit? → T17
- **I21 Aleatorisch und epistemisch trennen.** Mitglieder geben Mittelwert und Varianz aus (`het_net`)
  oder Quantile (QR-DQN). Aus dem Meeting: „epistemisch minus aleatorisch“. Weiter gedacht:
  Information-Directed Sampling. Das Glukose-Dynamikmodell macht das schon mit Gauß-Ausgaben
  (`predictor_type="gaussian_distribution_predictor"`); als Vorlage nutzen. → T13
- **I22 Andere Dropout-Raten.** MC-Dropout mit p = 0.1 war nicht besser als DQN. Eine höhere Rate
  vergrößert σ, ändert aber nicht, dass es mit mehr Daten kaum schrumpft. Noch kein Todo.
- **I23 Credal Sets und Kalibrierung.** Intervall pro Aktion mit probly's Credal-Methoden; prüfen, ob σ
  kalibriert ist. Noch kein Todo.
- **I36 Prior-Netze für das Glukose-Dynamikmodell.** Auf Deep Sea fiel σ ohne Prior zusammen
  (15×15: 7/30 ohne, 22/30 mit). Das Glukose-Ensemble hat noch keine. Mit dem Glukose-Teil abstimmen.
  Noch kein Todo.

## Kombinationen mit anderen RL-Verfahren

Eingebaut am 02.12., jeweils als Einstellung (standardmäßig aus) bzw. in `probly_rl/sb3.py`. → T29

- **I41 Optimistisch handeln, pessimistisch lernen.** Lernziel r + γ·(Q̄(s′) − α·σ(s′)) gegen die
  Überschätzung (wie Maxmin Q-Learning, REDQ), Aktionswahl bleibt UCB. Gegenprobe zu I13.
  Einstellung `target_pessimism`.
- **I42 εz-greedy (Dabney et al. 2021).** In der ε-Phase eine Zufallsaktion für n ~ Zipf(μ) Schritte
  wiederholen, damit die kurze Zufallsphase weiter kommt. Einstellung `eps_repeat_mu`.
- **I43 Information-Directed Sampling (Nikolov et al. 2019).** Aktion mit dem kleinsten
  Regret² / Informationsgewinn; unabhängig vom Maßstab der Q-Werte. Neuer Decider `action_from_ids`,
  Einstellung `directed="ids"`. Später mit Verteilungsköpfen für das aleatorische Rauschen (I21).
- **I44 Rainbow-Bausteine.** Dueling-Netz (`dueling`), Prioritized Replay mit σ in der Priorität
  (`per_alpha`, `per_sigma`, erweitert I18), NoisyNets als Vergleich (`noisy`).
- **I45 PPO und SAC aus stable-baselines3.** Weltmodell-Bonus für jeden Algorithmus
  (`WorldModelBonus`, allgemeine Fassung des Glukose-Wrappers, gehört zu T7 und I37) und Optimistic
  Actor-Critic für SAC (`OptimisticSAC`, σ über die Critics mit probly). Erweitert I27.
- **I46 Thompson + UCB.** Pro Episode einem Mitglied folgen und den UCB-Bonus addieren. Neuer
  Decider `action_from_thompson_ucb`, Einstellung `directed="thompson_ucb"`.
- **I47 OAC mit vielen Critics, Minimum nur über zwei (REDQ).** Aus T33: Mit 5 Critics wird SACs
  Lernziel zu pessimistisch, OAC findet seltener aus dem Stillstand. σ aus allen K Critics, das
  Lernziel aus dem Minimum über zwei zufällig gewählte. Noch kein Todo.
- **I48 Weltmodell-Bonus für MountainCar.** Aus T33: PPO scheitert dort auch mit β = 1. Bonus auf
  Zuständen statt Übergängen oder deutlich mehr Schritte. Noch kein Todo.
- **I49 εz-greedy mit μ je nach Umgebung.** Aus T32 und T37: allein μ = 3, in der Kombination μ = 2.
  Vielleicht μ an σ koppeln: lange Folgen, solange σ hoch ist. Noch kein Todo.
- **I50 Neuer Standard.** D + P + T + εz (Dueling, Prioritized Replay, Thompson + UCB, εz-greedy
  μ = 2) als Variante in `agents.py` aufnehmen, gesichert besser über 20 Seeds (T36). Umgesetzt als
  Variante `ens_rainbow` (03.12.). Seit T42 ohne σ in der Priorität: über 40 Seeds +0.15 [+0.09, +0.21],
  auch auf den bei der Auswahl unbeteiligten Seeds 20 bis 39. Prioritized Replay bleibt nötig (T43).

## Vergleichsverfahren

- **I24 Weitere Baselines.** Zählbonus mit echten Besuchszählern als Obergrenze, Tabellen-Q-Learning,
  RND, NoisyNets, Boltzmann, Mehrheitswahl. Noch kein Todo.

## Für das ganze Team

- **I25 Blueprint für alle Teilprojekte.** `probly_rl` so ablegen, dass JaxAtari, Glukose, Roboter,
  Curling und LunarLander ihn nutzen können. → T2
- **I26 Pseudocode für die Vorstellung.** „Funktion, in die das und das reinkommt“ aus dem Meeting. → T1
- **I27 Stufenlose Aktionen.** SAC mit einem Ensemble als Critic (REDQ), etwa für eine frei wählbare
  Insulindosis oder den Roboterarm. Noch kein Todo.
- **I28 Sicher erkunden, offline lernen.** UCB nur unter Aktionen mit ausreichend hohem LCB; aus Daten
  des Standardreglers lernen mit Q̄ − β·σ. Vor allem für die Glukose-Simulation. Noch kein Todo.
- **I29 LunarLander mit und ohne probly.** Aus dem Meeting. → T14

## Beiträge an probly

- **I30 Issue: Varianzzerlegung ignoriert Gewichte.** `sample_var()` 9, `epistemic` 25 für dieselbe
  gewichtete Stichprobe; in 0.9.1 und in diesem Fork. Entwurf liegt bereit. → T6
- **I31 Aktionswahl als probly-Decider.** UCB, LCB, Thompson und gierig, NumPy und torch, Prototyp in
  `probly_contrib/decider_action`. → T8
- **I32 Subensemble mit `freeze_backbone=False`.** Damit es auch für Netze passt, die von Null lernen. → T20
- **I33 Galerie-Beispiel.** Kleines Deep Sea in NumPy mit Ensemble + UCB für probly's Beispielgalerie. → T19
- **I34 Issue: `representer` ist langsam.** Etwa 8× langsamer als die Netze selbst rechnen; vorher auf
  dem aktuellen probly nachmessen. Noch kein Todo.
