# probly und Flax Linen: Subensemble (Entwurf für ein Issue)

Anlass: Der Branch `atari-uncertainty-agent` schreibt in `PROGRESS.txt`, die Subensemble-Transformation von
probly funktioniere nicht mit Flax. Deshalb ist sein Ensemble aus 8 Köpfen von Hand gebaut.

## Nachgestellt am 07.12. (JAX 0.12.1, Flax 0.12.12, probly aus diesem Fork)

| Modell | `subensemble(model, num_heads=8)` |
|---|---|
| Flax **NNX** (`nnx.Module` mit `nnx.Linear`) | geht. Ergebnis ist eine `nnx.List` mit 8 Mitgliedern. Jedes Mitglied lässt sich aufrufen, die Köpfe streuen. Die Liste selbst ist nicht aufrufbar. |
| Flax **Linen** (`linen.Module`, `@compact`) | `NotImplementedError: No subensemble generator is registered for type ...` |
| Linen über `nnx.bridge.ToNNX` | `ValueError: head_layer 1 must be less than to 0`: Der Traverser findet keine Schichten, weil die Linen-Schichten in der Brücke kein `in_features` haben. |

**Kurz:** probly unterstützt bei Flax nur NNX, nicht Linen. Der Atari-Agent ist in Linen geschrieben
(`flax.linen as nn`, wie die meisten RL-Codebasen in JAX, etwa PureJaxRL und CleanRL). Die Fehlermeldung sagt
nicht, dass Linen grundsätzlich fehlt. Und die Brücke von Flax, die das eigentlich lösen soll, scheitert an
einer zweiten Stelle.

Nebenbei:
- Die Fehlermeldung „must be less than to 0“ ist sprachlich falsch und sagt nicht, warum keine Schichten
  gefunden wurden.
- Prior-Netze, die im Atari-Agenten und in `deepsea` die Köpfe auseinanderhalten, bietet probly beim
  Subensemble nicht an.

## Möglichkeiten

1. **Für den Atari-Branch, ohne Änderung an probly:** das Netz auf NNX umstellen (`nnx.Conv`, `nnx.Linear`,
   `nnx.LayerNorm`), dann `subensemble(torso_mit_kopf, num_heads=8)` und die Mitglieder einzeln aufrufen.
   Prior-Netze bleiben von Hand.
2. **Für probly, klein:** eine klare Fehlermeldung für Linen-Module („Flax Linen is not supported, use
   flax.nnx or nnx.bridge“) und den Hinweis in der Dokumentation.
3. **Für probly, größer:** Linen-Unterstützung über die Brücke. Der Traverser müsste dafür Schichten in
   `ToNNX` erkennen.

## Text für das Issue (englisch, für das probly-Repo)

> **Subensemble: Flax Linen models are not supported (only NNX), and `nnx.bridge.ToNNX` fails**
>
> `probly.method.subensemble` works for `flax.nnx.Module` models but not for `flax.linen.Module` models, which
> most JAX RL code bases use (e.g. PureJaxRL, CleanRL).
>
> - Linen model: `NotImplementedError: No subensemble generator is registered for type <LTorso>`.
> - Linen model wrapped with `nnx.bridge.ToNNX(...)` and `nnx.bridge.lazy_init`: `ValueError: head_layer 1 must
>   be less than to 0`, because `subensemble_traverser` only collects modules with `in_features`, which the
>   bridged Linen layers do not expose.
>
> Minimal example: a three-layer MLP (`linen.Dense(32)`, `linen.Dense(32)`, `linen.Dense(4)`), then
> `subensemble(model, num_heads=8)`. The same MLP written with `nnx.Linear` works.
>
> Suggestions: (1) a clear error for Linen modules that points to NNX or the bridge, plus a note in the docs;
> (2) optionally, support for bridged Linen layers in the traverser. Happy to open a PR for (1).

Vor dem Absenden mit dem Team klären, an welches Repo (Fork oder Original), wie beim Decider-PR (T8).
