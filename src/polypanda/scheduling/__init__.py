"""v4.3 headroom check: a fast discrete-event model of the test cell (`cell`), its durations
fitted from the v4.1 physics shifts (`timing`), dispatch rules (`rules`), and the offline best
and online look-ahead schedules (`search`). No physics and no training here: the model decides
whether a learned scheduler has anything to win (docs/v4_3_headroom.md)."""
