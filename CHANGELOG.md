# Changelog

## 0.2.0

- Operator norms are exact or NaN; before, only cube corners were tried and could be too small.
- The contraction constant uses the map’s own norm.
- `DualSpace::functional` now has the dual norm; `annihilator` no longer panics and returns `Result`, as does `extend`.
- Empty sequences and systems are no longer reported as convergent; sizes that do not fit give NaN, not a panic.
