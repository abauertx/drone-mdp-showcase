# Four-Way Perpendicular Stochastic Wind Model

When stochastic wind is enabled (`wind_prob > 0`), the intended action succeeds with probability `1 - wind_prob` and the remaining `wind_prob` splits equally across all four axes perpendicular to the intended move—including vertical `U`/`D` downdrafts during horizontal flight at `z == 1`. Including downward drift at `z == 1` creates a striking, pedagogically clear MDP behavior where the optimal policy climbs to higher altitude before crossing over crash zones rather than skimming the ground.

## Considered Options

- **Horizontal-only wind drift (`N/S/E/W`)**: Simpler to picture as lateral wind, but never pushes an airborne drone into a `z == 0` crash zone during horizontal travel, so the optimal policy barely changes under wind.
- **Uniform random drift across all 6 actions**: Dilutes the intended axis and includes backwards reversals that feel less physically grounded than orthogonal deflection.
