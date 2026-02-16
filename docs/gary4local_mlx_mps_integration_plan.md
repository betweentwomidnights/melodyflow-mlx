# gary4local MLX/MPS Integration Plan

This repo is the staging area for validating MelodyFlow backend behavior before wiring into:

- [betweentwomidnights/gary-localhost-installer-mac](https://github.com/betweentwomidnights/gary-localhost-installer-mac)
- [betweentwomidnights/gary4juce](https://github.com/betweentwomidnights/gary4juce)

## Integration Direction

Expose a backend toggle in localhost backend config:

- `mps` (torch baseline; current quality reference)
- `mlx_patched` (parity-first MLX path)
- `mlx_native` (performance exploration path)

## Functional Expectations

1. preserve existing `edit` behavior contract used by gary4juce
2. keep variation prompts/settings identical by default
3. preserve 30-second auto-trim/token-limit behavior
4. emit enough stats/logging for backend A/B debugging

## Rollout Approach

1. continue ear-testing in this standalone repo
2. freeze a stable backend selection and defaults
3. add backend selector + plumbing in gary-localhost-installer-mac MelodyFlow backend
4. test gary4juce UX with backend switching
5. keep `mps` default until MLX quality/speed tradeoff is accepted
