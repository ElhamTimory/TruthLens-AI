# TruthLens AI | Testing results

## Controlled test results

| Experiment | Observation |
|---|---|
| Stage 1: basic fictional examples | 3/3 predicted labels matched expected labels |
| Stage 2: 12 challenging fictional examples | 10/12 matched expected labels (83.3%) |
| Stage 2: different subjects | False contradiction instead of neutral |
| Stage 2: proposed vs completed event | False contradiction instead of neutral |
| Stage 9: Eiffel Tower example | Direct Paris location excerpt selected, visitor and height details skipped |
| Stage 10: fictional museum sources | Supporting and contradicting excerpts shown; dashboard warned about unverified origin and independent sources |
| Offline Stage 10 dashboard tests | 5/5 passed in packaging checks |

**Interpretation:** These are instructional tests, not a real-world fact-checking benchmark. A high NLI label score does not establish the authenticity or factual accuracy of a source. The screenshot in `assets/` documents the user-tested fictional museum dashboard.
