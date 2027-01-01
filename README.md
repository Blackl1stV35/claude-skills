# prado-afml-modelling

A [Claude Code](https://claude.com/claude-code) skill for disciplined financial and time-series machine-learning modelling: triple-barrier labeling, meta-labeling, purged/embargoed cross-validation, sample uniqueness and sequential bootstrap, fractional differentiation, feature importance (MDI/MDA/SFI), backtest overfitting controls (CPCV, PSR/DSR), multiple-testing and selection-bias guards, bet sizing, hierarchical risk parity, and structural-break/entropy/microstructure features.

It is meant to be loaded before running a backtest, before reporting a Sharpe ratio or accuracy figure, or whenever a model, factor or signal is about to be called "working."

## Source

Distilled from Marcos López de Prado, *Advances in Financial Machine Learning* (Wiley, 2018), paraphrased in this skill's own wording. It is not a reproduction of the book's text. See the "Source and limits" section at the end of [SKILL.md](SKILL.md) for exactly what was read, what was paraphrased, and what in here is this skill's own addition rather than a claim from the book (for example the purged k-fold implementation and family-wise null-testing script are original code written for this skill, not transcribed from the book).

## Contents

- [`SKILL.md`](SKILL.md) — the procedure itself: a lookup table routing to topic references, numbered steps with gate checks, failure patterns, and a quick-procedure path for small tasks.
- [`references/`](references) — topic-organized notes (labeling, weights/bootstrap, purged CV/importance, backtesting/overfitting, statistics/sizing, clustering/structure, features/compute, and a book coverage map).
- [`reference_engines/`](reference_engines) and [`scripts/`](scripts) — runnable reference implementations, including a tested purged k-fold cross-validator.
- [`evals/`](evals) — an eval harness used while building this skill's reference digests.

## Using this skill

Copy this directory into your Claude Code skills folder, for example:

```
cp -r prado-afml-modelling ~/.claude/skills/
```

Claude Code picks up `SKILL.md`'s frontmatter automatically and loads the skill when a task matches its trigger conditions.

## License

MIT — see [LICENSE](LICENSE). The skill's prose is this repository's own paraphrase of ideas from the cited book; the book itself remains under its own copyright.
