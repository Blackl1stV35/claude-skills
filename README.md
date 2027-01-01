# claude-skills

An ongoing storage of [Claude Code](https://claude.com/claude-code) skills, added to over time. Each top-level folder is a self-contained skill: copy it into `~/.claude/skills/` and Claude Code picks it up automatically from its `SKILL.md` frontmatter. No connection between the skills is assumed — this is a shelf, not a suite.

## Skills

| Skill | What it's for | Status |
|---|---|---|
| [`prado-afml-modelling/`](prado-afml-modelling) | Disciplined financial/time-series ML modelling — triple-barrier labeling, purged/embargoed cross-validation, backtest-overfitting controls (CPCV, PSR/DSR), bet sizing, hierarchical risk parity, correlation denoising/detoning, nested clustered optimization. Distilled from Marcos López de Prado, *Advances in Financial Machine Learning* and *Machine Learning for Asset Managers*. | Ready |
| [`stochastic-calculus-shreve/`](stochastic-calculus-shreve) | Derivatives-pricing theory — risk-neutral pricing, Itô calculus, Black-Scholes-Merton, exotic/American options, term-structure models. Distilled from Steven Shreve, *Stochastic Calculus for Finance II*. | Ready |
| [`financial-signal-processing-akansu/`](financial-signal-processing-akansu) | Sparse/regularized portfolio construction, mean-reverting basket selection, high-dimensional covariance estimation, quantile/CVaR risk measures, AR(1) eigenportfolios, statistical dependence measures, stochastic-volatility option-pricing asymptotics, correlated Poisson processes. Distilled from Akansu, Kulkarni & Malioutov (eds.), *Financial Signal Processing and Machine Learning*. | Ready |

More skills get added as new rows here, with no fixed theme.

## Using a skill

```
cp -r <skill-folder> ~/.claude/skills/
```

## Adding a skill to this storage

Any self-contained Claude Code skill folder (a `SKILL.md` plus whatever references/scripts it needs) can be dropped in as a new top-level folder and added as a row above — no other change to this repo's structure required.

## Source and license

Where a skill is distilled from a book, it paraphrases the book's ideas in its own wording and does not reproduce its text; see that skill's own `SKILL.md` (its closing "Source and limits" section) for exactly what was read, what was paraphrased, and what's original to the skill rather than a claim from the source.

MIT license for this repository's own content — see [LICENSE](LICENSE). Any cited third-party source remains under its own copyright.
