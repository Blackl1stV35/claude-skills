# claude-skills

A small storage of [Claude Code](https://claude.com/claude-code) skills. Each top-level folder is a self-contained skill: copy it into `~/.claude/skills/` and Claude Code picks it up automatically from its `SKILL.md` frontmatter.

| Skill | What it's for | Status |
|---|---|---|
| [`prado-afml-modelling/`](prado-afml-modelling) | Disciplined financial/time-series ML modelling — triple-barrier labeling, purged/embargoed cross-validation, backtest-overfitting controls (CPCV, PSR/DSR), bet sizing, hierarchical risk parity. Distilled from Marcos López de Prado, *Advances in Financial Machine Learning*. | Ready |
| `stochastic-calculus-shreve/` | Derivatives-pricing theory — risk-neutral pricing, Itô calculus, Black-Scholes-Merton, exotic/American options, term-structure models. Distilled from Steven Shreve, *Stochastic Calculus for Finance II*. | In progress |

## Using a skill

```
cp -r <skill-folder> ~/.claude/skills/
```

## Source and license

Each skill folder paraphrases ideas from its cited book in its own wording; it does not reproduce the book's text. See that skill's own `SKILL.md` (its closing "Source and limits" section) for exactly what was read, what was paraphrased, and what's original to the skill rather than a claim from the book.

MIT license for this repository's own content — see [LICENSE](LICENSE). The cited books remain under their own copyright.
