# Probability foundations, conditioning, and martingales

See `SKILL.md` for the shared notation block. Tags: `[script]`, `[build-check]`, `[book-only]` as defined there. Everything in this file is `[book-only]` unless marked otherwise.

## When to use this file

Use this file when a question is really about whether a probabilistic construction is even well-defined -- does a conditional expectation exist, is a change of measure legitimate, does a limit argument over events actually converge -- rather than about a specific pricing formula. Most derivatives-pricing formulas elsewhere in this skill lean on the results here without restating them.

## Sigma-algebras and measurability

A sigma-algebra on a sample space is a collection of subsets containing the empty set and closed under complement and countable union; it is the collection of "events" that can be assigned a probability. Given an arbitrary collection of sets `C`, the sigma-algebra it generates is defined from the outside in:

`sigma(C) = {A : A belongs to every sigma-algebra G_bigger containing C}`

This is always well-defined because at least one sigma-algebra containing `C` exists (the full power set), and the intersection of sigma-algebras is itself a sigma-algebra.

Countable additivity is a separate, stronger axiom than finite additivity, because an infinite sum of probabilities is itself defined as a limit:

`Sum_{n=1}^infinity P(A_n) = lim_{N->infinity} Sum_{n=1}^N P(A_n)`

for pairwise disjoint events. This is why it is a genuinely separate assumption rather than a consequence of finite additivity, and why a measure like length on the unit interval cannot consistently be extended to every subset.

Continuity of probability along monotone sequences of events follows from countable additivity (Theorem A.1.1):

`(i) A_1 subset A_2 subset ... implies P(union_{k=1}^infinity A_k) = lim_{n->infinity} P(A_n); (ii) A_1 superset A_2 superset ... implies P(intersect_{k=1}^infinity A_k) = lim_{n->infinity} P(A_n)` The standard worked example is the Cantor set, built by repeatedly removing the open middle third of `[0,1]`: after `k` rounds the remaining set has `(2/3)^k` total probability (length), so the full Cantor set has probability zero, yet it is uncountable -- a standard illustration that "probability zero" is not the same as "small" in the cardinality sense.

A random variable can fail to have either a probability mass function or a density: the chapter's example is `Y = Sum_{n=1}^infinity (2 Y_n)/3^n` for iid fair 0/1 variables `Y_n`, whose distribution lands in the Cantor set almost surely, has a continuous CDF, but has a derivative of zero almost everywhere (a "singularly continuous" distribution) -- a genuine third possibility alongside discrete and absolutely continuous.

## Change of measure and the Radon-Nikodym derivative

The prototype for every measure change used later in this skill (Girsanov's theorem for Brownian motion, change of numeraire, change of Poisson intensity) is this one-variable case, in the book's own notation:

`Z = exp(-θX - ½θ²), X~N(0,1) under P  ⟹  E[Z]=1, and under P̃ with dP̃=Z dP, Y=X+θ ~ N(0,1)`

`Z` is a valid Radon-Nikodym derivative (positive, mean one under `P`), and the shifted variable `Y` is itself standard normal under the new measure `P̃`. The whole point of a Girsanov-type change of measure, in every later chapter, is exactly this: a deterministic shift in distribution (here, a shift in mean) can always be undone by a change of measure with an exponential density built from the shift amount.

The Radon-Nikodym theorem itself (cited later as Theorem 1.6.7) guarantees such a density process exists whenever the new measure is absolutely continuous with respect to the old one. Appendix B uses it to prove that the conditional expectation operator used everywhere in this skill actually exists: given an integrable nonnegative random variable `X` and a sub-sigma-algebra `G`, there is a `G`-measurable random variable `Y` such that

`integral_A Y dP = integral_A X dP for every A in G`

and this `Y` is, by definition, `E[X|G]`. The proof builds an equivalent probability measure with density proportional to `X+1`, restricts both measures to `G`, and applies Radon-Nikodym within `G` itself -- the key trick that makes the resulting density automatically `G`-measurable rather than only measurable with respect to the larger ambient sigma-algebra. This existence result is the reason every risk-neutral pricing formula of the form `E-tilde[payoff | F(t)]` used elsewhere in this skill is a well-defined object at all.

## Conditional expectation and martingales

Conditional expectation `E[X|G]` satisfies the usual toolkit used throughout this skill, in the book's own notation:

- Tower property: `E[E[X|G] | H] = E[X|H], whenever H is a sub-sigma-algebra of G`
- Taking out what is known: `E[XY|G] = X * E[Y|G], when X is G-measurable`
- Conditioning on independent information has no effect: `E[X|G] = E[X], whenever X is independent of G`
- Conditional Jensen's inequality: `E[phi(X) | G] >= phi(E[X|G]), for convex phi`

`[build-check]` The tower property was checked exactly on a finite binomial tree; conditional Jensen was checked exactly for `phi(x)=x^2` and by simulation for `phi(x)=exp(x/100)`; the mean and variance formulas for a jointly normal conditional distribution (`E[Y|X] = (rho * sigma2/sigma1) * (X - mu1) + mu2`, for `(X,Y)` jointly normal) were checked both symbolically and by simulation.

A stochastic process `M(t)` adapted to a filtration `F(t)` is a martingale if `E[M(t)|F(s)] = M(s)` for all `s < t` (a submartingale if `>=`, a supermartingale if `<=`). Every discounted risk-neutral asset-price process used elsewhere in this skill is, by construction, a martingale under the risk-neutral measure -- that is in fact the defining property risk-neutral pricing is built around.

A Markov process is one where the conditional distribution of its future, given the whole past, depends only on its current value (Theorem 6.3.1/Corollary 6.3.2, stated for a Markov SDE):

`E[h(X(T)) | F(t)] = g(t,X(t)), where g(t,x) = E^{t,x} h(X(T))`

Every short-rate and stock-price model used in the term-structure and option-pricing material elsewhere in this skill is Markov; this is what lets a pricing function be written as a function of `(t, current state)` alone rather than the whole path.

## Completing the proof of the Second Fundamental Theorem

A purely linear-algebra lemma is the last step in proving the Second Fundamental Theorem of Asset Pricing (stated in `references/risk-neutral-pricing-and-completeness.md`): if a linear system `A x = b` (`A` an `m` by `d` matrix) has a unique solution, then the transposed system `A-transpose y = c` has at least one solution for every choice of `c`. The argument is a kernel/rank/range-space duality: uniqueness forces `A`'s kernel to be trivial, which forces `A` to have full column rank `d`, which (since a matrix and its transpose share the same rank) forces the range of `A-transpose` to be all of `R^d`. `[build-check]` Checked numerically: for a random full-column-rank matrix and target vector, solving the transposed system by least squares gave a residual of order machine precision.

## Flagged as asserted without proof on the pages this skill draws from

- Two of the book's own early theorems are stated without the book supplying a proof.
- The financial interpretation of the matrix and vectors in the linear-algebra completeness lemma above is not spelled out in the appendix itself; it should be read alongside the Second Fundamental Theorem's own statement in `references/risk-neutral-pricing-and-completeness.md` rather than assumed from the lemma alone.
