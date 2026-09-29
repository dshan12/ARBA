# ARBA Paper Revision Blueprint — Publishability Plan
**Venue target: Health Care Management Science (Springer) primary; MSOM secondary**
**Date: 2026-09-28 | Branch: arba-v2-publishable | Theory + policy numbers in flux — DO NOT rewrite prose yet**
**Sources read: `paper/paper.tex` (807 lines), `paper/references.bib` (17 entries), `README.md`, `results/*.csv`, `src/`, `experiments/`**

---

## 1. Venue fit analysis

**Manufacturing & Service Operations Management (MSOM).** MSOM publishes stochastic service-operations work and would recognize the ED bed-allocation MDP, the Bertsimas–Sim Γ-robustness mechanism, and the online-learning regret framing as in-scope. However, MSOM's bar for theory is high: it expects either a genuinely new structural result (optimal policy form, tight bound) or a major substantive OM insight. Our Theorem 2 currently repackages Lorden (1971) + Hazan et al. (2007) with explicit constants and an honest linear tail — competent but derivative — and the simulation is a 20-bed stylized SimPy model rather than a calibrated industry collaboration. MSOM is a reach; submit here only if the theory agents deliver a novel result (e.g., joint CUSUM+Γ threshold optimality, or a tight lower bound matching the upper bound order). Expect a desk-reject risk on "incremental" grounds.

**Operations Research (INFORMS).** Out of scope as a primary target. OR's stochastic-models and optimization areas demand methodological novelty in detection theory, robust optimization, or online learning per se. Our detection theory is textbook Lorden/Siegmund applied to Poisson arrivals, our robust policy is a closed-form reservation heuristic (not a new RO tractability result), and the OCO bound is a direct Hazan citation. The healthcare application alone will not carry an OR submission, and the `golrezaei2026online` "forthcoming" citation (see §2) would draw immediate skepticism from OR referees. Do not target OR.

**Health Care Management Science (Springer) — RECOMMENDED primary target.** Best fit, for three converging reasons. (1) Scope match: HCMS explicitly publishes stochastic healthcare operations, sequential surveillance/detection methods applied to care delivery, and robust/stochastic optimization for hospital resources — our exact triple (Poisson CUSUM + Γ-robust allocation + SimPy ED evaluation) sits at the journal's center, alongside its prior robust-radiation-therapy papers (cf. Nohadani & Roy 2017, already cited). (2) Evidence standard match: HCMS values simulation-based policy evaluation with real-data calibration (NHAMCS + MIMIC-IV demo) and honest statistical reporting (paired tests, CIs) over asymptotic novelty; our 17–29% regret reductions with p<0.001 are the currency this venue trades in. (3) Theory-tolerance match: HCMS accepts textbook-derived bounds as supporting material when the contribution is the framework + empirical validation, which defuses our weakest point (derivative theory) provided we move proofs to an appendix and stop overselling. Plan: target HCMS regular article (~25 double-spaced pages ≈ our content after condensing §3); MSOM as backup only after strengthening theory.

---

## 2. Structural diagnosis (section-by-section verdicts)

| # | Section (paper.tex lines) | Verdict | Reason (1 line) |
|---|---|---|---|
| — | Title + author block (18–26) | REVISE | Fine title; add affiliations/co-authors policy and corresponding-author footnote per HCMS format |
| — | Abstract (32–34) | REVISE | Numbers are good but oversells ("O(log T) regret follows"); needs honest slope-vs-overhead claim — see §5 draft |
| 1 | Introduction + Related work + Contribution (36–58) | REVISE | Related work is 3 paragraphs and missing adaptive-RO/DRO-ED/surveillance literatures entirely — see §2c |
| 2 | Problem Formulation: MDP, acuity, NHPP, cost/regret (60–116) | KEEP | Clean, standard, well-cited; only fix: regret non-negativity vs negative epoch-0 values in `multi_rep_epoch_detail.csv` (see P0-6) |
| 3.1–3.2 | CUSUM: LLR derivation, numeric example, KL + Lemma 1 (117–216) | REVISE | Tutorial core — see §2a; condense to 1 page, push algebra to appendix |
| 3.3 | Lorden bound + Assumption block + NHPP/overshoot remarks (218–338) | REVISE | Assumption box is good (keep); 7-step "undergrad proof" must go to appendix; keep theorem + numeric illustration |
| 3.4 | Siegmund ARL + h=5 calibration narrative (339–361) | REVISE | Keep the formula + Monte-Carlo calibration result; cut "Undergrad check" arithmetic and chatty asides |
| 4.1–4.2 | Γ-robustness model + closed-form reservation policy (362–390) | KEEP | Strongest applied-modeling passage; add Γ-matched no-adaptation baseline discussion (P0-1) |
| 4.3 | AdaptivePolicy switching algorithm (391–439) | REVISE | Algorithm box is good; reversion rule (ε=0.5) and 0.7/0.3 smoothing are unjustified magic numbers — need sensitivity (P0-4) or cite calibration |
| 5 | Theoretical Analysis: decomposition + Theorem 2 + numeric check (441–601) | REVISE | Honest accounting is a strength — see §2b for exact restatement; cut "Undergrad numeric check" self-contradiction paragraph or fix constants |
| 6 | Simulation Architecture: SimPy env + scenarios + oracle (602–646) | KEEP | Adequate; add MILP-vs-greedy gap quantification (P0-2) and oracle resolution R justification |
| 7 | Experimental Design: calibration + params + stats methods (647–675) | KEEP | Solid; pre-register primary endpoint (Flash Flood regret) to blunt multiplicity critique |
| 8.1–8.2 | Results: regret + detection tables (676–723) | REVISE | Tables fine; Baseline 29.4% "improvement with no surge" needs correct interpretation (diurnal adaptation, not false-alarm luck) — currently hand-waved |
| 8.3 | Regret Growth Over Time + Fig.1 + log-log exponent claim (725–738) | REVISE | Figure file does not exist (see §3 P0); log-log exponents 0.6–0.8 on T=48 are indefensible — cut exponent sentence until T=168 data exist |
| 8.4–8.5 | Statistical Significance + MIMIC-IV Validation (740–786) | KEEP | t-stats + Wilcoxon + MIMIC 21.5% is the paper's best evidence; expand MIMIC to full cohort (P1-6) |
| 9 | Discussion and Limitations (788–796) | REVISE | Honest but reads as surrender ("remains an open question"); reframe each limitation as a bounded threat + named future experiment |
| 10 | Conclusion + Future work (798–802) | REVISE | Fine structure; drop "generalizes to OR scheduling/ambulances" throwaway unless cited |
| — | References (17 entries) | REVISE | 6–10 missing citations — see §2c; verify-or-cut `golrezaei2026online` (2026 "forthcoming" will be challenged) |

### 2a. Tutorial style ("proof for undergrads") — verdict: CONDENSE, not publishable as-is, but not fatal

The paper says "We explain it from first principles so an undergraduate can verify every algebraic step" (l.124–125), labels proofs "Proof for undergrads" / "Proof in 7 undergraduate steps" / "Undergrad check" / "Undergrad numeric check" (ll.194, 284, 350, 589). This is **patronizing in a peer-reviewed venue** and actively harms credibility: it signals the results are textbook exercises (which, for Lorden+Hazan, they partly are) while spending ~4 of ~12 content pages on Poisson-LLR algebra any HCMS referee already knows. It also backfires technically — the "Undergrad numeric check" (ll.589–600) publicly derives contradictory tails ("1400·23≈32200 but static robust tail is …18400?") and admits a 7.6× over-estimate from C_max, which a referee will quote back at us.

**Recommendation:**
1. **State theorems cleanly in main text** (Theorem 1 Lorden specialization: keep; Theorem 2: restate per §2b), with 2–3 sentence proof sketches citing Lorden 1971 / Siegmund 1985 Ch.8 / Hazan et al. 2007 Lemma 3.1.
2. **Move all step-by-step proofs to an Online Appendix** (HCMS permits e-companions): Lemma 1 proof, Lorden 7-step proof, overshoot/size-bias remark, Siegmund ARL arithmetic. Reframe as "self-contained appendix for reproducibility," never "for undergrads."
3. **Delete every instance of the word "undergrad"** from the manuscript (5 occurrences: ll.125, 194, 284, 350, 589). Global-find before submission.
4. **Keep** the Assumption box (ll.226–241), the de-seasonalization remark (ll.243–252), and the numeric illustrations (ll.330–337) in main text — these are genuinely useful and show care.
5. Net effect: §3 shrinks from ~5 pages to ~2, freeing space for related work (§2c) and ablations (§4).

### 2b. Honest O(log T) vs linear confusion (Sec. 5) — exact restatement

**The problem.** Three mutually inconsistent claims coexist: (i) README l.36 states total regret R(T) = O(log T); (ii) Theorem 2 Eq.(11) (`eq:total-bound`) includes an explicit linear tail ρ·C_max·(T−τ)⁺, i.e., total regret is **linear with improved slope**; (iii) the Discussion (ll.793–794) says post-detection scaling "remains an open question." A referee needs only quote (i) against (ii) to recommend rejection for overselling. The paper's own text (ll.528–531, 555–569) already contains the honest version — it is just not promoted to the abstract/README/contribution consistently.

**Proposed exact theorem restatement (Theorem 2, two-part form):**

> **Theorem 2 (Adaptive gain, M=1; informal).** Under Assumption 1 + (B1)–(B3):
> **(a) Gain vs static robust (headline result):** E[R^robust(T)] − E[R^adapt(T)] ≥ (1−ρ)·c·(T−τ*)⁺ − C_max·(h+κ)/D_KL − (λ_1/2)·log(T+1), i.e., the *gap grows linearly* — the adaptive policy wins by a constant per-hour margin after detection.
> **(b) Overhead vs shift-oracle (honest bound):** E[R^adapt(T)] ≤ C_max·τ* + C_max·(h+κ)/D_KL + (λ_1/2)·log(T+1) + ρ·C_max·(T−τ)⁺, i.e., *total regret vs the hindsight oracle is linear with slope ρ·C_max*, and only the detection+estimation *overhead beyond an oracle that knew τ⁎* is O(log T) when h = Θ(log ARL_0).
> With the paper's numbers (λ_0=10, λ_1=30, h=5): detection overhead ≤ ~2.9h of worst-case cost; empirical slope ratio ρ̂ ≈ 0.71–0.83 (from 17–29% reductions).

**Concrete edits required (do after theory agents settle constants):**
1. README l.34–36: replace `R(T) ≤ … = O(log T)` with the two-part statement; never claim sublinear total regret.
2. Abstract + Contribution bullet 2: "detection delay O(h/D_KL); adaptive-vs-robust gap grows linearly; overhead vs shift-oracle is O(log T)."
3. Cut or fix the "Undergrad numeric check" paragraph (ll.589–600): resolve the C_max=2000 vs w̄=13.1 inconsistency by defining both a crude C_max (for valid-but-loose bounds) and an effective per-hour cost c̄ = w̄·B_max for interpreting effect sizes; never mix them mid-paragraph.
4. Cut the log-log exponent sentence (l.731: "exponents 0.6–0.8 … consistent with sublinear growth") — with T=48 it contradicts Theorem 2(b); replace with slope-ratio estimate ρ̂ per scenario after T=168 runs.

### 2c. Missing related work — 10 citations to add (all high-confidence, verified real)

Current bib has 17 entries, zero on adaptive robust optimization, zero on DRO, zero on healthcare surveillance/CUSUM-in-practice, zero on non-stationary online learning beyond Zinkevich/Hazan, and zero on modern ED queueing. Add:

1. **Adaptive robust optimization (the "automated re-centering" precedent):**
```bibtex
@article{bental2004adjustable,
  title={Adjustable robust solutions of uncertain linear programs},
  author={Ben-Tal, Aharon and Goryashko, Alexander and Guslitzer, Arkadi and Nemirovski, Arkadi},
  journal={Mathematical Programming}, volume={99}, number={2}, pages={351--376}, year={2004}, publisher={Springer}
}
```
Position: our CUSUM trigger is a data-driven recourse rule inside the adjustable-RO paradigm — cite as the methodological parent of "adapt uncertainty set mid-horizon."

2. **Robust optimization survey (replaces over-reliance on Bertsimas & Sim 2004 alone):**
```bibtex
@article{bertsimas2011theory,
  title={Theory and applications of robust optimization},
  author={Bertsimas, Dimitris and Brown, David B and Caramanis, Constantine},
  journal={SIAM Review}, volume={53}, number={3}, pages={464--501}, year={2011}, publisher={SIAM}
}
```

3. **Distributionally robust optimization (the "what we don't do, and why" citation):**
```bibtex
@article{delage2010distributionally,
  title={Distributionally robust optimization under moment uncertainty with application to data-driven problems},
  author={Delage, Erick and Ye, Yinyu},
  journal={Operations Research}, volume={58}, number={3}, pages={595--612}, year={2010}, publisher={INFORMS}
}
```
Plus the tractable-DRO companion:
```bibtex
@article{wiesemann2014distributionally,
  title={Distributionally robust convex optimization},
  author={Wiesemann, Wolfram and Kuhn, Daniel and Sim, Melvyn},
  journal={Operations Research}, volume={62}, number={6}, pages={1365--1376}, year={2014}, publisher={INFORMS}
}
```
Position: DRO-ED-staffing is the natural alternative to our box-set approach; explain why box+CUSUM wins on computability for sequential decisions.

4. **Non-stationary stochastic optimization / dynamic regret (corrects the "O(log T)" framing with the right literature):**
```bibtex
@article{besbes2015non,
  title={Non-stationary stochastic optimization},
  author={Besbes, Omar and Gur, Yonatan and Zeevi, Assaf},
  journal={Operations Research}, volume={63}, number={5}, pages={1227--1244}, year={2015}, publisher={INFORMS}
}
```
(already cite the 2014 MOR companion; add this OR version explicitly for variation-budget regret bounds)
```bibtex
@article{hall2015online,
  title={Online convex optimization in dynamic environments},
  author={Hall, Eric C and Willett, Rebecca M},
  journal={IEEE Journal of Selected Topics in Signal Processing}, volume={9}, number={4}, pages={647--662}, year={2015}, publisher={IEEE}
}
```
Position: our Theorem 2(b) should be stated as a dynamic-regret bound in this lineage.

5. **Change-point detection reference (replaces sole reliance on Lorden/Moustakides):**
```bibtex
@book{tartakovsky2014sequential,
  title={Sequential Analysis: Hypothesis Testing and Changepoint Detection},
  author={Tartakovsky, Alexander and Nikiforov, Igor and Basseville, Mich{\`e}le},
  year={2014}, publisher={CRC Press}, address={Boca Raton, FL}
}
```

6. **Prospective healthcare surveillance — the "CUSUM in hospitals is established practice" citations:**
```bibtex
@article{sonesson2003review,
  title={A review and discussion of prospective statistical surveillance in public health},
  author={Sonesson, Christian and Bock, David},
  journal={Journal of the Royal Statistical Society: Series A}, volume={166}, number={1}, pages={5--21}, year={2003}
}
```
```bibtex
@article{unkel2012statistical,
  title={Statistical methods for the prospective detection of infectious disease outbreaks: a review},
  author={Unkel, Steffen and Farrington, C Paddy and Garthwaite, Paul H and Robertson, Chris and Andrews, Nick},
  journal={Journal of the Royal Statistical Society: Series A}, volume={175}, number={1}, pages={5
...[truncated 10969 chars]