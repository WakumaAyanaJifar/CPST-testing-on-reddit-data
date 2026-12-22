# CHB-D-26-09081 | Database analyses for Comments 2–4

**Draft for author review.** The database analyses reproduce the fifteen off-diagonal correlations in Table 4 and all six composite reliabilities at the reported precision. The strongest conclusion concerns sensitivity to measurement choices. The available design cannot identify the relative contributions of trait and method variance.

## Proposed response to Comment 2

We agree that shared labels do not ensure that two indicators capture the same behaviour. We examined which facets contribute to the physical composite, compared alternative weighting schemes and tested narrower language indicators. The physical score in Table 4 correlated more strongly in absolute value with tempo (.947) and activity density (.924) than with daily rhythm (.184). These components overlap in their constituent indicators, so the comparison describes the composition of the score. It does not independently validate any facet.

The text proxy for physical space reuses sleep and somatic vocabulary from the thinking block. The social text proxy reuses first-person plural, other-reference and second-person features. Thinking has no second measurement. The native measures themselves span metadata, time and thread structure. We therefore interpret Table 4 as a descriptive comparison of three selected proxy pairs. Neither the sign nor the magnitude of the contrasts identifies a variance decomposition across four spaces.

## Proposed response to Comment 3

The alternating-week analysis repeats the same measurement procedure. The absolute across-week correlations for cyber, physical, social and thinking scores were .876, .827, .338 and .871 among 2,412 authors. The corresponding largest within-half correlations with another space were .161, .176, .176 and .123. The social comparison illustrates why satisfying a relative criterion can coexist with modest temporal agreement. We interpret this control as evidence about repeatability. The community analyses test sensitivity to context under the same measurement design. Neither control separates differences in content from differences in method.

## Proposed response to Comment 4 and results for Section 7.3

### Paired contrasts

We subtracted the largest absolute within-method correlation with another space from the absolute correlation between the two proxies for the target space. We used 5,000 paired author bootstrap samples, refitting volume and tenure adjustments, ranks, component scores and the choice of comparator at each draw. We report pointwise percentile intervals. All authors contributed to the first table. Cross-method associations are uncorrected for measurement error here.

| Space | Same-space absolute correlation | Native contrast [95% interval] | Text contrast [95% interval] |
|---|---:|---:|---:|
| Cyber | .1674 | −.0648 [−.1413, .0049] | −.0394 [−.1099, .0211] |
| Physical | .0345 | −.1250 [−.1786, −.0708] | −.1723 [−.2275, −.1207] |
| Social | .0725 | −.1597 [−.2160, −.1044] | −.0902 [−.1409, −.0404] |

All six original point estimates were negative. The cyber intervals included zero. With equal weight magnitudes and directions aligned to PC1, the cyber correlation increased to .2874. Its two contrasts became positive at .0883 [.0163, .1479] and .0806 [.0186, .1325]. The physical and social contrasts remained negative. Thus the cyber result depends on the composite specification. This sensitivity analysis uses data-dependent signs and provides no independent validation of the alternative weights.

### Reliability sensitivity

Restricting the sample to authors present in both weekly halves retained 2,412 of 2,595 authors. We recomputed the composite reliabilities within each paired draw and applied the same correction to the target and all candidate comparators. Each cell gives the native and text contrasts respectively.

| Space | Uncorrected | Alternating records | Alternating weeks |
|---|---:|---:|---:|
| Cyber | −.095 / −.070 | −.114 / −.098 | −.186 / −.107 |
| Physical | −.139 / −.184 | −.157 / −.220 | −.217 / −.236 |
| Social | −.165 / −.085 | −.182 / −.097 | −.236 / −.080 |

All six weekly corrected intervals lay below zero on this restricted sample. Selection matters because even the uncorrected cyber intervals on this subset differ from those for the full sample. Nonpositive reliability made some record-based corrections undefined. Between 4,970 and 5,000 draws were usable per corrected contrast. Exact intervals and denominators appear in paired.csv. Correcting reliability cannot resolve differences in behavioural content.

### Facet comparisons

We distinguished night posting (estimated local 00:00 to before 05:00) from tempo (share of gaps shorter than five minutes). An English language screen identified 543 records from 312 authors with first-person sleep or wake expressions and a time cue in the same sentence. Text matching did not use the posting hour. We included nonmatching authors with zero rates. After the original adjustment and rank transformations, the association of night posting with this proxy was .0726 [.0334, .1019], compared with .0489 [.0109, .0879] for the broad sleep and somatic component. The paired gain in absolute association was .0237 [−.0275, .0643]. The comparable association between posting tempo and the targeted proxy was −.0009 [−.0312, .0225]. The data do not establish that the narrower screen improves convergence.

A secondary analysis ranking before adjustment gave a smaller association of .0333 for night posting with the targeted proxy. For conversational engagement, the share of records replying to a comment correlated .301 with the share of text-bearing records containing direct-address phrases. When estimated using opposite record halves the correlations were .281 and .266. These measures can share posting-role effects. Only 47 authors matched the first-person Reddit-use screen. That proxy is too sparse for a strong substantive interpretation. All phrase screens are exploratory and have not been checked against independently annotated text.

### Community and posting-role sensitivity

We adjusted for both community-block shares and submission share and removed those variables from the native cyber composite. The social native contrast changed from −.1597 to −.0347 [−.0942, .0220]. The adjusted estimates were .0097 [−.0600, .0714] in the anxiety block (1,707 authors) and −.1107 [−.2143, .0001] in the disengagement block (888 authors). The latter upper limit is slightly positive. These are intervals for separate estimates and do not test the difference between blocks. Adjustment addresses broad community composition and posting role. Residual differences between individual communities may remain.

### Reply coverage

Of 806,396 analytical comments, 13,882 (1.72%) linked to a parent within the analysis sample and 17,847 (2.21%) linked to a parent anywhere in the supplied database. These proportions measure direct parent availability. They do not estimate the fraction of all incoming responses captured. Among 2,478 authors with at least ten comments, five met 50% within-sample coverage and none met 70% or 90%. We therefore used exploratory bands chosen after inspecting coverage. All five bands are reported, including the open-ended upper band.

| Within-sample parent coverage | Authors | Adjusted social native contrast [95% interval] |
|---|---:|---:|
| Below 1% | 979 | −.024 [−.110, .056] |
| 1% to below 3% | 787 | −.094 [−.225, .026] |
| 3% to below 5% | 332 | −.016 [−.214, .115] |
| 5% to below 10% | 283 | −.068 [−.319, .081] |
| 10% or higher | 97 | −.077 [−.363, .255] |

Each interval uses 1,000 author bootstrap draws. Social native intervals included zero in all bands. The corresponding text contrasts and alternative database-wide coverage definition are reported in coverage_social.csv. The limited availability of parent links constrains conclusions about observed interaction. The analysis cannot establish robustness under nearly complete coverage.

### Proposed conclusion

The organisation of Reddit indicators was sensitive to channel assignment, composite construction and the observation of reply relationships. In particular, cyber convergence changed with weighting, social contrasts varied with participation controls, and a more specific sleep screen did not clearly improve convergence. Independent, facet-aligned measurements of the same participants over comparable periods would be needed to estimate relative trait and method contributions. Such a design could combine diaries or sensing with posting rhythms and an independently assessed thinking facet.

## Figure caption

Absolute cross-method association minus the largest relevant within-method association. Positive values favour the same-space pair. Each point represents the full-sample estimate and bars show 95% pointwise intervals from 5,000 paired author bootstrap draws. Equal magnitudes retain PC1-derived directions. Adjusted PCA controls for community-block composition and posting role and removes the corresponding cyber indicators.

## Verification before submission

The original code uses midnight UTC at the start of 31 December 2025 as the inclusive cutoff. Extending it to the end of that day added two records and no eligible authors. Analyses here preserve the original cutoff. The authors should disclose that convention. The bootstrap assumes independent authors despite possible shared threads. The analyses were developed during revision. No raw text was manually adjudicated. The document provides proposed wording, with manuscript integration and final page references still outstanding.
