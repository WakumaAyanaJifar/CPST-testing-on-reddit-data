# Weekly reliability and cross-method sensitivity
CHB-D-26-09081 · Working results for Comments 2, 3 and 4

## What changed

The original reliability findings reproduce. The strongest sensitivity is social. Its lower weekly reliability persists when the same authors are used for both estimates. The adjusted social contrast is much closer to zero than the original. Its interval includes zero in both community blocks. This weakens the case for generalising the original social result across specifications.

## Proposed response to the reviewer

Thank you for asking whether the observed convergence depends on reliability, the content of the composites and the composition of the sample. We compared alternating records with alternating weeks, examined physical facets separately and repeated the available native-channel comparisons after adjustment for community composition and posting role. We interpret the weekly control as a test of temporal repeatability. A consistent procedure can yield repeatable scores even when a second proxy measures a different aspect of behaviour.

For the 2,412 authors represented in both weekly halves, the social indicator median fell from 0.801 to 0.548 when the split changed from alternating records to alternating weeks. Social composite reliability fell from 0.798 to 0.505. Correcting both sides of the contrast with weekly estimates made the social contrast more negative. In a separate analysis of all 2,595 authors, the social contrast was sensitive to the inclusion of community and posting variables. The adjusted estimate was −0.0347 (95% interval −0.0942 to 0.0220). We therefore regard the evidence for a negative social contrast as sensitive to the measurement and adjustment choices.

This response covers only the analyses listed here. The complete six contrasts, targeted sleep reports and comparable reply coverage remain open.

## Proposed results and tables

Among 2,595 authors, 2,492 contributed to the first eligible weekly half and 2,515 to the second. Both halves were available for 2,412 authors (92.95%). The common sample included 1,577 authors from the anxiety block and 835 from the disengagement block. Record counts reconciled across the two halves for every retained author.

| Space | Original record median | Original weekly median | Record median, same sample | Weekly median, same sample |
|---|---:|---:|---:|---:|
| Cyber | .955 | .864 | .961 | .865 |
| Physical | .930 | .787 | .935 | .787 |
| Social | .799 | .561 | .801 | .548 |
| Thinking | .861 | .829 | .874 | .829 |

The original procedure adjusts for activity and tenure in each available half before intersecting authors. The last two columns repeat the adjustments after restricting both halves to the common sample. Values are medians across indicators of Spearman–Brown reliability. Individual indicators can have fewer observed cases.

The same-space correlations across weekly halves were .876, .827, .338 and .871 for cyber, physical, social and thinking scores, respectively. Each exceeded its largest within-half different-space correlation (.161, .176, .176 and .123). The social score therefore passed the relative criterion despite modest temporal agreement. This comparison uses the same feature definitions in each half and cannot establish content alignment across methods.

### Composite content

We reproduced all ten available off-diagonal entries of the five-score submatrix of Table 4 to the precision of the archived results. The original physical component explained 30.2% of its indicator variance. Its absolute correlations with the tempo and density components were .947 and .924, compared with .184 for rhythm. These are overlapping composites and their associations are descriptive. Rhythm and tempo correlated only .037 in absolute value. The rhythm and tempo components correlated .016 and .036 in absolute value with the broad sleep and somatic vocabulary component. The broad text proxy cannot establish convergence with time-specific personal sleep reports.

With equal magnitudes for weights and signs aligned to the first principal component, the absolute physical and social cross-method correlations were .013 and .059, respectively, compared with .035 and .073 using PCA. Alignment of signs is data-dependent. This sensitivity check changes the weights, without independently validating the content. Sleep and somatic terms and three pronoun indicators are reused from the thinking block. Thinking has no independent second method.

### Native-channel contrasts on the common sample

Each contrast subtracts the largest absolute correlation with a different native score from the absolute correlation with the same-space textual proxy. Negative estimates indicate that a native comparator was stronger. The strongest comparator was selected anew in every paired author bootstrap. Intervals are pointwise 95% percentile intervals.

| Correction | Physical | Social | Valid draws |
|---|---|---|---:|
| None | −.139 [−.196, −.080] | −.165 [−.226, −.105] | 5,000 |
| Alternating records | −.157 [−.229, −.089] | −.182 [−.258, −.114] | 4,970 |
| Alternating weeks | −.217 [−.299, −.129] | −.236 [−.326, −.149] | 5,000 |
| Weekly minus record correction | −.060 [−.082, −.028] | −.055 [−.079, −.029] | 4,970 |

The same 2,412 authors were eligible throughout. Each resample refitted activity and tenure adjustments, rank transformations and principal components in the full data and all four halves. The first component was oriented towards the block mean as in the archive. The Spearman–Brown correction used Pearson correlations of paired composite scores. All target and comparator correlations were divided by the geometric mean of their composite reliabilities. Thirty record-split draws yielded nonpositive native reliability estimates (29 physical, one social). Undefined corrected contrasts were omitted and counted. Correction is a sensitivity analysis because the halves may differ in both behaviour and measurement error. Raw estimates remain primary.

### Adjusted comparisons

The adjustment uses author shares of anxiety and disengagement records and submission share. These three indicators were excluded from the cyber composite. This is block-level composition adjustment. It cannot account for all differences between individual subreddits. Values are uncorrected for reliability and use 5,000 author resamples per sample. These intervals describe each adjusted contrast separately.

| Sample | n | Physical | Social |
|---|---:|---|---|
| All | 2,595 | −.1268 [−.1767, −.0647] | −.0347 [−.0942, .0220] |
| Anxiety | 1,707 | −.1225 [−.1788, −.0499] | .0097 [−.0600, .0714] |
| Disengagement | 888 | −.1354 [−.2204, −.0251] | −.1107 [−.2143, .0001] |

The original full-sample social contrast was −.1597. Removing the three indicators alone yielded −.1416. With this reduced cyber composite the contrast was −.0625 after composition adjustment alone and −.1294 after role adjustment alone. Joint adjustment changed the strongest social comparator from cyber to physical. These differences are descriptive. The intervals do not test the change between specifications or equality across communities.

## Scope

No simulated authors were used. Resampling reuses observed authors. Bootstrap inference assumes independent authors and does not account for dependence through shared threads. The missing platform vocabulary score prevents estimation of the cyber target and the full text-side maxima. Only two of the six original contrasts are therefore estimated directly. No private records, author identifiers or exact timestamps are included in this package. No changes were made to the submitted paper.
