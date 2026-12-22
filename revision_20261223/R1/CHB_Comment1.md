# CHB-D-26-09081 | Reviewer comment 1

Revision draft for coauthor review. The proposed passages below have not been inserted into the submitted PDF. Use the response in the past tense only after incorporating the edits. Results apply to the pooled sample.

## Proposed response to the reviewer

Thank you for identifying the inferential gap between observing weak discrimination and estimating the relative contributions of traits and methods. We agree that the original interpretation of R4 exceeded what our design could establish. Sixty of the 64 indicators have corresponding assignments, and the result depends on how the four remaining indicators are classified.

We repeated the paired comparison across all 16 binary assignments of the four indicators. We distinguish the original specification, two coherent alternatives and a structurally identical partition from twelve exploratory assignments that split a pair of related indicators. We used the same 500 author half-samples for every contrast. We also enumerated the entire restricted permutation distribution for each specification. Under the original classification, the difference was −0.000767 (95% interval −0.004956 to 0.003421). Classifying reply timing by timestamp changed its sign to +0.001984 (−0.001507 to 0.005474). Treating both link indicators as metadata and retaining reply timing in thread structure favoured the source partition by 0.004013. We report this result alongside all alternatives, with pointwise intervals and no selection based on statistical significance.

We also identified an inconsistency in the simulation percentages. The archived script reproduced a 7% pass rate at equal shares, whereas the submitted text reported 3%. We replaced the earlier percentages with an expanded simulation of 2,000 datasets per condition. R4 passed in 6.45% of equal-share simulations and 72.55% when traits accounted for three quarters of structured variance. These rates describe the behaviour of the decision rule under specified assumptions. We have withdrawn the inference that failure of R4 establishes that method variance equals or exceeds trait variance. We have also restricted the interpretation of the random benchmark to evidence of grouping and the interpretation of R4′ to the selected proxy pairs.

## Proposed manuscript text

### Section 3 | Replace the interpretation following the decision rules

R4 evaluates whether the CPST allocation satisfies all three specificity criteria under a specified assignment of indicators to data channels. If R2 holds and R4 fails, the observed grouping exceeds the random benchmark, but its attribution to CPST remains unresolved. Neither outcome estimates the relative contributions of traits and methods. R4′ separately assesses convergence and discrimination among the available proxy pairs.

### Section 6 | Paired comparisons and restricted permutations

We varied the source assignments of distinct link domains, social platform link share, median reply latency and fast reply share. The link measures use the recorded domain field, which can be classified by the content of the destination or by its storage as submission metadata. Reply timing requires both a parent relationship and timestamps. We therefore considered thread structure and timestamps as alternative sources. We retained the submitted specification as the reference. The analysis of alternative assignments was added during revision.

For each of 500 draws without replacement, we selected 1,297 of the 2,595 authors and recomputed the adjustments for record count and tenure, ranks, correlations and margins. We used the same authors for both partitions and all configurations. Following the original half-sampling procedure, we calculated pointwise 95% intervals as the full-sample difference plus or minus 1.96 times the standard deviation of the paired half-sample differences. For each source assignment, we enumerated all distinct reallocations of CPST labels within sources while preserving label counts in each source. The exact upper-tail probability is the proportion with a margin at least as large as the observed CPST margin, including ties. This reference distribution assumes exchangeability within channels. The paired interval and the restricted permutation test address different questions.

### Section 6 | Simulation

We generated 2,000 independent Gaussian datasets per condition with 2,595 authors and 64 indicators under the original source assignment. Each standardized indicator had a common factor contributing 0.05 of its variance, trait and channel factors jointly contributing 0.03, and independent residual variance of 0.92. The trait share of the 0.03 component took values of 0%, 25%, 50%, 75% and 100%. Independent factors were shared within their designated groups. We sampled the centred scatter matrix directly from its Gaussian sampling distribution with 2,594 degrees of freedom. Each replicate used 200 restricted relabellings. We report Wilson intervals for Monte Carlo uncertainty.

The simulation illustrates the three criteria under a simplified measurement model. It uses absolute Pearson correlations and uncorrected boundary associations. The empirical analysis uses adjusted Spearman correlations and reliability-corrected boundary associations. The simulation therefore illustrates sensitivity under this model and does not calibrate the empirical procedure exactly.

### Section 7.2 | Replace the pooled partition and simulation paragraphs

The CPST margin of 0.03144 exceeded all 1,000 unrestricted relabellings preserving block sizes (95th percentile 0.00578, p = 0.001). Random reassignment also disrupts groups derived from the same source. The comparison therefore establishes evidence of grouping while leaving its origin open.

The original source allocation agreed with CPST on 60 of 64 indicators. Its margin was 0.03220. The paired CPST minus source difference was −0.000767 (95% interval −0.004956 to 0.003421). Of 21,450 distinct within-channel reallocations, 2,500 equalled or exceeded the observed CPST margin (95th percentile 0.03345, exact p = 0.1166). The four boundary associations were mixed (Table 3). Only distinct link domains were closest to their assigned CPST space.

Assigning both timing indicators to timestamps yielded a difference of +0.001984 (−0.001507 to 0.005474). Assigning both link indicators to metadata while retaining reply timing in thread structure yielded −0.004013 (−0.008006 to −0.000019). The latter interval narrowly excluded zero in favour of the source allocation. Its upper limit is close to zero and the intervals are unadjusted across specifications. Assigning links to metadata and timing to timestamps made the two partitions identical. Across the 15 distinct alternatives, 14 intervals included zero and no restricted upper-tail probability fell below 0.05 (Supplementary Table S1). The direction of the contrast depended on the source definitions.

In the simulation, R4 passed in 0, 0, 129, 1,451 and 1,966 of 2,000 replicates as the trait share increased from 0% to 100% in increments of 25 percentage points. At equal shares, the CPST margin exceeded the channel margin in 1,274 replicates and the restricted threshold in 1,999, but all four boundary indicators favoured their assigned traits in only 132. Even at a trait share of 75%, the joint rule failed in 549 replicates (27.45%). The observed failure of R4 leaves the relative magnitude of trait and method variance unresolved.

### Table 11 | Replace the R4 outcome

R4 unmet. Reference difference −0.000767 [−0.004956, 0.003421], exact restricted p = 0.1166. The contrast changes sign across assignments. Simulated pass rate at equal shares 6.45%.

### Figure 6 | Proposed caption

Panel A shows the CPST margin minus the source margin for the three distinct assignments that keep each indicator pair together. Bars show pointwise 95% intervals from 500 paired author half-samples. Panel B shows the proportion satisfying all three R4 criteria at each simulated trait share. Bars show 95% Wilson intervals for 2,000 simulations per setting. The two zero counts have upper limits of 0.19%.

### Discussion and conclusion

The high correspondence between theoretical spaces and data channels limits what can be inferred from the partition comparison. Small changes in the treatment of links and reply timing reversed the ordering of the margins. The comparison does not establish equivalence between partitions or identify how much variance arises from traits and methods. The cross-method analysis addresses a separate question about convergence between selected proxies.

## Editorial checks before submission

- Retain the community-specific and clustering results separately. Their original analyses were not rerun in this step. If retaining the old Figure 6 benchmarks, move the old figure to the supplement and update its restricted threshold to 0.03345 or explicitly label the old Monte Carlo estimate.
- Replace the pooled 2,000-permutation description with exact enumeration. The archived estimate of 0.1104 used sampled permutations. The exact value of 2,500/21,450 removes this source of Monte Carlo error.
- The original script also reproduced 99% at full trait share, versus 98% in the manuscript. The source of the earlier percentages is unknown. Keep the original outputs and disclose the change.
- Remove the dominance claim in the highlights, abstract, introduction, discussion, conclusion and repository description. Check Table 11, the caption and all references to simulation percentages. Address R4′ in comments 2–4 before finalising the letter.
