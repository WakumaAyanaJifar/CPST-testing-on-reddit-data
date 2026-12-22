# Comment 1 replication

Use Python 3.10+ with the analysis dependencies from the uploaded CF2E repository. Extract the repository into a separate folder. From this package directory run the commands below, replacing ROOT with that repository directory (the one containing data and scripts). No private data required. Run on a working copy to preserve these outputs.

    python analysis.py "ROOT"
    python power.py "ROOT"
    python figure.py

To verify the archived simulation separately run python "ROOT/scripts/r4_power.py" and compare the output with original_rerun.txt. The original run used seed 7. The expanded independent simulation uses seeds 20261214 plus the percentage condition and five worker processes. The Gaussian model is unchanged. The Wishart construction draws the centred scatter directly, using the Bartlett factor and the model covariance, so individual pseudorandom draws differ from those of the archive. The channel, null95 and features columns count separate criteria. Joint counts require all three. This is a model-based sensitivity exercise with fixed sample size and overlap. It does not estimate variance shares in Reddit users.

analysis.py uses the archived preprocessing and checks the original paired result to absolute tolerance 1e-10. The random benchmark and paired half-samples each start at seed 42. The paired_margins file stores the 500 draws by assignment. For sensitivity.csv read bits as a four-character string. In order, the bits indicate domain count, social link share, median reply latency and fast reply share. 0 uses the CPST-equivalent assignment and 1 the original source assignment. The internal labels C/P/S/T stand for metadata/time/thread/content in this file. Table S1 uses different, mnemonic source abbreviations as explained above that table. The self-comparison has a degenerate null and must be omitted from inference. The full restricted enumeration chooses 2 of 26 content positions and 2 of 12 thread positions, giving 325 × 66 possible allocations. The half-sample intervals are descriptive, with no simultaneous coverage guarantee. Exact probabilities are conditional on within-channel exchangeability.

Inputs and environment follow.
3.12.16 (main, Oct 26 2026, 14:08:45) [Clang 23.1.3 ] 2.3.5 2.2.3 1.17.0 1.8.0 3.10.8
5fbd7e8dc050acbcf05342f63a82abf9b13b7913fd08c361a80ee2beaaf0c4a3  upload/CPST-testing-on-reddit-data-CF2E(1).zip
88bbb9d1e95392ef5c89440405a52c74bb6912d6c67beabc46480309c460b105  data/cpst_features.csv
69c629b18c7379488c8fa48917f037583fe432b27d20145568c44e8bf9941cbe  data/cpst_features_h1.csv
b47eaa6de161004c64c754660fbba7f7a609cda6901d92e4e38132725063515e  data/cpst_features_h2.csv
8a426344bb96b466fd48ee1419fb857577e8689dfa4fdea0526fb9525eab4e60  scripts/analyze_spaces_v2.py
b3f46ffe93eaf23dd3f5ce180380a4e28093ce7a18273eeca105f8e9981cc62f  scripts/analyze_validity.py
335ab0c592ae2800cc14f611527d0b7b06c12ec59c7dfcd37c00ebf054d90db1  scripts/extract_cpst_features.py
9dd37d10c60f71bcb71c475cf16ed353d2617d21b988d2bbde4bd34543ba6a33  scripts/fomo_collector_v6.py
cf131cff261b18deb6d0e1e7cdc77e2cc71d76544561c05fbddb13791adf72fc  scripts/make_figures.py
bc221c9d061a42a3a40e3a97c269ba3be30ecad44cdab5778b47a4cdf297de30  scripts/mh_robustness.py
85bc1e377ead12c2bc16eba93f127c75cf9f9dd4201e204f969705679bb7438b  scripts/prepare_public_data.py
4ccaf8390a7be43faad7a650c4b2e41068ca631c2494c124704bfaab96e4871d  scripts/r4_power.py
2408b10ea67c288c35c8676a10514f19cc2a6c3b3320eac7fb7488d2278cbe69  scripts/recover_and_expand.py
8778437f7e9aa7dcb141ea8ac623b2e6878b850a56cb5c94639a5d614b71441e  scripts/revision2_channel.py
f7dc34af189338c41524183789c653adb722f71c3bdb9927350bd5a6680113e0  scripts/revision3_checks.py
14331647849ca01a779450e0fd48b7e9f2062d0544bfa6d6f420badb11c1e666  scripts/revision4_final.py
3432387addf1f36649d0f96909c0b5afd38d4849a936ae6007369b6b6036ee49  scripts/revision_analyses.py
d7a326565dc7ec34148ede0b06e96ed3e9d3645adcccff7e7960f1036f4e0d83  scripts/revision_b1_check.py
929725502ad1504c6afc94e4c1f2839b58d81cdbfe83baedfe3280ec1217c091  scripts/revision_b7_loadings.py
