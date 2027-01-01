# AMIPO Gap 3 — Statistical validation

Seeds: 6

## Arm summaries
                               metric               arm  n_seeds        mean  sd_between_seeds    ci95_low   ci95_high
                             accuracy          original        1    0.863516               NaN    0.863516    0.863516
                             accuracy         protected        1    0.639028               NaN    0.639028    0.639028
                    average_precision          original        1    0.914052               NaN    0.914052    0.914052
                    average_precision         protected        1    0.707826               NaN    0.707826    0.707826
                    balanced_accuracy          original        1    0.857798               NaN    0.857798    0.857798
                    balanced_accuracy         protected        1    0.674600               NaN    0.674600    0.674600
                                   f1          original        1    0.866632               NaN    0.866632    0.866632
                                   f1         protected        1    0.703626               NaN    0.703626    0.703626
                            precision          original        1    0.833433               NaN    0.833433    0.833433
                            precision         protected        1    0.574093               NaN    0.574093    0.574093
         ranking_candidate_group_size          original        1    3.000000               NaN    3.000000    3.000000
         ranking_candidate_group_size         protected        1    3.000000               NaN    3.000000    3.000000
             ranking_eligible_queries          original        1 3480.000000               NaN 3480.000000 3480.000000
             ranking_eligible_queries         protected        1 3480.000000               NaN 3480.000000 3480.000000
         ranking_invalid_query_groups          original        1    0.000000               NaN    0.000000    0.000000
         ranking_invalid_query_groups         protected        1    0.000000               NaN    0.000000    0.000000
                          ranking_map          original        1    0.978496               NaN    0.978496    0.978496
                          ranking_map         protected        1    0.968439               NaN    0.968439    0.968439
                          ranking_mrr          original        1    0.978496               NaN    0.978496    0.978496
                          ranking_mrr         protected        1    0.968439               NaN    0.968439    0.968439
ranking_positive_candidates_per_query          original        1    1.000000               NaN    1.000000    1.000000
ranking_positive_candidates_per_query         protected        1    1.000000               NaN    1.000000    1.000000
               ranking_precision_at_1          original        1    0.961494               NaN    0.961494    0.961494
               ranking_precision_at_1         protected        1    0.938506               NaN    0.938506    0.938506
                               recall          original        1    0.911831               NaN    0.911831    0.911831
                               recall         protected        1    0.955685               NaN    0.955685    0.955685
                              roc_auc          original        1    0.924575               NaN    0.924575    0.924575
                              roc_auc         protected        1    0.761686               NaN    0.761686    0.761686
                        test_accuracy    fa_ldp_eps_0.5        5    0.696296      1.068632e-01    0.614815    0.781481
                        test_accuracy      fa_ldp_eps_1        5    0.729630      2.808472e-02    0.711111    0.755556
                        test_accuracy      fa_ldp_eps_2        5    0.785185      6.225088e-02    0.737037    0.837037
                        test_accuracy original_baseline        5    0.907407      0.000000e+00    0.907407    0.907407
                       test_binary_f1    fa_ldp_eps_0.5        5    0.160655      9.186176e-02    0.096935    0.236979
                       test_binary_f1      fa_ldp_eps_1        5    0.348374      1.437512e-01    0.225868    0.440994
                       test_binary_f1      fa_ldp_eps_2        5    0.400805      1.520861e-01    0.283158    0.515294
                       test_binary_f1 original_baseline        5    0.705882      0.000000e+00    0.705882    0.705882
                        test_macro_f1    fa_ldp_eps_0.5        5    0.485365      6.641097e-02    0.433768    0.536963
                        test_macro_f1      fa_ldp_eps_1        5    0.588124      7.307199e-02    0.525836    0.641414
                        test_macro_f1      fa_ldp_eps_2        5    0.634922      9.528920e-02    0.561063    0.706410
                        test_macro_f1 original_baseline        5    0.825469      0.000000e+00    0.825469    0.825469
              test_normalized_leakage    fa_ldp_eps_0.5        5    0.056503      1.217535e-01   -0.038092    0.151098
              test_normalized_leakage      fa_ldp_eps_1        5    0.244893      1.339653e-01    0.130700    0.342592
              test_normalized_leakage      fa_ldp_eps_2        5    0.330690      1.746969e-01    0.195282    0.461232
              test_normalized_leakage original_baseline        5    0.680026      0.000000e+00    0.680026    0.680026
                       test_precision    fa_ldp_eps_0.5        5    0.214943      1.761983e-01    0.095769    0.359559
                       test_precision      fa_ldp_eps_1        5    0.282444      9.967615e-02    0.195301    0.354286
                       test_precision      fa_ldp_eps_2        5    0.385000      1.668838e-01    0.260000    0.522727
                       test_precision original_baseline        5    0.750000      0.000000e+00    0.750000    0.750000
                  test_prior_macro_f1    fa_ldp_eps_0.5        5    0.454545      6.206335e-17    0.454545    0.454545
                  test_prior_macro_f1      fa_ldp_eps_1        5    0.454545      6.206335e-17    0.454545    0.454545
                  test_prior_macro_f1      fa_ldp_eps_2        5    0.454545      6.206335e-17    0.454545    0.454545
                  test_prior_macro_f1 original_baseline        5    0.454545      6.206335e-17    0.454545    0.454545
                          test_recall    fa_ldp_eps_0.5        5    0.177778      1.490712e-01    0.111111    0.311111
                          test_recall      fa_ldp_eps_1        5    0.466667      2.277100e-01    0.288889    0.622222
                          test_recall      fa_ldp_eps_2        5    0.422222      1.448712e-01    0.311111    0.533333
                          test_recall original_baseline        5    0.666667      0.000000e+00    0.666667    0.666667
                            threshold          original        1    0.418200               NaN    0.418200    0.418200
                            threshold         protected        1    0.392573               NaN    0.392573    0.392573
                  validation_macro_f1    fa_ldp_eps_0.5        5    0.663420      6.328520e-02    0.620181    0.716345
                  validation_macro_f1      fa_ldp_eps_1        5    0.627948      1.365004e-01    0.525306    0.732279
                  validation_macro_f1      fa_ldp_eps_2        5    0.728612      3.258892e-02    0.706628    0.757678
                  validation_macro_f1 original_baseline        5    0.958684      1.705606e-02    0.946228    0.971140

## Paired effects
                               metric baseline_arm protected_arm  n_seeds  n_paired_units  baseline_mean  protected_mean  mean_paired_delta_protected_minus_baseline  delta_ci95_low  delta_ci95_high paired_seed_sd cohens_dz wilcoxon_exact_p  sign_flip_permutation_p
                             accuracy     original     protected        1               1       0.863516        0.639028                                   -0.224488       -0.224488        -0.224488           None      None             None                      1.0
                    average_precision     original     protected        1               1       0.914052        0.707826                                   -0.206227       -0.206227        -0.206227           None      None             None                      1.0
                    balanced_accuracy     original     protected        1               1       0.857798        0.674600                                   -0.183198       -0.183198        -0.183198           None      None             None                      1.0
                                   f1     original     protected        1               1       0.866632        0.703626                                   -0.163006       -0.163006        -0.163006           None      None             None                      1.0
                            precision     original     protected        1               1       0.833433        0.574093                                   -0.259340       -0.259340        -0.259340           None      None             None                      1.0
         ranking_candidate_group_size     original     protected        1               1       3.000000        3.000000                                    0.000000        0.000000         0.000000           None      None             None                      1.0
             ranking_eligible_queries     original     protected        1               1    3480.000000     3480.000000                                    0.000000        0.000000         0.000000           None      None             None                      1.0
         ranking_invalid_query_groups     original     protected        1               1       0.000000        0.000000                                    0.000000        0.000000         0.000000           None      None             None                      1.0
                          ranking_map     original     protected        1               1       0.978496        0.968439                                   -0.010057       -0.010057        -0.010057           None      None             None                      1.0
                          ranking_mrr     original     protected        1               1       0.978496        0.968439                                   -0.010057       -0.010057        -0.010057           None      None             None                      1.0
ranking_positive_candidates_per_query     original     protected        1               1       1.000000        1.000000                                    0.000000        0.000000         0.000000           None      None             None                      1.0
               ranking_precision_at_1     original     protected        1               1       0.961494        0.938506                                   -0.022989       -0.022989        -0.022989           None      None             None                      1.0
                               recall     original     protected        1               1       0.911831        0.955685                                    0.043854        0.043854         0.043854           None      None             None                      1.0
                              roc_auc     original     protected        1               1       0.924575        0.761686                                   -0.162888       -0.162888        -0.162888           None      None             None                      1.0
                            threshold     original     protected        1               1       0.418200        0.392573                                   -0.025627       -0.025627        -0.025627           None      None             None                      1.0

## Holm correction
                               metric  p_value  holm_adjusted_p
                             accuracy      1.0              1.0
                    average_precision      1.0              1.0
                    balanced_accuracy      1.0              1.0
                                   f1      1.0              1.0
                            precision      1.0              1.0
         ranking_candidate_group_size      1.0              1.0
             ranking_eligible_queries      1.0              1.0
         ranking_invalid_query_groups      1.0              1.0
                          ranking_map      1.0              1.0
                          ranking_mrr      1.0              1.0
ranking_positive_candidates_per_query      1.0              1.0
               ranking_precision_at_1      1.0              1.0
                               recall      1.0              1.0
                              roc_auc      1.0              1.0
                            threshold      1.0              1.0

Delta is protected minus baseline. Interpret sign according to metric direction. Five seeds have limited inferential power; report intervals and effect sizes, not p-values alone.
Do not call these repeated-seed results unless input contains independent reruns.