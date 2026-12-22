## Mean test AUC per dataset (10 seeds, 100 training rows)
|                                   |   nano_base |   nano_binonly |   nano_catmix |   logreg_onehot |   lightgbm |   tabpfn_v4_default |
|:----------------------------------|------------:|---------------:|--------------:|----------------:|-----------:|--------------------:|
| ('categorical', 'car-evaluation') |       0.697 |          0.973 |         0.952 |           0.975 |      0.98  |               0.981 |
| ('categorical', 'kr-vs-kp')       |       0.856 |          0.925 |         0.91  |           0.937 |      0.945 |               0.943 |
| ('categorical', 'nursery')        |       1     |          1     |         1     |           1     |      1     |               1     |
| ('categorical', 'tic-tac-toe')    |       0.517 |          0.666 |         0.692 |           0.764 |      0.781 |               0.784 |
| ('categorical', 'vote')           |       0.968 |          0.982 |         0.983 |           0.984 |      0.971 |               0.983 |
| ('mixed', 'adult-income')         |       0.818 |          0.855 |         0.853 |           0.862 |      0.819 |               0.86  |
| ('mixed', 'australian')           |       0.873 |          0.914 |         0.901 |           0.91  |      0.899 |               0.916 |
| ('mixed', 'bank-marketing')       |       0.768 |          0.802 |         0.836 |           0.817 |      0.741 |               0.855 |
| ('mixed', 'churn-telecom')        |       0.788 |          0.829 |         0.82  |           0.74  |      0.78  |               0.815 |
| ('mixed', 'credit-g')             |       0.748 |          0.756 |         0.738 |           0.742 |      0.698 |               0.75  |
| ('numeric', 'blood-transfusion')  |       0.701 |          0.72  |         0.696 |           0.745 |      0.682 |               0.744 |
| ('numeric', 'diabetes')           |       0.759 |          0.814 |         0.808 |           0.796 |      0.772 |               0.813 |
| ('numeric', 'heart-statlog')      |       0.841 |          0.902 |         0.88  |           0.895 |      0.869 |               0.909 |
| ('travel', 'airlines-delay')      |       0.546 |          0.588 |         0.583 |           0.622 |      0.579 |               0.626 |
| ('travel', 'hotel-cancel')        |       0.762 |          0.754 |         0.765 |           0.797 |      0.756 |               0.805 |

## Mean AUC by group
| group       |   nano_base |   nano_binonly |   nano_catmix |   logreg_onehot |   lightgbm |   tabpfn_v4_default |
|:------------|------------:|---------------:|--------------:|----------------:|-----------:|--------------------:|
| categorical |       0.808 |          0.909 |         0.907 |           0.932 |      0.936 |               0.938 |
| mixed       |       0.799 |          0.831 |         0.829 |           0.814 |      0.787 |               0.839 |
| numeric     |       0.767 |          0.812 |         0.795 |           0.812 |      0.775 |               0.822 |
| travel      |       0.654 |          0.671 |         0.674 |           0.709 |      0.667 |               0.716 |

## CatMix minus stock (paired over seeds)
| dataset           |   mean |    se |
|:------------------|-------:|------:|
| adult-income      |  0.035 | 0.007 |
| airlines-delay    |  0.037 | 0.004 |
| australian        |  0.028 | 0.017 |
| bank-marketing    |  0.067 | 0.012 |
| blood-transfusion | -0.005 | 0.011 |
| car-evaluation    |  0.255 | 0.017 |
| churn-telecom     |  0.032 | 0.015 |
| credit-g          | -0.01  | 0.006 |
| diabetes          |  0.049 | 0.006 |
| heart-statlog     |  0.039 | 0.009 |
| hotel-cancel      |  0.003 | 0.006 |
| kr-vs-kp          |  0.054 | 0.025 |
| nursery           |  0     | 0     |
| tic-tac-toe       |  0.175 | 0.013 |
| vote              |  0.015 | 0.003 |

## CatMix minus ordered-bins ablation (paired)
| dataset           |   mean |    se |
|:------------------|-------:|------:|
| adult-income      | -0.002 | 0.005 |
| airlines-delay    | -0.005 | 0.006 |
| australian        | -0.013 | 0.002 |
| bank-marketing    |  0.034 | 0.009 |
| blood-transfusion | -0.024 | 0.006 |
| car-evaluation    | -0.021 | 0.004 |
| churn-telecom     | -0.009 | 0.006 |
| credit-g          | -0.019 | 0.005 |
| diabetes          | -0.006 | 0.002 |
| heart-statlog     | -0.022 | 0.004 |
| hotel-cancel      |  0.011 | 0.003 |
| kr-vs-kp          | -0.015 | 0.007 |
| nursery           |  0     | 0     |
| tic-tac-toe       |  0.026 | 0.009 |
| vote              |  0.001 | 0.001 |

CatMix clearly better (>2 SE) on 10, clearly worse on 0, within noise on 5 of 15 datasets. Overall mean AUC 0.828 vs 0.776.
