import numpy as np

def problem_scorecard():
    return [
        ("Predict visa decision",5,4,5,5,"AUC baseline comparison"),
        ("Audit approval gaps",5,3,4,2,"approval-rate differences"),
        ("Predict prevailing wage",5,1,2,5,"regression R2"),
        ("Detect wage-unit errors",0,4,3,1,"rule-based anomaly rate"),
        ("Group similar applications",0,2,2,1,"clustering validation")
    ]

def print_scorecard():
    print("Problem statement scorecard")
    for row in problem_scorecard():
        print(row)
