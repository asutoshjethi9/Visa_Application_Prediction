import os
import sys
import json
import numpy as np
from data import load_csv,FeatureBuilder,stratified_split,stratified_folds
from models import LogisticRegression,DecisionTree,RandomForest,GradientBoosting
from metrics import scores,best_threshold,risk_groups
from plots import Plotter

def main(path="Visadataset.csv"):
    rows,y=load_csv(path)
    train_idx,test_idx=stratified_split(y)
    train_rows=[rows[i] for i in train_idx]
    test_rows=[rows[i] for i in test_idx]
    y_train=y[train_idx]
    y_test=y[test_idx]
    builder=FeatureBuilder()
    x_train=builder.fit_transform(train_rows)
    x_test=builder.transform(test_rows)
    print("Rows:",len(rows),"Features:",x_train.shape[1])
    print("Class balance:",{ "Certified":round(float(y.mean()),4),"Denied":round(float(1-y.mean()),4)})
    models={
        "Logistic Regression":LogisticRegression(),
        "Decision Tree":DecisionTree(max_leaves=24,max_depth=6,min_leaf=30),
        "Random Forest":RandomForest(n_trees=60,max_features=7),
        "Gradient Boosting":GradientBoosting()
    }
    cv_results={}
    for name,model in models.items():
        fold_scores=[]
        for fold_id,val_idx in enumerate(stratified_folds(y_train,5)):
            mask=np.ones(len(y_train),dtype=bool)
            mask[val_idx]=False
            if name=="Gradient Boosting":
                fit_model=GradientBoosting(seed=100+fold_id)
                fit_model.fit(x_train[mask],y_train[mask],(x_train[val_idx],y_train[val_idx]))
            elif name=="Logistic Regression":
                fit_model=LogisticRegression().fit(x_train[mask],y_train[mask])
            elif name=="Decision Tree":
                fit_model=DecisionTree(max_leaves=24,max_depth=6,min_leaf=30).fit(x_train[mask],y_train[mask])
            else:
                fit_model=RandomForest(n_trees=60,max_features=7,seed=100+fold_id).fit(x_train[mask],y_train[mask])
            fold_scores.append(scores(y_train[val_idx],fit_model.predict_proba(x_train[val_idx])))
        cv_results[name]={k:float(np.mean([s[k] for s in fold_scores])) for k in ["auc","log_loss","accuracy"]}
        print(name,cv_results[name])
    winner=max(cv_results,key=lambda n:(cv_results[n]["auc"],-cv_results[n]["log_loss"]))
    print("Selected using cross-validation:",winner)
    final=models[winner]
    if winner=="Gradient Boosting":
        final=GradientBoosting()
        rng=np.random.default_rng(81)
        perm=rng.permutation(len(y_train))
        n_val=max(1,int(.1*len(perm)))
        fit_idx=perm[n_val:]
        val_idx=perm[:n_val]
        final.fit(x_train[fit_idx],y_train[fit_idx],(x_train[val_idx],y_train[val_idx]))
    else:
        final.fit(x_train,y_train)
    p_test=final.predict_proba(x_test)
    default_scores=scores(y_test,p_test,.5)
    cv_p=[]
    cv_y=[]
    for fold_id,val_idx in enumerate(stratified_folds(y_train,5)):
        mask=np.ones(len(y_train),dtype=bool)
        mask[val_idx]=False
        if winner=="Gradient Boosting":
            m=GradientBoosting(seed=200+fold_id).fit(x_train[mask],y_train[mask],(x_train[val_idx],y_train[val_idx]))
        elif winner=="Random Forest":
            m=RandomForest(seed=200+fold_id).fit(x_train[mask],y_train[mask])
        elif winner=="Decision Tree":
            m=DecisionTree(max_leaves=24,max_depth=6,min_leaf=30).fit(x_train[mask],y_train[mask])
        else:
            m=LogisticRegression().fit(x_train[mask],y_train[mask])
        cv_p.extend(m.predict_proba(x_train[val_idx]).tolist())
        cv_y.extend(y_train[val_idx].tolist())
    threshold=best_threshold(np.array(cv_y),np.array(cv_p))
    adjusted=scores(y_test,p_test,threshold)
    output={
        "rows":len(rows),"test_rows":len(test_idx),"features":builder.feature_names,"winner":winner,
        "cross_validation":cv_results,"test_default_threshold":{k:v for k,v in default_scores.items() if k!="confusion_matrix"},
        "test_default_confusion_matrix":default_scores["confusion_matrix"].tolist(),
        "selected_threshold":threshold,
        "test_selected_threshold":{k:v for k,v in adjusted.items() if k!="confusion_matrix"},
        "test_selected_confusion_matrix":adjusted["confusion_matrix"].tolist(),
        "risk_groups":risk_groups(y_test,p_test)
    }
    os.makedirs("outputs",exist_ok=True)
    with open("outputs/results.txt","w",encoding="utf-8") as f:
        f.write(json.dumps(output,indent=2))
    plotter=Plotter("outputs")
    plotter.problem_scorecard()
    plotter.overview(rows,y)
    plotter.comparison(cv_results)
    plotter.final_results(y_test,p_test,threshold)
    plotter.importance(final,x_test,y_test)
    demo_tree=DecisionTree(max_leaves=12,max_depth=3,min_leaf=30).fit(x_train,y_train)
    plotter.sample_tree(demo_tree)
    print(json.dumps(output,indent=2))
    print("Outputs saved in outputs/")
if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else "Visadataset.csv")
