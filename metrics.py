import numpy as np

def confusion_matrix(y,pred):
    y=np.asarray(y).astype(int)
    pred=np.asarray(pred).astype(int)
    return np.array([[np.sum((y==0)&(pred==0)),np.sum((y==0)&(pred==1))],[np.sum((y==1)&(pred==0)),np.sum((y==1)&(pred==1))]])

def auc_score(y,p):
    y=np.asarray(y).astype(int)
    p=np.asarray(p,float)
    order=np.argsort(p,kind="mergesort")
    ranks=np.empty(len(p),float)
    i=0
    while i<len(p):
        j=i+1
        while j<len(p) and p[order[j]]==p[order[i]]:
            j+=1
        ranks[order[i:j]]=(i+j-1)/2+1
        i=j
    n1=np.sum(y==1)
    n0=np.sum(y==0)
    if n1==0 or n0==0:
        return float("nan")
    return float((ranks[y==1].sum()-n1*(n1+1)/2)/(n1*n0))

def log_loss(y,p):
    y=np.asarray(y,float)
    p=np.clip(np.asarray(p,float),1e-9,1-1e-9)
    return float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p)))

def scores(y,p,threshold=0.5):
    pred=(p>=threshold).astype(int)
    cm=confusion_matrix(y,pred)
    tn,fp,fn,tp=cm.ravel()
    accuracy=(tp+tn)/len(y)
    precision=tp/max(tp+fp,1)
    recall=tp/max(tp+fn,1)
    denied_recall=tn/max(tn+fp,1)
    f1=2*precision*recall/max(precision+recall,1e-12)
    return {"accuracy":float(accuracy),"precision_certified":float(precision),"recall_certified":float(recall),"recall_denied":float(denied_recall),"f1_certified":float(f1),"balanced_accuracy":float((recall+denied_recall)/2),"auc":auc_score(y,p),"log_loss":log_loss(y,p),"confusion_matrix":cm}

def best_threshold(y,p):
    candidates=np.linspace(0.2,0.85,132)
    best=(0.5,-1)
    for t in candidates:
        s=scores(y,p,t)
        if s["balanced_accuracy"]>best[1]:
            best=(float(t),s["balanced_accuracy"])
    return best[0]

def risk_groups(y,p):
    risk=1-np.asarray(p)
    out={}
    for name,mask in (("Low risk",risk<0.2),( "Medium risk",(risk>=0.2)&(risk<0.5)),("High risk",risk>=0.5)):
        out[name]={"cases":int(mask.sum()),"denial_rate":float(np.mean(np.asarray(y)[mask]==0)) if mask.any() else float("nan")}
    return out
