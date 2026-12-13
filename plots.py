import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from metrics import scores

class Plotter:
    def __init__(self,outdir):
        self.outdir=outdir
        os.makedirs(outdir,exist_ok=True)
    def save(self,name):
        plt.tight_layout()
        plt.savefig(os.path.join(self.outdir,name),dpi=160,bbox_inches="tight")
        plt.close()
    def problem_scorecard(self):
        labels=["Visa decision","Approval gap audit","Wage prediction","Wage-unit audit","Clustering"]
        totals=[19,14,13,8,5]
        plt.figure(figsize=(9,5))
        plt.barh(labels[::-1],totals[::-1])
        plt.xlabel("Judgement score out of 20")
        plt.title("Problem statement selection")
        self.save("01_problem_statements.png")
    def sample_tree(self,model):
        tree=getattr(model,"tree",None)
        root=getattr(tree,"root",None)
        if root is None:
            return
        fig,ax=plt.subplots(figsize=(12,6))
        def draw(node,x,y,dx,level):
            label=(f"Feature {node.feature} <= {node.threshold:.2f}" if node.feature>=0 else f"Certified: {node.value:.0%}")
            ax.text(x,y,label,ha="center",va="center",bbox={"boxstyle":"round,pad=0.4","fc":"white","ec":"black"},fontsize=8)
            if node.feature>=0 and level<3:
                for child,sign,offset in ((node.left,"Yes",-1),(node.right,"No",1)):
                    nx=x+offset*dx
                    ny=y-1.1
                    ax.plot([x,nx],[y-.08,ny+.12],color="black",linewidth=.8)
                    ax.text((x+nx)/2,(y+ny)/2,sign,fontsize=8,ha="center")
                    draw(child,nx,ny,dx*.52,level+1)
        draw(root,0,0,3,0)
        ax.set_xlim(-7,7)
        ax.set_ylim(-4.2,.8)
        ax.axis("off")
        ax.set_title("Illustrative decision-tree structure")
        self.save("06_decision_tree.png")
    def overview(self,rows,y):
        fig,axs=plt.subplots(2,2,figsize=(12,8))
        groups=[("education_of_employee",["High School","Bachelor's","Master's","Doctorate"]),("has_job_experience",["N","Y"]),("continent",sorted(set(r["continent"] for r in rows))),("unit_of_wage",["Hour","Week","Month","Year"])]
        for ax,(key,cats) in zip(axs.flat,groups):
            rates=[np.mean([y[i] for i,r in enumerate(rows) if r[key]==c]) for c in cats]
            ax.bar(cats,rates)
            ax.set_title(key.replace("_"," ").title())
            ax.set_ylim(0,1)
            ax.tick_params(axis="x",rotation=25)
            ax.set_ylabel("Certified rate")
        self.save("02_data_overview.png")
    def comparison(self,results):
        names=list(results)
        fig,axs=plt.subplots(1,3,figsize=(14,4))
        for ax,key in zip(axs,["auc","log_loss","accuracy"]):
            vals=[results[n][key] for n in names]
            ax.bar(names,vals)
            ax.set_title(key.replace("_"," ").title())
            ax.tick_params(axis="x",rotation=35)
        self.save("03_model_comparison.png")
    def final_results(self,y,p,threshold):
        fig,axs=plt.subplots(1,3,figsize=(14,4))
        order=np.argsort(p)
        ys=np.asarray(y)[order]
        ps=np.asarray(p)[order]
        positives=np.sum(y)
        negatives=len(y)-positives
        tpr=[]
        fpr=[]
        for cut in np.linspace(0,1,101):
            pred=p>=cut
            tpr.append(np.sum(pred&(y==1))/max(positives,1))
            fpr.append(np.sum(pred&(y==0))/max(negatives,1))
        axs[0].plot(fpr,tpr)
        axs[0].plot([0,1],[0,1],"--")
        axs[0].set_title("ROC curve")
        from metrics import confusion_matrix
        cm=confusion_matrix(y,(p>=threshold).astype(int))
        axs[1].imshow(cm)
        axs[1].set_xticks([0,1],["Denied","Certified"])
        axs[1].set_yticks([0,1],["Denied","Certified"])
        axs[1].set_title("Confusion matrix")
        for i in range(2):
            for j in range(2):
                axs[1].text(j,i,str(cm[i,j]),ha="center",va="center")
        risk=1-p
        bins=[risk<.2,(risk>=.2)&(risk<.5),risk>=.5]
        rates=[np.mean(y[m]==0) if m.any() else 0 for m in bins]
        axs[2].bar(["Low","Medium","High"],rates)
        axs[2].set_ylim(0,1)
        axs[2].set_title("Observed denial rate by risk")
        self.save("04_final_results.png")
    def importance(self,model,x,y):
        base=auc_score_local(y,model.predict_proba(x))
        rng=np.random.default_rng(7)
        values=[]
        for j in range(x.shape[1]):
            xp=x.copy()
            xp[:,j]=rng.permutation(xp[:,j])
            values.append(max(0,base-auc_score_local(y,model.predict_proba(xp))))
        order=np.argsort(values)[::-1][:15]
        plt.figure(figsize=(10,6))
        plt.barh([str(i) for i in order[::-1]],[values[i] for i in order[::-1]])
        plt.xlabel("AUC decrease")
        plt.ylabel("Feature index")
        plt.title("Permutation importance")
        self.save("05_feature_importance.png")

def auc_score_local(y,p):
    from metrics import auc_score
    return auc_score(y,p)
