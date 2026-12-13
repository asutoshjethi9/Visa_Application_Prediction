import numpy as np
from structures import MaxHeap

def sigmoid(z):
    z=np.clip(z,-35,35)
    return 1.0/(1.0+np.exp(-z))

class Model:
    def fit(self,x,y):
        raise NotImplementedError
    def predict_proba(self,x):
        raise NotImplementedError
    def predict(self,x,threshold=0.5):
        return (self.predict_proba(x)>=threshold).astype(int)

class LogisticRegression(Model):
    def __init__(self,lam=1.0,max_iter=30):
        self.lam=lam
        self.max_iter=max_iter
    def fit(self,x,y):
        x=np.asarray(x,float)
        y=np.asarray(y,float)
        z=np.column_stack([np.ones(len(x)),x])
        w=np.zeros(z.shape[1])
        reg=np.eye(z.shape[1])*self.lam
        reg[0,0]=0
        for _ in range(self.max_iter):
            p=sigmoid(z@w)
            g=z.T@(p-y)+reg@w
            h=(z.T*(p*(1-p)))@z+reg+np.eye(z.shape[1])*1e-8
            step=np.linalg.solve(h,g)
            w-=step
            if np.linalg.norm(step)<1e-6:
                break
        self.w=w
        return self
    def predict_proba(self,x):
        return sigmoid(np.column_stack([np.ones(len(x)),x])@self.w)

class Node:
    __slots__=("value","feature","threshold","left","right")
    def __init__(self,value,feature=-1,threshold=0,left=None,right=None):
        self.value=value
        self.feature=feature
        self.threshold=threshold
        self.left=left
        self.right=right

class Tree:
    def __init__(self,max_leaves=24,max_depth=6,min_leaf=30,max_features=None,bins=32,lam=1.0,mode="classification",seed=0):
        self.max_leaves=max_leaves
        self.max_depth=max_depth
        self.min_leaf=min_leaf
        self.max_features=max_features
        self.bins=bins
        self.lam=lam
        self.mode=mode
        self.rng=np.random.default_rng(seed)
    def _prob(self,idx):
        return float(np.mean(self.y[idx]))
    def _score(self,idx):
        if self.mode=="classification":
            p=np.clip(self._prob(idx),1e-8,1-1e-8)
            return 2*p*(1-p)
        return float(np.var(self.y[idx]))
    def _best_split(self,idx,depth):
        if depth>=self.max_depth or len(idx)<2*self.min_leaf:
            return None
        features=np.arange(self.x.shape[1])
        if self.max_features is not None and self.max_features<len(features):
            features=self.rng.choice(features,self.max_features,replace=False)
        parent=self._score(idx)
        best=None
        for j in features:
            vals=self.x[idx,j]
            unique=np.unique(vals)
            if len(unique)<2:
                continue
            if len(unique)>self.bins+1:
                cuts=np.unique(np.quantile(vals,np.linspace(0,1,self.bins+1)[1:-1]))
            else:
                cuts=(unique[:-1]+unique[1:])/2
            for cut in cuts:
                mask=vals<=cut
                nl=int(mask.sum())
                nr=len(idx)-nl
                if nl<self.min_leaf or nr<self.min_leaf:
                    continue
                left=idx[mask]
                right=idx[~mask]
                gain=parent-(nl/len(idx))*self._score(left)-(nr/len(idx))*self._score(right)
                if best is None or gain>best[0]:
                    best=(float(gain),int(j),float(cut),left,right)
        return best
    def fit(self,x,y):
        self.x=np.asarray(x,float)
        self.y=np.asarray(y,float)
        root_idx=np.arange(len(self.y))
        base=float(np.mean(self.y)) if self.mode=="classification" else float(np.mean(self.y))
        self.root=Node(base)
        leaves=1
        heap=MaxHeap()
        split=self._best_split(root_idx,0)
        if split and split[0]>1e-12:
            heap.push((split[0],0,self.root,root_idx,split))
        serial=1
        while len(heap) and leaves<self.max_leaves:
            gain,depth,node,idx,split=heap.pop()
            if gain<=1e-12:
                break
            _,j,cut,left_idx,right_idx=split
            node.feature=j
            node.threshold=cut
            node.left=Node(float(np.mean(self.y[left_idx])))
            node.right=Node(float(np.mean(self.y[right_idx])))
            leaves+=1
            for child,child_idx in ((node.left,left_idx),(node.right,right_idx)):
                child_depth=depth+1
                candidate=self._best_split(child_idx,child_depth)
                if candidate and candidate[0]>1e-12 and child_depth<self.max_depth:
                    heap.push((candidate[0],child_depth,child,child_idx,candidate))
            serial+=1
        self.x=None
        self.y=None
        return self
    def predict(self,x):
        x=np.asarray(x,float)
        out=np.empty(len(x))
        for i,row in enumerate(x):
            node=self.root
            while node.feature>=0:
                node=node.left if row[node.feature]<=node.threshold else node.right
            out[i]=node.value
        return out

class DecisionTree(Model):
    def __init__(self,**kwargs):
        self.kwargs=kwargs
    def fit(self,x,y):
        self.tree=Tree(**self.kwargs).fit(x,y)
        return self
    def predict_proba(self,x):
        return np.clip(self.tree.predict(x),0,1)

class RandomForest(Model):
    def __init__(self,n_trees=60,max_features=7,seed=11):
        self.n_trees=n_trees
        self.max_features=max_features
        self.seed=seed
    def fit(self,x,y):
        rng=np.random.default_rng(self.seed)
        self.trees=[]
        n=len(y)
        for i in range(self.n_trees):
            sample=rng.integers(0,n,n)
            tree=Tree(max_leaves=64,max_depth=10,min_leaf=15,max_features=self.max_features,bins=32,seed=self.seed+i)
            tree.fit(x[sample],y[sample])
            self.trees.append(tree)
        return self
    def predict_proba(self,x):
        return np.mean([t.predict(x) for t in self.trees],axis=0)

class GradientBoosting(Model):
    def __init__(self,n_estimators=300,learning_rate=0.05,max_leaves=15,max_depth=6,min_leaf=20,lam=5,patience=20,seed=19):
        self.n_estimators=n_estimators
        self.learning_rate=learning_rate
        self.max_leaves=max_leaves
        self.max_depth=max_depth
        self.min_leaf=min_leaf
        self.lam=lam
        self.patience=patience
        self.seed=seed
    def fit(self,x,y,validation=None):
        x=np.asarray(x,float)
        y=np.asarray(y,float)
        p0=np.clip(y.mean(),1e-6,1-1e-6)
        self.base=float(np.log(p0/(1-p0)))
        f=np.full(len(y),self.base)
        if validation is None:
            vx,vy=x,y
        else:
            vx,vy=validation
        fv=np.full(len(vy),self.base)
        self.trees=[]
        best_loss=float("inf")
        best_count=0
        stale=0
        rng=np.random.default_rng(self.seed)
        for m in range(self.n_estimators):
            p=sigmoid(f)
            g=p-y
            h=p*(1-p)
            target=-g/np.maximum(h,1e-6)
            tree=Tree(max_leaves=self.max_leaves,max_depth=self.max_depth,min_leaf=self.min_leaf,bins=32,lam=self.lam,mode="regression",seed=self.seed+m)
            tree.fit(x,target)
            leaf_values={}
            for row_index in range(len(y)):
                leaf_values[row_index]=None
            update=tree.predict(x)
            f+=self.learning_rate*update
            self.trees.append(tree)
            if validation is None:
                current=sigmoid(f)
                loss=-np.mean(y*np.log(np.clip(current,1e-9,1))+(1-y)*np.log(np.clip(1-current,1e-9,1)))
            else:
                fv+=self.learning_rate*tree.predict(vx)
                current=sigmoid(fv)
                loss=-np.mean(vy*np.log(np.clip(current,1e-9,1))+(1-vy)*np.log(np.clip(1-current,1e-9,1)))
            if loss<best_loss-1e-6:
                best_loss=loss
                best_count=len(self.trees)
                stale=0
            else:
                stale+=1
            if stale>=self.patience:
                break
        self.trees=self.trees[:best_count or len(self.trees)]
        return self
    def predict_proba(self,x):
        f=np.full(len(x),self.base)
        for tree in self.trees:
            f+=self.learning_rate*tree.predict(x)
        return sigmoid(f)
