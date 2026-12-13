import csv
import numpy as np

CATEGORICAL=["continent","region_of_employment","unit_of_wage"]
BINARY=["has_job_experience","requires_job_training","full_time_position"]
EDUCATION={"High School":0,"Bachelor's":1,"Master's":2,"Doctorate":3}

class FeatureBuilder:
    def __init__(self):
        self.categories={}
        self.wage_sorted={}
        self.means=None
        self.stds=None
        self.feature_names=[]
    def _raw(self,rows,fit=False):
        rows=list(rows)
        cols=[]
        names=[]
        edu=np.array([EDUCATION.get(r["education_of_employee"],-1) for r in rows],dtype=float)
        cols.append(edu)
        names.append("education_level")
        for key in BINARY:
            cols.append(np.array([1.0 if r[key]=="Y" else 0.0 for r in rows]))
            names.append(key)
        employees=np.array([abs(float(r["no_of_employees"])) for r in rows])
        cols.append(np.log1p(employees))
        names.append("log_employees")
        years=np.array([float(r["yr_of_estab"]) for r in rows])
        cols.append(2016.0-years)
        names.append("company_age")
        wages=np.array([max(0.0,float(r["prevailing_wage"])) for r in rows])
        cols.append(np.log1p(wages))
        names.append("log_wage")
        units=[r["unit_of_wage"] for r in rows]
        if fit:
            for u in set(units):
                self.wage_sorted[u]=np.sort(wages[np.array(units)==u])
        ranks=[]
        for wage,unit in zip(wages,units):
            arr=self.wage_sorted.get(unit,np.array([wage]))
            ranks.append(np.searchsorted(arr,wage,side="right")/max(len(arr),1))
        cols.append(np.array(ranks))
        names.append("wage_rank_in_unit")
        for key in CATEGORICAL:
            if fit:
                self.categories[key]=sorted(set(r[key] for r in rows))
            for category in self.categories[key]:
                cols.append(np.array([1.0 if r[key]==category else 0.0 for r in rows]))
                names.append(key+"_"+category)
        self.feature_names=names
        return np.column_stack(cols)
    def fit_transform(self,rows):
        x=self._raw(rows,True)
        self.means=x.mean(axis=0)
        self.stds=x.std(axis=0)
        self.stds[self.stds<1e-12]=1.0
        return ((x-self.means)/self.stds).astype(float)
    def transform(self,rows):
        x=self._raw(rows,False)
        return ((x-self.means)/self.stds).astype(float)

def load_csv(path):
    with open(path,"r",newline="",encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    if not rows:
        raise ValueError("CSV contains no rows")
    required={"case_id","continent","education_of_employee","has_job_experience","requires_job_training","no_of_employees","yr_of_estab","region_of_employment","prevailing_wage","unit_of_wage","full_time_position","case_status"}
    missing=required-set(rows[0])
    if missing:
        raise ValueError("Missing columns: "+", ".join(sorted(missing)))
    y=np.array([1 if r["case_status"].strip().lower()=="certified" else 0 for r in rows],dtype=int)
    if len(np.unique(y))!=2:
        raise ValueError("case_status must contain Certified and Denied")
    return rows,y

def stratified_split(y,test_fraction=0.2,seed=42):
    rng=np.random.default_rng(seed)
    train=[]
    test=[]
    for label in np.unique(y):
        idx=np.flatnonzero(y==label)
        rng.shuffle(idx)
        n_test=int(round(len(idx)*test_fraction))
        test.extend(idx[:n_test])
        train.extend(idx[n_test:])
    rng.shuffle(train)
    rng.shuffle(test)
    return np.array(train),np.array(test)

def stratified_folds(y,n_splits=5,seed=43):
    rng=np.random.default_rng(seed)
    folds=[[] for _ in range(n_splits)]
    for label in np.unique(y):
        idx=np.flatnonzero(y==label)
        rng.shuffle(idx)
        for i,part in enumerate(np.array_split(idx,n_splits)):
            folds[i].extend(part.tolist())
    return [np.array(sorted(f),dtype=int) for f in folds]
