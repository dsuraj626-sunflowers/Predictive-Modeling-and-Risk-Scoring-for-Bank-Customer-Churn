import numpy as np
NUM=['CreditScore','Age','Tenure','Balance','NumOfProducts','HasCrCard','IsActiveMember','EstimatedSalary']
CAT=['Geography','Gender']; RAW=NUM+CAT
EXTRA=['BalanceSalaryRatio','ProductDensity','EngagementProducts','AgeTenure']
def engineer(df):
    x=df[RAW].copy()
    x['BalanceSalaryRatio']=np.log1p(x.Balance.clip(lower=0)/(x.EstimatedSalary.clip(lower=0)+1))
    x['ProductDensity']=x.NumOfProducts/(x.Tenure+1)
    x['EngagementProducts']=x.IsActiveMember*x.NumOfProducts
    x['AgeTenure']=x.Age*x.Tenure
    return x
