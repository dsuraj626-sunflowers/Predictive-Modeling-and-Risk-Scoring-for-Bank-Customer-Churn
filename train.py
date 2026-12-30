from pathlib import Path
import argparse,json
import numpy as np,pandas as pd,joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix,roc_curve,brier_score_loss
from sklearn.inspection import permutation_importance
from features import RAW,NUM,CAT,EXTRA,engineer
ROOT=Path(__file__).resolve().parent; OUT=ROOT/'outputs'; FIG=ROOT/'figures'
OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
def save(name):
    plt.tight_layout();plt.savefig(FIG/f'{name}.png',dpi=150,bbox_inches='tight');plt.close()
def main():
    a=argparse.ArgumentParser();a.add_argument('--data',default=str(ROOT/'data'/'bank_features.csv'));args=a.parse_args()
    raw=pd.read_csv(args.data); missing=int(raw.isna().sum().sum());dup=int(raw.duplicated().sum());n=len(raw)
    if 'CustomerId' in raw:raw=raw.drop_duplicates('CustomerId')
    df=raw[RAW+['Exited']].copy();df.to_csv(ROOT/'data'/'bank_features.csv',index=False)
    X=engineer(df);y=df.Exited.astype(int)
    tr,te,yt,ye=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    tr,va,yt,yv=train_test_split(tr,yt,test_size=.25,stratify=yt,random_state=42)
    def prep():return ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),NUM+EXTRA),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),CAT)],verbose_feature_names_out=False)
    models={'Logistic Regression':LogisticRegression(max_iter=1000,random_state=42),'Decision Tree':DecisionTreeClassifier(max_depth=5,min_samples_leaf=30,random_state=42),'Random Forest':RandomForestClassifier(n_estimators=150,min_samples_leaf=5,random_state=42,n_jobs=2),'Gradient Boosting':GradientBoostingClassifier(n_estimators=150,max_depth=3,learning_rate=.05,random_state=42)}
    fitted={};val=[];rows=[];probs={}
    for name,m in models.items():
        pipe=Pipeline([('preprocess',prep()),('model',m)]);pipe.fit(tr,yt);vp=pipe.predict_proba(va)[:,1];candidates=[]
        for t in np.arange(.10,.91,.01):
            h=vp>=t;pr=precision_score(yv,h,zero_division=0);f=f1_score(yv,h,zero_division=0);candidates.append((pr>=.6,f,pr,float(t)))
        _,vf,vpr,thr=max(candidates);fitted[name]=(pipe,thr);val.append({'Model':name,'Validation ROC-AUC':roc_auc_score(yv,vp),'Validation F1':vf,'Validation precision':vpr,'Threshold':thr})
    chosen=max(val,key=lambda r:r['Validation ROC-AUC'])['Model'];pd.DataFrame(val).to_csv(OUT/'validation_metrics.csv',index=False)
    plt.figure(figsize=(7,4.2))
    for name,(pipe,thr) in fitted.items():
        pr=pipe.predict_proba(te)[:,1];pred=pr>=thr;tn,fp,fn,tp=confusion_matrix(ye,pred,labels=[0,1]).ravel();probs[name]=pr
        row={'Model':name,'Threshold':thr,'Accuracy':accuracy_score(ye,pred),'Precision':precision_score(ye,pred,zero_division=0),'Recall':recall_score(ye,pred,zero_division=0),'F1':f1_score(ye,pred,zero_division=0),'ROC-AUC':roc_auc_score(ye,pr),'Brier':brier_score_loss(ye,pr),'TN':int(tn),'FP':int(fp),'FN':int(fn),'TP':int(tp)};rows.append(row);fpr,tpr,_=roc_curve(ye,pr);plt.plot(fpr,tpr,label=f"{name} ({row['ROC-AUC']:.3f})")
    plt.plot([0,1],[0,1],'--',color='gray');plt.xlabel('False positive rate');plt.ylabel('True positive rate');plt.title('Held-out test ROC curves');plt.legend(fontsize=8);save('roc')
    pd.DataFrame(rows).to_csv(OUT/'test_metrics.csv',index=False);pipe,thr=fitted[chosen];best=next(r for r in rows if r['Model']==chosen);pr=probs[chosen]
    joblib.dump({'pipeline':pipe,'threshold':thr,'model':chosen},OUT/'model.joblib',compress=3)
    pd.DataFrame({'Actual':ye.to_numpy(),'Probability':pr,'Prediction':(pr>=thr).astype(int)}).to_csv(OUT/'test_predictions.csv',index=False)
    groups=[]
    for feature in ['Geography','Gender','IsActiveMember','NumOfProducts','AgeBand']:
        z=df.assign(AgeBand=pd.cut(df.Age,[0,30,40,50,60,100],labels=['<=30','31-40','41-50','51-60','61+']))
        g=z.groupby(feature,observed=True,dropna=False).Exited.agg(['size','sum','mean']).reset_index();g.columns=['Segment','Customers','Churned','ChurnRate'];g.insert(0,'Feature',feature);groups.append(g)
    segments=pd.concat(groups,ignore_index=True);segments.to_csv(OUT/'segments.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(8,3.3))
    for ax,feat in zip(axes,['IsActiveMember','NumOfProducts']):
        g=segments[segments.Feature==feat];ax.bar(g.Segment.astype(str),100*g.ChurnRate,color='#197D91');ax.set_title(feat);ax.set_ylabel('Observed churn (%)');ax.set_ylim(0,110)
        for i,(_,r) in enumerate(g.iterrows()):ax.text(i,100*r.ChurnRate+2,f"n={r.Customers}",ha='center',fontsize=7)
    save('eda')
    perm=permutation_importance(pipe,va,yv,n_repeats=3,random_state=42,scoring='roc_auc',n_jobs=2);imp=pd.DataFrame({'Feature':va.columns,'Importance':perm.importances_mean,'Std':perm.importances_std}).sort_values('Importance',ascending=False);imp.to_csv(OUT/'feature_importance.csv',index=False)
    plt.figure(figsize=(7,3.5));g=imp.head(8).iloc[::-1];plt.barh(g.Feature,g.Importance,color='#197D91');plt.xlabel('Decrease in validation ROC-AUC when shuffled');plt.title('Permutation importance');save('importance')
    plt.figure(figsize=(7,3.5));plt.hist(pr[ye.to_numpy()==0],bins=np.linspace(0,1,21),alpha=.7,label='Retained',color='#197D91');plt.hist(pr[ye.to_numpy()==1],bins=np.linspace(0,1,21),alpha=.7,label='Churned',color='#E69F48');plt.axvline(thr,color='black',linestyle='--',label=f'Threshold {thr:.2f}');plt.xlabel('Predicted churn score');plt.ylabel('Test customers');plt.legend();save('distribution')
    base=df.loc[va.index,RAW].sample(600,random_state=42);pdrows=[];fig,axes=plt.subplots(1,2,figsize=(8,3.3))
    for ax,feat,grid in [(axes[0],'Age',np.arange(20,76,5)),(axes[1],'IsActiveMember',[0,1])]:
        vals=[]
        for v in grid:
            z=base.copy();z[feat]=v;avg=pipe.predict_proba(engineer(z))[:,1].mean();vals.append(avg);pdrows.append({'Feature':feat,'Value':v,'MeanProbability':avg})
        ax.plot(grid,vals,marker='o',color='#197D91');ax.set_title(feat);ax.set_ylabel('Mean predicted churn');ax.set_ylim(0,1)
    save('partial_dependence');pd.DataFrame(pdrows).to_csv(OUT/'partial_dependence.csv',index=False)
    status='not computed'
    try:
        import shap
        trans=pipe.named_steps['preprocess'];est=pipe.named_steps['model'];xx=trans.transform(va.sample(400,random_state=42));names=trans.get_feature_names_out()
        expl=shap.LinearExplainer(est,trans.transform(tr.sample(300,random_state=42))) if chosen=='Logistic Regression' else shap.TreeExplainer(est)
        v=expl.shap_values(xx)
        if isinstance(v,list):v=v[1]
        if np.asarray(v).ndim==3:v=np.asarray(v)[:,:,1]
        s=pd.DataFrame({'Feature':names,'MeanAbsSHAP':np.abs(v).mean(axis=0)}).sort_values('MeanAbsSHAP',ascending=False);s.to_csv(OUT/'shap_importance.csv',index=False)
        plt.figure(figsize=(7,3.5));g=s.head(8).iloc[::-1];plt.barh(g.Feature,g.MeanAbsSHAP,color='#7E5BA7');plt.xlabel('Mean absolute SHAP value (model output scale)');plt.title('SHAP on 400 validation records');save('shap');status='computed'
    except Exception as e:status=f'not computed: {type(e).__name__}: {e}'
    fairness=[]
    for feat in ['Gender','Geography']:
        for v in df.loc[te.index,feat].unique():
            mask=(df.loc[te.index,feat]==v).to_numpy();yy=ye.to_numpy()[mask];pp=pr[mask]>=thr;tn,fp,fn,tp=confusion_matrix(yy,pp,labels=[0,1]).ravel();fairness.append({'Feature':feat,'Group':v,'N':int(mask.sum()),'ObservedChurn':float(yy.mean()),'FlagRate':float(pp.mean()),'TPR':float(tp/max(tp+fn,1)),'FPR':float(fp/max(fp+tn,1))})
    pd.DataFrame(fairness).to_csv(OUT/'group_diagnostics.csv',index=False)
    info={'source_rows':n,'missing_cells':missing,'duplicate_rows':dup,'customers':len(df),'churned':int(y.sum()),'churn_rate':float(y.mean()),'train_n':len(tr),'validation_n':len(va),'test_n':len(te),'selected_model':chosen,'threshold':thr,'selected_test_metrics':best,'shap_status':status,'majority_accuracy':float(1-ye.mean())};(OUT/'summary.json').write_text(json.dumps(info,indent=2));print(json.dumps(info,indent=2));print(pd.DataFrame(rows).to_string(index=False));print(segments.to_string(index=False));print(imp.head(8).to_string(index=False))
if __name__=='__main__':main()
