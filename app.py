from pathlib import Path
import json,joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from features import engineer
ROOT=Path(__file__).resolve().parent; O=ROOT/'outputs'
st.set_page_config(page_title='Bank Churn Intelligence',page_icon='🏦',layout='wide')
st.title('Bank Churn Intelligence')
st.caption('Unified Mentor | Predictive Modeling and Risk Scoring | Educational prototype')
@st.cache_resource
def load_model():return joblib.load(O/'model.joblib')
@st.cache_data
def load_results():return json.loads((O/'summary.json').read_text()),pd.read_csv(O/'test_metrics.csv'),pd.read_csv(O/'segments.csv'),pd.read_csv(O/'test_predictions.csv'),pd.read_csv(O/'feature_importance.csv')
model=load_model();summary,metrics,segments,preds,importance=load_results();threshold=model['threshold'];m=summary['selected_test_metrics']
def score(values):return float(model['pipeline'].predict_proba(engineer(pd.DataFrame([values]))) [0,1])
a,b,c,d=st.columns(4);a.metric('Customers',f"{summary['customers']:,}");b.metric('Observed churn',f"{summary['churn_rate']:.2%}");c.metric('Test ROC-AUC',f"{m['ROC-AUC']:.3f}");d.metric('Test recall',f"{m['Recall']:.1%}")
overview,calculator,drivers,compare=st.tabs(['Portfolio overview','Risk calculator & what-if','Explainability','Model comparison'])
with overview:
    st.subheader('Observed churn by segment');feature=st.selectbox('Segment',segments.Feature.unique());g=segments[segments.Feature==feature].copy();g['Segment']=g.Segment.astype(str);g['Churn %']=100*g.ChurnRate
    st.plotly_chart(px.bar(g,x='Segment',y='Churn %',text_auto='.1f',hover_data=['Customers','Churned'],color_discrete_sequence=['#087E8B']),use_container_width=True)
    st.subheader('Held-out churn probability distribution');p=preds.assign(Outcome=preds.Actual.map({0:'Retained',1:'Churned'}));fig=px.histogram(p,x='Probability',color='Outcome',nbins=25,barmode='overlay',opacity=.65);fig.add_vline(x=threshold,line_dash='dash',annotation_text='Selected threshold');st.plotly_chart(fig,use_container_width=True)
with calculator:
    st.subheader('Customer profile');left,right=st.columns(2)
    with left:
        age=st.number_input('Age',18,92,40);credit=st.number_input('Credit score',350,850,650);geo=st.selectbox('Geography',['France','Germany','Spain']);gender=st.selectbox('Gender (for model demonstration)',['Female','Male']);tenure=st.number_input('Tenure (years)',0,10,5)
    with right:
        balance=st.number_input('Balance (dataset currency units)',0.,250898.09,75000.);salary=st.number_input('Estimated salary (dataset currency units)',0.,200000.,100000.);products=st.slider('Bank products',1,4,1);card=st.checkbox('Has credit card',True);active=st.checkbox('Active member',False)
    profile=dict(Age=age,CreditScore=credit,Geography=geo,Gender=gender,Tenure=tenure,Balance=balance,EstimatedSalary=salary,NumOfProducts=products,HasCrCard=int(card),IsActiveMember=int(active));base=score(profile)
    flag=base>=threshold;st.metric('Estimated churn probability',f'{base:.1%}');st.progress(base);st.write(f"Risk flag: **{'Flag for review' if flag else 'Not flagged'}** | threshold {threshold:.0%}")
    st.subheader('What-if scenario');x,y=st.columns(2);newproducts=x.slider('Scenario product count',1,4,products);newactive=y.checkbox('Scenario active membership',active);updated=score(dict(profile,NumOfProducts=newproducts,IsActiveMember=int(newactive)));st.metric('Scenario score',f'{updated:.1%}',f'{100*(updated-base):+.1f} percentage points',delta_color='inverse');st.plotly_chart(px.bar(pd.DataFrame({'Scenario':['Current','Adjusted'],'Score':[base,updated]}),x='Scenario',y='Score',range_y=[0,1],text_auto='.1%'),use_container_width=True)
    st.info('Scenario changes show model associations, not expected causal impact. Scores are not independently calibrated or validated for deployment. Do not use protected attributes to deny services.')
with drivers:
    st.subheader('Validation permutation importance');st.plotly_chart(px.bar(importance.sort_values('Importance'),x='Importance',y='Feature',orientation='h',error_x='Std'),use_container_width=True)
    if (O/'shap_importance.csv').exists():
        st.subheader('SHAP: mean absolute attribution');shap=pd.read_csv(O/'shap_importance.csv');st.plotly_chart(px.bar(shap.sort_values('MeanAbsSHAP'),x='MeanAbsSHAP',y='Feature',orientation='h'),use_container_width=True)
    st.subheader('Partial dependence');pdplot=pd.read_csv(O/'partial_dependence.csv');f=st.selectbox('Feature to vary',pdplot.Feature.unique());st.plotly_chart(px.line(pdplot[pdplot.Feature==f],x='Value',y='MeanProbability',markers=True,range_y=[0,1]),use_container_width=True);st.caption('Engineered features recomputed after each raw-feature change. Correlation and unrealistic scenarios may distort interpretation.')
with compare:
    st.subheader('Test metrics at validation-selected thresholds');st.dataframe(metrics,hide_index=True,use_container_width=True);st.image(str(ROOT/'figures'/'roc.png'));st.subheader('Group diagnostics: review before production');st.dataframe(pd.read_csv(O/'group_diagnostics.csv'),hide_index=True,use_container_width=True);st.caption('Single-year sample. Group differences are descriptive, not a fairness certification.')
