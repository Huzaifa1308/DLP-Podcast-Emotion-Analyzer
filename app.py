import streamlit as st
import pandas as pd
import numpy as np
import torch, json, joblib, time
from pathlib import Path
from torch import nn
from sentence_transformers import SentenceTransformer
P=Path(__file__).parent
@st.cache_resource
def load():
    c=json.loads((P/'config.json').read_text()); e=SentenceTransformer(c['encoder'],device='cpu')
    if c['model']=='logistic': m=joblib.load(P/'model.joblib')
    else:
        w=torch.load(P/'model.pt',map_location='cpu',weights_only=True); m=nn.Module(); m.net=nn.Sequential(nn.Linear(w['dim'],128),nn.ReLU(),nn.Dropout(.3),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,len(c['classes']))); m.net.load_state_dict({k.removeprefix('net.'):v for k,v in w['state'].items()}); m.eval()
    return c,e,m
st.title('Urdu Podcast Emotion Analyzer')
f=st.file_uploader('Upload episode CSV',type='csv')
if f:
    d=pd.read_csv(f)
    if not {'start_s','transcript'}<=set(d): st.error('Required columns: start_s and transcript'); st.stop()
    d['start_s']=pd.to_numeric(d.start_s,errors='coerce')
    if d.empty or d.start_s.isna().any() or d.transcript.fillna('').astype(str).str.strip().eq('').any(): st.error('Empty or invalid input'); st.stop()
    start=time.time(); c,e,m=load(); bar=st.progress(0); out=[]
    for i in range(0,len(d),16):
        X=e.encode(d.transcript.iloc[i:i+16].astype(str).tolist(),normalize_embeddings=True)
        if c['model']=='logistic': p=m.predict(X)
        else:
            with torch.no_grad(): p=np.array(c['classes'])[m.net(torch.tensor(X)).argmax(1).numpy()]
        out.extend(p); bar.progress(min(1,(i+16)/len(d)))
    d['predicted_emotion']=out; st.dataframe(d); st.download_button('Download predictions',d.to_csv(index=False).encode('utf-8-sig'),'predictions.csv'); st.caption(f'Elapsed: {time.time()-start:.1f} seconds (includes model loading if uncached)')
    shares=pd.crosstab((d.start_s//300)*5,d.predicted_emotion,normalize='index'); st.line_chart(shares); timeline=pd.get_dummies(d.predicted_emotion).astype(int); timeline.index=d.start_s/60; st.scatter_chart(timeline)
