import hashlib
import hmac
import os
import secrets
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "used_vehicles.csv"
DB_PATH = ROOT / "users.db"
st.set_page_config(page_title="MotoValue | Vehicle Price Studio", page_icon="🏁", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root { --ink:#132238; --muted:#708095; --line:#e6ebf1; --green:#c9f36a; --surface:#ffffff; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:linear-gradient(135deg,#f4f7fa 0%,#edf3f6 45%,#f8f9fb 100%); color:var(--ink); }
.block-container { max-width:1320px; padding-top:1.7rem; padding-bottom:3rem; }
[data-testid="stSidebar"] { background:#102238; }
[data-testid="stSidebar"] * { color:#f5f8fb !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { padding:8px 12px; border-radius:10px; }
.hero { background:linear-gradient(120deg,#122a43 0%,#1e4260 66%,#285c69 100%); padding:34px 38px; border-radius:24px; color:white; position:relative; overflow:hidden; margin:4px 0 24px; box-shadow:0 16px 40px #18395422; }
.hero:before {content:'';position:absolute;inset:auto -4% -115px 48%;height:240px;border:1px solid #ffffff1c;border-radius:50%;box-shadow:0 0 0 30px #ffffff08,0 0 0 62px #ffffff06;transform:rotate(-12deg);}
.hero:after {content:'◉';position:absolute;right:45px;top:-82px;font-size:250px;color:#ffffff10;}
.hero h1 {font-family:Manrope,sans-serif;font-size:38px;line-height:1.15;margin:8px 0 10px;color:white;letter-spacing:-1.5px;}
.hero p {font-size:15px;color:#c7d7e4;margin:0;max-width:600px;}
.eyebrow {text-transform:uppercase;letter-spacing:2px;font-size:11px;font-weight:700;color:#c9f36a;}
.metric {background:white;border:1px solid var(--line);padding:18px 20px;border-radius:17px;box-shadow:0 6px 24px #22334408;}
.metric .label {font-size:12px;color:#77879a;font-weight:600;letter-spacing:.3px;}
.metric .value {font-family:Manrope,sans-serif;font-size:24px;font-weight:800;color:#142b43;margin-top:4px;}
.metric .sub {font-size:11px;color:#8d9bab;margin-top:2px;}
.card {background:white;border:1px solid var(--line);border-radius:18px;padding:22px 24px;margin-bottom:16px;}
.vehicle-card {background:linear-gradient(145deg,#fff,#f7fafb);border:1px solid var(--line);border-radius:18px;padding:18px 20px;margin-bottom:12px;box-shadow:0 8px 26px #22334408;}
.vehicle-card .vehicle-name {font-family:Manrope,sans-serif;font-weight:800;font-size:18px;color:#152e47;margin:4px 0;}
.pill {display:inline-block;border-radius:99px;padding:4px 9px;background:#eef5e2;color:#47652a;font-size:11px;font-weight:700;margin-right:4px;}
.section-title {font-family:Manrope,sans-serif;font-weight:800;font-size:19px;color:#152e47;margin:0 0 4px;}
.caption {font-size:13px;color:#7a8a9c;margin:0 0 16px;}
.stButton>button {border-radius:11px;border:0;background:#c9f36a;color:#132238;font-weight:700;padding:.6rem 1.1rem;}
.stButton>button:hover {background:#b7e555;color:#132238;}
[data-testid="stForm"] {background:white;border:1px solid var(--line);border-radius:18px;padding:22px 24px;}
div[data-testid="stAlert"] {border-radius:14px;}
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)

FEATURES=['brand','model','year','km_driven','fuel','owner','transmission','vehicle_type']
CATEGORICAL=['brand','model','fuel','owner','transmission','vehicle_type']
NUMERICAL=['year','km_driven']

@st.cache_data
def load_data():
    df=pd.read_csv(DATA_PATH)
    df=df.dropna(subset=FEATURES+['price_lakh']).drop_duplicates()
    df['year']=pd.to_numeric(df['year'],errors='coerce')
    df['km_driven']=pd.to_numeric(df['km_driven'],errors='coerce')
    df['price_lakh']=pd.to_numeric(df['price_lakh'],errors='coerce')
    df=df.dropna(subset=['year','km_driven','price_lakh'])
    df=df[(df.price_lakh>0)&(df.km_driven>=0)&(df.year.between(1990,2026))]
    return df

@st.cache_resource
def train_model():
    df=load_data(); X=df[FEATURES]; y=df.price_lakh
    pre=ColumnTransformer([('categorical',OneHotEncoder(handle_unknown='ignore'),CATEGORICAL),('numeric','passthrough',NUMERICAL)])
    model=Pipeline([('prepare',pre),('regressor',RandomForestRegressor(n_estimators=240,min_samples_leaf=2,max_features=.85,random_state=42,n_jobs=-1))])
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.2,random_state=42)
    model.fit(X_train,y_train)
    pred=model.predict(X_test)
    return model,mean_absolute_error(y_test,pred),r2_score(y_test,pred),X_test,y_test,pred

def init_db():
    with sqlite3.connect(DB_PATH) as con:
        con.execute('CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY, name TEXT NOT NULL, email TEXT UNIQUE NOT NULL, salt BLOB NOT NULL, password_hash BLOB NOT NULL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)')

def hash_password(password,salt=None):
    salt=salt or secrets.token_bytes(16)
    digest=hashlib.pbkdf2_hmac('sha256',password.encode(),salt,310000)
    return salt,digest

def create_user(name,email,password):
    salt,digest=hash_password(password)
    try:
        with sqlite3.connect(DB_PATH) as con: con.execute('INSERT INTO users(name,email,salt,password_hash) VALUES(?,?,?,?)',(name.strip(),email.strip().lower(),salt,digest))
        return True
    except sqlite3.IntegrityError: return False

def verify_user(email,password):
    with sqlite3.connect(DB_PATH) as con: row=con.execute('SELECT name,salt,password_hash FROM users WHERE email=?',(email.strip().lower(),)).fetchone()
    if not row: return None
    _,digest=hash_password(password,row[1])
    return row[0] if hmac.compare_digest(digest,row[2]) else None

def money_range(pred):
    return max(0,pred*.9),pred*1.1

def login_screen():
    left,right=st.columns([1.05,1],gap='large')
    with left:
        st.markdown('<div class="hero" style="margin-top:24px"><div class="eyebrow">THE SMARTER WAY TO BUY</div><h1>Know what it\'s<br>really worth.</h1><p>A clear, data-backed view of the used vehicle market. Find your fair price and make your next move with confidence.</p><div style="margin-top:28px;font-size:13px;color:#c9f36a;font-weight:700">✦  VEHICLES, VALUED BETTER</div></div>',unsafe_allow_html=True)
        st.markdown('<div style="padding:8px 6px;color:#78899b;font-size:13px">🏁 &nbsp;Transparent estimates &nbsp;&nbsp;·&nbsp;&nbsp; 🔒 &nbsp;Private account</div>',unsafe_allow_html=True)
    with right:
        st.markdown('<div style="padding:20px 8px 0"><div class="eyebrow" style="color:#718298">YOUR PERSONAL PRICE STUDIO</div><h2 style="font-family:Manrope;color:#152e47;margin:5px 0">Welcome back</h2><p style="color:#708095;font-size:14px;margin-top:0">Sign in, or create an account to get started.</p></div>',unsafe_allow_html=True)
        tab1,tab2=st.tabs(['Sign in','Create account'])
        with tab1:
            with st.form('login'):
                email=st.text_input('Email address',placeholder='you@example.com')
                password=st.text_input('Password',type='password')
                submit=st.form_submit_button('Sign in  →',use_container_width=True)
            if submit:
                name=verify_user(email,password)
                if name: st.session_state.user=name; st.rerun()
                else: st.error('That email and password combination was not found.')
        with tab2:
            with st.form('register'):
                name=st.text_input('Your name',placeholder='Alex Morgan')
                email=st.text_input('Email address',placeholder='you@example.com',key='reg_email')
                password=st.text_input('Create password',type='password',key='reg_pw',help='Use at least 8 characters.')
                confirm=st.text_input('Confirm password',type='password')
                submit=st.form_submit_button('Create my account  →',use_container_width=True)
            if submit:
                if not name.strip() or '@' not in email: st.error('Enter your name and a valid email address.')
                elif len(password)<8: st.error('Choose a password with at least 8 characters.')
                elif password!=confirm: st.error('The passwords do not match.')
                elif not create_user(name,email,password): st.error('An account with this email already exists.')
                else: st.success('Account created. Sign in to continue.')
        st.caption('Your account is stored locally in this project. Passwords are securely hashed.')

def metric(label,value,sub=''):
    st.markdown(f'<div class="metric"><div class="label">{label}</div><div class="value">{value}</div><div class="sub">{sub}</div></div>',unsafe_allow_html=True)

def main_app():
    df=load_data(); model,mae,r2,X_test,y_test,pred=train_model()
    with st.sidebar:
        st.markdown('<div style="font-family:Manrope;font-weight:800;font-size:23px;padding:6px 0 18px">🏁 MotoValue</div>',unsafe_allow_html=True)
        st.markdown(f'Hello, **{st.session_state.user}**')
        page=st.radio('NAVIGATION',['Price estimator','Explore vehicles','Market insights','Model performance'],label_visibility='collapsed')
        st.markdown('---')
        st.caption('PRIVATE PRICE STUDIO')
        if st.button('Sign out',use_container_width=True): st.session_state.pop('user',None); st.rerun()
        st.markdown('<div style="font-size:11px;color:#91a7b9!important;margin-top:26px">Estimates are indicative and may vary by condition, location and market.</div>',unsafe_allow_html=True)
    if page=='Price estimator':
        st.markdown('<div class="hero"><div class="eyebrow">A BETTER WAY TO BUY AND SELL</div><h1>Your next vehicle,<br>priced with confidence.</h1><p>Tell us a little about the vehicle. We’ll compare it with real market patterns to estimate a sensible asking range.</p></div>',unsafe_allow_html=True)
        st.markdown('<div class="section-title">Build your estimate</div><div class="caption">A few details are all it takes to get a market-informed range.</div>',unsafe_allow_html=True)
        st.markdown('<div class="card"><div class="section-title">Start with your vehicle</div><div class="caption">Choose a type and brand to see matching models.</div>',unsafe_allow_html=True)
        pick_a,pick_b,pick_c=st.columns(3)
        with pick_a: vehicle_type=st.selectbox('Vehicle type',['Car','Bike'])
        typedf=df[df.vehicle_type==vehicle_type]
        with pick_b: brand=st.selectbox('Brand',sorted(typedf.brand.unique()))
        choices=typedf[typedf.brand==brand]
        with pick_c: model_name=st.selectbox('Model',sorted(choices.model.unique()))
        choices=choices[choices.model==model_name]
        st.markdown('</div>',unsafe_allow_html=True)
        fuels=sorted(choices.fuel.unique())
        with st.form('estimate'):
            a,b,c=st.columns(3)
            with a: year=st.number_input('Model year',min_value=2000,max_value=2026,value=2021,step=1)
            with b: km=st.number_input('Kilometres driven',min_value=0,max_value=500000,value=35000,step=1000); fuel=st.selectbox('Fuel type',fuels)
            with c: owner=st.selectbox('Ownership',['First','Second','Third+']); transmission=st.selectbox('Transmission',['Manual','Automatic']); asking=st.number_input('Seller asking price (optional, ₹ lakh)',min_value=0.0,value=0.0,step=.1,format='%.2f')
            submitted=st.form_submit_button('✨  Estimate fair price',use_container_width=True)
        if submitted:
            inp=pd.DataFrame([{'brand':brand,'model':model_name,'year':year,'km_driven':km,'fuel':fuel,'owner':owner,'transmission':'Manual' if vehicle_type=='Bike' else transmission,'vehicle_type':vehicle_type}])
            estimate=float(model.predict(inp[FEATURES])[0]); low,high=money_range(estimate)
            st.markdown('<div style="height:16px"></div>',unsafe_allow_html=True)
            l,r=st.columns([1.4,1])
            with l:
                st.markdown('<div class="card"><div class="eyebrow" style="color:#6d8c3a">YOUR FAIR MARKET RANGE</div>',unsafe_allow_html=True)
                st.markdown(f'<div style="font-family:Manrope;font-size:36px;font-weight:800;color:#142b43;margin:7px 0">₹{low:.2f} – ₹{high:.2f} <span style="font-size:15px">lakh</span></div><div style="color:#718197;font-size:13px">Best estimate: <b>₹{estimate:.2f} lakh</b></div></div>',unsafe_allow_html=True)
            with r:
                if asking>0:
                    ratio=asking/estimate
                    status='Fair price' if .9<=ratio<=1.1 else ('Above market' if ratio>1.1 else 'Below market')
                    color='#24663c' if status=='Fair price' else ('#a5532b' if ratio>1.1 else '#305f8e')
                    st.markdown(f'<div class="card"><div class="eyebrow" style="color:#718298">ASKING PRICE CHECK</div><div style="font-family:Manrope;font-size:25px;font-weight:800;color:{color};margin:8px 0">{status}</div><div style="font-size:13px;color:#718197">Seller asks ₹{asking:.2f} lakh.</div></div>',unsafe_allow_html=True)
                else: st.markdown('<div class="card"><div class="eyebrow" style="color:#718298">PRICE CONFIDENCE</div><div style="font-family:Manrope;font-size:22px;font-weight:800;color:#24663c;margin:8px 0">Market informed</div><div style="font-size:13px;color:#718197">Based on comparable listings in the dataset.</div></div>',unsafe_allow_html=True)
            st.caption('Estimate is indicative. Vehicle condition, service history, location and current demand can materially affect the final price.')
        st.markdown('<div style="height:12px"></div>',unsafe_allow_html=True)
        m1,m2,m3=st.columns(3); metric('VEHICLES IN DATASET',f'{len(df):,}','Demo market sample'); metric('AVERAGE LISTED PRICE',f'₹{df.price_lakh.mean():.2f}L','Across cars and bikes'); metric('MODEL TEST ERROR',f'±₹{mae:.2f}L','Mean absolute error')
    elif page=='Explore vehicles':
        st.markdown('<div class="hero"><div class="eyebrow">THE MOTOVALUE GARAGE</div><h1>Find your next<br>great ride.</h1><p>Browse a broader collection of cars and bikes, then narrow it down by type, brand, price and fuel.</p></div>',unsafe_allow_html=True)
        f1,f2,f3=st.columns([1,1,1.2])
        with f1: kind=st.selectbox('Vehicle type', ['All types','Car','Bike'],key='catalog_type')
        available=df if kind=='All types' else df[df.vehicle_type==kind]
        with f2: make=st.selectbox('Brand',['All brands']+sorted(available.brand.unique()),key='catalog_brand')
        with f3: search=st.text_input('Search models',placeholder='Try City, Swift, Activa…')
        if kind!='All types': available=available[available.vehicle_type==kind]
        if make!='All brands': available=available[available.brand==make]
        if search.strip(): available=available[available.model.str.contains(search.strip(),case=False,na=False)]
        low,high=st.slider('Price range (₹ lakh)',0.0,float(max(10,round(df.price_lakh.max()))),(0.0,float(max(10,round(df.price_lakh.max())))),step=1.0)
        available=available[available.price_lakh.between(low,high)]
        st.markdown(f'<div class="caption">Showing <b>{len(available):,}</b> listings · prices are indicative sample values</div>',unsafe_allow_html=True)
        if available.empty: st.info('No vehicles match these filters. Try widening your search.')
        else:
            display=available.sample(min(12,len(available)),random_state=42).sort_values('price_lakh')
            cols=st.columns(3)
            for i,(_,row) in enumerate(display.iterrows()):
                with cols[i%3]:
                    st.markdown(f'<div class="vehicle-card"><span class="pill">{row.vehicle_type}</span><span class="pill">{row.year}</span><div class="vehicle-name">{row.brand} {row.model}</div><div style="font-size:13px;color:#718197">{row.fuel} · {row.transmission} · {row.km_driven:,.0f} km</div><div style="font-family:Manrope;font-size:22px;font-weight:800;color:#23445c;margin-top:13px">₹{row.price_lakh:.2f} <span style="font-size:12px">lakh</span></div></div>',unsafe_allow_html=True)
    elif page=='Market insights':
        st.markdown('<div class="hero"><div class="eyebrow">THE MARKET AT A GLANCE</div><h1>See the story behind<br>the price.</h1><p>Explore how mileage, age and brand shape used vehicle values in the included sample dataset.</p></div>',unsafe_allow_html=True)
        c1,c2=st.columns(2)
        with c1:
            st.markdown('<div class="card"><div class="section-title">Price by vehicle type</div><div class="caption">Typical listed prices across the sample.</div>',unsafe_allow_html=True)
            fig=px.box(df,x='vehicle_type',y='price_lakh',color='vehicle_type',color_discrete_sequence=['#397da0','#a7ca51'],labels={'vehicle_type':'','price_lakh':'Price (₹ lakh)'},template='plotly_white'); fig.update_layout(showlegend=False,margin=dict(l=0,r=0,t=8,b=0),height=330); st.plotly_chart(fig,use_container_width=True)
        with c2:
            st.markdown('<div class="card"><div class="section-title">Mileage and resale value</div><div class="caption">Higher kilometres usually mean a lower resale value.</div>',unsafe_allow_html=True)
            fig=px.scatter(df,x='km_driven',y='price_lakh',color='vehicle_type',opacity=.55,color_discrete_sequence=['#397da0','#a7ca51'],labels={'km_driven':'Kilometres driven','price_lakh':'Price (₹ lakh)','vehicle_type':'Type'},template='plotly_white'); fig.update_layout(margin=dict(l=0,r=0,t=8,b=0),height=330); st.plotly_chart(fig,use_container_width=True)
        c1,c2=st.columns(2)
        with c1:
            avg=df.groupby('brand',as_index=False).price_lakh.median().sort_values('price_lakh',ascending=False).head(10)
            st.markdown('<div class="card"><div class="section-title">Median price by brand</div><div class="caption">Top brands in this sample by median value.</div>',unsafe_allow_html=True)
            fig=px.bar(avg,x='price_lakh',y='brand',orientation='h',color='price_lakh',color_continuous_scale=['#d5e7af','#4c7890'],labels={'price_lakh':'Median price (₹ lakh)','brand':''},template='plotly_white'); fig.update_layout(yaxis={'categoryorder':'total ascending'},coloraxis_showscale=False,margin=dict(l=0,r=0,t=8,b=0),height=350); st.plotly_chart(fig,use_container_width=True)
        with c2:
            st.markdown('<div class="card"><div class="section-title">Sample data</div><div class="caption">A preview of the records used for training.</div>',unsafe_allow_html=True); st.dataframe(df.head(12),use_container_width=True,hide_index=True)
    else:
        st.markdown('<div class="hero"><div class="eyebrow">MODEL TRANSPARENCY</div><h1>Understand the estimate.</h1><p>We hold back a test sample the model never sees during training to measure how well it generalizes.</p></div>',unsafe_allow_html=True)
        a,b,c=st.columns(3); metric('MEAN ABSOLUTE ERROR',f'₹{mae:.2f}L','Average absolute miss on holdout data'); metric('R² SCORE',f'{r2:.2f}','Variance explained on holdout data'); metric('TEST RECORDS',f'{len(y_test):,}','20% held out from training')
        c1,c2=st.columns([1.25,1])
        with c1:
            st.markdown('<div class="card"><div class="section-title">Actual vs predicted</div><div class="caption">Closer to the dashed line means a more accurate estimate.</div>',unsafe_allow_html=True)
            chart=pd.DataFrame({'Actual':y_test,'Predicted':pred}); fig=px.scatter(chart,x='Actual',y='Predicted',opacity=.65,color_discrete_sequence=['#467e98'],template='plotly_white'); lim=max(float(chart.max().max()),1); fig.add_shape(type='line',x0=0,y0=0,x1=lim,y1=lim,line=dict(color='#9fc650',dash='dash',width=2)); fig.update_layout(margin=dict(l=0,r=0,t=8,b=0),height=380,xaxis_title='Actual price (₹ lakh)',yaxis_title='Predicted price (₹ lakh)'); st.plotly_chart(fig,use_container_width=True)
        with c2:
            st.markdown('<div class="card"><div class="section-title">What drives price?</div><div class="caption">Relative importance in the trained model.</div>',unsafe_allow_html=True)
            prep=model.named_steps['prepare']; names=prep.get_feature_names_out(); vals=model.named_steps['regressor'].feature_importances_; imp=pd.DataFrame({'Feature':names,'Importance':vals}); imp['Feature']=imp.Feature.str.replace('categorical__','',regex=False).str.replace('numeric__','',regex=False); imp=imp.groupby('Feature',as_index=False).Importance.sum().sort_values('Importance',ascending=False).head(12).sort_values('Importance'); fig=px.bar(imp,x='Importance',y='Feature',orientation='h',color='Importance',color_continuous_scale=['#d4e5ad','#44778e'],template='plotly_white'); fig.update_layout(coloraxis_showscale=False,margin=dict(l=0,r=0,t=8,b=0),height=380); st.plotly_chart(fig,use_container_width=True)
        st.info('This project ships with a generated sample dataset for a working demo. Replace data/used_vehicles.csv with a properly licensed real listing dataset for production use. Test metrics reflect the included sample and should not be treated as a real-world guarantee.')

init_db()
if 'user' not in st.session_state: login_screen()
else: main_app()
