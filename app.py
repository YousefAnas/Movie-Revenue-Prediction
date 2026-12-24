from pathlib import Path
import tkinter as tk
from tkinter import messagebox
import customtkinter as ctk
import joblib
import numpy as np
import pandas as pd

GENRES = ['Action','Adventure','Animation','Comedy','Crime','Drama','Family','Fantasy','Horror','Romance','Science Fiction','Thriller']
MONTHS = ['January','February','March','April','May','June','July','August','September','October','November','December']

def features(budget, runtime, year, companies, month, english, us, genres):
    phase = 2*np.pi*(month-1)/12
    x = dict(budget=budget, runtime=runtime, year=year, company_count=companies,
             log_budget=np.log1p(budget), no_budget=np.isnan(budget), no_runtime=np.isnan(runtime),
             month_sin=np.sin(phase), month_cos=np.cos(phase), peak_month=month in [5,6,7,11,12], English=english, US=us)
    x.update({g:g in genres for g in GENRES})
    x['action_adventure'] = x['Action'] and x['Adventure']
    x['animated_family'] = x['Animation'] and x['Family']
    return pd.DataFrame([x]).astype('float32')

def predict(bundle, **kwargs):
    x = features(**kwargs)[bundle['fields']]
    return float(np.maximum(bundle['model'].predict(x), bundle['prediction_floor'])[0])

def main():
    ctk.set_appearance_mode('dark')
    ctk.set_default_color_theme('blue')
    root=ctk.CTk(); root.title('Movie Revenue Predictor'); root.geometry('1000x720'); root.minsize(760,600)
    try:
        bundle=joblib.load(Path(__file__).resolve().with_name('movie_revenue_model.joblib'))
    except Exception as e:
        messagebox.showerror('Model loading failed',str(e)); root.destroy(); return
    root.configure(fg_color='#101722')
    header=ctk.CTkFrame(root,fg_color='transparent'); header.pack(fill='x',padx=26,pady=(22,12))
    ctk.CTkLabel(header,text='MOVIE REVENUE PREDICTOR',font=('Segoe UI',25,'bold')).pack(anchor='w')
    ctk.CTkLabel(header,text='Machine Learning  /  Helwan National University',text_color='#94a3b8').pack(anchor='w')
    body=ctk.CTkFrame(root,fg_color='transparent'); body.pack(fill='both',expand=True,padx=26,pady=8)
    body.grid_columnconfigure(0,weight=3); body.grid_columnconfigure(1,weight=2); body.grid_rowconfigure(0,weight=1)
    left=ctk.CTkScrollableFrame(body,fg_color='#192333',corner_radius=12); left.grid(row=0,column=0,sticky='nsew',padx=(0,12))
    left.grid_columnconfigure((0,1),weight=1)
    ctk.CTkLabel(left,text='Movie information',font=('Segoe UI',19,'bold')).grid(row=0,column=0,columnspan=2,sticky='w',padx=12,pady=12)
    entries={}
    for i,(key,label,default) in enumerate([('budget','Budget (USD millions)','100'),('runtime','Runtime (minutes)','120'),('year','Release year','2017'),('companies','Production companies','3')]):
        r=1+2*(i//2); c=i%2
        ctk.CTkLabel(left,text=label).grid(row=r,column=c,sticky='w',padx=12)
        e=ctk.CTkEntry(left,height=35); e.insert(0,default); e.grid(row=r+1,column=c,sticky='ew',padx=12,pady=(2,10)); entries[key]=(e,default)
    ctk.CTkLabel(left,text='Release month').grid(row=5,column=0,sticky='w',padx=12)
    month=ctk.CTkOptionMenu(left,values=MONTHS); month.set('July'); month.grid(row=6,column=0,sticky='ew',padx=12,pady=5)
    english=ctk.BooleanVar(value=True); us=ctk.BooleanVar(value=True)
    ctk.CTkCheckBox(left,text='English language',variable=english).grid(row=5,column=1,sticky='w',padx=12)
    ctk.CTkCheckBox(left,text='US production',variable=us).grid(row=6,column=1,sticky='w',padx=12)
    ctk.CTkLabel(left,text='Genres',font=('Segoe UI',16,'bold')).grid(row=7,column=0,sticky='w',padx=12,pady=12)
    flags={}
    for i,g in enumerate(GENRES):
        v=ctk.BooleanVar(value=g in ['Action','Adventure']); flags[g]=v
        ctk.CTkCheckBox(left,text=g,variable=v).grid(row=8+i//2,column=i%2,sticky='w',padx=12,pady=5)
    ctk.CTkLabel(left,text='Leave budget or runtime blank if unknown.',text_color='#94a3b8',wraplength=300).grid(row=14,column=0,columnspan=2,pady=10)
    right=ctk.CTkFrame(body,fg_color='#192333',corner_radius=12); right.grid(row=0,column=1,sticky='nsew')
    ctk.CTkLabel(right,text='ESTIMATED REVENUE',text_color='#94a3b8').pack(pady=(45,8))
    result=ctk.CTkLabel(right,text='—',font=('Segoe UI',32,'bold'),text_color='#60a5fa'); result.pack(padx=12)
    status=ctk.CTkLabel(right,text='Enter movie details to predict.',wraplength=250,text_color='#94a3b8'); status.pack(padx=12,pady=12)
    ctk.CTkLabel(right,text='SELECTED MODEL',text_color='#94a3b8').pack(pady=(30,5))
    ctk.CTkLabel(right,text=bundle['model_name'],wraplength=240,font=('Segoe UI',16,'bold')).pack(padx=10)
    ctk.CTkLabel(right,text=f"Training through {bundle['train_through']}\nHistorical model • nominal USD",text_color='#94a3b8').pack(pady=16)
    def run():
        try:
            raw={k:e.get().strip() for k,(e,_) in entries.items()}
            b=float(raw['budget']) if raw['budget'] else np.nan
            t=float(raw['runtime']) if raw['runtime'] else np.nan
            y=int(raw['year']); c=int(raw['companies'])
            if raw['budget'] and (not np.isfinite(b) or b<0.001): raise ValueError('Budget must be at least 0.001 million USD, or blank.')
            if raw['runtime'] and (not np.isfinite(t) or not 30<=t<=300): raise ValueError('Runtime must be 30–300 minutes, or blank.')
            if not 1900<=y<=2100 or c<0: raise ValueError('Enter a valid year and nonnegative company count.')
            value=predict(bundle,budget=b,runtime=t,year=y,companies=c,month=MONTHS.index(month.get())+1,english=english.get(),us=us.get(),genres=[g for g,v in flags.items() if v.get()])
            result.configure(text=f'${value:,.2f}M'); status.configure(text='Estimate in USD millions.'+ ('\nYear beyond historical benchmark (2017): extrapolation.' if y>2017 else ''))
        except Exception as e: messagebox.showerror('Prediction error',str(e))
    def reset():
        for e,d in entries.values(): e.delete(0,'end'); e.insert(0,d)
        month.set('July'); english.set(True); us.set(True)
        for g,v in flags.items(): v.set(g in ['Action','Adventure'])
        result.configure(text='—'); status.configure(text='Enter movie details to predict.')
    ctk.CTkButton(left,text='Predict Revenue',command=run,height=42).grid(row=15,column=0,sticky='ew',padx=12,pady=12)
    ctk.CTkButton(left,text='Reset',command=reset,height=42,fg_color='#334155').grid(row=15,column=1,sticky='ew',padx=12,pady=12)
    ctk.CTkLabel(root,text='Academic project  •  Estimates are not guaranteed financial outcomes.',text_color='#94a3b8').pack(pady=(4,12))
    root.mainloop()

if __name__=='__main__': main()
