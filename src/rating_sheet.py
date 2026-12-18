import os
import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from config import DATA, WORK, MODEL
import pickle,numpy as np,pandas as pd,re
from openpyxl import Workbook
from openpyxl.styles import Font,Alignment,PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
d=pickle.load(open(WORK+'/res/shift_neut_0_0.pkl','rb'));e=d['extra']
w=pd.read_pickle(WORK+'/work.pkl'); te=np.asarray(d['te'])
rng=np.random.default_rng(7); themes=[]
for seg in ['pros','cons']:
    E=np.load(f'{WORK}/emb/{seg}_n.npy').astype(np.float32)[te]
    E/=np.linalg.norm(E,axis=1,keepdims=True)+1e-9
    C=e['centroids'][seg].astype(np.float32); C/=np.linalg.norm(C,axis=1,keepdims=True)
    S=E@C.T; a=S.argmax(1); top=S.max(1)
    for t in range(C.shape[0]):
        idx=np.where(a==t)[0]; 
        thr=np.quantile(top[idx],0.6); cand=idx[top[idx]>=thr]
        txt=w[seg].iloc[te[cand]].astype(str)
        txt=txt[(txt.str.len()>25)&(txt.str.len()<220)]
        ex=txt.sample(5,random_state=int(rng.integers(1e6))).tolist()
        themes.append(dict(seg=seg,t=t,kw=', '.join(e['words'][(seg,10)][t][:8]),ex=ex,n=len(idx)))
order=rng.permutation(len(themes))
cats=['Kompensasi & benefit','Manajemen & kepemimpinan','Budaya & rekan kerja','Kerja-hidup & jam kerja','Karier & pengembangan','Beban kerja & tekanan','Pelanggan & operasional','Lingkungan & fasilitas','Stabilitas & organisasi','Lainnya / campuran']
wb=Workbook(); ws=wb.active; ws.title='Petunjuk'
for r in ["Lembar penilaian tema SHIFT (Phase 8, validasi kualitatif)","",
"1. Isi lembar Anda sendiri (Penilai_1 atau Penilai_2) tanpa melihat isian penilai lain.",
"2. Untuk tiap tema, baca kata kunci dan 5 contoh ulasan.",
"3. Kolom Label: tulis label singkat 2-5 kata (bahasa Indonesia atau Inggris).",
"4. Kolom Koherensi: 1 = contoh tidak membahas hal yang sama; 3 = sebagian sama; 5 = semua jelas membahas satu hal.",
"5. Kolom Kategori HR: pilih satu dari daftar dropdown.",
"6. Kolom Catatan: opsional, misalnya tema bercampur atau mengandung nama merek.",
"Segmen 'pros' = hal positif yang ditulis karyawan; 'cons' = hal negatif.",
"Urutan tema sudah diacak. Status karyawan (aktif/mantan) sengaja tidak ditampilkan agar penilaian tidak bias.",
"Perkiraan waktu: 45-60 menit."]:
    ws.append([r])
ws['A1'].font=Font(bold=True,size=13); ws.column_dimensions['A'].width=120
wc=wb.create_sheet('Kategori')
for c in cats: wc.append([c])
hdr=['ID','Segmen','Kata kunci','Contoh 1','Contoh 2','Contoh 3','Contoh 4','Contoh 5','Label','Koherensi (1-5)','Kategori HR','Catatan']
for name in ['Penilai_1','Penilai_2']:
    s=wb.create_sheet(name); s.append(hdr)
    for c in s[1]: c.font=Font(bold=True,color='FFFFFF'); c.fill=PatternFill('solid',fgColor='305496'); c.alignment=Alignment(wrap_text=True,vertical='top')
    for i,j in enumerate(order):
        th=themes[j]; s.append([f'T{i+1:02d}',th['seg'],th['kw']]+th['ex']+['','',''  ,''])
    for row in s.iter_rows(min_row=2):
        for c in row: c.alignment=Alignment(wrap_text=True,vertical='top')
        for c in row[8:12]: c.fill=PatternFill('solid',fgColor='FFF2CC')
    for col,wd in zip('ABCDEFGHIJKL',[6,8,28,34,34,34,34,34,22,12,24,24]): s.column_dimensions[col].width=wd
    dv1=DataValidation(type='whole',operator='between',formula1='1',formula2='5'); s.add_data_validation(dv1); dv1.add(f'J2:J{len(order)+1}')
    dv2=DataValidation(type='list',formula1=f'=Kategori!$A$1:$A${len(cats)}'); s.add_data_validation(dv2); dv2.add(f'K2:K{len(order)+1}')
    s.freeze_panes='D2'
key=pd.DataFrame([dict(ID=f'T{i+1:02d}',seg=themes[j]['seg'],theme=themes[j]['t'],n_test=themes[j]['n']) for i,j in enumerate(order)])
key.to_csv(WORK+'/res/rating_key.csv',index=False)
wb.save(WORK+'/lembar_penilaian_tema.xlsx'); print(len(themes)); print(key.head())
