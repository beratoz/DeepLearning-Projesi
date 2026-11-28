# S&P 500 yön tahmini (v2) için yardımcı fonksiyonlar: veri hazırlama → bölme → değerlendirme
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

SEEDLER = [42, 43, 44, 45, 46]
EMBARGO_GUN = 10  # hedef 5 gün ileriye baktığı için bölmeler arasında boşluk

OZ_V1 = ['Log_Getiri', 'Volatilite_10g', 'Volatilite_30g', 'RSI_14',
         'MACD_12_26_9', 'MACDh_12_26_9', 'MACDs_12_26_9', 'BBL_20_2.0', 'BBU_20_2.0']
OZ_DURAGAN = ['Log_Getiri', 'Volatilite_10g', 'Volatilite_30g', 'RSI_14',
              'MACD_Oran', 'MACDs_Oran', 'BB_Yuzde_B', 'BB_Genislik']
OZ_HACIM = ['Log_Getiri', 'Volatilite_10g', 'Volatilite_30g', 'Log_Hacim',
            'Hacim_Degisimi', 'RSI_14', 'SMA_Uzaklik_20']


# --- Veri hazırlama ---

# CSV'yi okur; sonsuz değerleri NaN yapar
def veri_oku(dosya):
    df = pd.read_csv(dosya, parse_dates=['Tarih'])
    return df.replace([np.inf, -np.inf], np.nan)


# Hedef = 1, eğer 5 işlem günü sonraki fiyat bugünkünden yüksekse (her olay penceresinde ayrı)
def hedef_olustur(df):
    df = df.sort_values(['Olay_Ismi', 'Hisse', 'T0_Goreceli_Gun']).reset_index(drop=True)
    df['Fiyat_T5'] = df.groupby(['Olay_Ismi', 'Hisse'])['Duzeltilmis_Kapanis'].shift(-5)
    df = df.dropna(subset=['Fiyat_T5']).copy()
    df['Hedef'] = (df['Fiyat_T5'] > df['Duzeltilmis_Kapanis']).astype(int)
    return df


# Aynı (tarih, varlık) için tek satır bırakır
def tekillestir(df):
    df = df.sort_values(['Tarih', 'Hisse', 'T0_Goreceli_Gun'])
    return df.drop_duplicates(['Tarih', 'Hisse'], keep='last').reset_index(drop=True)


# Bollinger ve MACD'yi fiyata oranlar; negatif fiyatlı satırı (ham petrol, 20.04.2020) çıkarır
def duragan_ozellik_ekle(df):
    df = df[df['Duzeltilmis_Kapanis'] > 0].copy()
    fiyat = df['Duzeltilmis_Kapanis']
    bant = df['BBU_20_2.0'] - df['BBL_20_2.0']
    df['BB_Yuzde_B'] = (fiyat - df['BBL_20_2.0']) / bant
    df['BB_Genislik'] = bant / fiyat
    df['MACD_Oran'] = df['MACD_12_26_9'] / fiyat
    df['MACDs_Oran'] = df['MACDs_12_26_9'] / fiyat
    return df


# --- Bölme: iki fonksiyon da (X_egitim, y_egitim, X_dogrulama, y_dogrulama, X_test, y_test) döndürür ---

# Parçaları ölçekler; ölçekleyici yalnızca `olcek_verisi` ile öğrenilir
def _diziler(parcalar, ozellikler, olcek_verisi):
    olcek = StandardScaler().fit(olcek_verisi[ozellikler])
    sonuc = []
    for p in parcalar:
        sonuc += [olcek.transform(p[ozellikler]), p['Hedef'].values]
    return sonuc


# ESKİ yöntem (v1): satır sırasıyla %80 eğitim / %20 test; doğrulama = eğitimin son %20'si
def bol_v1(df, ozellikler):
    df = df.dropna(subset=ozellikler).reset_index(drop=True)
    egitim, test = train_test_split(df, test_size=0.20, shuffle=False)
    kesim = int(len(egitim) * 0.8)
    return _diziler([egitim.iloc[:kesim], egitim.iloc[kesim:], test], ozellikler, olcek_verisi=egitim)


# YENİ yöntem: tarihe göre %70 / %15 / %15, aralarında EMBARGO_GUN işlem günü boşluk
def bol_tarih(df, ozellikler):
    df = df.dropna(subset=ozellikler)
    tarih = np.sort(df['Tarih'].unique())
    v, t = int(len(tarih) * 0.70), int(len(tarih) * 0.85)
    egitim = df[df['Tarih'] < tarih[v - EMBARGO_GUN]]
    dogrulama = df[(df['Tarih'] >= tarih[v]) & (df['Tarih'] < tarih[t - EMBARGO_GUN])]
    test = df[df['Tarih'] >= tarih[t]]
    for ad, p in [('Eğitim', egitim), ('Doğrulama', dogrulama), ('Test', test)]:
        print(f"{ad:10s}: {len(p):6,} satır | {p['Tarih'].min().date()} → {p['Tarih'].max().date()}")
    return _diziler([egitim, dogrulama, test], ozellikler, olcek_verisi=egitim)


# --- Model ve değerlendirme ---

# v1 ile aynı mimari: Dense(64) → Dropout → Dense(32) → Dropout → Dense(1, sigmoid)
def fnn_kur(ozellik_sayisi, seed):
    tf.keras.utils.set_random_seed(seed)
    model = Sequential([
        Input(shape=(ozellik_sayisi,)),
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(32, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid'),
    ])
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model


# Doğruluk, AUC ve modelin "yükseliş" deme oranı
def metrikler(y, olasilik):
    tahmin = (olasilik >= 0.5).astype(int)
    return {'dogruluk': accuracy_score(y, tahmin), 'auc': roc_auc_score(y, olasilik),
            'yukselis_tahmin_orani': tahmin.mean()}


# Aynı veride üç modeli karşılaştırır: çoğunluk baseline'ı, lojistik regresyon, FNN (5 seed)
def degerlendir(deney, Xtr, ytr, Xva, yva, Xte, yte):
    cogunluk = np.full(len(yte), float(ytr.mean() >= 0.5))
    lojistik = LogisticRegression(max_iter=2000).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    satirlar = [{'deney': deney, 'model': 'Çoğunluk baseline', **metrikler(yte, cogunluk)},
                {'deney': deney, 'model': 'Lojistik regresyon', **metrikler(yte, lojistik)}]

    for seed in SEEDLER:
        model = fnn_kur(Xtr.shape[1], seed)
        gecmis = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=50, batch_size=64, verbose=0,
                           callbacks=[EarlyStopping(patience=10, restore_best_weights=True)])
        olasilik = model.predict(Xte, verbose=0).ravel()
        satirlar.append({'deney': deney, 'model': 'FNN', 'seed': seed, 'epoch': len(gecmis.epoch),
                         **metrikler(yte, olasilik)})

    print(ozetle(pd.DataFrame(satirlar)).drop(columns='deney').round(4).to_string(index=False))
    return satirlar


# Deney ve model bazında ortalama; FNN için 5 seed'in AUC standart sapması
def ozetle(sonuclar):
    g = sonuclar.groupby(['deney', 'model'], sort=False)
    ozet = g[['dogruluk', 'auc', 'yukselis_tahmin_orani']].mean()
    ozet['auc_std'] = g['auc'].std()
    return ozet.reset_index()
