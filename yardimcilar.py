"""
S&P 500 yön tahmini (v2) için yardımcı fonksiyonlar.

Notebook'taki akış:
    veri hazırlama  ->  bölme  ->  değerlendirme  ->  özet
"""
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

SEEDLER = [42, 43, 44, 45, 46]
EMBARGO_GUN = 10  # hedef 5 gün ileriye baktığı için bölmeler arasında en az 5 işlem günü boşluk gerekir

OZ_V1 = ['Log_Getiri', 'Volatilite_10g', 'Volatilite_30g', 'RSI_14',
         'MACD_12_26_9', 'MACDh_12_26_9', 'MACDs_12_26_9', 'BBL_20_2.0', 'BBU_20_2.0']
OZ_DURAGAN = ['Log_Getiri', 'Volatilite_10g', 'Volatilite_30g', 'RSI_14',
              'MACD_Oran', 'MACDh_Oran', 'MACDs_Oran', 'BB_Yuzde_B', 'BB_Genislik']
OZ_HACIM = ['Log_Getiri', 'Volatilite_10g', 'Volatilite_30g', 'Log_Hacim',
            'Hacim_Degisimi', 'RSI_14', 'SMA_Uzaklik_20']


# ------------------------------------------------------------------
# 1. Veri hazırlama
# ------------------------------------------------------------------
def veri_oku(dosya):
    """CSV'yi okur, tarihi datetime yapar ve sonsuz değerleri NaN'a çevirir."""
    df = pd.read_csv(dosya)
    df['Tarih'] = pd.to_datetime(df['Tarih'])
    return df.replace([np.inf, -np.inf], np.nan)


def hedef_olustur(df):
    """Hedef = 1 eğer 5 işlem günü sonraki fiyat bugünkünden yüksekse.
    Her (olay, varlık) penceresi içinde ayrı hesaplanır."""
    df = df.sort_values(['Olay_Ismi', 'Hisse', 'T0_Goreceli_Gun']).reset_index(drop=True)
    df['Fiyat_T5'] = df.groupby(['Olay_Ismi', 'Hisse'])['Duzeltilmis_Kapanis'].shift(-5)
    df = df.dropna(subset=['Fiyat_T5']).copy()
    df['Hedef'] = (df['Fiyat_T5'] > df['Duzeltilmis_Kapanis']).astype(int)
    return df


def tekillestir(df):
    """Aynı (tarih, varlık) çiftinden tek satır bırakır:
    pencere başlangıcından en uzak olanı (göstergeleri en uzun geçmişle hesaplanmış)."""
    return (df.sort_values(['Tarih', 'Hisse', 'T0_Goreceli_Gun'])
              .drop_duplicates(['Tarih', 'Hisse'], keep='last')
              .reset_index(drop=True))


def duragan_ozellik_ekle(df):
    """Fiyat seviyesine bağlı göstergeleri fiyata oranlar.
    Negatif fiyatlı satırlar (ham petrol, 20.04.2020) oranları bozduğu için çıkarılır."""
    df = df[df['Duzeltilmis_Kapanis'] > 0].copy()
    fiyat = df['Duzeltilmis_Kapanis']
    bant = df['BBU_20_2.0'] - df['BBL_20_2.0']
    df['BB_Yuzde_B'] = (fiyat - df['BBL_20_2.0']) / bant   # fiyatın bant içindeki konumu
    df['BB_Genislik'] = bant / fiyat
    df['MACD_Oran'] = df['MACD_12_26_9'] / fiyat
    df['MACDh_Oran'] = df['MACDh_12_26_9'] / fiyat
    df['MACDs_Oran'] = df['MACDs_12_26_9'] / fiyat
    return df


# ------------------------------------------------------------------
# 2. Bölme  (iki fonksiyon da aynı şeyi döndürür: ölçeklenmiş 6 dizi)
# ------------------------------------------------------------------
def _olcekle(egitim, dogrulama, test, ozellikler):
    """StandardScaler yalnızca eğitim setine fit edilir."""
    olcek = StandardScaler().fit(egitim[ozellikler])
    X = [olcek.transform(p[ozellikler]) for p in (egitim, dogrulama, test)]
    y = [p['Hedef'].values for p in (egitim, dogrulama, test)]
    return X[0], y[0], X[1], y[1], X[2], y[2]


def bol_v1(df, ozellikler):
    """v1'in ESKİ yöntemi: tekrarlı veri, satır sırasıyla %80 eğitim / %20 test.
    Doğrulama, Keras'taki validation_split=0.2 gibi eğitim setinin son %20'sidir.
    Ölçekleyici v1'deki gibi doğrulama dahil tüm eğitim kısmına fit edilir."""
    df = df.dropna(subset=ozellikler).reset_index(drop=True)
    egitim_tum, test = train_test_split(df, test_size=0.20, shuffle=False)
    olcek = StandardScaler().fit(egitim_tum[ozellikler])
    val_kesim = int(len(egitim_tum) * 0.8)
    parcalar = (egitim_tum.iloc[:val_kesim], egitim_tum.iloc[val_kesim:], test)
    X = [olcek.transform(p[ozellikler]) for p in parcalar]
    y = [p['Hedef'].values for p in parcalar]
    return X[0], y[0], X[1], y[1], X[2], y[2]


def bol_tarih(df, ozellikler):
    """YENİ yöntem: tarih sırasıyla %70 eğitim / %15 doğrulama / %15 test.
    Her bölmenin son EMBARGO_GUN işlem günü atılır (hedefin geleceğe sızmaması için)."""
    df = df.dropna(subset=ozellikler)
    tarihler = np.sort(df['Tarih'].unique())
    i_val, i_test = int(len(tarihler) * 0.70), int(len(tarihler) * 0.85)
    egitim = df[df['Tarih'] < tarihler[i_val - EMBARGO_GUN]]
    dogrulama = df[(df['Tarih'] >= tarihler[i_val]) & (df['Tarih'] < tarihler[i_test - EMBARGO_GUN])]
    test = df[df['Tarih'] >= tarihler[i_test]]
    for ad, p in [('Eğitim', egitim), ('Doğrulama', dogrulama), ('Test', test)]:
        print(f"  {ad:10s}: {len(p):6,} satır | {p['Tarih'].min().date()} → {p['Tarih'].max().date()}")
    return _olcekle(egitim, dogrulama, test, ozellikler)


# ------------------------------------------------------------------
# 3. Modeller ve değerlendirme
# ------------------------------------------------------------------
def fnn_kur(ozellik_sayisi, seed):
    """v1 ile aynı mimari: Dense(64) → Dropout(0.5) → Dense(32) → Dropout(0.5) → Dense(1, sigmoid)."""
    tf.keras.utils.set_random_seed(seed)
    model = Sequential([
        Input(shape=(ozellik_sayisi,)),
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(32, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid'),
    ])
    model.compile(loss='binary_crossentropy', optimizer=Adam(learning_rate=0.001), metrics=['accuracy'])
    return model


def metrikler(y, olasilik):
    """Doğruluk, ROC AUC ve modelin 'yükseliş' deme oranı."""
    tahmin = (olasilik >= 0.5).astype(int)
    auc = roc_auc_score(y, olasilik) if np.unique(olasilik).size > 1 else 0.5
    return {'dogruluk': accuracy_score(y, tahmin), 'auc': auc, 'yukselis_tahmin_orani': tahmin.mean()}


def degerlendir(deney, Xtr, ytr, Xva, yva, Xte, yte):
    """Üç modeli aynı veride karşılaştırır:
      1) Çoğunluk baseline'ı  (eğitimdeki çoğunluk sınıfını her zaman tahmin eder)
      2) Lojistik regresyon
      3) FNN, 5 farklı seed ile
    Satır listesi ve ilk seed'in eğitim geçmişi + karışıklık matrisini döndürür."""
    satirlar = []
    ekle = lambda model, seed, olasilik: satirlar.append(
        {'deney': deney, 'model': model, 'seed': seed, 'n_egitim': len(ytr), 'n_test': len(yte),
         **metrikler(yte, olasilik)})

    cogunluk = float(ytr.mean() >= 0.5)
    ekle('Çoğunluk baseline', None, np.full(len(yte), cogunluk))
    lr = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
    ekle('Lojistik regresyon', None, lr.predict_proba(Xte)[:, 1])

    ilk_seed = {}
    for seed in SEEDLER:
        model = fnn_kur(Xtr.shape[1], seed)
        gecmis = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=50, batch_size=64, verbose=0,
                           callbacks=[EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)])
        olasilik = model.predict(Xte, verbose=0).ravel()
        ekle('FNN', seed, olasilik)
        satirlar[-1]['epoch'] = len(gecmis.history['loss'])
        if not ilk_seed:
            ilk_seed = {'gecmis': gecmis.history,
                        'karisiklik': confusion_matrix(yte, (olasilik >= 0.5).astype(int))}

    print(ozetle(pd.DataFrame(satirlar)).drop(columns=['deney']).round(4).to_string(index=False))
    return satirlar, ilk_seed


def ozetle(sonuclar):
    """Deney ve model bazında ortalama; FNN için 5 seed'in standart sapması da eklenir."""
    g = sonuclar.groupby(['deney', 'model'], sort=False)
    ozet = g[['n_egitim', 'n_test', 'dogruluk', 'auc', 'yukselis_tahmin_orani']].mean()
    ozet['dogruluk_std'] = g['dogruluk'].std()
    ozet['auc_std'] = g['auc'].std()
    return ozet.reset_index()
