# S&P 500 Yön Tahmini: Feedforward Neural Network

> **T+5 gün sonra S&P 500 sektör ETF'lerinin yönünü (yükseliş / düşüş) tahmin etmeye çalışan bir ikili sınıflandırma çalışması.**
> Gürültülü finansal zaman serilerinde derin öğrenmenin nasıl davrandığını ve doğru değerlendirme yönteminin sonuçları nasıl değiştirdiğini inceler.

![Python](https://img.shields.io/badge/Python-3.9%20%7C%203.13-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-API-red?logo=keras&logoColor=white)
![Status](https://img.shields.io/badge/Durum-v2%20(d%C3%BCzeltilmi%C5%9F)-success)

---

## 📌 İçindekiler

- [Proje Hakkında](#-proje-hakkında)
- [v2'de Neler Değişti?](#-v2de-neler-değişti)
- [Eski Sürümde Neden Fazladan Satır Vardı?](#-eski-sürümde-neden-fazladan-satır-vardı)
- [Problem Tanımı](#-problem-tanımı)
- [Veri Setleri ve Özellikler](#-veri-setleri-ve-özellikler)
- [Model Mimarisi](#-model-mimarisi)
- [v2 Sonuçları](#-v2-sonuçları)
- [v1 Deneyleri (Arşiv)](#-v1-deneyleri-arşiv)
- [RNN / LSTM ile Karşılaştırma Üzerine](#-rnn--lstm-ile-karşılaştırma-üzerine)
- [Çıkarılan Dersler](#-çıkarılan-dersler)
- [Kurulum ve Kullanım](#-kurulum-ve-kullanım)
- [Proje Yapısı](#-proje-yapısı)

---

## 🎯 Proje Hakkında

Bu proje, **finansal zaman serisi tahmininin sınırlarını** ileri beslemeli (feedforward) bir sinir ağı üzerinden deneysel olarak araştırır.
Amaç yüksek doğruluk peşinde koşmak değil; gürültülü piyasa verisinde modelin gerçekten bir şey öğrenip öğrenmediğini **dürüst bir değerlendirmeyle** ölçmektir.

Proje iki aşamadan oluşur:

| Sürüm | Notebook | Açıklama |
|---|---|---|
| **v1** | `sp500_feedforward_dense_model1.ipynb` | İlk çalışma. Geçmiş kayıt olarak değiştirilmeden bırakıldı. |
| **v2** | `sp500_feedforward_v2_duzeltilmis.ipynb` | Metodoloji hataları düzeltilmiş, tüm deneylerin yeniden çalıştırıldığı güncel sürüm. |

**Öne çıkan bulgular (v2):**

| Bulgu | Değer |
|---|---|
| v1 sonucu yeniden üretildi mi? | ✅ Seed 42 ile %55,85 / 12 epoch (v1: %55,84 / 12 epoch) |
| v1 test setinde "hep yükseliş" baseline'ı | **%54,72** |
| ETF/emtia, düzeltilmiş kurulum — FNN test AUC | **0,495 ± 0,006** (rastgele = 0,50) |
| Yalnızca VIX yön tahmini — FNN test AUC | **0,601 ± 0,013** |
| v1'in "en iyi" sonucu (%56,77) | Aynı test setindeki çoğunluk baseline'ına (%56,80) eşit |

> **Özet:** Bu özelliklerle ETF'lerin 5 günlük yönü, çoğunluk sınıfını ("yükseliş") tahmin etmekten anlamlı ölçüde iyi tahmin edilemiyor.
> Görülen küçük sinyalin kaynağı, ortalamaya dönme eğilimi gösteren VIX endeksidir.

---

## 🔧 v2'de Neler Değişti?

| # | v1'deki sorun | v2'deki düzeltme |
|---|---|---|
| 1 | Aynı ETF'in aynı günü veri setinde 7 kata kadar tekrar ediyor (aşağıda açıklandı). | Her *tarih + varlık* çifti için tek satır. |
| 2 | Bölme satır sırasına göre yapıldığından eğitim ve test aynı tarihleri içerebiliyordu (eğitim 2021-01'e kadar, test 2019-11'den başlıyordu). | Kesin tarih eşikleriyle %70 eğitim / %15 doğrulama / %15 test ve aralarında 10 işlem günü boşluk (embargo). |
| 3 | Keras `validation_split` doğrulama verisini eğitim dizisinin sonundan alıyordu. | Tarihçe sonraki ayrı bir doğrulama seti. |
| 4 | Bollinger bantları ve MACD ham fiyat seviyesindeydi (varlıklar arası ölçek farkı, durağan değil). | Fiyata oranlanmış özellikler: `%B`, bant genişliği, MACD / fiyat. |
| 5 | `^VIX` ve `^GSPC` endeksleri işlem gören ETF'lerle aynı hedefteydi. | ETF/emtia modeli ve VIX ayrı ayrı incelendi. |
| 6 | Yalnızca doğruluk raporlanıyordu; "hep yükseliş" baseline'ı ile karşılaştırma yoktu. | Çoğunluk baseline'ı, lojistik regresyon, ROC AUC ve modelin "yükseliş" tahmin oranı. |
| 7 | Tek seed. | 5 seed, ortalama ± standart sapma; `enable_op_determinism` ile tekrarlanabilir. |
| 8 | Ham petrolün 20.04.2020'deki negatif fiyatı (−37,63) ve `Hacim_Degisimi`'ndeki sonsuz değerler ele alınmamıştı. | Fiyatı ≤ 0 olan satırlar çıkarıldı, sonsuz değerler temizlendi. |

Kod sade tutuldu: notebook yalnızca akışı (veri → bölme → deneyler → sonuçlar) gösterir, yardımcı fonksiyonlar `yardimcilar.py` dosyasındadır.
Ayrıca: `.gitignore` artık repodaki veri setlerini açıkça kapsıyor, `requirements.txt` eklendi, `SP500_DerinOgrenme_Sunum.pdf.pptx` dosya adı `SP500_DerinOgrenme_Sunum.pptx` olarak düzeltildi.

---

## 🔁 Eski Sürümde Neden Fazladan Satır Vardı?

Ana veri seti, 391 makroekonomik olayın (aylık TÜFE, FOMC kararları, seçimler, krizler…) her biri için **−30 ile +30 gün** arasındaki pencerelerden oluşturuldu.
Aylık TÜFE ve FOMC tarihleri birbirine çok yakın olduğundan bu pencereler üst üste biner ve **aynı gün birden fazla olayın penceresine düşer.**

Örnek: 29 Aralık 2000 tarihli ham petrol (`CL=F`) verisi hem `2001_02_TUFE` hem `2001_01_31_FOMC` penceresinde yer alır.
Kapanış fiyatı iki satırda da 26,80'dir; RSI ise göstergeler her pencere için ayrı hesaplandığından 38,04 ve 37,75 olarak hafifçe farklıdır.

| Ölçüm | Değer |
|---|---|
| Toplam satır | 257.603 |
| Benzersiz *tarih + varlık* çifti | **68.592** |
| Aynı *tarih + varlık* tekrarı | 189.011 |
| Bir *tarih + varlık* en fazla kaç kez geçiyor | 7 |
| Kopyalarda kapanış fiyatı farkı | 0 (birebir aynı) |
| Aynı gün için çelişen hedef | 0 |

> Aynı tarihte **farklı varlıkların** (12 ETF / endeks / emtia) bulunması normaldir ve sorun değildir.
> Sorun, **aynı varlığın aynı gününün** tekrar etmesidir. Bu durum veriyi olduğundan ~3,8 kat büyük gösterir,
> modelin aynı günü birkaç kez görmesine ve satır sırasıyla bölmede aynı günün hem eğitimde hem testte bulunmasına yol açar.

Hacim bilgili ikinci veri setinde de (`sp500_olay_calismasi_ham_veri.csv`) İsrail-İran 2024 ve ABD Seçimleri 2024 pencereleri çakıştığı için 1.892 tekrar satır vardır.

---

## ❓ Problem Tanımı

```
Hedef = 1   eğer  Fiyat(T+5) > Fiyat(T)     (Yükseliş)
Hedef = 0   aksi halde                       (Düşüş)
```

Hedef her (olay, varlık) penceresi içinde hesaplanır; v2'de tekilleştirme hedef oluşturulduktan sonra yapılır.

**Neden zor?** Finansal piyasaların sinyal/gürültü oranı düşüktür; ayrıca veri setinde yükseliş oranı ~%55 olduğu için
"hep yükseliş" diyen bir model bile ~%55 doğruluk alır. Bu yüzden **doğruluk tek başına yanıltıcıdır**; AUC ve baseline karşılaştırması şarttır.

---

## 📊 Veri Setleri ve Özellikler

| Dosya | Satır | İçerik |
|---|---|---|
| `sp500_deep_learning_massive_data.csv` | 257.603 (68.592 tekil) | 391 olay × 12 varlık (10 sektör ETF'i / emtia + `^GSPC`, `^VIX`), 1999-12 → 2025-01 |
| `sp500_olay_calismasi_ham_veri.csv` | 17.520 | 5 büyük olay × 11 varlık, hacim bilgili (v1'deki Deneme 6) |

**Özellik setleri (v2):**

| Set | Özellikler |
|---|---|
| v1 (9) | `Log_Getiri, Volatilite_10g, Volatilite_30g, RSI_14, MACD_12_26_9, MACDh_12_26_9, MACDs_12_26_9, BBL_20_2.0, BBU_20_2.0` |
| Durağan (9) | `Log_Getiri, Volatilite_10g, Volatilite_30g, RSI_14, MACD_Oran, MACDh_Oran, MACDs_Oran, BB_Yuzde_B, BB_Genislik` |
| Hacim (7) | `Log_Getiri, Volatilite_10g, Volatilite_30g, Log_Hacim, Hacim_Degisimi, RSI_14, SMA_Uzaklik_20` |

---

## 🧠 Model Mimarisi

v1 ile aynıdır:

```
Input → Dense(64, ReLU) → Dropout(0.5) → Dense(32, ReLU) → Dropout(0.5) → Dense(1, Sigmoid)
```

Adam (lr = 0,001), binary crossentropy, batch 64, en fazla 50 epoch, EarlyStopping (patience = 10, en iyi ağırlıklar). Toplam 2.753 parametre (9 özellik ile).

---

## 📈 v2 Sonuçları

FNN değerleri 5 seed'in ortalaması ± standart sapmasıdır. Tüm sayılar `sonuclar/v2_ozet.csv` dosyasından alınmıştır.

| Deney | Kurulum | Çoğunluk baseline doğruluk | LojReg AUC | FNN doğruluk | FNN AUC | FNN "yükseliş" tahmin oranı |
|---|---|---|---|---|---|---|
| 1 | v1 yöntemi (tekrarlı veri, satır sırası) | %54,72 | 0,515 | %55,75 ± 0,13 | 0,511 ± 0,005 | %93,2 |
| 2 | Düzeltilmiş, ETF/emtia, durağan özellikler | %55,08 | 0,503 | %55,08 ± 0,02 | 0,495 ± 0,006 | %99,9 |
| 3 | Düzeltilmiş, yalnızca VIX | %54,27 | 0,597 | %57,39 ± 1,61 | **0,601 ± 0,013** | %30,9 |
| 4a | Hacim verisi, v1 yöntemi | %56,80 | 0,512 | %56,83 ± 0,09 | 0,503 ± 0,004 | %99,7 |
| 4b | Hacim verisi, düzeltilmiş | %56,40 | 0,532 | %56,37 ± 0,07 | 0,479 ± 0,012 | %99,9 |

![AUC karşılaştırması](images/v2_auc_karsilastirma.png)

**Yorum:**

1. **v1'in %55,84'ü yeniden üretildi, ancak baseline'ın yalnızca ~1 puan üzerinde.** AUC 0,51 ile model sınıfları neredeyse ayırt edemiyor.
2. **ETF ve emtialarda öğrenilebilir sinyal yok.** Düzeltilmiş yöntemle (Deney 2) FNN'in doğruluğu baseline'a eşit, AUC 0,495; model örneklerin %99,9'unda "yükseliş" diyor.
3. **Küçük sinyalin kaynağı VIX.** Yalnızca VIX tahmin edildiğinde AUC 0,60'a çıkıyor. VIX ortalamaya döndüğü için kısmen tahmin edilebilir.
4. **v1'deki "hacim bilgisiyle en iyi sonuç" (%56,77) bir yanılsama.** Aynı yöntemle model %56,83 alıyor ama test setinde "hep yükseliş" baseline'ı zaten %56,80.
   Artış, hacim bilgisinden değil test setindeki yükseliş oranının yüksekliğinden geliyor.
5. **Basit model derin modelden kötü değil.** Deney 3 dışında lojistik regresyonun AUC'si FNN'den yüksek; Deney 3'teki fark seed'ler arası sapmanın içinde.
   (Deney 4b'de lojistik regresyonun AUC'si 0,532 olsa da her örnekte "yükseliş" dediği için doğruluğu baseline'a eşit; 2.321 örneklik küçük test setinde bu fark gürültü sınırında.)

![Eğitim eğrileri ve karışıklık matrisi](images/v2_egitim_ve_karisiklik.png)

Karışıklık matrisi (Deney 2) modelin neredeyse her örnekte "yükseliş" tahmin ettiğini gösterir: %55 doğruluk, öğrenilmiş bir örüntüden değil sınıf dengesizliğinden gelir.

---

## 🗂️ v1 Deneyleri (Arşiv)

Aşağıdaki denemeler v1 kurulumuyla (tekrarlı veri, satır sırasıyla bölme) yapılmıştır; ayrıntıları `SP500_Denemeler_Raporu.pdf` dosyasındadır.
v2 sonuçlarının gösterdiği gibi, bu denemeler arasındaki farklar (±1 puan) baseline'a göre anlamlı değildir.

| # | Konfigürasyon | Test Loss | Test Acc |
|---|---|---|---|
| 1 | Adam, küçük model (baseline) | 0,6866 | %55,84 |
| 2 | Adam lr=0.0001, batch=128 | 0,6865 | %55,87 |
| 3 | AdamW varsayılan | 0,6868 | %55,93 |
| 4 | AdamW düşük LR + uzun eğitim (121 epoch) | 0,6867 | %55,77 |
| 5 | Büyük model (12.417 param) + BN + swish | 0,6911 | %55,45 (overfitting) |
| 6 | Hacim bilgili veri seti | 0,6838 | %56,77 (bkz. v2 Deney 4a: baseline %56,80) |

---

## 🔬 RNN / LSTM ile Karşılaştırma Üzerine

v1'de bu çalışma, RNN/LSTM/GRU kullanan ve %74–75 doğruluk raporlayan bir çalışmayla (Edet) karşılaştırılmıştı.
Feedforward ağın geçmiş diziyi görememesi gerçek bir sınırlamadır ve LSTM denemeye değer.
Ancak bu problemde %60 üzeri sonuçlar genellikle veri sızıntısı işaretidir ve iki çalışma farklı veri ve bölme yöntemleri kullanır.
Adil bir karşılaştırma için LSTM'in **bu projedeki düzeltilmiş kurulumla** (tekil veri, tarih bölmesi, embargo, baseline) test edilmesi gerekir.

---

## 🎓 Çıkarılan Dersler

1. **Önce baseline.** "Hep çoğunluk sınıfı" baseline'ı hesaplanmadan doğruluk yorumlanamaz.
2. **Veriyi tanı.** Üst üste binen olay pencereleri veriyi ~3,8 kat şişirmişti; bu yalnızca *tarih + varlık* bazında tekrar kontrolüyle görüldü.
3. **Zaman serisinde bölme tarihle yapılır** ve hedefin baktığı ufuk kadar boşluk (embargo) bırakılır.
4. **AUC ve karışıklık matrisi** modelin tek sınıfı tahmin ettiğini hemen ortaya çıkarır.
5. **Model karmaşıklığı sinyal yaratmaz.** Lojistik regresyon FNN kadar iyi; sinyal yoksa daha büyük ağ yalnızca gürültüyü ezberler.
6. **Sinyalin kaynağını ara.** Toplu sonuçtaki küçük başarı tek bir varlıktan (VIX) geliyordu.

---

## ⚙️ Kurulum ve Kullanım

```bash
git clone https://github.com/beratoz/DeepLearning-Projesi.git
cd DeepLearning-Projesi

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

jupyter notebook sp500_feedforward_v2_duzeltilmis.ipynb
```

Veri setleri repoda bulunduğu için ek indirme gerekmez. v2 notebook'u baştan sona çalıştırıldığında
`sonuclar/` klasörüne sonuç tablolarını, `images/` klasörüne grafikleri yazar. Tüm deneyler 2 çekirdekli bir CPU'da yaklaşık 10 dakika sürer.

---

## 📁 Proje Yapısı

```
DeepLearning-Projesi/
├── sp500_feedforward_v2_duzeltilmis.ipynb   # v2 – güncel, düzeltilmiş notebook
├── yardimcilar.py                           # v2 yardımcı fonksiyonları (veri hazırlama, bölme, değerlendirme)
├── sp500_feedforward_dense_model1.ipynb     # v1 – ilk sürüm (arşiv)
├── sp500_deep_learning_massive_data.csv     # Ana veri seti (257.603 satır, 68.592 tekil)
├── sp500_olay_calismasi_ham_veri.csv        # Hacim bilgili veri seti (17.520 satır)
├── sonuclar/
│   ├── v2_deney_sonuclari.csv               # Her deney / model / seed için metrikler
│   └── v2_ozet.csv                          # Deney ve model bazında özet
├── images/
│   ├── v2_auc_karsilastirma.png
│   └── v2_egitim_ve_karisiklik.png
├── SP500_Denemeler_Raporu.pdf               # v1 denemelerinin raporu
├── SP500_DerinOgrenme_Sunum.pdf             # Proje sunumu (v1)
├── SP500_DerinOgrenme_Sunum.pptx
├── requirements.txt
└── README.md
```

---

## 🔭 İleri Adımlar

- [ ] Walk-forward (kayan pencere) doğrulama
- [ ] LSTM / GRU'nun aynı düzeltilmiş kurulumla denenmesi
- [ ] Makro değişkenler (faiz, dolar endeksi) ve VIX'in ETF modeline özellik olarak eklenmesi
- [ ] Olasılık eşiğinin doğrulama setinde seçilmesi
- [ ] Getiri bazlı backtest

---

## 📚 Referanslar

- Edet, S. — *RNN-Based Stock Price Direction Prediction with S&P 500 Data*
- Hochreiter, S. & Schmidhuber, J. (1997). *Long Short-Term Memory*. Neural Computation.
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley. (purging / embargo)

> *"Finansal tahminde asıl kazanım model değişikliklerinden değil, doğru değerlendirmeden ve veri kalitesinden gelir."*
