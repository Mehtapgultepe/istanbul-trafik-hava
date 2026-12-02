# %% [markdown]
# # İstanbul'da Hava Koşulları, Zaman ve Trafik Hızı Arasındaki İlişki
# **Veri Madenciliği Dönem Projesi**
#
# Bu notebook, İBB Açık Veri Portalı'ndaki *Saatlik Trafik Yoğunluk Veri Seti* (Aralık 2024 – Ocak 2025) ile
# Open-Meteo saatlik hava durumu verisini birleştirir ve:
# 1. Veriyi temizler, keşifsel analiz yapar,
# 2. Bölge-saat düzeyinde **ortalama hızı** üç regresyon algoritmasıyla (Lineer Regresyon, Random Forest, Gradient Boosting) tahmin edip karşılaştırır,
# 3. Bölgeleri günlük hız profillerine göre **kümeler** (K-Means ve Hiyerarşik Kümeleme).
#
# Tüm sonuçlar `sabit RASTGELE_TOHUM` ile tekrarlanabilir. Veri dosyaları `data/` klasöründe olmalıdır.

# %%
import time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.inspection import permutation_importance
from sklearn.cluster import KMeans, AgglomerativeClustering

warnings.filterwarnings("ignore")
RASTGELE_TOHUM = 42
np.random.seed(RASTGELE_TOHUM)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .3, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
RENK = ["#2E5E8C", "#D9822B", "#3A9D5D", "#B03A48", "#7A5BA8", "#8C6D46"]
SEKIL = "figs/"
def kaydet(ad):
    plt.tight_layout(); plt.savefig(SEKIL + ad + ".png", dpi=200, bbox_inches="tight")

# %% [markdown]
# ## 1. Verilerin yüklenmesi
# **Trafik:** Her satır, 6 karakterlik bir *geohash* hücresinin (yaklaşık 1,2 km × 0,6 km) bir saatlik ölçümüdür.
# **Hava durumu:** Open-Meteo Historical Weather API, İstanbul merkezi için en yakın ızgara noktası (41,02 K; 29,02 D), saatlik.

# %%
trafik = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in
                    ["data/trafik_2024_12.csv", "data/trafik_2025_01.csv"]], ignore_index=True)
trafik["DATE_TIME"] = pd.to_datetime(trafik["DATE_TIME"])
trafik = trafik.drop(columns="_id")
print("Trafik verisi boyutu:", trafik.shape)
print(trafik.dtypes.to_string())
trafik.head()

# %%
def open_meteo_oku(yol):
    """Open-Meteo CSV'sinin baştaki konum satırlarını atlayıp saatlik tabloyu okur."""
    satirlar = open(yol, encoding="utf-8-sig").read().splitlines()
    bas = next(i for i, s in enumerate(satirlar) if s.startswith("time"))
    h = pd.read_csv(yol, skiprows=bas, encoding="utf-8-sig")
    h.columns = [c.split(" (")[0] for c in h.columns]
    h["time"] = pd.to_datetime(h["time"])
    return h.rename(columns={"time": "DATE_TIME", "temperature_2m": "sicaklik", "precipitation": "yagis",
                             "rain": "yagmur", "snowfall": "kar", "wind_speed_10m": "ruzgar",
                             "relative_humidity_2m": "nem"})

hava = open_meteo_oku("data/hava_durumu.csv")
print("Hava durumu boyutu:", hava.shape)
print(hava.describe().round(2).T.to_string())

# %% [markdown]
# ## 2. Veri setinin tanıtılması

# %%
print(trafik.describe().round(1).T[["mean", "std", "min", "25%", "50%", "75%", "max"]].to_string())
print("\nFarklı bölge (geohash) sayısı :", trafik.GEOHASH.nunique())
print("Farklı saat sayısı            :", trafik.DATE_TIME.nunique())
print("Tarih aralığı                 :", trafik.DATE_TIME.min(), "→", trafik.DATE_TIME.max())

# %% [markdown]
# ## 3. Veri ön işleme
# ### 3.1 Eksik değerler ve eksik saatler

# %%
print("Hücre bazında eksik değer:\n", trafik.isna().sum().to_string())
tum_saatler = pd.date_range("2024-12-01", "2025-01-31 23:00", freq="h")
eksik = tum_saatler.difference(trafik.DATE_TIME.unique())
print(f"\nBeklenen saat: {len(tum_saatler)}, veride olan: {trafik.DATE_TIME.nunique()}, eksik: {len(eksik)}")
eksik_gun = pd.Series(1, index=eksik).groupby(eksik.date).size()
print("Eksik saatlerin günlere dağılımı:\n", eksik_gun.to_string())
print("\nHava verisinde eksik değer:", int(hava.isna().sum().sum()))

# %%
kapsama = trafik.groupby(trafik.DATE_TIME.dt.date).GEOHASH.size()
fig, ax = plt.subplots(figsize=(10, 3))
gunler = pd.date_range("2024-12-01", "2025-01-31").date
ax.bar(gunler, kapsama.reindex(gunler, fill_value=0), color=RENK[0], width=.8)
ax.set_title("Günlük kayıt sayısı (boşluklar veri kaynağındaki kesintiler)")
ax.set_ylabel("Kayıt sayısı"); fig.autofmt_xdate()
kaydet("01_gunluk_kapsama")

# %% [markdown]
# Eksik saatler (17–30 Aralık arasında yoğunlaşan 211 saat) kaynak sistemdeki kesintilerden kaynaklanmaktadır.
# Hedef değişken (hız) bu saatlerde hiç ölçülmediği için **doldurma (imputation) yapılmamış**, bu saatler analiz dışı bırakılmıştır.
# Yapay değer üretmek modele gerçekte olmayan bilgi katacağı için tercih edilmemiştir.
#
# ### 3.2 Tekrarlı kayıtlar, tutarlılık ve aykırı değerler

# %%
print("Tekrarlı (saat, geohash) kaydı:", trafik.duplicated(["DATE_TIME", "GEOHASH"]).sum())
print("min > ort hız:", (trafik.MINIMUM_SPEED > trafik.AVERAGE_SPEED).sum(),
      "| ort > max hız:", (trafik.AVERAGE_SPEED > trafik.MAXIMUM_SPEED).sum())

fig, axs = plt.subplots(1, 3, figsize=(12, 3.2))
for ax, c, r in zip(axs, ["AVERAGE_SPEED", "MAXIMUM_SPEED", "NUMBER_OF_VEHICLES"], RENK):
    ax.boxplot(trafik[c], vert=False, widths=.6, flierprops=dict(markersize=1, alpha=.2),
               boxprops=dict(color=r), medianprops=dict(color="black"))
    ax.set_title(c); ax.set_yticks([])
kaydet("02_kutu_grafikleri")

q1, q3 = trafik.AVERAGE_SPEED.quantile([.25, .75])
print(f"\nOrtalama hız IQR sınırları: [{q1 - 1.5*(q3-q1):.0f}, {q3 + 1.5*(q3-q1):.0f}] km/sa")
for esik in [150, 200]:
    print(f"Ortalama hızı > {esik} km/sa olan kayıt:", (trafik.AVERAGE_SPEED > esik).sum())
print("Azami hızı > 200 km/sa olan kayıt:", (trafik.MAXIMUM_SPEED > 200).sum())
print("Araç sayısı < 5 olan kayıt:", (trafik.NUMBER_OF_VEHICLES < 5).sum(),
      f"({(trafik.NUMBER_OF_VEHICLES < 5).mean():.1%})")

# %% [markdown]
# Temizleme kuralları ve gerekçeleri:
# * **Ortalama hız > 140 km/sa:** Türkiye'de otoyollardaki en yüksek yasal sınır 140 km/sa'dir; saatlik *ortalamanın* bunu aşması ölçüm hatasına işaret eder.
# * **Azami hız > 200 km/sa:** Fiziksel olarak olası olmayan, GPS sıçraması kaynaklı değerler.
# * **Araç sayısı < 5:** Birkaç araçtan hesaplanan ortalama hız güvenilir değildir (tek bir aracın hızı tüm hücreyi temsil eder).
# * **Kapsamı düşük bölgeler:** Saatlerin %90'ından azında görülen hücreler (çoğunlukla şehir dışı/az kullanılan yollar) çıkarılmıştır.

# %%
n0 = len(trafik)
temiz = trafik[(trafik.AVERAGE_SPEED <= 140) & (trafik.MAXIMUM_SPEED <= 200) & (trafik.NUMBER_OF_VEHICLES >= 5)]
kapsam = temiz.groupby("GEOHASH").size() / trafik.DATE_TIME.nunique()
iyi_bolgeler = kapsam[kapsam >= .90].index
temiz = temiz[temiz.GEOHASH.isin(iyi_bolgeler)].copy()
ozet = pd.DataFrame({"Adım": ["Ham veri", "Hız/araç kuralları sonrası", "Kapsam filtresi sonrası"],
                     "Kayıt": [n0, int(((trafik.AVERAGE_SPEED <= 140) & (trafik.MAXIMUM_SPEED <= 200) &
                                        (trafik.NUMBER_OF_VEHICLES >= 5)).sum()), len(temiz)],
                     "Bölge": [trafik.GEOHASH.nunique(), np.nan, temiz.GEOHASH.nunique()]})
print(ozet.to_string(index=False))
print(f"\nToplam çıkarılan kayıt oranı: {1 - len(temiz)/n0:.1%}")

# %% [markdown]
# ### 3.3 Hava verisiyle birleştirme ve yeni değişkenler
# * Takvim: saat, haftanın günü, hafta sonu, resmî tatil (1 Ocak), **okul yarıyıl tatili** (18–31 Ocak 2025, hafta sonu dâhil)
# * Hava: sıcaklık, yağış, kar, rüzgâr, nem ve *yağışlı saat* (yağış ≥ 0,5 mm) bayrağı
# * Döngüsel saat kodlaması: sin/cos (23.00 ile 00.00'ın yakın olduğunu modele anlatmak için)

# %%
veri = temiz.merge(hava, on="DATE_TIME", how="left")
print("Birleştirme sonrası hava değeri eksik kayıt:", veri["sicaklik"].isna().sum())

dt = veri.DATE_TIME
veri["saat"] = dt.dt.hour
veri["gun"] = dt.dt.dayofweek                      # 0 = Pazartesi
veri["hafta_sonu"] = (veri.gun >= 5).astype(int)
veri["resmi_tatil"] = (dt.dt.date == pd.Timestamp("2025-01-01").date()).astype(int)
veri["okul_tatili"] = dt.between("2025-01-18", "2025-01-31 23:59").astype(int)
veri["saat_sin"] = np.sin(2 * np.pi * veri.saat / 24)
veri["saat_cos"] = np.cos(2 * np.pi * veri.saat / 24)
veri["yagisli"] = (veri.yagis >= .5).astype(int)
veri["tarih"] = dt.dt.date
print(veri.shape)

# %% [markdown]
# ## 4. Keşifsel veri analizi

# %%
fig, axs = plt.subplots(1, 2, figsize=(12, 3.6))
axs[0].hist(veri.AVERAGE_SPEED, bins=70, color=RENK[0])
axs[0].set_title("Ortalama hız dağılımı"); axs[0].set_xlabel("km/sa"); axs[0].set_ylabel("Kayıt")
profil = veri.groupby(["hafta_sonu", "saat"]).AVERAGE_SPEED.mean().unstack(0)
axs[1].plot(profil.index, profil[0], color=RENK[0], lw=2, label="Hafta içi")
axs[1].plot(profil.index, profil[1], color=RENK[1], lw=2, label="Hafta sonu")
axs[1].set_title("Saatlik ortalama hız profili"); axs[1].set_xlabel("Saat"); axs[1].set_ylabel("km/sa")
axs[1].set_xticks(range(0, 24, 3)); axs[1].legend()
kaydet("03_dagilim_profil")
print(profil.round(1).T.to_string())

# %%
isi = veri.groupby(["gun", "saat"]).AVERAGE_SPEED.mean().unstack()
fig, ax = plt.subplots(figsize=(11, 3.3))
im = ax.imshow(isi, aspect="auto", cmap="RdYlGn")
ax.set_yticks(range(7), ["Pzt", "Sal", "Çar", "Per", "Cum", "Cmt", "Paz"])
ax.set_xticks(range(0, 24, 2)); ax.set_xlabel("Saat"); ax.grid(False)
ax.set_title("Gün × saat ortalama hız (km/sa) — kırmızı: yavaş, yeşil: hızlı")
plt.colorbar(im, ax=ax, fraction=.02)
kaydet("04_gun_saat_isi_haritasi")

# %%
bolge = veri.groupby("GEOHASH").agg(enlem=("LATITUDE", "first"), boylam=("LONGITUDE", "first"),
                                    hiz=("AVERAGE_SPEED", "mean"), arac=("NUMBER_OF_VEHICLES", "mean"))
fig, ax = plt.subplots(figsize=(10, 5))
sc = ax.scatter(bolge.boylam, bolge.enlem, c=bolge.hiz, s=9, cmap="RdYlGn", marker="s")
plt.colorbar(sc, ax=ax, label="Ortalama hız (km/sa)")
ax.set_title("Bölgelere göre ortalama hız"); ax.set_xlabel("Boylam"); ax.set_ylabel("Enlem"); ax.set_aspect(1.3)
kaydet("05_bolge_haritasi")

# %% [markdown]
# ### 4.1 Hava durumu ve şehir geneli hız
# Yağışın etkisini saatin ve günün etkisinden ayırmak için her saatin şehir geneli ortalama hızı,
# **aynı hafta günü ve saatin yağışsız saatlerdeki ortalamasından** çıkarılarak *sapma* hesaplanmıştır.
# Böylece "yağmurlu saatler zaten yoğun saatlere denk geldiği için yavaş" yanılgısı önlenir.

# %%
sehir = veri.groupby("DATE_TIME").agg(hiz=("AVERAGE_SPEED", "mean"), arac=("NUMBER_OF_VEHICLES", "sum")).reset_index()
sehir = sehir.merge(hava, on="DATE_TIME")
sehir["gun"], sehir["saat"] = sehir.DATE_TIME.dt.dayofweek, sehir.DATE_TIME.dt.hour
sehir["yagisli"] = (sehir.yagis >= .5).astype(int)
sehir["karli"] = (sehir.kar > 0).astype(int)
sehir["tatil"] = ((sehir.DATE_TIME.dt.date == pd.Timestamp("2025-01-01").date()) |
                  sehir.DATE_TIME.between("2025-01-18", "2025-01-31 23:59")).astype(int)
ref = sehir[(sehir.yagisli == 0) & (sehir.karli == 0) & (sehir.tatil == 0)].groupby(["gun", "saat"]).hiz.mean().rename("ref")
sehir = sehir.join(ref, on=["gun", "saat"])
sehir["sapma"] = sehir.hiz - sehir.ref

fig, axs = plt.subplots(2, 1, figsize=(12, 5.5), sharex=True)
seri = sehir.set_index("DATE_TIME").hiz.reindex(tum_saatler)   # eksik saatler NaN kalır, çizgi birleşmez
axs[0].plot(seri.index, seri.values, color=RENK[0], lw=.7)
axs[0].set_ylabel("Şehir ort. hız (km/sa)"); axs[0].set_title("Şehir geneli saatlik ortalama hız ve yağış")
axs[1].bar(hava.DATE_TIME, hava.yagis, width=.04, color=RENK[0], label="Yağış (mm)")
axs[1].set_ylabel("mm"); axs[1].legend(loc="upper left")
for t0, t1 in [("2024-12-17", "2024-12-31")]:
    axs[0].axvspan(pd.Timestamp(t0), pd.Timestamp(t1), color="grey", alpha=.12, lw=0)
axs[0].text(pd.Timestamp("2024-12-24"), axs[0].get_ylim()[1] * .98, "kesintili dönem", ha="center", va="top", fontsize=8, color="grey")
kaydet("06_zaman_serisi")

grup = sehir[sehir.tatil == 0].copy()
grup["durum"] = np.select([grup.karli == 1, grup.yagisli == 1], ["Karlı", "Yağışlı"], "Kuru")
tablo = grup.groupby("durum").agg(saat_sayisi=("sapma", "size"), ort_sapma_kms=("sapma", "mean"),
                                  medyan_sapma=("sapma", "median")).round(2)
print(tablo.to_string())

from scipy.stats import mannwhitneyu
kuru_s, yagis_s = grup.loc[grup.durum == "Kuru", "sapma"], grup.loc[grup.durum == "Yağışlı", "sapma"]
u, p_deger = mannwhitneyu(yagis_s, kuru_s, alternative="less")
etki = 1 - 2 * u / (len(yagis_s) * len(kuru_s))     # rank-biserial korelasyon (etki büyüklüğü)
print(f"\nMann-Whitney U (H1: yağışlı saatlerde sapma daha düşük): U = {u:.0f}, p = {p_deger:.2e}, "
      f"rank-biserial r = {etki:.2f}")

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.6))
sira = [d for d in ["Kuru", "Yağışlı", "Karlı"] if d in grup.durum.unique()]
ax.boxplot([grup.loc[grup.durum == d, "sapma"] for d in sira], tick_labels=sira, widths=.5,
           medianprops=dict(color="black"), flierprops=dict(markersize=2))
ax.axhline(0, color="grey", lw=.8, ls="--")
ax.set_ylabel("Beklenen hızdan sapma (km/sa)")
ax.set_title("Hava durumuna göre şehir geneli hız sapması")
kaydet("07_hava_sapma")

# %%
kor = veri[["AVERAGE_SPEED", "NUMBER_OF_VEHICLES", "saat_sin", "saat_cos", "hafta_sonu", "okul_tatili",
            "sicaklik", "yagis", "kar", "ruzgar", "nem"]].sample(200_000, random_state=RASTGELE_TOHUM).corr()
fig, ax = plt.subplots(figsize=(7, 5.6))
im = ax.imshow(kor, cmap="RdBu_r", vmin=-1, vmax=1); ax.grid(False)
ax.set_xticks(range(len(kor)), kor.columns, rotation=60, ha="right"); ax.set_yticks(range(len(kor)), kor.columns)
for i in range(len(kor)):
    for j in range(len(kor)):
        ax.text(j, i, f"{kor.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
ax.set_title("Korelasyon matrisi (200 bin kayıtlık örneklem)")
kaydet("08_korelasyon")

# %% [markdown]
# ## 5. Modelleme verisinin hazırlanması
# * **Hedef:** bölge-saat ortalama hızı (`AVERAGE_SPEED`).
# * **Araç sayısı girdi olarak kullanılmamıştır.** Aynı saatte ölçülen araç sayısı hızla eşzamanlıdır ve önceden bilinemez.
#   Amaç, *konum + zaman + hava tahmini* ile beklenen hızı öngörmektir.
# * Hesaplama süresini makul tutmak için temiz bölgelerden **rastgele 400 bölge** seçilmiştir.
# * **Eğitim/test ayrımı gün bazında yapılmıştır:** günlerin %20'si test için ayrılmıştır. Aynı günün saatleri birbirine çok
#   benzediğinden satır bazında rastgele ayırmak test başarısını yapay olarak şişirirdi (veri sızıntısı).
#   Hiperparametre seçimi de aynı mantıkla **GroupKFold (gruplar = günler)** çapraz doğrulamasıyla yapılmıştır.
# * İki senaryo karşılaştırılmıştır:
#   * **Senaryo A:** konum (enlem, boylam, bölgenin eğitim günlerindeki genel ortalama hızı) + takvim + hava.
#     Modelin saat-konum etkileşimini **kendisinin öğrenmesi** gerekir; algoritmaların gücü burada ayrışır.
#   * **Senaryo B:** A'ya ek olarak bölgenin eğitim günlerindeki *aynı saat ve gün tipi* ortalaması (tarihsel profil).
#     Bu senaryoda modeller, tarihsel ortalamadan **sapmayı** (hava, tatil vb.) öğrenir.
# * Bölge ortalamaları yalnızca eğitim günlerinden hesaplanır; test bilgisi modele sızmaz.

# %%
rng = np.random.default_rng(RASTGELE_TOHUM)
secili = rng.choice(sorted(veri.GEOHASH.unique()), size=400, replace=False)
m = veri[veri.GEOHASH.isin(secili)].copy()

gun_listesi = np.array(sorted(m.tarih.unique()))
test_gunleri = set(rng.choice(gun_listesi, size=int(round(len(gun_listesi) * .2)), replace=False))
m["test"] = m.tarih.isin(test_gunleri)
egitim, test = m[~m.test].copy(), m[m.test].copy()
print("Test günleri:", sorted(str(g) for g in test_gunleri))
print(f"Eğitim: {len(egitim):,} kayıt / {egitim.tarih.nunique()} gün — Test: {len(test):,} kayıt / {test.tarih.nunique()} gün")

gh_ort = egitim.groupby("GEOHASH").AVERAGE_SPEED.mean().rename("bolge_ort")
gh_saat = egitim.groupby(["GEOHASH", "hafta_sonu", "saat"]).AVERAGE_SPEED.mean().rename("bolge_saat_ort")
for d in (egitim, test):
    d["bolge_ort"] = d.GEOHASH.map(gh_ort)
    d["bolge_saat_ort"] = d.set_index(["GEOHASH", "hafta_sonu", "saat"]).index.map(gh_saat)
    d["bolge_saat_ort"] = d["bolge_saat_ort"].fillna(d["bolge_ort"])

TAKVIM = ["saat_sin", "saat_cos", "gun", "hafta_sonu", "resmi_tatil", "okul_tatili"]
HAVA = ["sicaklik", "yagis", "ruzgar", "nem", "yagisli"]
# Not: incelenen dönemde kar yağışı hiç ölçülmediği (kar = 0) için kar değişkeni modele alınmamıştır.
print("Toplam kar yağışı (cm):", hava.kar.sum())
SENARYO = {"A": ["LATITUDE", "LONGITUDE", "bolge_ort"] + TAKVIM + HAVA}
SENARYO["B"] = SENARYO["A"] + ["bolge_saat_ort"]
y_eg, g_eg, y_te = egitim.AVERAGE_SPEED, egitim.tarih, test.AVERAGE_SPEED
for s, ozl in SENARYO.items():
    print(f"Senaryo {s} girdileri ({len(ozl)}):", ozl)

# %% [markdown]
# ## 6. Algoritmaların uygulanması
# Karşılaştırma için önce basit bir **referans (baseline)** tanımlanmıştır: her bölgenin eğitim günlerindeki aynı saat
# (ve hafta içi/sonu) ortalaması. Bir modelin işe yarar sayılması için bu referansa yaklaşması veya onu geçmesi gerekir.

# %%
def olc(y, p):
    return {"MAE": mean_absolute_error(y, p), "RMSE": mean_squared_error(y, p) ** .5, "R2": r2_score(y, p)}

sonuclar, tahminler, modeller = {}, {}, {}
tahminler["Referans"] = test.bolge_saat_ort.values
sonuclar[("-", "Referans (tarihsel ort.)")] = {**olc(y_te, test.bolge_saat_ort), "Eğitim süresi (sn)": 0.0}
print(pd.Series(sonuclar[("-", "Referans (tarihsel ort.)")]).round(3).to_string())

def egit(ad, model, s):
    ozl = SENARYO[s]
    t = time.time(); model.fit(egitim[ozl], y_eg); sure = time.time() - t
    p = model.predict(test[ozl])
    tahminler[(s, ad)], modeller[(s, ad)] = p, model
    sonuclar[(s, ad)] = {**olc(y_te, p), "Eğitim süresi (sn)": sure}
    print(f"Senaryo {s} — {ad}: " + ", ".join(f"{k}={v:.3f}" for k, v in sonuclar[(s, ad)].items()))

# %% [markdown]
# ### 6.1 Çoklu Lineer Regresyon
# **Neden:** En yorumlanabilir yöntemdir; katsayılar her değişkenin hıza doğrusal etkisini doğrudan gösterir. Diğer modeller için alt sınır oluşturur.
# Haftanın günü kategorik olduğu için *one-hot* kodlanmış, sayısal değişkenler standartlaştırılmıştır (z-skoru).
# Ayarlanacak bir hiperparametresi yoktur.

# %%
def lr_kur(s):
    on = ColumnTransformer([("kat", OneHotEncoder(drop="first"), ["gun"]),
                            ("say", StandardScaler(), [c for c in SENARYO[s] if c != "gun"])])
    return Pipeline([("on", on), ("model", LinearRegression())])

for s in SENARYO:
    egit("Lineer Regresyon", lr_kur(s), s)
lr_a = modeller[("A", "Lineer Regresyon")]
katsayi = pd.Series(lr_a.named_steps["model"].coef_, index=lr_a.named_steps["on"].get_feature_names_out())
print("\nSenaryo A standartlaştırılmış katsayılar (1 std artışın km/sa etkisi):")
print(katsayi.sort_values().round(3).to_string())

# %% [markdown]
# ### 6.2 Random Forest Regresyonu
# **Neden:** Doğrusal olmayan ilişkileri ve etkileşimleri (ör. *konum × saat*, *yağmur × akşam*) yakalar, aykırı değerlere dayanıklıdır,
# ölçeklendirme gerektirmez. Hiperparametreler Senaryo A için 120 bin kayıtlık alt örneklemde, günlere göre gruplanmış 3 katlı
# çapraz doğrulamayla seçilmiş ve iki senaryoda da kullanılmıştır.

# %%
alt = egitim.sample(120_000, random_state=RASTGELE_TOHUM)
cv = GroupKFold(n_splits=3)
def cv_tablo(ara):
    return (pd.DataFrame(ara.cv_results_)[["params", "mean_test_score", "std_test_score"]]
            .assign(mean_test_score=lambda d: -d.mean_test_score).rename(columns={"mean_test_score": "CV RMSE", "std_test_score": "std"}))

rf_ara = GridSearchCV(RandomForestRegressor(n_estimators=60, random_state=RASTGELE_TOHUM, n_jobs=-1),
                      {"max_depth": [12, 24], "min_samples_leaf": [5, 20]},
                      cv=cv, scoring="neg_root_mean_squared_error", n_jobs=1)
rf_ara.fit(alt[SENARYO["A"]], alt.AVERAGE_SPEED, groups=alt.tarih)
print("En iyi parametreler:", rf_ara.best_params_)
print(cv_tablo(rf_ara).round(3).to_string(index=False))
for s in SENARYO:
    egit("Random Forest", RandomForestRegressor(n_estimators=150, max_samples=.5, random_state=RASTGELE_TOHUM,
                                                n_jobs=-1, **rf_ara.best_params_), s)

# %% [markdown]
# ### 6.3 Gradient Boosting (Histogram tabanlı)
# **Neden:** Ağaçları ardışık olarak, bir öncekinin hatasını düzeltecek şekilde kurar; tablo verilerinde genellikle en yüksek doğruluğu verir.
# Histogram tabanlı sürüm (LightGBM benzeri) yüz binlerce kayıtta hızlı çalışır.

# %%
gb_ara = GridSearchCV(HistGradientBoostingRegressor(max_iter=300, early_stopping=False, random_state=RASTGELE_TOHUM),
                      {"learning_rate": [.05, .1], "max_leaf_nodes": [63, 255]},
                      cv=cv, scoring="neg_root_mean_squared_error", n_jobs=1)
gb_ara.fit(alt[SENARYO["A"]], alt.AVERAGE_SPEED, groups=alt.tarih)
print("En iyi parametreler:", gb_ara.best_params_)
print(cv_tablo(gb_ara).round(3).to_string(index=False))
def gb_kur():
    return HistGradientBoostingRegressor(max_iter=500, early_stopping=False, random_state=RASTGELE_TOHUM, **gb_ara.best_params_)
for s in SENARYO:
    egit("Gradient Boosting", gb_kur(), s)

# %% [markdown]
# ## 7. Sonuçların karşılaştırılması

# %%
karsilastirma = pd.DataFrame(sonuclar).T
karsilastirma.index.names = ["Senaryo", "Model"]
ref_mae = karsilastirma.loc[("-", "Referans (tarihsel ort.)"), "MAE"]
karsilastirma["Referansa göre MAE değişimi (%)"] = (karsilastirma.MAE / ref_mae - 1) * 100
print(karsilastirma.round(3).to_string())
karsilastirma.round(4).to_csv("sonuclar/model_karsilastirma.csv")

MODEL_ADLARI = ["Lineer Regresyon", "Random Forest", "Gradient Boosting"]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
x = np.arange(3)
for ax, metr in zip(axs, ["MAE", "RMSE"]):
    for i, (s, r) in enumerate(zip(["A", "B"], [RENK[0], RENK[1]])):
        v = [karsilastirma.loc[(s, ad), metr] for ad in MODEL_ADLARI]
        bars = ax.bar(x + (i - .5) * .38, v, width=.38, color=r, label=f"Senaryo {s}")
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.axhline(karsilastirma.loc[("-", "Referans (tarihsel ort.)"), metr], color="black", ls="--", lw=1, label="Referans")
    ax.set_xticks(x, ["Lineer\nRegresyon", "Random\nForest", "Gradient\nBoosting"])
    ax.set_title(metr + " (km/sa, düşük iyi)"); ax.set_ylim(0, karsilastirma[metr].max() * 1.15)
axs[0].legend(fontsize=8)
kaydet("09_model_karsilastirma")

# %%
fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
ornek = np.random.default_rng(1).choice(len(y_te), 15_000, replace=False)
for ax, ad, r in zip(axs, MODEL_ADLARI, RENK[:3]):
    ax.scatter(y_te.values[ornek], tahminler[("A", ad)][ornek], s=2, alpha=.15, color=r)
    ax.plot([0, 140], [0, 140], color="black", lw=.8)
    ax.set_title(f"{ad} (Senaryo A)\nR² = {sonuclar[('A', ad)]['R2']:.3f}"); ax.set_xlabel("Gerçek hız (km/sa)")
axs[0].set_ylabel("Tahmin (km/sa)")
kaydet("10_gercek_tahmin")

# %%
test_k = test.assign(**{f"h_{k}": np.abs(y_te.values - tahminler[k2]) for k, k2 in
                        [("ref", "Referans"), ("lr", ("A", "Lineer Regresyon")), ("rf", ("A", "Random Forest")),
                         ("gb", ("A", "Gradient Boosting")), ("gbB", ("B", "Gradient Boosting"))]})
hata_sut = ["h_ref", "h_lr", "h_rf", "h_gb", "h_gbB"]
hata_ad = ["Referans", "LR (A)", "RF (A)", "GB (A)", "GB (B)"]
saatlik_hata = test_k.groupby("saat")[hata_sut].mean()
fig, ax = plt.subplots(figsize=(9.5, 3.5))
for c, ad, r in zip(hata_sut, hata_ad, [RENK[5], RENK[0], RENK[2], RENK[1], RENK[3]]):
    ax.plot(saatlik_hata.index, saatlik_hata[c], marker="o", ms=3, label=ad, color=r, ls="--" if c == "h_ref" else "-")
ax.set_xlabel("Saat"); ax.set_ylabel("MAE (km/sa)"); ax.set_xticks(range(0, 24, 2)); ax.legend(fontsize=8, ncol=5)
ax.set_title("Saatlere göre ortalama mutlak hata (test günleri)")
kaydet("11_saatlik_hata")

durum_hata = test_k.assign(durum=np.select([test_k.kar > 0, test_k.yagisli == 1], ["Karlı", "Yağışlı"], "Kuru")
                           ).groupby("durum")[hata_sut].mean().round(2)
durum_hata.columns = hata_ad
durum_hata["saat sayısı"] = test_k.assign(durum=np.select([test_k.kar > 0, test_k.yagisli == 1], ["Karlı", "Yağışlı"], "Kuru")
                                          ).groupby("durum").DATE_TIME.nunique()
print("Hava durumuna göre MAE (km/sa):\n", durum_hata.to_string())
durum_hata.to_csv("sonuclar/hava_durumuna_gore_hata.csv")

# %% [markdown]
# ### 7.1 Farklar istatistiksel olarak anlamlı mı? (gün bazlı bootstrap)
# Test kümesi 11 günden oluştuğu için hatalar gün içinde birbirine bağımlıdır. Bu nedenle güven aralıkları, **günler yerine
# konularak yeniden örnekleme** (blok bootstrap, 5.000 tekrar) ile hesaplanmıştır. Bir farkın %95 güven aralığı sıfırı içeriyorsa,
# iki model arasındaki fark istatistiksel olarak anlamlı kabul edilmez.

# %%
hk = pd.DataFrame({"tarih": test.tarih.values,
                   "Referans": np.abs(y_te.values - tahminler["Referans"]),
                   **{f"{ad} ({s})": np.abs(y_te.values - tahminler[(s, ad)]) for s in SENARYO for ad in MODEL_ADLARI}})
gun_top = hk.groupby("tarih").sum(); gun_n = hk.groupby("tarih").size()
rngb = np.random.default_rng(RASTGELE_TOHUM)
idx = rngb.integers(0, len(gun_n), size=(5000, len(gun_n)))
def boot_mae(sutun):
    return gun_top[sutun].values[idx].sum(1) / gun_n.values[idx].sum(1)
ci = pd.DataFrame({c: np.percentile(boot_mae(c), [2.5, 97.5]) for c in gun_top.columns}, index=["%2,5", "%97,5"]).T
ci.insert(0, "MAE", hk.drop(columns="tarih").mean())
print("MAE ve %95 güven aralıkları (km/sa):\n", ci.round(3).to_string())
karsilastirmalar = [("Gradient Boosting (B)", "Random Forest (B)"), ("Gradient Boosting (B)", "Referans"),
                    ("Random Forest (A)", "Lineer Regresyon (A)"), ("Gradient Boosting (A)", "Random Forest (A)")]
fark = []
for a, b in karsilastirmalar:
    d = boot_mae(a) - boot_mae(b)
    lo, hi = np.percentile(d, [2.5, 97.5])
    fark.append({"Karşılaştırma": f"{a} − {b}", "MAE farkı": hk[a].mean() - hk[b].mean(), "%2,5": lo, "%97,5": hi,
                 "Anlamlı mı?": "Evet" if (lo > 0 or hi < 0) else "Hayır"})
fark = pd.DataFrame(fark)
print("\nModel farkları (negatif = ilk model daha iyi):\n", fark.round(3).to_string(index=False))
ci.round(4).to_csv("sonuclar/mae_guven_araliklari.csv"); fark.round(4).to_csv("sonuclar/model_farklari_bootstrap.csv", index=False)

# %% [markdown]
# ### 7.2 Değişken önemleri ve hava durumunun katkısı
# Permütasyon önemi: bir değişkenin değerleri karıştırıldığında test hatasının ne kadar arttığı. Modelden bağımsız, güvenilir bir ölçüdür.

# %%
pi_ornek = test.sample(40_000, random_state=RASTGELE_TOHUM)
onem = {}
for ad in ["Random Forest", "Gradient Boosting"]:
    r = permutation_importance(modeller[("A", ad)], pi_ornek[SENARYO["A"]], pi_ornek.AVERAGE_SPEED, n_repeats=3,
                               random_state=RASTGELE_TOHUM, scoring="neg_mean_absolute_error", n_jobs=1)
    onem[ad] = pd.Series(r.importances_mean, index=SENARYO["A"])
onem = pd.DataFrame(onem).sort_values("Gradient Boosting")
print("Senaryo A permütasyon önemi (MAE artışı, km/sa):\n", onem.round(3).to_string())
onem.round(4).to_csv("sonuclar/permutasyon_onemi.csv")

# bolge_ort diğerlerinden ~10 kat büyük olduğu için grafikte ayrı not olarak gösterilir
cizim = onem.drop(index="bolge_ort")
fig, ax = plt.subplots(figsize=(8, 4.6))
yy = np.arange(len(cizim))
ax.barh(yy - .2, cizim["Random Forest"], height=.4, color=RENK[2], label="Random Forest")
ax.barh(yy + .2, cizim["Gradient Boosting"], height=.4, color=RENK[1], label="Gradient Boosting")
ax.set_yticks(yy, cizim.index); ax.set_xlabel("MAE artışı (km/sa)"); ax.legend(loc="lower right")
ax.set_title(f"Permütasyon önemi (Senaryo A)\nbolge_ort ölçek dışı: RF {onem.loc['bolge_ort', 'Random Forest']:.1f}, "
             f"GB {onem.loc['bolge_ort', 'Gradient Boosting']:.1f} km/sa")
kaydet("12_degisken_onemi")

# %%
# Ablasyon: hava değişkenleri çıkarılarak aynı Gradient Boosting modeli yeniden eğitilir
yagisli_maske = ((test.yagisli == 1) | (test.kar > 0)).values
abl = []
for s in SENARYO:
    ozl = [c for c in SENARYO[s] if c not in HAVA]
    mdl = gb_kur().fit(egitim[ozl], y_eg)
    p = mdl.predict(test[ozl]); p_h = tahminler[(s, "Gradient Boosting")]
    abl.append({"Senaryo": s, "MAE hava dahil": mean_absolute_error(y_te, p_h), "MAE hava hariç": mean_absolute_error(y_te, p),
                "Yağışlı saat MAE hava dahil": mean_absolute_error(y_te[yagisli_maske], p_h[yagisli_maske]),
                "Yağışlı saat MAE hava hariç": mean_absolute_error(y_te[yagisli_maske], p[yagisli_maske])})
    if s == "B":
        p_havasiz_B = p
ablasyon = pd.DataFrame(abl).set_index("Senaryo")
# Hava katkısının anlamlılığı (Senaryo B, gün bazlı bootstrap)
e_h = np.abs(y_te.values - tahminler[("B", "Gradient Boosting")]); e_y = np.abs(y_te.values - p_havasiz_B)
dd = pd.DataFrame({"t": test.tarih.values, "d": e_h - e_y}).groupby("t").d.agg(["sum", "size"])
bd = dd["sum"].values[idx].sum(1) / dd["size"].values[idx].sum(1)
print("Hava değişkenlerinin MAE'ye etkisi (B): %.3f km/sa, %%95 GA [%.3f, %.3f]" % (e_h.mean() - e_y.mean(), *np.percentile(bd, [2.5, 97.5])))
print("Yağışlı/karlı test saati sayısı:", test.loc[yagisli_maske, "DATE_TIME"].nunique())
print(ablasyon.round(3).T.to_string())
ablasyon.round(4).to_csv("sonuclar/hava_ablasyon.csv")

# %%
# Senaryo analizi: diğer her şey sabitken yağış miktarı değişirse model ne tahmin ediyor?
senaryo_df = test[(test.hafta_sonu == 0) & (test.saat.isin([8, 18]))]
senaryo_df = senaryo_df.sample(min(20_000, len(senaryo_df)), random_state=RASTGELE_TOHUM).copy()
miktarlar = [0, .5, 1, 1.5, 2, 3]
print("Gözlenen yağışlı saat sayıları: ≥0,5 mm:", (hava.yagis >= .5).sum(), "| ≥2 mm:", (hava.yagis >= 2).sum(),
      "| >3 mm:", (hava.yagis > 3).sum(), "→ senaryo 0–3 mm ile sınırlandırıldı (daha yüksek değerlerde veri çok az)")
cikti = {}
for s in SENARYO:
    v = []
    for mm in miktarlar:
        d = senaryo_df.copy(); d["yagis"] = mm; d["yagisli"] = int(mm >= .5); d["kar"] = 0
        v.append(modeller[(s, "Gradient Boosting")].predict(d[SENARYO[s]]).mean())
    cikti[f"GB Senaryo {s}"] = v
cikti = pd.DataFrame(cikti, index=pd.Index(miktarlar, name="yağış (mm)"))
fig, ax = plt.subplots(figsize=(6, 3.3))
for c, r in zip(cikti, [RENK[0], RENK[1]]):
    ax.plot(cikti.index, cikti[c], marker="o", color=r, label=c)
ax.set_xlabel("Saatlik yağış (mm)"); ax.set_ylabel("Ortalama tahmin (km/sa)"); ax.legend(fontsize=8)
ax.set_title("Yağış senaryosu: hafta içi 08.00 ve 18.00")
kaydet("13_yagis_senaryosu")
print(cikti.round(2).to_string())

# %% [markdown]
# ## 8. Kümeleme: bölgelerin günlük hız davranışı
# Her bölge için hafta içi 24 saatlik ortalama hız profili çıkarılmış ve bölgenin **serbest akış hızına**
# (kendi 95. yüzdelik hızı) bölünerek *göreli hız profiline* dönüştürülmüştür. Böylece otoyol ve ara sokak,
# mutlak hızına göre değil, **gün içinde ne zaman ve ne kadar yavaşladığına** göre gruplanır.
# * **K-Means:** hızlı ve yorumlanabilir merkezler üretir; k, dirsek yöntemi ve siluet skoruyla seçilmiştir.
# * **Hiyerarşik kümeleme (Ward):** küme sayısını önceden varsaymayan, K-Means sonucunu doğrulamak için kullanılan ikinci yöntem.

# %%
hi = veri[veri.hafta_sonu == 0]
prof = hi.groupby(["GEOHASH", "saat"]).AVERAGE_SPEED.mean().unstack()
serbest = veri.groupby("GEOHASH").AVERAGE_SPEED.quantile(.95)
prof_g = prof.div(serbest, axis=0).dropna()
print("Kümelenen bölge sayısı:", len(prof_g))

k_ler = range(2, 9)
inertia, siluet = [], []
for k in k_ler:
    km = KMeans(n_clusters=k, n_init=10, random_state=RASTGELE_TOHUM).fit(prof_g)
    inertia.append(km.inertia_); siluet.append(silhouette_score(prof_g, km.labels_))
fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
axs[0].plot(list(k_ler), inertia, marker="o", color=RENK[0]); axs[0].set_title("Dirsek yöntemi"); axs[0].set_xlabel("k"); axs[0].set_ylabel("Küme içi kareler toplamı")
axs[1].plot(list(k_ler), siluet, marker="o", color=RENK[1]); axs[1].set_title("Siluet skoru"); axs[1].set_xlabel("k")
kaydet("14_k_secimi")
print(pd.DataFrame({"k": list(k_ler), "inertia": np.round(inertia, 1), "siluet": np.round(siluet, 3)}).to_string(index=False))

# %% [markdown]
# **k seçimi:** Siluet skoru k = 2'de en yüksektir; ancak k = 2 yalnızca "otoyol / şehir içi" ayrımını verir ve
# şehir içindeki farklı tıkanıklık düzeylerini ayırt etmez. Dirsek grafiğinde azalmanın k = 4'ten sonra belirgin biçimde
# yavaşlaması ve dört kümenin trafik mühendisliği açısından yorumlanabilir olması nedeniyle **k = 4** seçilmiştir.
# Bu seçimin kararlılığı, aynı k ile hiyerarşik kümelemenin sonucuyla karşılaştırılarak sınanmıştır.

# %%
K = 4
km = KMeans(n_clusters=K, n_init=20, random_state=RASTGELE_TOHUM).fit(prof_g)
hc = AgglomerativeClustering(n_clusters=K, linkage="ward").fit(prof_g)
kume_sonuc = pd.DataFrame({
    "Yöntem": ["K-Means", "Hiyerarşik (Ward)"],
    "Siluet": [silhouette_score(prof_g, km.labels_), silhouette_score(prof_g, hc.labels_)]})
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score
kume_sonuc["Davies-Bouldin (düşük iyi)"] = [davies_bouldin_score(prof_g, km.labels_), davies_bouldin_score(prof_g, hc.labels_)]
print(kume_sonuc.round(3).to_string(index=False))
print("İki yöntemin uyumu (Düzeltilmiş Rand İndeksi):", round(adjusted_rand_score(km.labels_, hc.labels_), 3))
kume_sonuc.round(4).to_csv("sonuclar/kumeleme_karsilastirma.csv", index=False)

# %%
# Kümeleri yorumlanabilir sırayla adlandır: en derin yavaşlamadan en az yavaşlamaya
etiket = pd.Series(km.labels_, index=prof_g.index)
merkez = prof_g.groupby(etiket).mean()
sira = merkez.min(axis=1).sort_values().index
yeni = {eski: i for i, eski in enumerate(sira)}
etiket = etiket.map(yeni); merkez = prof_g.groupby(etiket).mean()

kume_ozet = pd.DataFrame({
    "bolge_sayisi": etiket.value_counts().sort_index(),
    "serbest_akis_kms": serbest.reindex(etiket.index).groupby(etiket).mean(),
    "en_dusuk_goreli_hiz": merkez.min(axis=1),
    "en_yavas_saat": merkez.idxmin(axis=1),
    "sabah_8": merkez[8], "aksam_18": merkez[18],
    "ort_arac": bolge.arac.reindex(etiket.index).groupby(etiket).mean()}).round(2)
print(kume_ozet.to_string())
kume_ozet.to_csv("sonuclar/kume_ozeti.csv")

fig, axs = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1, 1.25]})
for k in range(K):
    axs[0].plot(range(24), merkez.loc[k], lw=2.2, color=RENK[k], label=f"Küme {k} (n={int(kume_ozet.bolge_sayisi[k])})")
axs[0].set_xlabel("Saat"); axs[0].set_ylabel("Göreli hız (hız / serbest akış)")
axs[0].set_xticks(range(0, 24, 3)); axs[0].legend(fontsize=8); axs[0].set_title("Küme merkezleri: hafta içi göreli hız profili")
b = bolge.join(etiket.rename("kume"), how="inner")
for k in range(K):
    s = b[b.kume == k]
    axs[1].scatter(s.boylam, s.enlem, s=8, marker="s", color=RENK[k], label=f"Küme {k}")
axs[1].set_aspect(1.3); axs[1].set_title("Kümelerin İstanbul'daki dağılımı"); axs[1].legend(fontsize=8, markerscale=2)
axs[1].set_xlabel("Boylam"); axs[1].set_ylabel("Enlem")
kaydet("15_kumeler")

# %% [markdown]
# ## 9. Sonuç tabloları
# Tüm performans tabloları `sonuclar/`, grafikler `figs/` klasörüne kaydedilmiştir.

# %%
print(karsilastirma.round(3).to_string())
print()
print(ablasyon.round(3).to_string())
print()
print(kume_ozet.to_string())
