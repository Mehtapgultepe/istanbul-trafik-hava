# İstanbul'da Hava Koşulları ve Zamanın Trafik Hızına Etkisi

Veri Madenciliği dönem projesi — Mehtap Gültepe

İBB saatlik trafik verisi ile Open-Meteo hava durumu verisi birleştirilerek İstanbul'daki ~1.900 bölgenin ortalama hızı Lineer Regresyon, Random Forest ve Gradient Boosting ile tahmin edilmiş; bölgeler K-Means ve hiyerarşik kümeleme ile gruplanmıştır. En iyi model Gradient Boosting (MAE 3,17 km/s).

## İçerik
- `Veri_Madenciligi_Rapor_Mehtap_Gultepe.pdf` / `.docx` — rapor
- `istanbul_trafik_hava.ipynb` — açıklamalı kod ve çıktılar
- `istanbul_trafik_hava.py` — aynı kodun düz Python sürümü
- `sonuclar/` — performans tabloları (CSV)
- `figs/` — grafikler
- `data/hava_durumu.csv` — hava durumu verisi

## Veri
Trafik dosyaları boyut nedeniyle pakette yoktur. İBB Açık Veri Portalı'ndan indirip `data/` klasörüne şu adlarla koyun:
- Aralık 2024 → `trafik_2024_12.csv`
- Ocak 2025 → `trafik_2025_01.csv`

Kaynak: https://data.ibb.gov.tr/dataset/hourly-traffic-density-data-set

Hava durumu (Open-Meteo):
https://archive-api.open-meteo.com/v1/archive?latitude=41.01&longitude=28.97&start_date=2024-12-01&end_date=2025-01-31&hourly=temperature_2m,precipitation,rain,snowfall,wind_speed_10m,relative_humidity_2m&timezone=Europe/Istanbul&format=csv

## Çalıştırma
Python 3, pandas, numpy, matplotlib, scikit-learn. Notebook'u baştan sona çalıştırın (yaklaşık 6 dakika). Rastgele tohum 42 olduğu için sonuçlar tekrarlanabilir.
