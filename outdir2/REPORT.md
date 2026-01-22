# ECG Dataset – Feature Engineering Çalışması

## Veri Seti Özeti
- X shape: (2259, 5000, 12)  → 2259 kayıt, 5000 örnek, 12 lead
- y shape: (2259,)  → sınıflar: {0,1,2}

## Etiket Dağılımı
- Class 0: 509 (%22.5)
- Class 1: 1633 (%72.3)
- Class 2: 117 (%5.2)
> Veri seti dengesizdir (özellikle Class 2 az).

## Veri Kalitesi
- NaN: yok
- Inf: yok
- Lead bazında sıfıra yakın enerji oranı:
  - İlk 6 lead: 0
  - Son 6 lead: %2.7–%3.6 arası (düşük varyanslı örnekler)

## Çıkarılan Feature Grupları
1) **İstatistiksel özellikler (features_basic.npy)**  
   - mean, std, min, max, ptp, RMS (12 lead × 6 = 72)
   - shape: (2259, 72)

2) **Lead korelasyon özetleri (features_corr.npy)**  
   - mean / min / max corr
   - shape: (2259, 3)
   - Not: düşük varyanslı lead'lerden kaynaklı NaN değerleri `nan_to_num` ile 0'a çevrilmiştir.

3) **Segment bazlı düzensizlik (features_segvar.npy)**  
   - K=10 segment RMS std (12 lead)
   - shape: (2259, 12)

## Birleştirilmiş Feature Matrisi
- X_features.npy shape: (2259, 87)

## Çalıştırma
```bash
py run_all.py
```
