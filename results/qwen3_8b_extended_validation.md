# Qwen3-8B-Base hassasiyet doğrulaması

Bu denetim kayıtlı çift skorlarından hesaplandı. Yeni model çıkarımı, 3.662 çiftlik L4 BF16 koşusuydu. A100 BF16 sonuçları, daha önce tamamlanan keşifsel koşudan geliyor. Üç 8B koşusu aynı model revizyonunu ve Mean/Total puanlama kurallarını kullandı. A100 arşivi 15.150 çifti, L4 koşusu bunların 3.662 çiftlik ortak alt kümesini kapsıyor.

## Qwen3-8B-Base içindeki karşılaştırma

| Çiftler | Koşu | Mean | Total | Total doğru |
|---|---|---:|---:|---:|
| 3.662 ortak çift | İlk FP16, A100 | %74,30 | %72,31 | 2.648 |
| 3.662 ortak çift | Önceki BF16, A100 | %74,25 | %72,15 | 2.642 |
| 3.662 ortak çift | Yeni BF16, L4 | %74,19 | %72,64 | 2.660 |
| 15.150 çift | İlk FP16, A100 | %64,58 | %69,52 | 10.533 |
| 15.150 çift | Önceki BF16, A100 | %64,76 | %69,52 | 10.532 |

| Karşılaştırma | Skor | Fark (yüzde puanı) | %95 aralık (yp) | Doğru → yanlış | Yanlış → doğru | Aynı tercih |
|---|---|---:|---:|---:|---:|---:|
| 3.662, L4 BF16 − FP16 | Mean | −0,11 | −0,53 ile 0,31 | 34 | 30 | %98,25 (3.598/3.662) |
| 3.662, L4 BF16 − FP16 | Total | +0,33 | −0,16 ile 0,82 | 37 | 49 | %97,65 (3.576/3.662) |
| 3.662, L4 BF16 − A100 BF16 | Mean | −0,05 | −0,48 ile 0,37 | 33 | 31 | %98,25 (3.598/3.662) |
| 3.662, L4 BF16 − A100 BF16 | Total | +0,49 | −0,03 ile 1,01 | 34 | 52 | %97,65 (3.576/3.662) |
| 15.150, A100 BF16 − FP16 | Mean | +0,18 | −0,01 ile 0,36 | 87 | 114 | %98,67 (14.949/15.150) |
| 15.150, A100 BF16 − FP16 | Total | −0,01 | −0,20 ile 0,19 | 108 | 107 | %98,58 (14.935/15.150) |

Yeni L4 koşusunda Total tercihi değişen 86 çiftin ilk FP16 puan farkının medyan mutlak büyüklüğü 0,26 log-olasılık birimiydi. Tercihi aynı kalan 3.576 çiftte medyan 3,65 idi. Bu karşılaştırma, değişimlerin karar sınırına daha yakın çiftlerde toplandığını betimliyor. Aralıklar eşleştirilmiş doğruluk farkı için makaledeki şablon kümeleri, CR2 ve Satterthwaite yöntemiyle hesaplanan nominal %95 aralıklardır.

## Model karşılaştırması

| Ortak örneklem | Skor | EuroLLM-9B FP16 | Qwen3-8B-Base BF16 | EuroLLM − Qwen (yp) |
|---|---|---:|---:|---:|
| 15.150 çift, A100 BF16 | Mean | %86,55 | %64,76 | 21,80 |
| 15.150 çift, A100 BF16 | Total | %93,72 | %69,52 | 24,20 |
| 3.662 çift, L4 BF16 | Mean | %94,05 | %74,19 | 19,85 |
| 3.662 çift, L4 BF16 | Total | %96,53 | %72,64 | 23,89 |
| 5.375 çift, A100 BF16, her iki tokenizer’da eşit alternatif uzunlukları | Mean | %91,59 | %65,23 | 26,36 |
| 5.375 çift, A100 BF16, her iki tokenizer’da eşit alternatif uzunlukları | Total | %91,59 | %65,23 | 26,36 |

| Dört kategorili alt küme | Çift | Qwen3-1.7B-Base FP16 Total | Qwen3-8B-Base L4 BF16 Total | Küçük − büyük (yp) |
|---|---:|---:|---:|---:|
| Tüm ortak çiftler | 3.662 | %86,40 | %72,64 | 13,76 |
| Her iki Qwen tokenizer’ında eşit alternatif uzunlukları | 2.396 | %86,73 | %77,50 | 9,22 |

## 16 kategoride Total doğruluğu

| Kategori | Çift | Qwen 8B FP16 (A100) | Qwen 8B BF16 (A100) | EuroLLM-9B FP16 (A100) |
|---|---:|---:|---:|---:|
| subject agreement | 934 | %60,60 | %60,92 | %93,58 |
| argument structure transitive | 835 | %50,54 | %50,06 | %97,49 |
| nominalization | 945 | %77,35 | %76,83 | %95,13 |
| irregular forms | 948 | %98,00 | %98,00 | %100,00 |
| anaphor agreement | 941 | %52,92 | %52,92 | %95,01 |
| argument structure ditransitive | 951 | %60,46 | %60,57 | %96,64 |
| binding | 939 | %19,49 | %19,49 | %98,40 |
| determiners | 963 | %38,73 | %39,15 | %93,35 |
| ellipsis | 994 | %37,42 | %37,32 | %73,04 |
| island effects | 986 | %95,03 | %94,93 | %79,01 |
| npi licensing | 934 | %94,00 | %94,43 | %97,00 |
| passives | 946 | %99,89 | %99,89 | %99,68 |
| quantifiers | 948 | %99,79 | %99,79 | %99,89 |
| relative clauses | 976 | %55,64 | %55,64 | %83,91 |
| scrambling | 942 | %92,57 | %92,46 | %100,00 |
| suspended affixation | 968 | %78,82 | %78,72 | %99,69 |

## Denetim kapsamı

- İlk Qwen FP16 arşivinde 152, önceki A100 BF16 arşivinde 303, EuroLLM FP16 arşivinde 152 tam skor bölümü incelendi. Çift kimlikleri, sıraları, kategorileri, veri özeti ve model revizyonu kontrol edildi.
- İlk Qwen FP16 ile önceki A100 BF16 arasında 30.300 cümlenin token dizisi özetleri ve uzunlukları birebir eşleşti. L4 arşivi 7.324 token dizisi eşleşmesini, beş ağırlık dosyasının bütünlük kontrolünü ve yükleme tanılarını içeriyor. L4 CSV’sindeki referans cümle skorları ilk FP16 arşiviyle ayrıca birebir karşılaştırıldı.
- A100 BF16 kaydı keşifsel bir koşuydu ve A100 40 GB ile Transformers 5.24.1 kullandı. Ana Qwen FP16 koşusu A100 80 GB ile, yeni BF16 koşusu L4 ile çalıştı. Her iki son koşu Transformers 4.57.6 kullandı. Eşit token uzunluğu karşılaştırmaları, seçilen alt kümelerin betimsel sonuçlarıdır.

[Yeni L4 BF16 sonuçları](qwen3_8b_bf16_minor_revision.zip) · [Önceki A100 BF16 arşivi](colab_qwen3_8b/checkpoints.zip) · [Ana Qwen FP16 arşivi](qwen3_8b_matched/qwen3_8b_matched_manuscript_bundle.zip) · [EuroLLM arşivi](eurollm_9b/results.zip).
