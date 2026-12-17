# Qwen3-8B Colab sonuçları: 16 TurBLiMP kategorisi

BF16 ve bitsandbytes NF4 koşulları, sabit Qwen3-8B-Base sürümü ve aynı 15.150 minimal çift üzerinde NVIDIA A100-SXM4-40GB ile tamamlandı. Bu, önceki dört kategorili 1.7B MLX deneyine ek bir analizdir. Tam yöntem ve sürüm sabitlemeleri [Colab yönteminde](../../docs/colab_qwen3_8b.md) yer alır.

## Genel sonuç

| Puan | BF16 | NF4 | Fark (yüzde puan) | NF4 kazandı / kaybetti |
| --- | ---: | ---: | ---: | ---: |
| mean | %64,76 (9.811/15.150) | %65,35 (9.901/15.150) | +0,59 | 1.023 / 933 |
| total | %69,52 (10.532/15.150) | %71,03 (10.761/15.150) | +1,51 | 1.057 / 828 |

*Doğruluk, her minimal çifte eşit ağırlık verir. “Kazandı/kaybetti”, BF16’dan NF4’e geçerken doğru/yanlış kararın değiştiği çift sayısıdır. Sonuçlar gözlemsel ve betimseldir; NF4 doğruluğundaki artış genellenmiş bir nicemleme yararı olarak yorumlanmamalıdır.*

## Kategori bazında doğruluk

| Kategori | n | BF16 mean | NF4 mean | Δ mean (yp) | BF16 total | NF4 total | Δ total (yp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `subject_agreement` | 934 | %72,59 | %70,34 | -2,25 | %60,92 | %60,06 | -0,86 |
| `argument_structure_transitive` | 835 | %53,05 | %54,49 | +1,44 | %50,06 | %52,22 | +2,16 |
| `nominalization` | 945 | %70,79 | %69,95 | -0,85 | %76,83 | %73,65 | -3,17 |
| `irregular_forms` | 948 | %98,00 | %98,52 | +0,53 | %98,00 | %98,52 | +0,53 |
| `anaphor_agreement` | 941 | %55,26 | %60,79 | +5,53 | %52,92 | %60,26 | +7,33 |
| `argument_structure_ditransitive` | 951 | %59,20 | %56,78 | -2,42 | %60,57 | %59,83 | -0,74 |
| `binding` | 939 | %21,94 | %25,99 | +4,05 | %19,49 | %22,58 | +3,09 |
| `determiners` | 963 | %98,03 | %99,27 | +1,25 | %39,15 | %47,56 | +8,41 |
| `ellipsis` | 994 | %37,32 | %33,60 | -3,72 | %37,32 | %33,60 | -3,72 |
| `island_effects` | 986 | %47,26 | %50,41 | +3,14 | %94,93 | %96,45 | +1,52 |
| `npi_licensing` | 934 | %74,30 | %74,84 | +0,54 | %94,43 | %94,97 | +0,54 |
| `passives` | 946 | %19,03 | %19,24 | +0,21 | %99,89 | %99,79 | -0,11 |
| `quantifiers` | 948 | %81,43 | %78,90 | -2,53 | %99,79 | %99,89 | +0,11 |
| `relative_clauses` | 976 | %55,12 | %57,68 | +2,56 | %55,64 | %57,79 | +2,15 |
| `scrambling` | 942 | %93,42 | %95,33 | +1,91 | %92,46 | %95,01 | +2,55 |
| `suspended_affixation` | 968 | %98,97 | %99,28 | +0,31 | %78,72 | %83,26 | +4,55 |

Kategoriler arasında etki yönü değişmektedir. Ortalama log olasılık ölçüsünde NF4, 16 kategorinin 11’inde daha yüksek, 5’inde daha düşük doğruluk verir. En büyük pozitif fark `anaphor_agreement` (+5,53 yp), en büyük negatif fark `ellipsis` (−3,72 yp) kategorisindedir. Toplam log olasılıkta da yön 11/5 olarak ayrılır. Uzunluğu farklı cümleler için mean ve total ölçüleri farklı tercihler üretebilir; iki ölçü ayrı raporlanmıştır.

## Kaynak kullanımı ve yeniden üretim

303’er parçada kayıtlı puanlama süreleri BF16 için 1.524,6 sn (25,4 dk), NF4 için 2.569,6 sn (42,8 dk) idi. Kaydedilen en yüksek `torch.cuda.max_memory_allocated` BF16 için 15,32 GiB, NF4 için 5,79 GiB idi. Bunlar model yükleme, veri erişimi ve oturum hazırlığının toplam süresini ya da GPU’nun tüm belleğini ölçmez. NF4 bu koşuda daha az ayrılmış GPU belleği kullanırken daha yavaş puanladı.

Ham çift puanları ve çalışma metaverisi [sıkıştırılmış kontrol noktalarında](checkpoints.zip); tam sayısal doğruluklar [CSV’de](qwen3_8b_accuracy.csv) bulunur. ZIP SHA-256: `7af2883581b1db0af3e8eee13b79d218b09e500d1816f9ccb911387c95eb1f82`. Arşiv, 303 BF16 ve 303 NF4 tam koşu parçası, iki smoke parçası ve CSV içerir.

```bash
unzip checkpoints.zip -d /tmp/qwen3_8b_results
python3 scripts/summarize_colab_qwen3_8b.py --output /tmp/qwen3_8b_results/turblimp-qwen3-8b
```

Yeniden hesaplama 15.150 çiftin her iki hassasiyette eksiksiz olduğunu, sıralama ve kimliklerin sabit veri özetiyle eşleştiğini doğrular. Kontrol noktalarındaki kod SHA-256 değeri `e466291fe8bec671718fdc9322955c8d79f039acbab687e6eb889d933d7d2244` olarak kaydedilmiştir.

## Yorum sınırları

Bu genişletme tek bir 8B modeli ve tek bir 4-bit yöntemini karşılaştırır. Önceki 1.7B koşularındaki MLX Q4 ile buradaki NF4 aynı nicemleme yöntemi değildir; kategoriler de önceki deneyden daha geniştir. Bu nedenle 1.7B ve 8B tabloları tek başına model ölçeğinin nedensel etkisini göstermez. TurBLiMP doğruluğu gerçek kullanım performansının tamamını temsil etmez.

