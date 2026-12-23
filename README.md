# Türkçe dilbilgisel yargılarda model nicemleme

*Weight Quantization and the Stability of Turkish Grammatical Judgments in EuroLLM-9B and Qwen3-8B-Base* makalesinin yeniden üretim paketi.

## Ana deney: EuroLLM-9B ve Qwen3-8B-Base

İki model, TurBLiMP'in 16 temel kategorisinin tamamından aynı 15.150 benzersiz minimal çift üzerinde değerlendirildi. FP16, LLM.int8 ve 4-bit NF4 yapılandırmalarında ortalama ve toplam token log-olasılıkları kullanıldı. Her nicelenmiş yapılandırma kendi modelinin FP16 referansıyla, iki modelin niceleme etkileri ise aynı çiftler üzerinden karşılaştırıldı.

| İçerik | Sonuçlar ve yeniden üretim |
| --- | --- |
| İki modelin karşılaştırması | [Doğruluk, tercih değişimleri, TOST, eşleştirilmiş karşılaştırmalar, GPU ölçümleri ve 16 kategori](results/qwen3_8b_matched/manuscript_tables.md) |
| EuroLLM-9B | [Deney kaydı ve istatistikler](results/eurollm_9b/), [ham sonuç arşivi](results/eurollm_9b/results.zip), [Colab defteri](notebooks/eurollm_9b_colab.ipynb) |
| Qwen3-8B-Base | [Deney kaydı](results/qwen3_8b_matched/), [ham sonuç ve karşılaştırma arşivi](results/qwen3_8b_matched/qwen3_8b_matched_manuscript_bundle.zip), [Colab defteri](notebooks/qwen3_8b_matched_colab.ipynb) |

Ana deney için makalede verilen [sabit depo sürümü](https://github.com/ozturkomerfaruk/NLP-Turkce-Quantization/tree/c79c99f2d81335b65511781a4bf6cd47a3c1815d) her iki modelin sonuçlarını içerir. [Veri manifesti](data/full_16/manifest.json), iki modelde kullanılan ortak veri setini tanımlar.

## Küçük revizyon için BF16 doğrulaması

Qwen3-8B-Base, ortak 3.662 çiftte NVIDIA L4 üzerinde BF16 ile yeniden puanlandı. Total doğruluğu FP16 arşivinde %72,31, yeni BF16 koşusunda %72,64 oldu. [Colab defteri](notebooks/qwen3_8b_bf16_minor_revision.ipynb) karşılaştırmayı ve yeniden çalıştırma kodunu içerir. [Sonuç ZIP’i](results/qwen3_8b_bf16_minor_revision.zip) çift bazındaki skorları, model yükleme kayıtlarını ve koşu özetini içerir.

[Ayrıntılı doğrulama raporu](results/qwen3_8b_extended_validation.md) yeni L4 koşusunu önceki A100 BF16 sonuçlarıyla karşılaştırır. [Makale sayı denetimi](results/manuscript_numeric_audit.csv) 12 tablo ve metindeki sonuçlar için kayıtlı skorlar ve çalışma kayıtlarından yapılan karşılaştırmaları içerir.

## Ön deney: EuroLLM-1.7B ve Qwen3-1.7B-Base

Ön deney, iki 1.7B modelin FP16, Q8 ve Q4 yapılandırmalarını dört kategorideki aynı 3.662 TurBLiMP minimal çifti üzerinde karşılaştırdı.

| Model | Skor | FP16 | Q8 | Q4 |
| --- | --- | ---: | ---: | ---: |
| EuroLLM | Mean | %91,04 | %91,02 | %88,80 |
| EuroLLM | Total | %94,13 | %94,13 | %91,13 |
| Qwen | Mean | %82,55 | %82,44 | %79,46 |
| Qwen | Total | %86,40 | %86,43 | %83,18 |

Tablo, 3.662 çiftin eşit ağırlıklı doğruluğunu gösterir. Q8 doğruluğu, her iki model ve puanlama kuralında önceden belirlenen ±1 yüzde puanlık marj içinde FP16’ya eşdeğer bulundu. Q4 doğruluğu dört karşılaştırmada 2,24–3,22 yüzde puan düştü. Her iki bulgu 2.662 önceden puanlanmamış çiftte de gözlendi. Tekil tercih değişimleri, kategoriye eşit ağırlık veren Macro Accuracy ve belirsizlik aralıkları [istatistik tablolarında](results/revision_v2/statistics/) yer alır.

## Ön deneyin sonuçlarını yeniden üretme

```bash
git clone --single-branch --branch revision/major-revision-v2 \
  https://github.com/ozturkomerfaruk/NLP-Turkce-Quantization.git
cd NLP-Turkce-Quantization
```

- **Kayıtlı skorlardan analiz.** Python 3.12 ve R ile 444 kontrol noktasının SHA-256 değerlerini doğrulayın, dokuz istatistik tablosunu yeniden hesaplayın ve arşivle karşılaştırın. Bu yol macOS veya Linux üzerinde model ağırlığı ve GPU gerektirmeden çalışır.
- **Ağırlıklardan tam deney.** Apple Silicon ve Metal destekli MLX ortamında kaynak ağırlıkları sabit sürümlerden indirip altı yapılandırmayı oluşturun. Küçük doğrulama koşularının ardından 3.662 çifti yeniden puanlayın. Karşılaştırma komutu her model, hassasiyet ve skor kuralı için doğru sayısını, değişen tercihleri ve en büyük cümle skoru farkını verir.

Ön deneyin kurulum ve komutları [yeniden üretim kılavuzunda](docs/reproducibility_v2.md) yer alır. Kayıtlı skorlar, veri, model manifestleri ve deneyde kullanılan tokenizer ile ayar dosyaları Git’te yer alır. Model ağırlıkları, önbellekler ve yeni koşu çıktıları yerelde oluşturulur.

## Ön deneyin sabit arşivi

[Sabit ön deney sürümü](https://github.com/ozturkomerfaruk/NLP-Turkce-Quantization/tree/c440d3acea0b6772a9f1352cb5ab70a166d396a6) dört seçili TurBLiMP kategorisindeki 3.662 tekrarsız çifti, 444 doğrulanmış skor kontrol noktasını ve dokuz istatistik tablosunu içerir.

[Makale tablolarının kaynakları](docs/reproducibility_v2.md#manuscript-table-sources), [kayıtlı skorların doğrulanması](docs/reproducibility_v2.md#verify-the-saved-scores) ve [dokuz istatistik tablosunun yeniden üretilmesi](docs/reproducibility_v2.md#recompute-tables-from-saved-scores) ayrı adımlar halinde belgelenmiştir. Bir yeniden üretim bildirirken kullandığınız depo sürümünü `git rev-parse HEAD` ile kaydedin.

Çift kör değerlendirmede editöre sabit depo bağlantısı ayrı başlık sayfasında verilir. Hakemlere verilecek anonim ZIP deney girdilerini ve kayıtlı sonuçları kendi içinde taşır. Dosya bütünlüğü paketteki `SHA256SUMS.txt` ile doğrulanabilir.

## Araştırma kayıtları

| Kayıt | İçerik |
| --- | --- |
| [Veri manifesti](data/revision_v2/manifest.json) ve [veri kapsamı](docs/revision_scope_v2.md) | Veri sürümü, kategori sayıları ve ilk örnekleme ait çiftlerin işareti |
| [Analiz protokolü](docs/revision_analysis_protocol_v1.md) ve [istatistik yöntemi](results/revision_v2/statistics/methods.md) | Araştırma soruları, eşdeğerlik marjı, heterojenlik ve sağlamlık testleri |
| [EuroLLM](docs/eurollm_revision_build.md) ve [Qwen](docs/qwen_revision_build.md) | Sabit model sürümleri, dönüşüm komutları ve model dosyalarının SHA-256 kayıtları |
| [Revizyon modeli dosyaları](models/revision_v2/) | Makalede kullanılan kaynak, FP16, Q8 ve Q4 yapılandırmaları ve tokenizer’lar |
| [Skor arşivi](results/revision_v2/) ve [doğrulama kaydı](results/revision_v2/verification.json) | Altı yapılandırmanın 21.972 çift değerlendirmesi |
| [Sonuç raporu](results/revision_v2/statistics/report.md) ve [duyarlılık incelemesi](results/revision_v2/diagnostics/report.md) | İstatistik bulguları, yüklem filtresi ve tek koşulu kaynak ölçümleri |

İlk 1.000 çiftlik EuroLLM deneyinin [başlangıç denetimi](docs/baseline_audit_v2.md), [ana tabloları](results/analysis/) ve [keşifsel parçalanma analizi](results/fragmentation_analysis/fragmentation_report.md) tarihsel karşılaştırma için erişilebilir.

## Keşifsel Qwen3-8B BF16/NF4 çalıştırması

Ana deneyden önceki BF16/NF4 çalıştırmasının [Colab defteri](notebooks/qwen3_8b_colab.ipynb), [yöntemi](docs/colab_qwen3_8b.md) ve [sonuç arşivi](results/colab_qwen3_8b/) tarihsel kayıt olarak saklanır. Makaledeki eşleştirilmiş Qwen3-8B-Base sonuçları yukarıdaki ana deney paketindedir.

Özgün kod [MIT](LICENSE) lisanslıdır. Veri ve yukarı akış model bileşenlerinin lisansları [üçüncü taraf bildirimlerinde](THIRD_PARTY_NOTICES.md) yer alır.
