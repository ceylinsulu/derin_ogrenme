# Kanser hücre hatlarında ilaç yanıtı tahmini

## Google Colab

### Tam Proje ve Model Eğitimi

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ceylinsulu/derin_ogrenme/blob/main/notebooks/derin_ogrenme.ipynb)

### Model Sonuçlarının İncelenmesi

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ceylinsulu/derin_ogrenme/blob/main/notebooks/sonuclar.ipynb)

Bu notebook üzerinden model eğitimine gerek kalmadan
performans sonuçları ve karşılaştırmalar incelenebilir.

## Veri Seti

Bu projede University of Helsinki, Aittokallio Lab tarafından
geliştirilen Integrated Drug Response Resource (iDRR v1.1)
veri seti kullanılmıştır.

| Özellik | Değer |
|---|---:|
| Gözlem sayısı | 195.313 |
| Değişken sayısı | 25 |
| İlaç kimliği | 760 |
| Hücre hattı | 1.111 |
| Doku türü | 27 |
| Dosya boyutu | 44 MB |
| Hedef değişken | DRS |

### Veri Setine Erişim

- [Veri Setinin Orijinal Kaynağı](https://aittokallio.group/iDRR/)
- [CSV Dosyasını İndir](https://aittokallio.group/iDRR/download/iDRR_metrics.csv)
- [Veri Seti Dokümantasyonu](https://aittokallio.group/iDRR/download/README.txt)

### Çalıştırma Talimatları

1. CSV dosyasını yukarıdaki bağlantıdan indirin.
2. Tam eğitim notebook'unu Google Colab üzerinden açın.
3. Sol menüdeki Dosyalar bölümüne iDRR_metrics.csv dosyasını yükleyin.
4. GPU çalışma ortamını etkinleştirin.
5. Notebook hücrelerini sırasıyla çalıştırın.

Yalnızca sonuçları incelemek için sonuclar.ipynb dosyasını
kullanabilirsiniz. Bu işlem için veri seti veya GPU gerekmez.

Eğitimde ayrı ayrı gözlenen bir ilaç ve hücre hattı ilk kez eşleştirildiğinde DRS puanını ne kadar doğru tahmin edebiliriz? Bu projede dört PyTorch modeli aynı veri bölünmesinde değerlendirildi.

[Sonuç defteri](notebooks/sonuclar.ipynb) · [Tam eğitim defteri](notebooks/derin_ogrenme.ipynb) · [Test metrikleri](results/final_test_metrics.csv) · [Optuna özeti](results/optimization_summary.csv)

## Test sonuçları

Doğrulama kümesinde en düşük RMSE değerini veren **Factorization Machine** testte de en düşük RMSE değerini aldı. Hibrit modelin test RMSE değeri 0,0173 DRS puanı daha yüksek. Tek veri bölünmesi ve tek tohumla elde edilen bu küçük farkın istatistiksel anlamlılığı ölçülmedi.

| Model | RMSE ↓ | MAE ↓ | R² ↑ | Parametre |
|---|---:|---:|---:|---:|
| [Factorization Machine](models/factorization_machine.py) | 2,7790 | 2,0561 | 0,8217 | 169.261 |
| [Hibrit Attention DCN](models/hybrid_model.py) | 2,7963 | 2,0562 | 0,8195 | 236.866 |
| [MLP](models/mlp.py) | 2,8465 | 2,1053 | 0,8129 | 108.801 |
| [Doğrusal regresyon](models/linear_regression.py) | 3,5060 | 2,6187 | 0,7162 | 2.605 |

![Test kümesinde gerçek ve tahmin edilen DRS puanları](figures/final/actual_vs_predicted_all_models.png)

## Google Colab'da çalıştırma

1. [Google Colab](https://colab.research.google.com/) üzerinden GitHub sekmesini açın. Bu reponun adresini aratın. Alternatif olarak ilgili defteri indirip Colab’a yükleyin.
2. **Hızlı inceleme** için `notebooks/sonuclar.ipynb` defterini açın ve tüm hücreleri çalıştırın. Defterin içinde kaydedilmiş özet tablolar bulunur. GPU, Drive veya CSV gerekmez.
3. **Tam deney** için `notebooks/derin_ogrenme.ipynb` defterinde GPU seçin. [Veri açıklamasındaki](data/README.md) CSV dosyasını Colab’ın Dosyalar paneline yükleyin. Oturumda dosya yolu `/content/iDRR_metrics.csv` olmalıdır. Dört mimarinin kodu defterde de bulunur.
4. Tüm hücreleri çalıştırmak ilk eğitimleri, Optuna aramasını ve yeniden eğitimleri başlatır. Bu işlem saatler sürebilir. Son hücre üretilen dosyaları ZIP olarak indirir. Yeni oturuma geçildiğinde yerel dosyalar kaybolabilir.

Deney ortamı NVIDIA L4 ve PyTorch kullandı. [requirements.txt](requirements.txt) özgün ortamın paket sürümlerini belgeler. Colab defteri hazır ortamın GPU uyumlu PyTorch kurulumunu kullanır. Ağırlıklar ve ham veri bu pakete dahil değildir.

## Deney tasarımı

- **Veri:** 195.313 benzersiz ilaç–hücre çifti ve 25 sütun. Tohum 42 ile karıştırılan kayıtlar %70, %15 ve %15 oranlarında ayrıldı. Eğitimde görülmeyen kimliklere ait altı kayıt ayrıldıktan sonra 136.719 eğitim, 29.293 doğrulama ve 29.295 test kaydı kaldı.
- **Girdiler:** İlaç ve hücre kimlikleri, ilaç sınıfı, doku, hedef ve etki mekanizması. Hedef ve mekanizma listelerinden iki sayı ve iki eksiklik göstergesi üretildi. Encoder ve ölçekleyiciler yalnızca eğitim verisine uyarlandı. Aynı deneyden hesaplanan IC50, DSS ve AUC gibi yanıt ölçümleri dışarıda tutuldu.
- **Hibrit ağ:** MLP tüm özellik temsillerini alır. Paralel Cross Network dalında attention, on özellik vektörünü ağırlıklandırır. İki dalın çıktıları birleştirilir. [Seçilen mimaride](configs/hybrid_config.json) embedding boyutu 32, attention gizli boyutu 16, çapraz katman sayısı 1 ve birleşim katmanı 128 birimdir.
- **Optimizasyon:** TPE ve Median Pruner ile 90 denemenin 58'i tamamlandı, 32'si erken kesildi. Seçim ölçütü doğrulama RMSE değeriydi. Modeller seçilen ayarlarla yeniden eğitildi. Arama ve eğitim bütçeleri modeller arasında değişti.

![Yeniden eğitim kayıp eğrileri](figures/final/all_models_loss_curves.png)

[Genelleme analizi](results/generalization_analysis.csv) · [Attention grafiği](figures/optimized/optimized_attention_weights.png) · [Doku bazında R²](figures/final/tissue_performance_heatmap.png) · [DRS aralıklarına göre hatalar](figures/final/drs_range_heatmap.png)

## Yorum sınırları

Test kümesi aynı ilaç ve hücrelerin yeni çiftlerini değerlendirir. Yeni ilaçlar, yeni hücreler veya hasta yanıtları için başarı ölçülmedi. Aynı test bölümü önceki pilot deneyde de incelendi. Bağımsız dış doğrulama yapılmadı. Attention ağırlıkları biyolojik nedensellik göstermez. Attention katkısı ayrı bir deneyle ölçülmedi.
