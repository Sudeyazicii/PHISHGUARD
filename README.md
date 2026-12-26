# PHISHGUARD

### Web Sayfası Ekran Görüntülerinden Oltalama Tespiti ve Model Dayanıklılığının İncelenmesi

PHISHGUARD, web sayfalarının ekran görüntülerini analiz ederek oltalama (phishing) ve meşru (legitimate) sayfaları birbirinden ayırmayı amaçlayan, derin öğrenme tabanlı bir görüntü sınıflandırma projesidir.

Proje kapsamında MobileNetV2 mimarisi kullanılarak bir sınıflandırma modeli geliştirilmiş ve bu model Gradio tabanlı bir web arayüzü ile kullanılabilir hâle getirilmiştir. Sistem, kullanıcı tarafından yüklenen web sayfası ekran görüntüsünü analiz ederek oltalama olasılığını hesaplar. Ayrıca Grad-CAM ve Occlusion Sensitivity yöntemleriyle modelin tahmininde etkili olan görüntü bölgelerinin incelenmesine olanak tanır.

> **Önemli:** PHISHGUARD bir karar destek ve araştırma prototipidir. Tek başına bir web sitesinin güvenli olduğunu kanıtlamaz veya kesin adli bilişim kararı vermez.

---

## 1. Projenin Amacı

Oltalama saldırıları, kullanıcıları sahte web sitelerine yönlendirerek kişisel bilgilerini, giriş bilgilerini veya finansal verilerini ele geçirmeyi hedefleyen sosyal mühendislik saldırılarıdır.

Geleneksel oltalama tespit yaklaşımlarında URL, HTML içeriği ve alan adı gibi farklı özelliklerden yararlanılabilir. Bu projede ise web sayfalarının görsel görünümünden yararlanılarak ekran görüntüsü tabanlı bir sınıflandırma yaklaşımı ele alınmıştır.

Projenin temel amaçları:

- Web sayfası ekran görüntülerinden oltalama tespiti gerçekleştirmek.
- MobileNetV2 mimarisini kullanarak ikili görüntü sınıflandırma modeli geliştirmek.
- Sınıf dengesizliğinin model eğitimine etkisini sınıf ağırlıklarıyla ele almak.
- Model performansını test verisi üzerinde değerlendirmek.
- Grad-CAM ile modelin görüntü üzerinde odaklandığı bölgeleri görselleştirmek.
- Occlusion Sensitivity ile belirli görüntü bölgeleri kapatıldığında tahmin olasılığının nasıl değiştiğini incelemek.
- Eğitilen modeli kullanıcıların deneyebileceği bir Gradio arayüzüyle sunmak.

## 2. Kullanılan Teknolojiler

| Teknoloji / Kütüphane | Kullanım Amacı                         |
| --------------------- | -------------------------------------- |
| Python                | Proje geliştirme dili                  |
| TensorFlow / Keras    | Derin öğrenme modeli ve eğitim         |
| MobileNetV2           | Görüntü sınıflandırma mimarisi         |
| NumPy                 | Sayısal işlemler                       |
| OpenCV                | Görüntü işleme işlemleri               |
| Pillow (PIL)          | Görüntü okuma ve dönüştürme            |
| Scikit-learn          | Veri bölme ve performans değerlendirme |
| Matplotlib            | Grafik ve sonuç görselleştirme         |
| Gradio                | Kullanıcı arayüzü                      |

## 3. Veri Seti

Projede Hugging Face üzerinde yayımlanan **Web Content Classification Dataset with HTML and Screenshots** veri setinden yararlanılmıştır.

Veri seti bağlantısı:

[https://huggingface.co/datasets/mafiabasbush/Dataset_Phising](https://huggingface.co/datasets/mafiabasbush/Dataset_Phising)

Veri seti toplam 1000 örnekten oluşmaktadır. Her örnek için URL, HTML içeriği, ekran görüntüsü ve sınıf etiketi bulunmaktadır.

Bu projede sınıflandırma modeli yalnızca ekran görüntülerini girdi olarak kullanmaktadır. URL ve HTML alanları modelin tahmin aşamasında kullanılmamaktadır.

### Veri setinin sınıf dağılımı

| Sınıf               | Etiket | Örnek Sayısı |
| ------------------- | -----: | -----------: |
| Meşru (Legitimate)  |      0 |          200 |
| Oltalama (Phishing) |      1 |          800 |
| **Toplam**          |        |     **1000** |

Veri seti eğitim, doğrulama ve test kümelerine katmanlı (stratified) örnekleme yöntemiyle %70, %15 ve %15 oranlarında ayrılmıştır.

| Veri Kümesi | Örnek Sayısı |
| ----------- | -----------: |
| Eğitim      |          700 |
| Doğrulama   |          150 |
| Test        |          150 |
| **Toplam**  |     **1000** |

Sınıflar arasındaki dengesizliğin eğitim sürecindeki etkisini azaltmak amacıyla sınıf ağırlıkları kullanılmıştır:

- Meşru sınıfı (0): 2.5
- Oltalama sınıfı (1): 0.625

## 4. Kullanılan Model ve Yöntem

### 4.1. MobileNetV2

Projenin sınıflandırma aşamasında ImageNet üzerinde önceden eğitilmiş MobileNetV2 mimarisi kullanılmıştır.

MobileNetV2, daha düşük hesaplama maliyetiyle görüntülerden özellik çıkarabilen bir evrişimsel sinir ağı mimarisidir. Önceden eğitilmiş ağırlıklardan yararlanılması, sınırlı büyüklükteki veri setlerinde eğitim sürecini kolaylaştırmaktadır.

Modelin temel yapısı:

1. Girdi görüntüsü 224 × 224 piksel boyutuna dönüştürülür.
2. MobileNetV2 taban ağı görüntüden özellik çıkarır.
3. Global Average Pooling katmanı özellikleri özetler.
4. Dropout katmanı aşırı öğrenme riskini azaltmaya yardımcı olur.
5. Sigmoid aktivasyonlu çıkış katmanı oltalama olasılığını üretir.

Model, transfer learning yaklaşımıyla geliştirilmiştir. MobileNetV2'nin önceden eğitilmiş taban katmanları dondurularak sınıflandırma katmanları eğitilmiştir.

### 4.2. Sınıflandırma Eşiği

Modelin sigmoid çıkışı, görüntünün oltalama sınıfına ait olma olasılığını ifade eder.

PHISHGUARD uygulamasında karar eşiği 0.40 olarak belirlenmiştir:

- Oltalama olasılığı %40 veya üzerindeyse: **Oltalama**
- Oltalama olasılığı %40'ın altındaysa: **Meşru**

Bu eşik, doğrulama kümesindeki değerlendirmeler dikkate alınarak seçilmiştir.

### 4.3. Grad-CAM

Grad-CAM, derin öğrenme modellerinin tahmin sırasında görüntünün hangi bölgelerine daha fazla ağırlık verdiğini görselleştirmeye yardımcı olan bir açıklanabilirlik yöntemidir.

PHISHGUARD'da Grad-CAM kullanılarak modelin sınıflandırma sırasında öne çıkardığı bölgeler ısı haritası şeklinde gösterilmektedir.

Bu görselleştirme, modelin karar sürecini incelemek ve tahminin hangi görsel alanlarla ilişkili olduğunu değerlendirmek amacıyla kullanılır.

### 4.4. Occlusion Sensitivity

Occlusion Sensitivity, görüntünün belirli bir bölgesini kapatarak modelin tahmin olasılığındaki değişimi inceleyen bir yöntemdir.

PHISHGUARD'da görüntünün belirli bir alanı gri bir maske ile kapatılır ve model aynı görüntüyü yeniden analiz eder.

İlk tahmin ile maskeleme sonrası tahmin karşılaştırılarak kapatılan bölgenin model çıktısı üzerindeki etkisi incelenir.

Bu yöntem, tek başına modelin kararının doğru veya yanlış olduğunu kanıtlamaz; modelin belirli görüntü bölgelerine duyarlılığını değerlendirmeye yardımcı olur.

## 5. Deneysel Sonuçlar

Model, daha önce eğitim sürecinde kullanılmamış test kümesi üzerinde değerlendirilmiştir. Ana değerlendirmede karar eşiği 0.40 olarak kullanılmıştır.

### Test Kümesi Performansı

| Performans Ölçütü  |  Sonuç |
| ------------------ | -----: |
| Accuracy           | %87.33 |
| Balanced Accuracy  | %85.83 |
| Phishing Precision | %95.50 |
| Phishing Recall    | %88.33 |
| Phishing F1-Score  | %91.77 |

### Karmaşıklık Matrisi

| Gerçek / Tahmin | Meşru | Oltalama |
| --------------- | ----: | -------: |
| Meşru           |    25 |        5 |
| Oltalama        |    14 |      106 |

Karmaşıklık matrisine göre:

- 25 meşru sayfa doğru sınıflandırılmıştır.
- 106 oltalama sayfası doğru sınıflandırılmıştır.
- 5 meşru sayfa yanlışlıkla oltalama olarak sınıflandırılmıştır.
- 14 oltalama sayfası yanlışlıkla meşru olarak sınıflandırılmıştır.

Oltalama sayfalarının meşru olarak sınıflandırılması (False Negative), güvenlik açısından özellikle dikkat edilmesi gereken hata türüdür.

## 6. Projenin Arayüzü ve Kullanımı

PHISHGUARD, Gradio kullanılarak geliştirilen bir kullanıcı arayüzüne sahiptir.

Uygulamanın temel kullanım adımları:

1. Kullanıcı arayüzünü açar.
2. Analiz etmek istediği web sayfası ekran görüntüsünü yükler.
3. **Görseli Analiz Et** butonuna basar.
4. Model görüntüyü işler ve oltalama olasılığını hesaplar.
5. Tahmin edilen sınıf ve olasılık değerleri görüntülenir.
6. Grad-CAM ısı haritası ve orijinal görüntüyle birleştirilmiş görselleştirme sunulur.
7. Görüntünün belirli bir bölgesi maskelenerek yeniden tahmin gerçekleştirilir.
8. İlk tahmin ve maskeleme sonrası tahmin karşılaştırmalı olarak gösterilir.

### Arayüz Çıktıları

- **Orijinal Tahmin:** Yüklenen görüntünün sınıflandırma sonucu ve olasılıkları.
- **Grad-CAM Görselleştirmesi:** Modelin öne çıkardığı bölgeleri gösteren ısı haritası.
- **Maskelenmiş Görüntü:** Belirli bir alanı gri maske ile kapatılmış görüntü.
- **Maskelenmiş Tahmin:** Maskeleme sonrasında modelin ürettiği yeni tahmin.
- **Karşılaştırmalı Rapor:** İlk tahmin ve maskeleme sonrası sonuç arasındaki değişim.

## 7. Kurulum

Projeyi kendi bilgisayarınızda çalıştırmak için aşağıdaki adımları izleyebilirsiniz.

### 7.1. Gereksinimler

- Python 3.10 veya 3.11
- pip paket yöneticisi
- Git (isteğe bağlı)

### 7.2. Projeyi İndirme

GitHub deposunu bilgisayarınıza indirin:

```bash
git clone https://github.com/Sudeyazicii/PHISHGUARD
```

`REPOSITORY_URL` yerine bu projenin GitHub depo bağlantısını yazın.

Alternatif olarak GitHub sayfasında **Code → Download ZIP** seçeneğini kullanarak projeyi ZIP biçiminde indirebilirsiniz.

### 7.3. Proje Klasörüne Girme

```bash
cd PHISHGUARD
```

### 7.4. Sanal Ortam Oluşturma (Önerilir)

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

Linux / macOS:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 7.5. Gerekli Kütüphaneleri Yükleme

Proje klasöründe terminal açarak aşağıdaki komutu çalıştırın:

```bash
pip install -r requirements.txt
```

Bu komut `requirements.txt` dosyasında listelenen kütüphaneleri yükler.

## 8. Uygulamayı Çalıştırma

Kurulum tamamlandıktan sonra model dosyasının ve uygulama dosyasının aynı klasörde bulunduğundan emin olun.

Proje klasörünün yapısı aşağıdaki gibi olmalıdır:

```text
PHISHGUARD/
│
├── app.py
├── requirements.txt
├── final_phishing_model.keras
├── final_experiment_results.csv
└── README.md
```

Uygulamayı başlatmak için terminalde şu komutu çalıştırın:

```bash
python app.py
```

Gradio uygulaması başlatıldığında terminalde yerel bir adres görüntülenir. Bu adresi tarayıcıda açarak PHISHGUARD arayüzünü kullanabilirsiniz.

**Not:** `final_phishing_model.keras` dosyası uygulamanın çalışması için gereklidir. Model dosyası `app.py` ile aynı klasörde bulunmalıdır.

## 9. Proje Dosyaları

| Dosya                          | Açıklama                                                                   |
| ------------------------------ | -------------------------------------------------------------------------- |
| `app.py`                       | Gradio arayüzü, görüntü analizi, sınıflandırma ve görselleştirme işlemleri |
| `requirements.txt`             | Projenin çalışması için gereken Python kütüphaneleri                       |
| `final_phishing_model.keras`   | Eğitilmiş MobileNetV2 tabanlı sınıflandırma modeli                         |
| `final_experiment_results.csv` | Deneysel sonuçların kaydedildiği CSV dosyası                               |
| `README.md`                    | Proje açıklaması ve kurulum/kullanım yönergeleri                           |

## 10. Sınırlılıklar

- Model yalnızca ekran görüntülerini kullanarak tahmin üretmektedir.
- Veri seti 1000 örnekten oluştuğu için farklı web sitesi türleri ve görsel tasarımlar açısından daha geniş veriyle ek değerlendirmeler yapılması yararlı olacaktır.
- Modelin tahminleri kesin güvenlik kararı olarak değerlendirilmemelidir.
- Grad-CAM ve Occlusion Sensitivity çıktıları modelin davranışını incelemeye yardımcı olur; modelin kararının her durumda doğru veya güvenilir olduğunu garanti etmez.
- Test kümesindeki başarı oranları, farklı veri kümelerinde veya gerçek zamanlı kullanım koşullarında aynı performansın elde edileceği anlamına gelmez.

## 11. Gelecekteki Geliştirmeler

- Daha büyük ve çeşitli veri kümeleriyle modelin değerlendirilmesi.
- Farklı derin öğrenme mimarilerinin karşılaştırılması.
- Modelin farklı alan adları ve web sitesi tasarımlarındaki performansının daha kapsamlı incelenmesi.
- Kullanıcı arayüzünün geliştirilmesi ve kullanım deneyiminin iyileştirilmesi.
- Görsel analiz sonuçlarının daha ayrıntılı raporlanması.

## 12. Geliştirici ve Proje Bilgileri

**Proje Adı:** PHISHGUARD

**Proje Başlığı:** Web Sayfası Ekran Görüntülerinden Oltalama Tespiti ve Model Dayanıklılığının İncelenmesi

**Ders:** YZM365 – Adli Bilişim

**Bölüm:** Yazılım Mühendisliği

**Üniversite:** Samsun Üniversitesi

**Akademik Dönem:** 2026–2027 Güz

---

## Lisans ve Kullanım

Bu depo akademik proje ve eğitim amaçlı hazırlanmıştır. Proje kodunun, modelin ve veri setinin yeniden kullanımı sırasında ilgili kütüphanelerin ve veri setinin kendi lisans koşulları dikkate alınmalıdır.

PHISHGUARD, araştırma ve gösterim amacıyla geliştirilmiş bir prototiptir. Gerçek güvenlik kararlarında tek başına kullanılmamalıdır.
