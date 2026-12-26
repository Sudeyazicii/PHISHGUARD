# ============================================================
# 🛡️ PHISHGUARD
# Web Sayfalarında Oltalama Tespit Sistemi
# ============================================================

import tensorflow as tf
import numpy as np
import cv2
import gradio as gr

from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ------------------------------------------------------------
# MODELİN YÜKLENMESİ
# ------------------------------------------------------------

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

model_path = BASE_DIR / "final_phishing_model.keras"

if not model_path.exists():
    raise FileNotFoundError(
        f"Model dosyası bulunamadı: {model_path}"
    )

model = tf.keras.models.load_model(
    str(model_path),
    compile=False
)

grad_model = tf.keras.models.Model(
    inputs=model.inputs,
    outputs=[
        model.get_layer("out_relu").output,
        model.output
    ]
)

print("PHISHGUARD modeli başarıyla yüklendi.")




# ------------------------------------------------------------
# 1. TEMEL AYARLAR
# ------------------------------------------------------------

IMG_SIZE = 224
threshold = 0.40
patch_size = 48


# ------------------------------------------------------------
# 2. GÖRSELİ MODELİN BEKLEDİĞİ FORMATA DÖNÜŞTÜRME
# ------------------------------------------------------------

def prepare_image(image):

    image = image.convert("RGB").resize(
        (IMG_SIZE, IMG_SIZE)
    )

    image_array = np.array(
        image,
        dtype=np.float32
    )

    image_array = preprocess_input(image_array)

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# ------------------------------------------------------------
# 3. MODEL TAHMİNİ
# ------------------------------------------------------------

def get_prediction(image_array):

    prediction = model.predict(
        image_array,
        verbose=0
    )

    return float(prediction[0][0])


# ------------------------------------------------------------
# 4. TAHMİN KARTI TASARIMI
# ------------------------------------------------------------

def make_prediction_card(probability):

    phishing_probability = probability * 100
    legitimate_probability = (1 - probability) * 100

    predicted_class = (
        "Oltalama"
        if probability >= threshold
        else "Meşru"
    )

    title_color = (
        "#ff6464"
        if predicted_class == "Oltalama"
        else "#35d0a0"
    )

    return f"""
    <div class="prediction-card">

        <div class="prediction-heading"
             style="color: {title_color};">
            {predicted_class}
        </div>

        <div class="probability-row">
            <span>Oltalama</span>
            <strong>{phishing_probability:.2f}%</strong>
        </div>

        <div class="probability-bar">
            <div class="phishing-bar"
                 style="width: {phishing_probability:.2f}%;">
            </div>
        </div>

        <div class="probability-row">
            <span>Meşru</span>
            <strong>{legitimate_probability:.2f}%</strong>
        </div>

        <div class="probability-bar">
            <div class="legitimate-bar"
                 style="width: {legitimate_probability:.2f}%;">
            </div>
        </div>

        <div class="threshold-note">
            Karar eşiği: %{threshold * 100:.0f}
        </div>

    </div>
    """


# ------------------------------------------------------------
# 5. ANA GÖRSEL ANALİZ FONKSİYONU
# ------------------------------------------------------------

def analyze_image(uploaded_image):

    if uploaded_image is None:
        return (
            None,
            None,
            None,
            None,
            "Lütfen bir görsel yükleyin."
        )

    # --------------------------------------------------------
    # A. ORİJİNAL GÖRSEL VE İLK TAHMİN
    # --------------------------------------------------------

    original_image = uploaded_image.convert("RGB").resize(
        (IMG_SIZE, IMG_SIZE)
    )

    image_array = prepare_image(original_image)

    original_probability = get_prediction(image_array)

    original_class = (
        "Oltalama"
        if original_probability >= threshold
        else "Meşru"
    )


    # --------------------------------------------------------
    # B. GRAD-CAM ISI HARİTASI
    # --------------------------------------------------------

    with tf.GradientTape() as tape:

        conv_outputs, predictions = grad_model(image_array)

        phishing_score = predictions[:, 0]

    grads = tape.gradient(
        phishing_score,
        conv_outputs
    )

    pooled_grads = tf.reduce_mean(
        grads,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_grads,
        axis=-1
    )

    heatmap = tf.maximum(
        heatmap,
        0
    )

    heatmap = heatmap / (
        tf.reduce_max(heatmap)
        + tf.keras.backend.epsilon()
    )

    heatmap = heatmap.numpy()

    heatmap_resized = cv2.resize(
        heatmap,
        (IMG_SIZE, IMG_SIZE)
    )

    heatmap_uint8 = np.uint8(
        255 * heatmap_resized
    )

    colored_heatmap = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )

    original_array = np.array(original_image)

    overlay = cv2.addWeighted(
        original_array,
        0.6,
        colored_heatmap,
        0.4,
        0
    )

    overlay = cv2.cvtColor(
        overlay,
        cv2.COLOR_BGR2RGB
    )


    # --------------------------------------------------------
    # C. EN YÜKSEK AKTİVASYONLU BÖLGEYİ BULMA
    # --------------------------------------------------------

    peak_y, peak_x = np.unravel_index(
        np.argmax(heatmap_resized),
        heatmap_resized.shape
    )

    half_patch = patch_size // 2

    y1 = max(0, peak_y - half_patch)
    y2 = min(IMG_SIZE, peak_y + half_patch)

    x1 = max(0, peak_x - half_patch)
    x2 = min(IMG_SIZE, peak_x + half_patch)


    # --------------------------------------------------------
    # D. ÖNEMLİ BÖLGEYİ GRİ RENKLE KAPATMA
    # --------------------------------------------------------

    masked_image = original_array.copy()

    masked_image[y1:y2, x1:x2] = [
        128,
        128,
        128
    ]

    masked_pil = Image.fromarray(
        masked_image
    )


    # --------------------------------------------------------
    # E. KAPATILMIŞ GÖRSELİ YENİDEN TAHMİN ETME
    # --------------------------------------------------------

    masked_array = prepare_image(
        masked_pil
    )

    masked_probability = get_prediction(
        masked_array
    )

    masked_class = (
        "Oltalama"
        if masked_probability >= threshold
        else "Meşru"
    )


    # --------------------------------------------------------
    # F. OLASILIK FARKINI HESAPLAMA
    # --------------------------------------------------------

    difference = (
        masked_probability - original_probability
    ) * 100

    absolute_difference = abs(
        difference
    )


    # --------------------------------------------------------
    # G. İLK TAHMİN KARTI
    # --------------------------------------------------------

    prediction_output = make_prediction_card(
        original_probability
    )


    # --------------------------------------------------------
    # H. KAPATMA SONRASI TAHMİN KARTI
    # --------------------------------------------------------

    masked_prediction_output = make_prediction_card(
        masked_probability
    )


    # --------------------------------------------------------
    # I. KARŞILAŞTIRMALI ANALİZ RAPORU
    # --------------------------------------------------------

    report = f"""
## İlk Model Tahmini

- **Karar: {original_class}**
- Oltalama olasılığı: **%{original_probability * 100:.2f}**
- Meşru olasılığı: **%{(1-original_probability) * 100:.2f}**

## Kapatma Sonrası Model Tahmini

- **Karar: {masked_class}**
- Oltalama olasılığı: **%{masked_probability * 100:.2f}**
- Meşru olasılığı: **%{(1-masked_probability) * 100:.2f}**

## Karşılaştırma

- Oltalama olasılığındaki değişim: **{difference:+.2f} yüzde puan**
- Mutlak değişim: **{absolute_difference:.2f} yüzde puan**
- Karar eşiği: **%{threshold * 100:.0f}**
- Tahmin sınıfı değişti mi?: **{"Evet" if original_class != masked_class else "Hayır"}**

## Değerlendirme

{"Kapatılan bölgeden sonra oltalama olasılığı azalmıştır." if difference < 0 else "Kapatılan bölgeden sonra oltalama olasılığı artmıştır." if difference > 0 else "Oltalama olasılığında değişiklik gözlenmemiştir."}

Bu sonuç, kapatılan bölgenin model tahmini üzerindeki etkisini gösterir.
Tek başına modelin karar verme nedenini kesin olarak kanıtlamaz.
"""


    # --------------------------------------------------------
    # J. TÜM ÇIKTILARI DÖNDÜRME
    # --------------------------------------------------------

    return (
        prediction_output,
        overlay,
        masked_image,
        masked_prediction_output,
        report
    )


# ============================================================
# 6. ARAYÜZ TASARIMI (CSS)
# ============================================================

custom_css = """
.gradio-container {
    background: #0b1220 !important;
    color: #e5edf5 !important;
    font-family: Arial, sans-serif;
}

#main-panel {
    max-width: 1050px;
    margin: auto;
}

#header {
    text-align: center;
    padding: 25px 10px;
}

#header h1 {
    color: #35d0c3;
    font-size: 34px;
    letter-spacing: 2px;
}

#header p {
    color: #aab8c8;
}

.section-title {
    color: #35d0c3;
    font-weight: 600;
}

button.primary {
    background: #159e98 !important;
    border: none !important;
}

/* Tahmin kartı */

.prediction-card {
    background: #111c2e;
    border: 1px solid #26364b;
    border-radius: 14px;
    padding: 22px;
    color: #e5edf5;
    min-height: 180px;
}

.prediction-heading {
    font-size: 28px;
    font-weight: 700;
    margin-bottom: 22px;
}

.probability-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin: 13px 0 7px 0;
    font-size: 15px;
}

.probability-row strong {
    font-size: 16px;
}

.probability-bar {
    width: 100%;
    height: 10px;
    background: #26364b;
    border-radius: 20px;
    overflow: hidden;
}

.phishing-bar {
    height: 100%;
    background: #ef6464;
    border-radius: 20px;
}

.legitimate-bar {
    height: 100%;
    background: #35d0a0;
    border-radius: 20px;
}

.threshold-note {
    color: #aab8c8;
    font-size: 12px;
    margin-top: 18px;
}

footer {
    display: none !important;
}
"""


# ============================================================
# 7. GRADIO ARAYÜZÜ
# ============================================================

with gr.Blocks(
    theme=gr.themes.Base(),
    css=custom_css
) as demo:

    with gr.Column(elem_id="main-panel"):

        # Başlık
        gr.HTML("""
        <div id="header">
            <h1>🛡️ PHISHGUARD</h1>
            <p>Web Sayfalarında Oltalama Tespit Sistemi</p>
            <p>Görsel tabanlı güvenlik analizi ve model açıklanabilirliği</p>
        </div>
        """)

        # Görsel yükleme
        gr.Markdown("### Görsel Analizi")

        image_input = gr.Image(
            type="pil",
            label="Web sayfası ekran görüntüsü",
            height=280
        )

        analyze_button = gr.Button(
            "Görseli Analiz Et",
            variant="primary"
        )

        gr.Markdown("---")


        # İlk tahmin
        gr.Markdown(
            "### İlk Model Tahmini",
            elem_classes="section-title"
        )

        prediction_output = gr.HTML()

        gr.Markdown("---")


        # Grad-CAM
        gr.Markdown(
            "### Grad-CAM Isı Haritası",
            elem_classes="section-title"
        )

        heatmap_output = gr.Image(
            label="Modelin Odaklandığı Bölgeler"
        )

        gr.Markdown("---")


        # Kapatılmış görsel ve tahmin
        gr.Markdown(
            "### Önemli Bölgenin Kapatılması",
            elem_classes="section-title"
        )

        with gr.Row():

            masked_image_output = gr.Image(
                label="Gri Alan ile Kapatılmış Görsel"
            )

            masked_prediction_output = gr.HTML()


        gr.Markdown("---")


        # Karşılaştırmalı analiz
        gr.Markdown(
            "### Karşılaştırmalı Analiz",
            elem_classes="section-title"
        )

        text_output = gr.Markdown()


        # Buton ve fonksiyon bağlantısı
        analyze_button.click(
            fn=analyze_image,
            inputs=image_input,
            outputs=[
                prediction_output,
                heatmap_output,
                masked_image_output,
                masked_prediction_output,
                text_output
            ]
        )


# ============================================================
# 8. UYGULAMAYI BAŞLATMA
# ============================================================

demo.launch()