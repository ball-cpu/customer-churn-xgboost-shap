import streamlit as st
from google import genai
from google.genai import types

from utils.constants import FEATURE_LABELS

MODEL_NAME = "gemini-3.5-flash-lite"


def mark_ai_pending(pending_key: str, result_key: str):
    """
    Mengunci permintaan ketika tombol ditekan.
    Mencegah permintaan berulang selama proses berjalan
    maupun setelah hasil berhasil dibuat.
    """
    if not st.session_state.get(pending_key, False) and not st.session_state.get(
        result_key
    ):
        st.session_state[pending_key] = True


def _get_client():
    api_key = st.secrets.get("API_KEY")

    if not api_key:
        raise RuntimeError("API_KEY tidak ditemukan. Periksa .streamlit/secrets.toml.")

    return genai.Client(api_key=api_key)


def _generate(prompt: str) -> str:
    client = _get_client()

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            max_output_tokens=700,
        ),
    )

    result = (response.text or "").strip()

    if not result:
        raise RuntimeError("AI tidak menghasilkan teks rekomendasi.")

    return result


def generate_local_recommendation(
    row,
    shap_row,
    prediction: int,
    churn_probability: float,
) -> str:

    if prediction != 1:
        raise ValueError("Rekomendasi lokal hanya tersedia untuk prediksi Churn.")

    drivers = []

    for feature, value, shap_value in zip(
        row.index,
        row.values,
        shap_row,
    ):
        drivers.append(
            {
                "fitur": FEATURE_LABELS.get(feature, feature),
                "nilai": float(value),
                "shap": float(shap_value),
            }
        )

    drivers.sort(
        key=lambda item: abs(item["shap"]),
        reverse=True,
    )

    prompt = f"""
Anda adalah analis customer retention yang membantu menyusun
rekomendasi tindak lanjut berdasarkan hasil model prediksi churn.

DATA PREDIKSI:
- Kelas prediksi: Churn
- Probabilitas churn: {churn_probability:.4f}

NILAI FITUR DAN SHAP:
{drivers}

INSTRUKSI:
1. Gunakan Bahasa Indonesia formal, jelas, dan ringkas.
2. Berikan maksimal 3 rekomendasi yang relevan dengan fitur.
3. Prioritaskan fitur dengan kontribusi SHAP positif terbesar.
4. SHAP positif menunjukkan kontribusi terhadap output model
   menuju kelas churn, bukan bukti sebab-akibat.
5. Jangan menyatakan bahwa fitur menyebabkan pelanggan churn.
6. Jangan mengarang isi keluhan, penyebab gangguan jaringan,
   kepuasan, niat pelanggan, atau informasi yang tidak tersedia.
7. Call Failure hanya menunjukkan jumlah panggilan gagal.
8. Complains hanya menunjukkan ada atau tidaknya keluhan.
9. Charge Amount merupakan atribut ordinal, bukan nominal uang.
10. Customer Value tidak memiliki rumus atau satuan yang
    terdokumentasi dalam data penelitian.
11. Jika informasi tidak cukup untuk tindakan spesifik,
    sarankan pemeriksaan data atau evaluasi lebih lanjut.
12. Jangan mengubah hasil prediksi atau menafsirkan SHAP
    sebagai probabilitas individual.
13. Hindari mengulang rekomendasi yang sama dengan kalimat berbeda.

FORMAT JAWABAN:
### Rekomendasi

Tuliskan maksimal 3 rekomendasi dalam daftar bernomor.

Untuk setiap rekomendasi sertakan:
- **Dasar pertimbangan:** fitur dan arah kontribusi SHAP.
- **Tindakan:** langkah yang dapat dipertimbangkan perusahaan.
- **Batasan:** hal yang belum dapat dipastikan dari dataset.

Akhiri dengan satu kalimat bahwa rekomendasi merupakan
bahan pertimbangan awal dan belum diuji pada perusahaan.
"""

    return _generate(prompt)


def generate_global_recommendation(summary) -> str:

    top_features = []

    for _, item in summary.head(8).iterrows():
        top_features.append(
            {
                "peringkat": int(item["Peringkat"]),
                "fitur": str(item["Fitur"]),
                "mean_abs_shap": float(item["Mean |SHAP|"]),
            }
        )

    prompt = f"""
Anda adalah analis customer retention yang menyusun rekomendasi
berdasarkan interpretasi global model XGBoost menggunakan SHAP.

PERINGKAT KONTRIBUSI FITUR:
{top_features}

INSTRUKSI:
1. Gunakan Bahasa Indonesia formal dan ringkas.
2. Berikan maksimal 3 rekomendasi prioritas perusahaan.
3. Prioritaskan fitur dengan Mean |SHAP| terbesar.
4. Mean |SHAP| menunjukkan besarnya kontribusi absolut rata-rata
   fitur terhadap output model, bukan arah pengaruh dan bukan
   hubungan sebab-akibat.
5. Jangan menyatakan bahwa fitur menyebabkan churn.
6. Jangan mengarang penyebab churn, isi keluhan, gangguan jaringan,
   kepuasan pelanggan, atau informasi yang tidak ada dalam data.
7. Call Failure adalah jumlah panggilan gagal, bukan bukti
   gangguan jaringan.
8. Complains hanya menunjukkan keberadaan keluhan.
9. Charge Amount adalah atribut ordinal, bukan nominal uang.
10. Customer Value tidak memiliki rumus atau satuan yang
    terdokumentasi dalam dataset.
11. Rekomendasi harus berupa langkah evaluasi atau pemantauan
    yang dapat dipertimbangkan, bukan klaim efektivitas.
12. Jangan membuat angka, target, atau hasil yang tidak tersedia.
13. Hindari pengulangan rekomendasi dengan kalimat berbeda.

FORMAT JAWABAN:
### Prioritas Rekomendasi Perusahaan

Untuk setiap rekomendasi tuliskan:
- **Fitur terkait**
- **Dasar pertimbangan**
- **Tindakan yang disarankan**
- **Batasan interpretasi**

Akhiri dengan penjelasan singkat bahwa rekomendasi merupakan
pertimbangan awal berdasarkan kontribusi model dan belum
diuji pada perusahaan telekomunikasi.
"""

    return _generate(prompt)
