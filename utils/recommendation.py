from typing import Any

import numpy as np
import pandas as pd

from utils.constants import FEATURES, FEATURE_LABELS

MAX_LOCAL = 3
TOP_N_GLOBAL = 3


DISCLAIMER = (
    "Rekomendasi merupakan bahan pertimbangan awal berdasarkan pola "
    "prediksi model dan penelitian terdahulu. Nilai SHAP menjelaskan "
    "kontribusi fitur terhadap output model, bukan hubungan sebab-akibat. "
    "Efektivitas tindakan yang disarankan belum diuji pada perusahaan "
    "telekomunikasi."
)


# =========================================================
# DASAR PENELITIAN DAN ATURAN REKOMENDASI
# =========================================================

RECOMMENDATION_RULES = {
    "Frequency of use": {
        "judul": "Evaluasi frekuensi penggunaan pelanggan",
        "saran": (
            "Perusahaan dapat memprioritaskan pemeriksaan pelanggan "
            "dengan frekuensi penggunaan rendah dan hasil prediksi "
            "churn yang tinggi. Pemeriksaan dapat diarahkan pada "
            "kesesuaian paket dengan kebutuhan pelanggan. Penawaran "
            "layanan yang disesuaikan dapat dipertimbangkan setelah "
            "kebutuhan pelanggan dievaluasi."
        ),
        "alasan": (
            "Frekuensi penggunaan merupakan salah satu atribut dengan "
            "kontribusi absolut rata-rata tertinggi. Pada hasil penelitian, "
            "nilai atribut yang rendah cenderung memberikan kontribusi "
            "positif terhadap prediksi Churn."
        ),
        "batasan": (
            "Nilai frekuensi penggunaan tidak menjelaskan alasan pelanggan "
            "menggunakan layanan dengan intensitas tertentu. Data satu "
            "periode juga tidak cukup untuk menyimpulkan perubahan "
            "perilaku penggunaan dari waktu ke waktu."
        ),
        "sumber": ["Zdziebko et al. (2024)"],
        "dasar_penelitian": (
            "Zdziebko et al. (2024) membahas aktivitas dan perubahan "
            "penggunaan layanan panggilan sebagai informasi yang relevan "
            "dalam identifikasi kecenderungan churn serta penggunaan "
            "penawaran yang disesuaikan dengan preferensi pelanggan "
            "sebagai tindakan retensi."
        ),
    },
    "Call  Failure": {
        "judul": "Pemeriksaan riwayat panggilan gagal",
        "saran": (
            "Perusahaan dapat memeriksa catatan kegagalan panggilan "
            "untuk mengidentifikasi kemungkinan gangguan teknis atau "
            "jaringan. Apabila gangguan terkonfirmasi, tindak lanjut "
            "dapat dilakukan melalui perbaikan teknis dan komunikasi "
            "yang jelas kepada pelanggan. Permintaan maaf atau "
            "kompensasi dapat dipertimbangkan sesuai kondisi gangguan "
            "dan kebijakan penyedia layanan."
        ),
        "alasan": (
            "Jumlah panggilan gagal memiliki kontribusi positif terhadap "
            "output prediksi Churn pada observasi ini. Pada interpretasi "
            "global, nilai atribut yang tinggi cenderung memberikan "
            "kontribusi positif terhadap prediksi Churn."
        ),
        "batasan": (
            "Dataset hanya mencatat jumlah panggilan gagal, tanpa "
            "informasi penyebab, lokasi, waktu kejadian, atau sumber "
            "gangguan. Nilai ini tidak secara langsung membuktikan "
            "adanya gangguan jaringan."
        ),
        "sumber": [
            "Ribeiro et al. (2024)",
            "Major & Williams (2026)",
        ],
        "dasar_penelitian": (
            "Ribeiro et al. (2024) mengidentifikasi kualitas layanan "
            "jaringan sebagai aspek yang berkaitan dengan perpindahan "
            "pelanggan, tetapi menjelaskan bahwa tingkat call failure "
            "tidak selalu menunjukkan pengaruh signifikan terhadap churn. "
            "Major & Williams (2026) membahas pemulihan layanan melalui "
            "respons cepat, penjelasan masalah, permintaan maaf, dan "
            "kompensasi setelah terjadi kegagalan layanan."
        ),
    },
    "Seconds of Use": {
        "judul": "Evaluasi durasi penggunaan layanan",
        "saran": (
            "Perusahaan dapat memprioritaskan pemeriksaan pelanggan "
            "dengan durasi penggunaan rendah dan hasil prediksi churn "
            "yang tinggi. Evaluasi dapat dilakukan terhadap kebutuhan "
            "penggunaan dan kesesuaian paket pelanggan. Penyesuaian "
            "paket atau penawaran layanan dapat dipertimbangkan "
            "berdasarkan hasil evaluasi tersebut."
        ),
        "alasan": (
            "Durasi penggunaan merupakan salah satu atribut dengan "
            "kontribusi absolut rata-rata tertinggi. Pada hasil penelitian, "
            "nilai atribut yang rendah cenderung memberikan kontribusi "
            "positif terhadap prediksi Churn."
        ),
        "batasan": (
            "Durasi penggunaan tidak menjelaskan kebutuhan, kepuasan, "
            "atau alasan pelanggan menggunakan layanan. Data satu "
            "periode juga tidak cukup untuk menyimpulkan perubahan "
            "perilaku penggunaan dari waktu ke waktu."
        ),
        "sumber": [
            "Zdziebko et al. (2024)",
            "Abdelhady & Mohamed (2025)",
        ],
        "dasar_penelitian": (
            "Zdziebko et al. (2024) menggunakan informasi durasi dan "
            "aktivitas panggilan dalam pemodelan churn serta membahas "
            "penyesuaian penawaran berdasarkan kebutuhan pelanggan. "
            "Abdelhady & Mohamed (2025) mengidentifikasi total durasi "
            "penggunaan layanan sebagai atribut penting dalam pemodelan "
            "churn dan membahas penyesuaian layanan dalam strategi retensi."
        ),
    },
}


# =========================================================
# SHAP UTILITIES
# =========================================================


def get_shap_matrix(explanation: Any) -> np.ndarray:
    """
    Mengubah output SHAP menjadi matriks observasi x fitur.

    Untuk output tiga dimensi, nilai SHAP kelas churn (kelas 1)
    digunakan apabila dimensi terakhir menunjukkan kelas.
    """

    values = np.asarray(
        explanation.values if hasattr(explanation, "values") else explanation,
        dtype=float,
    )

    if values.ndim == 3:
        if values.shape[-1] == 2:
            values = values[:, :, 1]
        elif values.shape[-1] == 1:
            values = values[:, :, 0]
        else:
            raise ValueError("Dimensi kelas pada output SHAP tidak dikenali.")

    if values.ndim != 2:
        raise ValueError("Matriks SHAP harus berbentuk observasi x fitur.")

    if not np.isfinite(values).all():
        raise ValueError("Nilai SHAP mengandung angka yang tidak valid.")

    return values


def _validate_data(data: pd.DataFrame) -> None:
    if list(data.columns) != FEATURES:
        raise ValueError("Nama atau urutan kolom tidak sesuai dengan fitur model.")


def _format_value(value: Any) -> str:
    if isinstance(value, (int, np.integer)):
        return str(int(value))

    if isinstance(value, (float, np.floating)):
        return f"{float(value):g}"

    return str(value)


def _driver(
    feature: str,
    value: Any,
    shap_value: float,
) -> dict:
    return {
        "fitur": FEATURE_LABELS.get(feature, feature),
        "nilai": _format_value(value),
        "shap": float(shap_value),
    }


# =========================================================
# LOCAL INTERPRETATION
# =========================================================


def local_recommendations(
    row: pd.Series,
    shap_row: np.ndarray,
) -> dict:
    """
    Menghasilkan rekomendasi lokal untuk observasi yang diprediksi churn.

    Aturan:
    - Hanya menggunakan tiga fitur yang dibahas dalam Tabel 4.9.
    - Hanya fitur dengan kontribusi SHAP positif yang direkomendasikan.
    - Call Failure harus memiliki nilai lebih dari nol.
    - Urutan rekomendasi berdasarkan kontribusi SHAP positif.
    """

    shap_row = np.asarray(shap_row, dtype=float)

    if shap_row.ndim != 1 or len(shap_row) != len(FEATURES):
        raise ValueError("Jumlah nilai SHAP tidak sesuai dengan jumlah fitur model.")

    if not np.isfinite(shap_row).all():
        raise ValueError("Nilai SHAP mengandung angka yang tidak valid.")

    contribution = dict(zip(FEATURES, shap_row))
    recommendations = []

    for feature, rule in RECOMMENDATION_RULES.items():

        shap_value = float(contribution[feature])
        feature_value = row[feature]

        # Rekomendasi lokal hanya dibuat untuk kontribusi positif.
        if shap_value <= 0:
            continue

        # Call Failure tidak relevan jika tidak ada panggilan gagal.
        if feature == "Call  Failure" and float(feature_value) <= 0:
            continue

        recommendations.append(
            {
                "judul": rule["judul"],
                "saran": rule["saran"],
                "alasan": rule["alasan"],
                "batasan": rule["batasan"],
                "dasar_penelitian": rule["dasar_penelitian"],
                "sumber": rule["sumber"],
                "drivers": [
                    _driver(
                        feature,
                        feature_value,
                        shap_value,
                    )
                ],
                "skor": shap_value,
            }
        )

    recommendations.sort(
        key=lambda item: item["skor"],
        reverse=True,
    )

    return {
        "rekomendasi": recommendations[:MAX_LOCAL],
        "disclaimer": DISCLAIMER,
    }


# =========================================================
# GLOBAL INTERPRETATION
# =========================================================


def global_feature_summary(
    data: pd.DataFrame,
    shap_matrix: np.ndarray,
) -> pd.DataFrame:
    """
    Menghitung peringkat kontribusi global berdasarkan Mean |SHAP|.
    """

    _validate_data(data)

    shap_matrix = np.asarray(shap_matrix, dtype=float)

    if shap_matrix.ndim != 2:
        raise ValueError("Matriks SHAP global harus berbentuk observasi x fitur.")

    if shap_matrix.shape != (len(data), len(FEATURES)):
        raise ValueError(
            "Dimensi matriks SHAP tidak sesuai dengan data dan fitur model."
        )

    if not np.isfinite(shap_matrix).all():
        raise ValueError("Matriks SHAP mengandung angka yang tidak valid.")

    mean_abs_shap = np.mean(
        np.abs(shap_matrix),
        axis=0,
    )

    summary = pd.DataFrame(
        {
            "Fitur": [FEATURE_LABELS.get(feature, feature) for feature in FEATURES],
            "Mean |SHAP|": mean_abs_shap,
            "feature_key": FEATURES,
        }
    )

    summary = summary.sort_values(
        "Mean |SHAP|",
        ascending=False,
    ).reset_index(drop=True)

    summary.insert(
        0,
        "Peringkat",
        np.arange(1, len(summary) + 1),
    )

    return summary


def global_recommendations(
    summary: pd.DataFrame,
    top_n: int = TOP_N_GLOBAL,
) -> list:
    """
    Membuat rekomendasi global berdasarkan peringkat Mean |SHAP|.

    Mean |SHAP| digunakan untuk menentukan prioritas fitur,
    bukan untuk menyimpulkan arah pengaruh fitur.
    """

    recommendations = []

    # Batasi rekomendasi pada tiga fitur yang memiliki dasar penelitian.
    eligible = summary[
        summary["feature_key"].isin(RECOMMENDATION_RULES.keys())
    ].sort_values(
        "Mean |SHAP|",
        ascending=False,
    )

    for _, row in eligible.head(top_n).iterrows():

        feature = row["feature_key"]
        rule = RECOMMENDATION_RULES[feature]

        recommendations.append(
            {
                "peringkat": int(row["Peringkat"]),
                "fitur": row["Fitur"],
                "mean_abs_shap": float(row["Mean |SHAP|"]),
                "judul": rule["judul"],
                "saran": rule["saran"],
                "batasan": rule["batasan"],
                "dasar_penelitian": rule["dasar_penelitian"],
                "sumber": rule["sumber"],
            }
        )

    return recommendations
