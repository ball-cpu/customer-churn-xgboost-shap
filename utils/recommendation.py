from typing import Any

import numpy as np
import pandas as pd

from utils.constants import FEATURES, FEATURE_LABELS

MAX_LOCAL = 3
TOP_N_GLOBAL = 3


DISCLAIMER = (
    "Rekomendasi merupakan bahan pertimbangan awal berdasarkan pola "
    "prediksi model. Nilai SHAP menjelaskan kontribusi fitur terhadap "
    "output model, bukan hubungan sebab-akibat. Efektivitas tindakan "
    "yang disarankan belum diuji pada perusahaan telekomunikasi."
)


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


def local_recommendations(
    row: pd.Series,
    shap_row: np.ndarray,
) -> dict:
    """
    Menghasilkan saran tindak lanjut berdasarkan kontribusi SHAP
    positif pada satu observasi yang diprediksi churn.

    Tidak menggunakan Spearman atau ambang kontribusi buatan.
    """

    shap_row = np.asarray(shap_row, dtype=float)

    if shap_row.ndim != 1 or len(shap_row) != len(FEATURES):
        raise ValueError("Jumlah nilai SHAP tidak sesuai dengan jumlah fitur model.")

    if not np.isfinite(shap_row).all():
        raise ValueError("Nilai SHAP mengandung angka yang tidak valid.")

    contribution = dict(zip(FEATURES, shap_row))

    recommendations = []

    # =====================================================
    # 1. AKTIVITAS PENGGUNAAN
    # =====================================================

    usage_features = (
        "Frequency of use",
        "Seconds of Use",
    )

    usage_drivers = [
        _driver(
            feature,
            row[feature],
            contribution[feature],
        )
        for feature in usage_features
        if contribution[feature] > 0
    ]

    if usage_drivers:

        positive_score = sum(item["shap"] for item in usage_drivers)

        recommendations.append(
            {
                "judul": ("Evaluasi pola aktivitas dan kesesuaian layanan pelanggan"),
                "saran": (
                    "Perusahaan dapat meninjau pola frekuensi panggilan "
                    "dan durasi penggunaan pelanggan dengan membandingkannya "
                    "terhadap kelompok pelanggan yang memiliki karakteristik "
                    "serupa. Hasil peninjauan tersebut dapat menjadi "
                    "pertimbangan untuk mengevaluasi kesesuaian layanan "
                    "dengan kebutuhan pelanggan."
                ),
                "alasan": (
                    "Fitur aktivitas penggunaan memberikan kontribusi "
                    "positif terhadap output prediksi churn pada observasi ini."
                ),
                "batasan": (
                    "Nilai SHAP tidak membuktikan bahwa rendahnya aktivitas "
                    "penggunaan menyebabkan churn. Dataset juga tidak "
                    "menyediakan riwayat perubahan penggunaan pelanggan "
                    "dari waktu ke waktu."
                ),
                "drivers": usage_drivers,
                "skor": float(positive_score),
            }
        )

    # =====================================================
    # 2. PANGGILAN GAGAL
    # =====================================================

    call_failure = "Call  Failure"

    if row[call_failure] > 0 and contribution[call_failure] > 0:

        recommendations.append(
            {
                "judul": ("Evaluasi riwayat panggilan gagal pelanggan"),
                "saran": (
                    "Perusahaan dapat menjadikan jumlah panggilan gagal "
                    "sebagai indikator untuk meninjau catatan penggunaan "
                    "dan informasi operasional yang relevan. Apabila "
                    "terdapat pola kegagalan berulang yang terkonfirmasi, "
                    "hasil pemeriksaan dapat menjadi bahan evaluasi "
                    "bagi bagian terkait."
                ),
                "alasan": (
                    "Jumlah panggilan gagal memiliki kontribusi positif "
                    "terhadap output prediksi churn pada observasi ini."
                ),
                "batasan": (
                    "Dataset hanya mencatat jumlah panggilan gagal, "
                    "tanpa informasi penyebab, lokasi, waktu kejadian, "
                    "atau sumber gangguan."
                ),
                "drivers": [
                    _driver(
                        call_failure,
                        row[call_failure],
                        contribution[call_failure],
                    )
                ],
                "skor": float(contribution[call_failure]),
            }
        )

    # =====================================================
    # 3. KELUHAN PELANGGAN
    # =====================================================

    complains = "Complains"

    if row[complains] == 1 and contribution[complains] > 0:

        recommendations.append(
            {
                "judul": ("Penanganan dan penyelesaian keluhan pelanggan"),
                "saran": (
                    "Perusahaan dapat memberikan perhatian terhadap "
                    "catatan keluhan pelanggan dengan meninjau status "
                    "penanganan dan memastikan keluhan yang tercatat "
                    "telah memperoleh tindak lanjut. Informasi hasil "
                    "penanganan juga dapat menjadi bahan evaluasi "
                    "dalam menjaga hubungan dengan pelanggan."
                ),
                "alasan": (
                    "Keberadaan keluhan memberikan kontribusi positif "
                    "terhadap output prediksi churn pada observasi ini."
                ),
                "batasan": (
                    "Dataset hanya mencatat keberadaan keluhan, "
                    "bukan isi, tingkat urgensi, status penyelesaian, "
                    "atau penyebab keluhan."
                ),
                "drivers": [
                    _driver(
                        complains,
                        row[complains],
                        contribution[complains],
                    )
                ],
                "skor": float(contribution[complains]),
            }
        )

    # Urutkan berdasarkan jumlah kontribusi SHAP positif.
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

GLOBAL_RECOMMENDATION_RULES = {
    "Frequency of use": {
        "judul": "Pemantauan frekuensi penggunaan pelanggan",
        "saran": (
            "Perusahaan dapat menggunakan frekuensi penggunaan sebagai "
            "indikator untuk memantau pola aktivitas pelanggan. Hasil "
            "pemantauan dapat dibandingkan dengan kelompok pelanggan "
            "yang memiliki karakteristik serupa sebagai bahan evaluasi "
            "hubungan penggunaan layanan."
        ),
        "batasan": (
            "Nilai frekuensi penggunaan tidak menjelaskan alasan "
            "pelanggan menggunakan layanan dengan intensitas tertentu."
        ),
    },
    "Call  Failure": {
        "judul": "Evaluasi indikator panggilan gagal",
        "saran": (
            "Perusahaan dapat memberikan perhatian pada pola panggilan "
            "gagal dan menggunakannya sebagai salah satu indikator "
            "evaluasi operasional. Pemeriksaan lebih lanjut memerlukan "
            "catatan teknis yang tidak tersedia dalam dataset penelitian."
        ),
        "batasan": (
            "Jumlah panggilan gagal tidak secara langsung menunjukkan "
            "penyebab kegagalan atau membuktikan adanya gangguan jaringan."
        ),
    },
    "Seconds of Use": {
        "judul": "Pemantauan durasi penggunaan layanan",
        "saran": (
            "Perusahaan dapat meninjau durasi penggunaan sebagai "
            "indikator pola aktivitas pelanggan. Informasi tersebut "
            "dapat dipertimbangkan bersama frekuensi penggunaan dan "
            "karakteristik pelanggan lain untuk mengevaluasi kesesuaian "
            "layanan."
        ),
        "batasan": (
            "Durasi penggunaan tidak menjelaskan kebutuhan, kepuasan, "
            "atau alasan pelanggan menggunakan layanan."
        ),
    },
    "Complains": {
        "judul": "Evaluasi keberadaan keluhan pelanggan",
        "saran": (
            "Perusahaan dapat menggunakan keberadaan keluhan sebagai "
            "indikator untuk meninjau proses pencatatan dan penanganan "
            "keluhan pelanggan berdasarkan informasi operasional yang "
            "tersedia."
        ),
        "batasan": (
            "Dataset hanya mencatat ada atau tidaknya keluhan, tanpa "
            "menyediakan isi dan status penyelesaiannya."
        ),
    },
    "Frequency of SMS": {
        "judul": "Pemantauan aktivitas penggunaan SMS",
        "saran": (
            "Perusahaan dapat meninjau frekuensi penggunaan SMS "
            "sebagai bagian dari gambaran aktivitas pelanggan bersama "
            "indikator penggunaan layanan lainnya."
        ),
        "batasan": (
            "Frekuensi SMS tidak menjelaskan alasan atau kebutuhan "
            "pelanggan dalam menggunakan layanan pesan."
        ),
    },
    "Distinct Called Numbers": {
        "judul": "Evaluasi pola nomor tujuan pelanggan",
        "saran": (
            "Perusahaan dapat mempertimbangkan jumlah nomor tujuan unik "
            "sebagai salah satu gambaran pola komunikasi pelanggan "
            "bersama frekuensi dan durasi penggunaan."
        ),
        "batasan": (
            "Jumlah nomor tujuan unik tidak menjelaskan identitas "
            "penerima maupun tujuan komunikasi pelanggan."
        ),
    },
    "Subscription  Length": {
        "judul": "Evaluasi kelompok masa berlangganan",
        "saran": (
            "Perusahaan dapat menggunakan lama berlangganan untuk "
            "mengelompokkan pelanggan berdasarkan durasi hubungan "
            "berlangganan dan membandingkan pola kontribusi fitur "
            "pada setiap kelompok."
        ),
        "batasan": (
            "Lama berlangganan tidak secara langsung menunjukkan "
            "tingkat kepuasan atau loyalitas pelanggan."
        ),
    },
}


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
    Membuat saran global dari fitur dengan Mean |SHAP| tertinggi.
    """

    recommendations = []

    for _, row in summary.head(top_n).iterrows():

        feature = row["feature_key"]

        rule = GLOBAL_RECOMMENDATION_RULES.get(feature)

        if rule is None:

            continue

        recommendations.append(
            {
                "peringkat": int(row["Peringkat"]),
                "fitur": row["Fitur"],
                "mean_abs_shap": float(row["Mean |SHAP|"]),
                "judul": rule["judul"],
                "saran": rule["saran"],
                "batasan": rule["batasan"],
            }
        )

    return recommendations
