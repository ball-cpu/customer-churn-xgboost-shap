"""
Mesin rekomendasi berbasis aturan (rule-based).

Modul membaca hasil prediksi dan nilai SHAP dari model XGBoost.
Modul tidak mengubah model, dataset, parameter pelatihan, atau metrik
evaluasi penelitian.

Seluruh rekomendasi merupakan bahan evaluasi awal, bukan bukti
hubungan sebab-akibat atau jaminan penurunan customer churn.
"""

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd

from utils.constants import FEATURES, FEATURE_LABELS

# =========================================================
# PARAMETER HEURISTIK
# =========================================================

# Ambang kontribusi SHAP dalam skala output model.
# Nilai ini merupakan ketentuan awal (heuristik), bukan hasil optimasi.
MIN_SHAP_SINGLE = 0.30
MIN_SHAP_GROUP = 0.50

# Maksimal rekomendasi lokal untuk satu pelanggan.
MAX_LOCAL = 3

# Ambang korelasi Spearman untuk membaca kecenderungan arah global.
DIRECTION_THRESHOLD = 0.30

# Minimal observasi untuk menghitung arah global.
MIN_ROWS_DIRECTION = 30

# Jumlah fitur teratas yang ditampilkan pada rekomendasi global.
TOP_N_GLOBAL = 5


# =========================================================
# KLASIFIKASI FITUR
# =========================================================

# Fitur yang dapat menjadi dasar evaluasi operasional.
ACTIONABLE = {
    "Call  Failure",
    "Complains",
    "Charge  Amount",
    "Seconds of Use",
    "Frequency of use",
    "Frequency of SMS",
}

# Fitur yang lebih tepat digunakan sebagai konteks atau segmentasi.
CONTEXT_NOTES = {
    "Subscription  Length": (
        "Lama berlangganan dapat digunakan sebagai dasar segmentasi "
        "untuk memahami karakteristik pelanggan pada setiap tahap "
        "hubungan berlangganan."
    ),
    "Tariff Plan": (
        "Jenis tarif dapat digunakan untuk mengevaluasi kesesuaian "
        "paket dengan karakteristik dan kebutuhan penggunaan pelanggan."
    ),
    "Status": (
        "Status pelanggan perlu diperiksa berdasarkan kondisi akun "
        "aktual sebelum menentukan tindak lanjut."
    ),
    "Age": (
        "Usia dapat digunakan sebagai informasi segmentasi karakteristik "
        "pelanggan, bukan sebagai dasar perlakuan diskriminatif."
    ),
    "Customer Value": (
        "Customer Value dapat digunakan sebagai konteks segmentasi "
        "dan pertimbangan prioritas evaluasi. Nilai ini tidak dapat "
        "diubah secara langsung hanya berdasarkan hasil prediksi."
    ),
    "Distinct Called Numbers": (
        "Jumlah nomor tujuan unik dapat digunakan sebagai konteks "
        "pola komunikasi pelanggan. Interpretasinya perlu "
        "mempertimbangkan fitur penggunaan lainnya."
    ),
}

DISCLAIMER = (
    "Rekomendasi merupakan bahan pertimbangan awal berdasarkan pola "
    "prediksi model. Nilai SHAP menjelaskan kontribusi fitur terhadap "
    "output model, bukan hubungan sebab-akibat. Efektivitas tindakan "
    "yang disarankan belum diuji pada perusahaan telekomunikasi."
)


# =========================================================
# ATURAN LOKAL
# =========================================================


@dataclass(frozen=True)
class Rule:
    id: str
    judul: str
    features: tuple
    min_shap: float
    saran: tuple
    alasan: str
    batasan: str
    condition: Optional[Callable[[pd.Series], bool]] = None
    referensi: str = ""


LOCAL_RULES = [
    Rule(
        id="R1",
        judul="Kontribusi aktivitas penggunaan mendorong prediksi churn",
        features=(
            "Frequency of use",
            "Seconds of Use",
            "Frequency of SMS",
        ),
        min_shap=MIN_SHAP_GROUP,
        saran=(
            "Tinjau pola frekuensi dan durasi penggunaan pelanggan "
            "dibandingkan dengan kelompok pelanggan yang memiliki "
            "karakteristik serupa.",
            "Evaluasi kesesuaian layanan atau paket dengan pola "
            "penggunaan pelanggan.",
            "Jika diperlukan, uji penawaran layanan secara terbatas "
            "dan evaluasi hasilnya sebelum diterapkan lebih luas.",
        ),
        alasan=(
            "Secara agregat, kontribusi fitur aktivitas penggunaan "
            "mendorong output model ke arah churn pada pelanggan ini."
        ),
        batasan=(
            "Kontribusi SHAP tidak membuktikan bahwa rendahnya aktivitas "
            "menyebabkan churn. Kondisi dan kebutuhan pelanggan perlu "
            "diperiksa lebih lanjut."
        ),
    ),
    Rule(
        id="R2",
        judul="Panggilan gagal berkontribusi menaikkan prediksi churn",
        features=("Call  Failure",),
        min_shap=MIN_SHAP_SINGLE,
        saran=(
            "Periksa riwayat panggilan gagal dan keluhan layanan "
            "pada pelanggan ini.",
            "Verifikasi kondisi layanan menggunakan data operasional "
            "atau data kualitas jaringan sebelum menentukan tindakan.",
        ),
        alasan=(
            "Kontribusi fitur Call Failure mendorong output model "
            "ke arah churn pada pelanggan ini."
        ),
        batasan=(
            "Hubungan fitur Call Failure dengan churn tidak dapat "
            "langsung ditafsirkan sebagai bukti gangguan jaringan. "
            "Perlu pemeriksaan data operasional lebih lanjut."
        ),
        condition=lambda row: row["Call  Failure"] > 0,
    ),
    Rule(
        id="R3",
        judul="Keluhan pelanggan berkontribusi menaikkan prediksi churn",
        features=("Complains",),
        min_shap=MIN_SHAP_SINGLE,
        saran=(
            "Tinjau status penyelesaian keluhan pelanggan.",
            "Pertimbangkan tindak lanjut oleh tim layanan pelanggan "
            "sesuai jenis dan kondisi keluhan.",
        ),
        alasan=(
            "Fitur Complains berkontribusi mendorong output model "
            "ke arah churn pada pelanggan ini."
        ),
        batasan=(
            "Data yang digunakan hanya menunjukkan keberadaan keluhan. "
            "Isi, tingkat urgensi, dan penyebab keluhan tidak tersedia "
            "dalam fitur model."
        ),
        condition=lambda row: row["Complains"] == 1,
    ),
    Rule(
        id="R4",
        judul="Kontribusi nilai pelanggan dan tingkat tagihan",
        features=(
            "Customer Value",
            "Charge  Amount",
        ),
        min_shap=MIN_SHAP_GROUP,
        saran=(
            "Evaluasi karakteristik nilai pelanggan bersama pola "
            "penggunaan dan kebutuhan layanan.",
            "Tinjau kesesuaian paket atau tingkat biaya dengan "
            "profil penggunaan pelanggan.",
        ),
        alasan=(
            "Secara agregat, fitur Customer Value dan/atau Charge Amount "
            "memberikan kontribusi positif terhadap output churn."
        ),
        batasan=(
            "Customer Value dan Charge Amount tidak boleh langsung "
            "ditafsirkan sebagai penyebab churn. Rumus dan satuan "
            "Customer Value juga tidak dijelaskan secara rinci "
            "dalam dokumentasi dataset."
        ),
    ),
]


# =========================================================
# EKSTRAKSI NILAI SHAP
# =========================================================


def get_shap_matrix(explanation) -> np.ndarray:
    """
    Mengambil matriks nilai SHAP dengan bentuk:
    jumlah_observasi x jumlah_fitur.

    Jika SHAP menghasilkan tiga dimensi, output kelas positif
    dipilih untuk klasifikasi biner.
    """

    values = np.asarray(
        explanation.values if hasattr(explanation, "values") else explanation
    )

    if values.ndim == 3:

        # Format umum: (observasi, fitur, kelas).
        if values.shape[-1] == 2:
            values = values[:, :, 1]

        elif values.shape[-1] == 1:
            values = values[:, :, 0]

        else:
            raise ValueError("Output SHAP memiliki dimensi kelas yang tidak dikenali.")

    if values.ndim != 2:

        raise ValueError(
            "Matriks SHAP harus memiliki dua dimensi " "(observasi x fitur)."
        )

    if not np.isfinite(values).all():

        raise ValueError("Nilai SHAP mengandung angka yang tidak valid.")

    return values


def _validate_feature_columns(data: pd.DataFrame) -> None:
    """Memastikan data memiliki fitur dan urutan sesuai model."""

    if list(data.columns) != FEATURES:

        raise ValueError("Urutan atau nama kolom data tidak sesuai dengan fitur model.")


# =========================================================
# REKOMENDASI LOKAL
# =========================================================


def local_recommendations(
    row: pd.Series,
    shap_row: np.ndarray,
) -> dict:
    """
    Mencocokkan aturan lokal berdasarkan nilai fitur dan SHAP.

    SHAP positif:
        Mendorong output model ke arah churn.

    SHAP negatif:
        Mendorong output model menjauhi churn.
    """

    if len(shap_row) != len(FEATURES):

        raise ValueError("Jumlah nilai SHAP tidak sesuai dengan jumlah fitur model.")

    contribution = {name: float(value) for name, value in zip(FEATURES, shap_row)}

    matched = []

    for rule in LOCAL_RULES:

        # Jumlah kontribusi SHAP dari fitur dalam aturan.
        total = sum(contribution[name] for name in rule.features)

        # Aturan hanya terpenuhi jika kontribusi agregat
        # melewati ambang positif yang telah ditentukan.
        if total < rule.min_shap:
            continue

        # Periksa kondisi nilai fitur jika aturan memilikinya.
        if rule.condition is not None and not rule.condition(row):
            continue

        # Hanya fitur dengan SHAP positif yang dicantumkan
        # sebagai pemicu aturan.
        drivers = [
            (
                FEATURE_LABELS.get(name, name),
                row[name],
                contribution[name],
            )
            for name in rule.features
            if contribution[name] > 0
        ]

        # Jangan tampilkan aturan tanpa pemicu positif.
        if not drivers:
            continue

        matched.append(
            {
                "id": rule.id,
                "judul": rule.judul,
                "saran": list(rule.saran),
                "alasan": rule.alasan,
                "batasan": rule.batasan,
                "referensi": rule.referensi,
                "pemicu": drivers,
                "skor": float(total),
            }
        )

    # Urutkan berdasarkan kontribusi agregat terbesar.
    matched.sort(
        key=lambda item: item["skor"],
        reverse=True,
    )

    # Informasi kontekstual ditampilkan terpisah dari rekomendasi aksi.
    context = []

    for name, note in CONTEXT_NOTES.items():

        if name not in contribution:
            continue

        # Status 2 adalah nonaktif menurut pemetaan input aplikasi.
        if name == "Status":

            if row[name] != 2:
                continue

            if contribution[name] < MIN_SHAP_SINGLE:
                continue

            note = (
                "Status pelanggan tercatat nonaktif dan kontribusinya "
                "mendorong output model ke arah churn. Verifikasi kondisi "
                "akun aktual sebelum menentukan tindak lanjut."
            )

        else:

            if contribution[name] < MIN_SHAP_SINGLE:
                continue

        context.append(
            {
                "fitur": FEATURE_LABELS.get(name, name),
                "catatan": note,
                "shap": float(contribution[name]),
            }
        )

    context.sort(
        key=lambda item: item["shap"],
        reverse=True,
    )

    return {
        "rekomendasi": matched[:MAX_LOCAL],
        "konteks": context,
    }


# =========================================================
# ATURAN GLOBAL
# =========================================================

# Arah yang digunakan sebagai hipotesis pola monotonik:
# "low"  = nilai fitur lebih rendah cenderung berkaitan dengan SHAP positif.
# "high" = nilai fitur lebih tinggi cenderung berkaitan dengan SHAP positif.

GLOBAL_RULES = {
    "Frequency of use": {
        "arah": "low",
        "saran": (
            "Perhatikan kelompok pelanggan dengan frekuensi penggunaan "
            "lebih rendah sebagai salah satu kelompok pantauan."
        ),
        "tindak": (
            "Evaluasi pola penggunaan dan kesesuaian layanan. "
            "Jika diperlukan, uji program peningkatan penggunaan "
            "secara terbatas dan ukur hasilnya."
        ),
    },
    "Seconds of Use": {
        "arah": "low",
        "saran": (
            "Perhatikan kelompok pelanggan dengan durasi penggunaan "
            "lebih rendah sebagai salah satu kelompok pantauan."
        ),
        "tindak": (
            "Evaluasi kesesuaian paket atau layanan dengan pola "
            "durasi penggunaan pelanggan."
        ),
    },
    "Frequency of SMS": {
        "arah": "low",
        "saran": (
            "Gunakan aktivitas SMS yang lebih rendah sebagai sinyal "
            "pendukung dalam pemantauan pelanggan."
        ),
        "tindak": (
            "Gabungkan informasi penggunaan SMS dengan indikator "
            "aktivitas lainnya dan jangan menggunakannya sebagai "
            "satu-satunya dasar tindakan."
        ),
    },
    "Call  Failure": {
        "arah": "high",
        "saran": (
            "Tinjau kelompok pelanggan dengan jumlah panggilan gagal " "lebih tinggi."
        ),
        "tindak": (
            "Verifikasi kondisi layanan menggunakan data operasional. "
            "Pola ini bukan bukti bahwa gangguan jaringan menyebabkan churn."
        ),
    },
    "Complains": {
        "arah": "high",
        "saran": ("Perhatikan kelompok pelanggan yang memiliki keluhan."),
        "tindak": ("Evaluasi proses penanganan keluhan dan status penyelesaiannya."),
    },
    "Charge  Amount": {
        "arah": "low",
        "saran": (
            "Evaluasi karakteristik pelanggan dengan tingkat tagihan "
            "yang lebih rendah."
        ),
        "tindak": (
            "Tinjau kesesuaian paket dengan profil penggunaan pelanggan. "
            "Jangan mengubah biaya hanya berdasarkan hasil prediksi."
        ),
    },
}


DIRECTION_TEXT = {
    "high": (
        "Nilai fitur lebih tinggi cenderung berkaitan "
        "dengan kontribusi SHAP yang lebih positif"
    ),
    "low": (
        "Nilai fitur lebih rendah cenderung berkaitan "
        "dengan kontribusi SHAP yang lebih positif"
    ),
    "mixed": ("Arah hubungan monotonik tidak cukup kuat atau tidak konsisten"),
    "unknown": ("Arah kontribusi tidak dapat ditentukan"),
}


def _direction(
    feature_values: np.ndarray,
    shap_values: np.ndarray,
) -> tuple:
    """
    Menghitung korelasi Spearman nilai fitur dengan nilai SHAP.

    Hasil digunakan sebagai diagnostik kecenderungan monotonik,
    bukan sebagai bukti kausal atau gambaran lengkap hubungan nonlinier.
    """

    if len(feature_values) < MIN_ROWS_DIRECTION:

        return np.nan, "unknown"

    rho = pd.Series(feature_values).corr(
        pd.Series(shap_values),
        method="spearman",
    )

    if pd.isna(rho):

        return np.nan, "unknown"

    if rho >= DIRECTION_THRESHOLD:

        return float(rho), "high"

    if rho <= -DIRECTION_THRESHOLD:

        return float(rho), "low"

    return float(rho), "mixed"


# =========================================================
# RINGKASAN FITUR GLOBAL
# =========================================================


def global_feature_summary(
    data: pd.DataFrame,
    shap_matrix: np.ndarray,
) -> pd.DataFrame:
    """
    Menghasilkan ringkasan global:
    - Mean |SHAP|
    - Korelasi Spearman nilai fitur dengan SHAP
    - Kecenderungan arah kontribusi
    - Kategori keterlaksanaan fitur
    """

    _validate_feature_columns(data)

    if shap_matrix.shape != (len(data), len(FEATURES)):

        raise ValueError(
            "Dimensi matriks SHAP tidak sesuai dengan data yang dianalisis."
        )

    rows = []

    for index, name in enumerate(FEATURES):

        feature_values = data[name].to_numpy(dtype=float)

        feature_shap = shap_matrix[:, index]

        rho, direction_code = _direction(
            feature_values,
            feature_shap,
        )

        rows.append(
            {
                "key": name,
                "Fitur": FEATURE_LABELS.get(name, name),
                "Mean |SHAP|": float(np.abs(feature_shap).mean()),
                "Korelasi nilai-SHAP": rho,
                "kode_arah": direction_code,
                "Arah kontribusi": DIRECTION_TEXT[direction_code],
                "Dapat ditindaklanjuti": ("Ya" if name in ACTIONABLE else "Konteks"),
            }
        )

    summary = pd.DataFrame(rows)

    summary = summary.sort_values(
        "Mean |SHAP|",
        ascending=False,
    )

    summary.insert(
        0,
        "Peringkat",
        range(1, len(summary) + 1),
    )

    return summary.reset_index(drop=True)


# =========================================================
# REKOMENDASI GLOBAL
# =========================================================


def global_recommendations(
    summary: pd.DataFrame,
    top_n: int = TOP_N_GLOBAL,
) -> list:
    """
    Menyusun rekomendasi global berdasarkan fitur dengan
    Mean |SHAP| tertinggi.

    Rekomendasi hanya ditampilkan jika kecenderungan arah
    Spearman sesuai dengan arah yang digunakan oleh aturan.
    """

    output = []

    for _, row in summary.head(top_n).iterrows():

        name = row["key"]

        item = {
            "peringkat": int(row["Peringkat"]),
            "fitur": row["Fitur"],
            "mean_shap": float(row["Mean |SHAP|"]),
            "arah": row["Arah kontribusi"],
            "status": "konteks",
        }

        # Fitur tanpa aturan operasional ditampilkan sebagai konteks.
        if name not in GLOBAL_RULES:

            item["catatan"] = CONTEXT_NOTES.get(
                name,
                (
                    "Fitur ini dapat digunakan sebagai informasi "
                    "kontekstual dalam memahami karakteristik pelanggan."
                ),
            )

            output.append(item)
            continue

        expected_direction = GLOBAL_RULES[name]["arah"]

        observed_direction = row["kode_arah"]

        # Jangan keluarkan saran jika arah tidak sesuai atau tidak jelas.
        if observed_direction != expected_direction:

            item["status"] = "ditahan"

            item["catatan"] = (
                "Arah kontribusi pada data yang dianalisis tidak sesuai "
                "dengan pola yang digunakan oleh aturan rekomendasi. "
                "Saran operasional tidak ditampilkan. Periksa kembali "
                "distribusi fitur dan SHAP Summary Plot."
            )

            output.append(item)
            continue

        item["status"] = "rekomendasi"

        item["saran"] = GLOBAL_RULES[name]["saran"]

        item["tindak"] = GLOBAL_RULES[name]["tindak"]

        output.append(item)

    return output
