FEATURES = [
    "Call  Failure",
    "Complains",
    "Subscription  Length",
    "Charge  Amount",
    "Seconds of Use",
    "Frequency of use",
    "Frequency of SMS",
    "Distinct Called Numbers",
    # "Age Group",
    "Tariff Plan",
    "Status",
    "Age",
    "Customer Value",
]


FEATURE_LABELS = {
    "Call  Failure": "Jumlah Panggilan Gagal",
    "Complains": "Keluhan",
    "Subscription  Length": "Lama Berlangganan",
    "Charge  Amount": "Charge Amount",
    "Seconds of Use": "Durasi Penggunaan",
    "Frequency of use": "Frekuensi Penggunaan",
    "Frequency of SMS": "Frekuensi SMS",
    "Distinct Called Numbers": "Jumlah Nomor Tujuan Unik",
    # "Age Group": "Kelompok Usia",
    "Tariff Plan": "Jenis Tarif",
    "Status": "Status Pelanggan",
    "Age": "Usia",
    "Customer Value": "Customer Value",
}


MODEL_METRICS = {
    "Accuracy": 94.91,
    "Precision": 78.30,
    "Recall": 93.26,
    "F1-Score": 85.13,
}


DATASET_INFO = {
    "name": "Iranian Churn Dataset",
    "instances_initial": 3150,
    "duplicates_removed": 300,
    "instances_modeling": 2850,
    "features": 12,
    "doi": "10.24432/C5JW3Z",
    "url": "https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset",
    "doi_url": "https://doi.org/10.24432/C5JW3Z",
}


MODEL_INFO = {
    "trees": 200,
    "max_depth": 5,
    "learning_rate": 0.1,
}
