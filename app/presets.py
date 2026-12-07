"""
================================================================================
presets.py
Data contoh mahasiswa (36 fitur) untuk keperluan demo presentasi.
Digunakan pada form Tambah Mahasiswa Baru agar bisa diisi otomatis 1 klik.
================================================================================
"""

# Data mahasiswa BERISIKO TINGGI
# Sumber: model/sample_prediction_output.json (kasus nyata dari test set)
# Profil: usia 49 tahun, menunggak UKT, punya hutang, nilai akademik rendah
HIGH_RISK_PRESET = {
    # A. Demografi
    "marital_status":            2,      # Menikah
    "nationality":               1,      # Portuguese
    "gender":                    1,      # Laki-laki
    "age_at_enrollment":         49,     # Usia dewasa (faktor risiko tinggi)
    "displaced":                 0,
    "international":             0,

    # B. Sosial-Ekonomi & Finansial
    "mothers_qual":              1,
    "fathers_qual":              3,
    "mothers_occ":               4,
    "fathers_occ":               2,
    "educational_special_needs": 0,
    "debtor":                    1,      # PUNYA TUNGGAKAN/HUTANG
    "tuition_fees":              0,      # UKT TIDAK LUNAS
    "scholarship_holder":        0,      # Tidak ada beasiswa
    "unemployment_rate":         8.9,
    "inflation_rate":            1.4,
    "gdp":                       3.51,

    # C. Admisi
    "application_mode":          39,     # Over 23 years old
    "application_order":         1,
    "course":                    9003,   # Agronomy
    "daytime_attendance":        1,
    "prev_qualification":        1,
    "prev_qual_grade":           111.0,
    "admission_grade":           162.4,

    # D1. Akademik Semester 1
    "cu1_credited":              4,
    "cu1_enrolled":              12,
    "cu1_evaluations":           16,
    "cu1_approved":              5,      # Hanya lulus 5 dari 12 MK
    "cu1_grade":                 11.6,   # Nilai rendah (di bawah 12)
    "cu1_no_eval":               0,

    # D2. Akademik Semester 2
    "cu2_credited":              2,
    "cu2_enrolled":              7,
    "cu2_evaluations":           7,
    "cu2_approved":              5,      # Lulus sedikit
    "cu2_grade":                 11.2,   # Nilai rendah
    "cu2_no_eval":               0,
}

# Data mahasiswa AMAN / BERPRESTASI
# Profil: usia 19 tahun, beasiswa, UKT lunas, nilai akademik tinggi
LOW_RISK_PRESET = {
    # A. Demografi
    "marital_status":            1,      # Lajang
    "nationality":               1,
    "gender":                    0,      # Perempuan
    "age_at_enrollment":         19,     # Usia ideal mahasiswa baru
    "displaced":                 0,
    "international":             0,

    # B. Sosial-Ekonomi & Finansial
    "mothers_qual":              2,
    "fathers_qual":              3,
    "mothers_occ":               4,
    "fathers_occ":               2,
    "educational_special_needs": 0,
    "debtor":                    0,      # Tidak ada hutang
    "tuition_fees":              1,      # UKT LUNAS tepat waktu
    "scholarship_holder":        1,      # Penerima beasiswa
    "unemployment_rate":         10.8,
    "inflation_rate":            1.4,
    "gdp":                       1.74,

    # C. Admisi
    "application_mode":          1,
    "application_order":         1,
    "course":                    9500,   # Nursing
    "daytime_attendance":        1,
    "prev_qualification":        1,
    "prev_qual_grade":           160.0,
    "admission_grade":           155.0,

    # D1. Akademik Semester 1
    "cu1_credited":              0,
    "cu1_enrolled":              6,
    "cu1_evaluations":           8,
    "cu1_approved":              6,      # Lulus SEMUA MK
    "cu1_grade":                 14.5,   # Nilai tinggi
    "cu1_no_eval":               0,

    # D2. Akademik Semester 2
    "cu2_credited":              0,
    "cu2_enrolled":              6,
    "cu2_evaluations":           8,
    "cu2_approved":              6,      # Lulus SEMUA MK
    "cu2_grade":                 14.8,   # Nilai tinggi, naik dari sem 1
    "cu2_no_eval":               0,
}
