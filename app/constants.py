"""
================================================================================
constants.py
Berisi semua kamus/mapping label kategorikal untuk dropdown form input.
Digunakan oleh sections/ dan database.py agar tidak ada duplikasi data.
================================================================================
"""

# ── Status Pernikahan ─────────────────────────────────────────────────────────
MARITAL_STATUS = {
    1: "Lajang",
    2: "Menikah",
    3: "Duda/Janda",
    4: "Cerai",
    5: "Facto Union",
    6: "Legal Separation",
}

# ── Jalur Pendaftaran Masuk ───────────────────────────────────────────────────
APPLICATION_MODE = {
    1:  "1st phase – general contingent",
    2:  "Ordinance No. 612/93",
    5:  "1st phase – special contingent (Azores Island)",
    7:  "Holders of other higher courses",
    10: "Ordinance No. 854-B/99",
    15: "International student (bachelor)",
    16: "1st phase – special contingent (Madeira Island)",
    17: "2nd phase – general contingent",
    18: "3rd phase – general contingent",
    26: "Ordinance No. 533-A/99, item b2) (Different Plan)",
    27: "Ordinance No. 533-A/99, item b3 (Other Institution)",
    39: "Over 23 years old",
    42: "Transfer",
    43: "Change of course",
    44: "Technological specialization diploma holders",
    51: "Change of institution/course",
    53: "Short cycle diploma holders",
    57: "Change of institution/course (International)",
}

# ── Program Studi ─────────────────────────────────────────────────────────────
COURSE = {
    33:   "Biofuel Production Technologies",
    171:  "Animation and Multimedia Design",
    8014: "Social Service (evening attendance)",
    9003: "Agronomy",
    9070: "Communication Design",
    9085: "Veterinary Nursing",
    9119: "Informatics Engineering",
    9130: "Equinculture",
    9147: "Management",
    9238: "Social Service",
    9254: "Tourism",
    9500: "Nursing",
    9556: "Oral Hygiene",
    9670: "Advertising and Marketing Management",
    9773: "Journalism and Communication",
    9853: "Basic Education",
    9991: "Management (evening attendance)",
}

# ── Kualifikasi Pendidikan Sebelumnya ─────────────────────────────────────────
PREV_QUALIFICATION = {
    1:  "Secondary education",
    2:  "Higher education – bachelor's degree",
    3:  "Higher education – degree",
    4:  "Higher education – master's",
    5:  "Higher education – doctorate",
    6:  "Frequency of higher education",
    9:  "12th year – not completed",
    10: "11th year – not completed",
    12: "Other – 11th year",
    14: "10th year",
    15: "10th year – not completed",
    19: "Basic education 3rd cycle",
    38: "Basic education 2nd cycle",
    39: "Technological specialization",
    40: "Higher education – degree (1st cycle)",
    42: "Professional higher tech course",
    43: "Higher education – master (2nd cycle)",
}

# ── Kewarganegaraan ───────────────────────────────────────────────────────────
NATIONALITY = {
    1:   "Portuguese",
    2:   "German",
    6:   "Spanish",
    11:  "Italian",
    13:  "Dutch",
    14:  "English",
    17:  "Lithuanian",
    21:  "Angolan",
    22:  "Cape Verdean",
    24:  "Guinean",
    25:  "Mozambican",
    26:  "Santomean",
    32:  "Turkish",
    41:  "Brazilian",
    62:  "Romanian",
    100: "Moldova",
    101: "Mexican",
    103: "Ukrainian",
    105: "Russian",
    108: "Cuban",
    109: "Colombian",
}

# ── Tingkat Pendidikan (untuk Ibu & Ayah) ────────────────────────────────────
QUALIFICATION_LEVEL = {
    1:  "Secondary Education",
    2:  "Higher Ed. – Bachelor",
    3:  "Higher Ed. – Degree",
    4:  "Higher Ed. – Master",
    5:  "Higher Ed. – Doctorate",
    6:  "Frequency of Higher Ed.",
    9:  "12th Year (not completed)",
    10: "11th Year (not completed)",
    11: "7th Year (Old)",
    12: "Other – 11th Year",
    14: "10th Year",
    18: "General Commerce Course",
    19: "Basic Ed. 3rd Cycle",
    22: "Technical-Professional Course",
    26: "7th Year of Schooling",
    27: "2nd Cycle of Basic Ed.",
    29: "9th Year – not completed",
    30: "8th Year",
    34: "Unknown",
    35: "Can't Read or Write",
    36: "Can Read Without 4th Year",
    37: "Basic Ed. 1st Cycle (4th Year)",
    38: "Basic Ed. 2nd Cycle (6th Year)",
    39: "Tech. Specialization",
    40: "Higher Ed. 1st Cycle",
    41: "Specialized Higher Studies",
    42: "Professional Higher Tech.",
    43: "Higher Ed. Master (2nd Cycle)",
    44: "Higher Ed. Doctorate (3rd Cycle)",
}

# ── Pekerjaan (untuk Ibu & Ayah) ─────────────────────────────────────────────
OCCUPATION = {
    0:   "Student",
    1:   "Legislative/Executive Rep.",
    2:   "Intellectual & Scientific",
    3:   "Intermediate Technician",
    4:   "Administrative staff",
    5:   "Personal Services & Security",
    6:   "Farmers & Fishers",
    7:   "Industry & Construction Workers",
    8:   "Machine Operators",
    9:   "Unskilled Workers",
    10:  "Armed Forces",
    90:  "Other",
    99:  "Blank",
    122: "Health professionals",
    123: "Teachers",
    125: "ICT Specialists",
    131: "Mid-level science & engineering",
    132: "Mid-level health tech.",
    134: "Mid-level legal & social",
    141: "Secretaries & data processing",
    143: "Finance & accounting",
    144: "Other administrative support",
    151: "Personal service workers",
    152: "Sellers",
    153: "Personal care workers",
    171: "Skilled construction",
    173: "Skilled manufacturing",
    175: "Skilled food processing",
    191: "Cleaning workers",
    192: "Unskilled agriculture",
    193: "Unskilled manufacturing & transport",
    194: "Meal preparation",
}


def get_idx(options, value):
    """Helper: dapatkan index dari value dalam list options (untuk st.selectbox)."""
    ks = list(options)
    return ks.index(value) if value in ks else 0
