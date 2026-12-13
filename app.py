import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

KATEGORI = ["BusinessTravel", "Department", "EducationField", "JobRole", "MaritalStatus"]
UTAMA = ["Age", "MonthlyIncome", "TotalWorkingYears", "NumCompaniesWorked", "YearsAtCompany",
         "OverTime", "JobRole", "MaritalStatus", "StockOptionLevel", "JobSatisfaction",
         "EnvironmentSatisfaction", "RelationshipSatisfaction", "WorkLifeBalance"]

def fitur(d):
    d = d.copy()
    d["AvgYearsPerCompany"] = d.TotalWorkingYears / (d.NumCompaniesWorked + 1)
    d["TenureRatio"] = d.YearsAtCompany / (d.TotalWorkingYears + 1)
    d["IncomePerAge"] = d.MonthlyIncome / d.Age
    d["AvgSatisfaction"] = d[["EnvironmentSatisfaction", "JobSatisfaction",
                              "RelationshipSatisfaction", "WorkLifeBalance"]].mean(axis=1)
    d["OverTime"] = d.OverTime.map({"Yes": 1, "No": 0})
    d["Gender"] = d.Gender.map({"Male": 0, "Female": 1})
    return d

@st.cache_resource
def latih():
    asli = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")
    asli = asli.drop(columns=["EmployeeCount", "StandardHours", "Over18", "EmployeeNumber"])
    y = (asli.pop("Attrition") == "Yes").astype(int)
    X = pd.get_dummies(fitur(asli), columns=KATEGORI, drop_first=True)
    X_latih, X_uji, y_latih, y_uji = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=10,
                                   max_features="sqrt", class_weight="balanced", random_state=42)
    model.fit(X_latih, y_latih)
    cm = confusion_matrix(y_uji, model.predict_proba(X_uji)[:, 1] >= 0.5)
    return model, asli, X.columns, cm

model, data, kolom, cm = latih()

st.title("Prediksi Risiko Pengunduran Diri Karyawan")
st.caption("Random Forest, dataset IBM HR Analytics (data fiktif). Untuk penapisan awal, bukan dasar keputusan.")

def masukan(nama, wadah):
    s = data[nama]
    if not pd.api.types.is_numeric_dtype(s):
        pilihan = sorted(s.unique())
        return wadah.selectbox(nama, pilihan, index=pilihan.index(s.mode()[0]))
    return wadah.number_input(nama, int(s.min()), int(s.max()), int(s.median()))

with st.form("data"):
    kiri, kanan = st.columns(2)
    nilai = {n: masukan(n, kiri if i % 2 == 0 else kanan) for i, n in enumerate(UTAMA)}
    with st.expander("Data lainnya (sudah diisi nilai tengah)"):
        for n in data.columns:
            if n not in UTAMA:
                nilai[n] = masukan(n, st)
    kirim = st.form_submit_button("Prediksi")

if kirim:
    x = pd.get_dummies(fitur(pd.DataFrame([nilai])), columns=KATEGORI).reindex(columns=kolom, fill_value=0)
    skor = model.predict_proba(x)[0, 1]
    st.metric("Skor risiko keluar", f"{skor:.0%}")
    if skor >= 0.5:
        st.error("Berisiko keluar")
    else:
        st.success("Cenderung bertahan")

with st.expander("Kinerja model pada data uji"):
    tn, fp, fn, tp = cm.ravel()
    st.write(f"Terdeteksi {tp} dari {tp + fn} karyawan yang keluar. Salah ditandai {fp} dari {tn + fp} yang bertahan.")
