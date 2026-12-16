
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from src.preprocessing import (
    prepare_dataset,
    FEATURE_COLUMNS,
    TARGET
)
from src.model import train_and_evaluate, predict_one


# ==========================================
# 1. KONFIGURASI APLIKASI
# ==========================================

st.set_page_config(
    page_title="BikeShare Analytics",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. TAMPILAN DAN DESAIN APLIKASI
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    --ink: #142b3b;
    --muted: #71808c;
    --paper: #f5f3ed;
    --lime: #c9f36a;
    --orange: #ff805c;
    --blue: #315b78;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: var(--paper);
}

section[data-testid="stSidebar"] {
    background: #142b3b;
    border-right: 1px solid #254456;
}

section[data-testid="stSidebar"] * {
    color: #f4f7f4 !important;
}

/* Upload dataset */

section[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    background: #fffefa !important;
    border: 1px solid #dce3e5 !important;
    border-radius: 12px !important;
    padding: 12px !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploader"] * {
    color: #142b3b !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
    background: #f5f3ed !important;
    border: 1px dashed #315b78 !important;
    border-radius: 10px !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploader"] button {
    background: #142b3b !important;
    color: white !important;
    border-radius: 8px !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploader"] button * {
    color: white !important;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 7px 9px;
    border-radius: 9px;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: #24465a;
}

/* Header utama */

.hero {
    position: relative;
    overflow: hidden;
    min-height: 210px;
    background: linear-gradient(
        112deg,
        #142b3b 0%,
        #234d62 68%,
        #367b70 100%
    );
    padding: 30px 34px;
    border-radius: 22px;
    color: white;
    margin-bottom: 24px;
    box-shadow: 0 14px 35px rgba(20,43,59,.13);
}

.hero:after {
    content: '🚲';
    position: absolute;
    right: 42px;
    top: 18px;
    font-size: 112px;
    opacity: .13;
    transform: rotate(-12deg);
}

.hero h1 {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.35rem;
    line-height: 1.08;
    margin: 10px 0 0;
    color: white;
    max-width: 680px;
}

.hero p {
    color: #dce9e6;
    margin: 11px 0 0;
    font-size: .98rem;
    max-width: 650px;
}

.eyebrow {
    display: inline-block;
    background: rgba(201,243,106,.15);
    color: #d9ff91;
    border: 1px solid rgba(201,243,106,.32);
    padding: 5px 10px;
    border-radius: 99px;
    font-size: .72rem;
    letter-spacing: .12em;
    font-weight: 700;
}

/* Kartu statistik */

.kpi {
    background: #fffefa;
    border: 1px solid #e8e5dc;
    border-radius: 17px;
    padding: 18px 19px;
    box-shadow: 0 6px 18px rgba(20,43,59,.045);
    min-height: 116px;
}

.kpi-label {
    color: #7a858b;
    font-size: .72rem;
    font-weight: 700;
    letter-spacing: .09em;
}

.kpi-value {
    color: #142b3b;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.55rem;
    font-weight: 700;
    margin-top: 9px;
    overflow-wrap: anywhere;
}

.kpi-note {
    color: #8a9296;
    font-size: .75rem;
    margin-top: 4px;
}

.section-title {
    color: #142b3b;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.25rem;
    font-weight: 700;
    margin: 10px 0 5px;
}

div[data-testid="stMetric"] {
    background: #fffefa;
    padding: 14px 16px;
    border: 1px solid #e8e5dc;
    border-radius: 14px;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 7px;
}

.stTabs [data-baseweb="tab"] {
    background: #eae8df;
    border-radius: 10px 10px 0 0;
    padding: 9px 16px;
}

.stTabs [aria-selected="true"] {
    background: #fffefa !important;
}

.stButton button[kind="primary"],
.stFormSubmitButton button {
    background: #142b3b;
    border: 0;
    border-radius: 10px;
}

.stDownloadButton button {
    border-radius: 10px;
}

div[data-testid="stPlotlyChart"] {
    background: #fffefa;
    border: 1px solid #e8e5dc;
    border-radius: 15px;
    padding: 7px;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. MEMUAT DATASET DAN MODEL
# ==========================================

@st.cache_data(show_spinner=False)
def load_default_data():
    return pd.read_csv("data/train.csv")


@st.cache_data(show_spinner=False)
def analyze_and_train(data_bytes):
    import io

    raw = pd.read_csv(io.BytesIO(data_bytes))

    clean, audit = prepare_dataset(raw)

    results, best_name, best_pipeline, split_info = (
        train_and_evaluate(clean)
    )

    return clean, audit, results, best_name, best_pipeline, split_info


def fmt_num(value):
    return f"{value:,.0f}".replace(",", ".")


# ==========================================
# 4. SIDEBAR DAN NAVIGASI
# ==========================================

st.sidebar.markdown("## 🚲 BikeShare")
st.sidebar.caption("Analytics & Demand Prediction")

page = st.sidebar.radio(
    "NAVIGASI",
    [
        "Dashboard",
        "Exploratory Data Analysis",
        "Preprocessing",
        "Model & Evaluation",
        "Prediction",
        "Tentang Proyek"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Dataset**")

uploaded = st.sidebar.file_uploader(
    "Upload dataset CSV (opsional)",
    type=["csv"]
)

if uploaded is not None:
    data_bytes = uploaded.getvalue()
    data_source = uploaded.name

else:
    try:
        default_df = load_default_data()
        data_bytes = default_df.to_csv(index=False).encode("utf-8")
        data_source = "data/train.csv"

    except Exception:
        st.error(
            "Dataset default tidak ditemukan. "
            "Pastikan file data/train.csv tersedia."
        )
        st.stop()


# ==========================================
# 5. PREPROCESSING DAN TRAINING MODEL
# ==========================================

try:
    with st.spinner("Menyiapkan data dan melatih model..."):

        df, audit, results, best_name, best_pipeline, split_info = (
            analyze_and_train(data_bytes)
        )

except Exception as e:
    st.error(f"Dataset belum dapat diproses: {e}")
    st.info(
        "Pastikan kolom dataset sesuai format Bike Sharing Demand."
    )
    st.stop()



# ==========================================
# 6. HEADER APLIKASI
# ==========================================

st.markdown(
    """
<div class="hero">
<span class="eyebrow">URBAN MOBILITY INTELLIGENCE</span>
<h1>Ride the Data.<br>Predict the Demand.</h1>
<p>BikeShare Lab membaca ritme mobilitas kota
untuk membantu memperkirakan kebutuhan sepeda
pada setiap jam.</p>
</div>
""",
    unsafe_allow_html=True
)


# ==========================================
# 7. HALAMAN DASHBOARD
# ==========================================

if page == "Dashboard":

    st.markdown(
        '<div class="section-title">Mobility Snapshot</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    cards = [
        (
            c1,
            "DATA POINTS",
            fmt_num(len(df)),
            "Observasi siap dianalisis"
        ),
        (
            c2,
            "TOTAL RIDES",
            fmt_num(df[TARGET].sum()),
            "Total perjalanan tercatat"
        ),
        (
            c3,
            "AVG. RIDES / HOUR",
            f"{df[TARGET].mean():.1f}",
            "Rata-rata per jam"
        ),
        (
            c4,
            "TOP MODEL",
            best_name,
            "RMSE terendah pada data uji"
        )
    ]

    for col, label, value, note in cards:

        with col:
            st.markdown(
                f"""
                <div class="kpi">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value">{value}</div>
                    <div class="kpi-note">{note}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown("### Tren jumlah penyewaan")

    trend = (
        df.set_index("datetime")[TARGET]
        .resample("D")
        .sum()
        .reset_index()
    )

    fig = px.line(
        trend,
        x="datetime",
        y=TARGET,
        labels={
            "datetime": "Tanggal",
            "count": "Jumlah penyewaan"
        },
        color_discrete_sequence=["#ff805c"]
    )

    fig.update_layout(
        template="plotly_white",
        height=360,
        margin=dict(l=10, r=10, t=15, b=10)
    )

    st.plotly_chart(fig, width="stretch")

    left, right = st.columns(2)

    with left:

        by_hour = df.groupby(
            "hour",
            as_index=False
        )[TARGET].mean()

        fig = px.bar(
            by_hour,
            x="hour",
            y=TARGET,
            labels={
                "hour": "Jam",
                "count": "Rata-rata penyewaan"
            },
            color=TARGET,
            color_continuous_scale=[
                "#dce9b6",
                "#315b78"
            ]
        )

        fig.update_layout(
            template="plotly_white",
            height=320,
            coloraxis_showscale=False
        )

        st.plotly_chart(fig, width="stretch")

    with right:

        by_weather = df.groupby(
            "weather",
            as_index=False
        )[TARGET].mean()

        fig = px.bar(
            by_weather,
            x="weather",
            y=TARGET,
            labels={
                "weather": "Kode cuaca",
                "count": "Rata-rata penyewaan"
            },
            color=TARGET,
            color_continuous_scale=[
                "#dce9b6",
                "#315b78"
            ]
        )

        fig.update_layout(
            template="plotly_white",
            height=320,
            coloraxis_showscale=False
        )

        st.plotly_chart(fig, width="stretch")

    st.caption(
        f"Sumber data: {data_source}. "
        f"Periode: {df.datetime.min():%d %b %Y} "
        f"– {df.datetime.max():%d %b %Y}."
    )


# ==========================================
# 8. HALAMAN EXPLORATORY DATA ANALYSIS
# ==========================================

elif page == "Exploratory Data Analysis":

    st.markdown("### Exploratory Data Analysis (EDA)")

    tab1, tab2, tab3 = st.tabs(
        [
            "Preview Data",
            "Statistik Deskriptif",
            "Visualisasi"
        ]
    )

    # Preview Data

    with tab1:

        st.write(
            "Contoh data setelah pembersihan dan feature engineering."
        )

        st.dataframe(
            df.head(30),
            width="stretch"
        )

        st.write("Informasi tipe data")

        info = pd.DataFrame({
            "Kolom": df.columns,
            "Tipe Data": [
                str(x) for x in df.dtypes
            ],
            "Missing Value": df.isna().sum().values
        })

        st.dataframe(
            info,
            width="stretch",
            hide_index=True
        )

    # Statistik Deskriptif

    with tab2:

        st.write(
            "Ringkasan statistik untuk seluruh fitur numerik "
            "dan target penyewaan."
        )

        numeric_stats = df.describe(
            include=[np.number]
        ).T

        st.dataframe(
            numeric_stats,
            width="stretch"
        )

    # Visualisasi

    with tab3:

        a, b = st.columns(2)

        with a:

            fig = px.histogram(
                df,
                x=TARGET,
                nbins=45,
                title="Distribusi jumlah penyewaan",
                color_discrete_sequence=["#ff805c"]
            )

            fig.update_layout(
                template="plotly_white",
                height=340
            )

            st.plotly_chart(fig, width="stretch")

        with b:

            fig = px.box(
                df,
                x="season",
                y=TARGET,
                color="season",
                title="Penyewaan berdasarkan musim"
            )

            fig.update_layout(
                template="plotly_white",
                height=340,
                showlegend=False
            )

            st.plotly_chart(fig, width="stretch")

        hourly = df.groupby(
            ["hour", "workingday"],
            as_index=False
        )[TARGET].mean()

        hourly["Jenis hari"] = hourly[
            "workingday"
        ].map({
            0: "Akhir pekan/libur",
            1: "Hari kerja"
        })

        fig = px.line(
            hourly,
            x="hour",
            y=TARGET,
            color="Jenis hari",
            markers=True,
            title="Pola penyewaan per jam",
            color_discrete_sequence=[
                "#ff805c",
                "#315b78"
            ]
        )

        fig.update_layout(
            template="plotly_white",
            height=360
        )

        st.plotly_chart(fig, width="stretch")


# ==========================================
# 9. HALAMAN PREPROCESSING
# ==========================================

elif page == "Preprocessing":

    st.markdown("### Data Preprocessing")

    st.write(
        "Pembersihan dilakukan sebelum data digunakan "
        "untuk membangun model Machine Learning."
    )

    st.dataframe(
        pd.DataFrame(
            audit,
            columns=["Pemeriksaan", "Hasil"]
        ),
        width="stretch",
        hide_index=True
    )

    st.markdown("#### Fitur yang digunakan")

    st.code(
        ", ".join(FEATURE_COLUMNS),
        language="text"
    )

    st.info(
        "Kolom casual dan registered sengaja tidak digunakan "
        "sebagai fitur karena keduanya merupakan komponen "
        "pembentuk target count. Penggunaannya dapat menyebabkan "
        "data leakage."
    )

    st.markdown("#### Dataset hasil preprocessing")

    st.dataframe(
        df.head(20),
        width="stretch"
    )


# ==========================================
# 10. HALAMAN MODEL DAN EVALUASI
# ==========================================

elif page == "Model & Evaluation":

    st.markdown(
        "### Perbandingan Tiga Algoritma Regresi"
    )

    st.caption(
        "Pembagian data dilakukan secara kronologis. "
        "Data periode awal digunakan untuk training, "
        "sedangkan periode terbaru digunakan untuk testing."
    )

    metric_cols = st.columns(3)

    best_row = results.loc[
        results["Model"] == best_name
    ].iloc[0]

    metric_cols[0].metric(
        "Model terbaik",
        best_name
    )

    metric_cols[1].metric(
        "RMSE terbaik",
        f'{best_row["RMSE"]:.2f}'
    )

    metric_cols[2].metric(
        "R² terbaik",
        f'{best_row["R2"]:.3f}'
    )

    st.markdown("#### Hasil perbandingan model")

    st.dataframe(
        results.style.format({
            "MAE": "{:.2f}",
            "RMSE": "{:.2f}",
            "R2": "{:.3f}"
        }),
        width="stretch",
        hide_index=True
    )

    left, right = st.columns(2)

    with left:

        fig = px.bar(
            results,
            x="Model",
            y="RMSE",
            color="Model",
            title="Perbandingan RMSE (lebih kecil lebih baik)",
            color_discrete_sequence=[
                "#ff805c",
                "#315b78",
                "#9ab64c"
            ]
        )

        fig.update_layout(
            template="plotly_white",
            showlegend=False,
            height=350
        )

        st.plotly_chart(fig, width="stretch")

    with right:

        fig = px.bar(
            results,
            x="Model",
            y="R2",
            color="Model",
            title="Perbandingan R² (lebih besar lebih baik)",
            color_discrete_sequence=[
                "#ff805c",
                "#315b78",
                "#9ab64c"
            ]
        )

        fig.update_layout(
            template="plotly_white",
            showlegend=False,
            height=350
        )

        st.plotly_chart(fig, width="stretch")

    st.markdown("#### Cara membaca metrik")

    st.write(
        "- **MAE:** rata-rata selisih absolut antara "
        "prediksi dan nilai aktual."
    )

    st.write(
        "- **RMSE:** memberikan penalti lebih besar "
        "pada kesalahan prediksi yang besar."
    )

    st.write(
        "- **R²:** menunjukkan seberapa besar variasi "
        "target yang dapat dijelaskan oleh model."
    )

    st.success(
        f"Model dengan RMSE terendah pada data pengujian "
        f"adalah {best_name}."
    )

    st.download_button(
        "⬇️ Download hasil perbandingan",
        results.to_csv(index=False).encode("utf-8"),
        "hasil_evaluasi_model.csv",
        "text/csv"
    )


# ==========================================
# 11. HALAMAN PREDICTION
# ==========================================

elif page == "Prediction":

    st.markdown(
        "### Simulasi Prediksi Penyewaan Sepeda"
    )

    st.write(
        f"Model yang digunakan: **{best_name}**"
    )

    with st.form("prediction_form"):

        c1, c2, c3 = st.columns(3)

        with c1:

            date_value = st.date_input(
                "Tanggal",
                value=pd.Timestamp("2012-06-15").date()
            )

            hour = st.slider(
                "Jam",
                0,
                23,
                8
            )

            season = st.selectbox(
                "Musim",
                [1, 2, 3, 4],
                format_func=lambda x: {
                    1: "Semi",
                    2: "Panas",
                    3: "Gugur",
                    4: "Dingin"
                }[x]
            )

        with c2:

            weather = st.selectbox(
                "Kondisi cuaca",
                [1, 2, 3, 4],
                format_func=lambda x: {
                    1: "Cerah / sedikit awan",
                    2: "Kabut / berawan",
                    3: "Hujan ringan / salju",
                    4: "Cuaca buruk"
                }[x]
            )

            temp = st.slider(
                "Suhu (°C)",
                0.0,
                41.0,
                20.0,
                0.5
            )

            atemp = st.slider(
                "Suhu terasa (°C)",
                0.0,
                45.5,
                23.0,
                0.5
            )

        with c3:

            humidity = st.slider(
                "Kelembapan (%)",
                0,
                100,
                60
            )

            windspeed = st.slider(
                "Kecepatan angin",
                0.0,
                57.0,
                12.0,
                0.5
            )

            holiday = st.selectbox(
                "Hari libur?",
                [0, 1],
                format_func=lambda x: "Ya" if x else "Tidak"
            )

        workingday = st.selectbox(
            "Hari kerja?",
            [0, 1],
            format_func=lambda x: "Ya" if x else "Tidak"
        )

        submitted = st.form_submit_button(
            "Prediksi jumlah penyewaan",
            type="primary",
            width="stretch"
        )

    if submitted:

        input_row = {
            "datetime": pd.Timestamp(
                date_value
            ).replace(hour=hour),

            "season": season,
            "holiday": holiday,
            "workingday": workingday,
            "weather": weather,
            "temp": temp,
            "atemp": atemp,
            "humidity": humidity,
            "windspeed": windspeed
        }

        prediction = predict_one(
            best_pipeline,
            input_row
        )

        st.markdown("---")

        st.metric(
            "Estimasi penyewaan sepeda",
            f"{prediction:,.0f} sepeda"
        )

        st.caption(
            "Hasil merupakan estimasi model berdasarkan "
            "pola pada dataset, bukan jumlah aktual "
            "atau jaminan permintaan."
        )


# ==========================================
# 12. HALAMAN TENTANG PROYEK
# ==========================================

elif page == "Tentang Proyek":

    st.markdown("### Tentang Proyek")

    st.write("""
    **Bike Sharing Demand Prediction** merupakan aplikasi
    analisis data dan prediksi jumlah penyewaan sepeda per jam.

    Aplikasi ini menerapkan tahapan data science mulai dari
    Exploratory Data Analysis (EDA), preprocessing,
    pemodelan Machine Learning, evaluasi metrik,
    hingga simulasi prediksi menggunakan Streamlit.
    """)

    st.markdown("#### Algoritma yang digunakan")

    st.write(
        "1. **Linear Regression** — model dasar untuk "
        "melihat hubungan linear antarvariabel."
    )

    st.write(
        "2. **Random Forest Regressor** — gabungan "
        "beberapa pohon keputusan untuk mempelajari "
        "pola data yang lebih kompleks."
    )

    st.write(
        "3. **Gradient Boosting Regressor** — model "
        "yang dibangun secara bertahap dengan "
        "memperbaiki kesalahan prediksi sebelumnya."
    )

    st.markdown("#### Catatan metodologi")

    st.write(
        "Dataset dipisahkan berdasarkan waktu agar "
        "pengujian menggunakan periode yang lebih baru "
        "daripada data pelatihan."
    )

    st.write(
        "Kolom casual dan registered dikeluarkan "
        "dari fitur untuk mencegah kebocoran target "
        "(data leakage)."
    )

    st.caption(
        "BikeShare Lab | Proyek UAS Machine Learning / Data Mining"
    )
