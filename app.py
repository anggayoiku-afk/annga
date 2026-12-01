import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)

st.set_page_config(
    page_title="Praktik Pemrograman Terpadu",
    layout="wide",
)

# ==============================================================================
# DATASET DUMMY BAWAAN (DIPAKAI OTOMATIS JIKA BELUM UNGGAH CSV)
# ==============================================================================
CSV_PELANGGAN_DUMMY = """ID_Pelanggan,Jumlah_Transaksi,Total_Pembelian_Rp
CUST-001,2,210000
CUST-002,18,6840000
CUST-003,11,2420000
CUST-004,4,480000
CUST-005,24,8400000
CUST-006,1,120000
CUST-007,14,3220000
CUST-008,29,11600000
CUST-009,5,650000
CUST-010,9,1890000
CUST-011,21,7560000
CUST-012,3,330000
CUST-013,15,3750000
CUST-014,32,13440000
CUST-015,6,900000
CUST-016,12,2640000
CUST-017,26,9880000
CUST-018,2,180000
CUST-019,16,4160000
CUST-020,8,1600000
"""

CSV_PRODUK_DUMMY = """ID_Produk,Suhu_Mesin_C,Tekanan_Bar,Kecepatan_RPM,Getaran_mm_s,Status_Produk
PRD-0001,72.5,5.1,1100,1.9,Tidak Cacat
PRD-0002,88.0,4.8,1250,3.4,Cacat
PRD-0003,74.0,5.0,1150,2.0,Tidak Cacat
PRD-0004,86.5,3.7,1300,2.8,Cacat
PRD-0005,71.0,5.2,1080,1.8,Tidak Cacat
PRD-0006,76.5,6.4,1200,2.3,Cacat
PRD-0007,73.0,4.9,1120,2.1,Tidak Cacat
PRD-0008,90.0,5.3,1420,3.6,Cacat
PRD-0009,75.0,5.1,1140,2.0,Tidak Cacat
PRD-0010,85.0,4.0,1180,3.2,Cacat
PRD-0011,70.5,5.0,1050,1.7,Tidak Cacat
PRD-0012,87.5,5.5,1390,3.3,Cacat
PRD-0013,74.5,4.8,1160,2.2,Tidak Cacat
PRD-0014,78.0,6.3,1220,2.5,Cacat
PRD-0015,72.0,5.1,1090,1.9,Tidak Cacat
PRD-0016,89.0,3.8,1350,3.5,Cacat
PRD-0017,73.5,5.0,1130,2.0,Tidak Cacat
PRD-0018,84.5,5.2,1410,3.1,Cacat
PRD-0019,71.5,4.9,1070,1.8,Tidak Cacat
PRD-0020,86.0,6.2,1280,3.0,Cacat
"""


@st.cache_data
def muat_data_pelanggan(file_bytes):
    if file_bytes is not None:
        return pd.read_csv(io.BytesIO(file_bytes))
    df = pd.read_csv(io.StringIO(CSV_PELANGGAN_DUMMY))
    return pd.concat([df] * 3, ignore_index=True)


@st.cache_data
def muat_data_produk(file_bytes):
    if file_bytes is not None:
        return pd.read_csv(io.BytesIO(file_bytes))
    df = pd.read_csv(io.StringIO(CSV_PRODUK_DUMMY))
    return pd.concat([df] * 3, ignore_index=True)


st.title("Aplikasi Praktik Pemrograman Terpadu")
st.caption("Ubah nilai parameter atau dataset kapan saja; seluruh hasil dan grafik akan terbarui otomatis.")

tab1, tab2, tab3 = st.tabs([
    "Tugas 1: Simulasi Monte Carlo",
    "Tugas 2: Data Mining (K-Means)",
    "Tugas 3: Machine Learning (Decision Tree)",
])

# ==============================================================================
# TUGAS 1 - SIMULASI MONTE CARLO
# ==============================================================================
with tab1:
    st.subheader("Tugas 1 - Simulasi Monte Carlo")
    col_input, col_hasil = st.columns([1, 2])

    with col_input:
        n_percobaan = int(
            st.number_input(
                "Jumlah percobaan (standar: 1000)",
                min_value=1,
                max_value=500000,
                value=1000,
                step=100,
            )
        )
        kapasitas_mesin = float(
            st.number_input(
                "Kapasitas mesin (unit/jam)",
                min_value=0.1,
                max_value=100000.0,
                value=15.0,
                step=1.0,
            )
        )
        waktu_min = float(
            st.number_input(
                "Waktu operasi minimum (jam)",
                min_value=0.0,
                max_value=1000.0,
                value=5.0,
                step=0.5,
            )
        )
        waktu_max = float(
            st.number_input(
                "Waktu operasi maksimum (jam)",
                min_value=0.1,
                max_value=1000.0,
                value=9.0,
                step=0.5,
            )
        )
        batas_unit = float(
            st.number_input(
                "Batas produksi evaluasi (< unit)",
                min_value=0.0,
                max_value=1000000.0,
                value=100.0,
                step=5.0,
            )
        )
        seed_mc = int(
            st.number_input(
                "Seed acak",
                min_value=0,
                max_value=999999,
                value=42,
                step=1,
            )
        )

    with col_hasil:
        if waktu_max <= waktu_min:
            st.error("Waktu operasi maksimum harus lebih besar dari waktu operasi minimum.")
        else:
            rng = np.random.default_rng(seed_mc)
            waktu_operasi = rng.uniform(waktu_min, waktu_max, n_percobaan)
            jumlah_produksi = kapasitas_mesin * waktu_operasi

            rata_rata_produksi = float(np.mean(jumlah_produksi))
            peluang_kurang_batas = float(np.mean(jumlah_produksi < batas_unit))

            k1, k2 = st.columns(2)
            k1.metric("Rata-rata Produksi", f"{rata_rata_produksi:.2f} unit")
            k2.metric(
                f"Peluang Produksi < {batas_unit:g} unit",
                f"{peluang_kurang_batas:.4f} ({peluang_kurang_batas * 100:.2f}%)",
            )

            fig, ax = plt.subplots(figsize=(8, 4))
            ax.hist(jumlah_produksi, bins=25, edgecolor="black", alpha=0.8)
            ax.axvline(
                rata_rata_produksi,
                color="red",
                linestyle="--",
                label=f"Rata-rata: {rata_rata_produksi:.2f} unit",
            )
            ax.axvline(
                batas_unit,
                color="orange",
                linestyle="-.",
                label=f"Batas: {batas_unit:g} unit",
            )
            ax.set_title(f"Histogram Simulasi Produksi ({n_percobaan:,} Percobaan)")
            ax.set_xlabel("Jumlah Produksi (unit)")
            ax.set_ylabel("Frekuensi")
            ax.legend()
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

# ==============================================================================
# TUGAS 2 - DATA MINING (K-MEANS)
# ==============================================================================
with tab2:
    st.subheader("Tugas 2 - Data Mining (K-Means)")
    up_pelanggan = st.file_uploader(
        "Unggah file CSV data pelanggan (opsional; kosongkan untuk memakai data dummy)",
        type=["csv"],
        key="upload_pelanggan",
    )
    df_pelanggan = muat_data_pelanggan(up_pelanggan.getvalue() if up_pelanggan else None).copy()

    kolom_numerik_c = df_pelanggan.select_dtypes(include=[np.number]).columns.tolist()
    if len(kolom_numerik_c) < 2:
        st.warning("Data pelanggan harus memiliki minimal 2 kolom numerik.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        idx_trx = kolom_numerik_c.index("Jumlah_Transaksi") if "Jumlah_Transaksi" in kolom_numerik_c else 0
        idx_buy = (
            kolom_numerik_c.index("Total_Pembelian_Rp")
            if "Total_Pembelian_Rp" in kolom_numerik_c
            else min(1, len(kolom_numerik_c) - 1)
        )

        kol_transaksi = c1.selectbox("Kolom Jumlah Transaksi", kolom_numerik_c, index=idx_trx)
        kol_pembelian = c2.selectbox("Kolom Total Pembelian", kolom_numerik_c, index=idx_buy)

        max_k = min(8, len(df_pelanggan))
        default_k = min(3, max_k)
        if max_k < 2:
            st.warning("Jumlah baris data terlalu sedikit untuk K-Means (minimal 2 baris).")
        else:
            n_clusters = int(
                c3.slider("Jumlah klaster (k)", min_value=2, max_value=max_k, value=default_k, step=1)
            )
            seed_km = int(c4.number_input("Seed K-Means", min_value=0, max_value=999999, value=42, step=1))

            fitur_df = df_pelanggan[[kol_transaksi, kol_pembelian]].dropna()
            if len(fitur_df) < n_clusters:
                st.warning("Jumlah baris valid setelah menghapus nilai kosong lebih sedikit dari jumlah klaster.")
            else:
                scaler = StandardScaler()
                fitur_scaled = scaler.fit_transform(fitur_df)

                kmeans = KMeans(n_clusters=n_clusters, random_state=seed_km, n_init=10)
                df_hasil_k = fitur_df.copy()
                df_hasil_k["Cluster"] = kmeans.fit_predict(fitur_scaled)

                st.markdown("**Ringkasan Hasil Pengelompokan (K-Means)**")
                ringkasan = df_hasil_k.groupby("Cluster")[[kol_transaksi, kol_pembelian]].agg(
                    ["count", "mean", "min", "max"]
                )
                st.dataframe(ringkasan, use_container_width=True)

                fig_k, ax_k = plt.subplots(figsize=(8, 4.5))
                for cl in sorted(df_hasil_k["Cluster"].unique()):
                    sub = df_hasil_k[df_hasil_k["Cluster"] == cl]
                    ax_k.scatter(sub[kol_transaksi], sub[kol_pembelian], label=f"Cluster {cl}", alpha=0.8)
                ax_k.set_title(f"Segmentasi Pelanggan K-Means (k = {n_clusters})")
                ax_k.set_xlabel(kol_transaksi)
                ax_k.set_ylabel(kol_pembelian)
                ax_k.legend()
                fig_k.tight_layout()
                st.pyplot(fig_k)
                plt.close(fig_k)

# ==============================================================================
# TUGAS 3 - MACHINE LEARNING (DECISION TREE)
# ==============================================================================
with tab3:
    st.subheader("Tugas 3 - Machine Learning (Decision Tree)")
    up_produk = st.file_uploader(
        "Unggah file CSV data produk (opsional; kosongkan untuk memakai data dummy)",
        type=["csv"],
        key="upload_produk",
    )
    df_produk = muat_data_produk(up_produk.getvalue() if up_produk else None).copy()

    semua_kolom = df_produk.columns.tolist()
    if len(semua_kolom) < 2:
        st.warning("Data produk membutuhkan minimal 1 kolom fitur dan 1 kolom target.")
    else:
        idx_target = (
            semua_kolom.index("Status_Produk")
            if "Status_Produk" in semua_kolom
            else len(semua_kolom) - 1
        )
        kol_target = st.selectbox("Kolom target (Cacat / Tidak Cacat)", semua_kolom, index=idx_target)

        kandidat_fitur = [
            c for c in df_produk.select_dtypes(include=[np.number]).columns.tolist() if c != kol_target
        ]
        fitur_terpilih = st.multiselect(
            "Pilih fitur numerik input",
            options=kandidat_fitur,
            default=kandidat_fitur,
        )

        p1, p2, p3 = st.columns(3)
        persen_uji = int(
            p1.slider("Persentase data uji (%)", min_value=10, max_value=50, value=20, step=5)
        )
        kedalaman_pohon = int(
            p2.slider("Kedalaman pohon (max_depth)", min_value=1, max_value=15, value=4, step=1)
        )
        seed_dt = int(p3.number_input("Seed Decision Tree", min_value=0, max_value=999999, value=42, step=1))

        if len(fitur_terpilih) == 0:
            st.warning("Pilih minimal satu fitur numerik untuk melatih model Decision Tree.")
        else:
            data_bersih = df_produk[fitur_terpilih + [kol_target]].dropna()
            X = data_bersih[fitur_terpilih]
            y = data_bersih[kol_target].astype(str)

            if len(data_bersih) < 5 or y.nunique() < 2:
                st.warning("Data tidak cukup atau kolom target memiliki kurang dari 2 kelas.")
            else:
                bisa_stratify = y.value_counts().min() >= 2
                X_train, X_test, y_train, y_test = train_test_split(
                    X,
                    y,
                    test_size=persen_uji / 100.0,
                    random_state=seed_dt,
                    stratify=y if bisa_stratify else None,
                )

                model_dt = DecisionTreeClassifier(max_depth=kedalaman_pohon, random_state=seed_dt)
                model_dt.fit(X_train, y_train)
                y_pred = model_dt.predict(X_test)

                kelas_unik = sorted(y.unique().tolist())
                kelas_positif = "Cacat" if "Cacat" in kelas_unik else kelas_unik[0]
                label_pos = st.selectbox(
                    "Kelas positif untuk metrik Precision, Recall, dan F1-Score",
                    options=kelas_unik,
                    index=kelas_unik.index(kelas_positif),
                )

                acc = float(accuracy_score(y_test, y_pred))
                prec = float(precision_score(y_test, y_pred, pos_label=label_pos, zero_division=0))
                rec = float(recall_score(y_test, y_pred, pos_label=label_pos, zero_division=0))
                f1 = float(f1_score(y_test, y_pred, pos_label=label_pos, zero_division=0))

                st.info(
                    f"Pembagian data: **{100 - persen_uji}% Latih** ({len(X_train)} data) "
                    f"dan **{persen_uji}% Uji** ({len(X_test)} data)."
                )

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Accuracy", f"{acc:.4f}")
                m2.metric(f"Precision ({label_pos})", f"{prec:.4f}")
                m3.metric(f"Recall ({label_pos})", f"{rec:.4f}")
                m4.metric(f"F1-Score ({label_pos})", f"{f1:.4f}")

                st.markdown("**Classification Report**")
                st.code(classification_report(y_test, y_pred, zero_division=0), language="text")

                st.markdown("**Simulasi Prediksi Produk Baru**")
                input_cols = st.columns(len(fitur_terpilih))
                nilai_input = []
                for i, nama_fitur in enumerate(fitur_terpilih):
                    nilai_awal = float(round(X[nama_fitur].mean(), 2))
                    val = input_cols[i].number_input(
                        label=nama_fitur,
                        value=nilai_awal,
                        step=0.1,
                        key=f"pred_input_{nama_fitur}",
                    )
                    nilai_input.append(val)

                if st.button("Prediksi Status Produk"):
                    df_input_baru = pd.DataFrame([nilai_input], columns=fitur_terpilih)
                    hasil_prediksi = model_dt.predict(df_input_baru)[0]
                    st.success(f"Hasil Prediksi Model: **{hasil_prediksi}**")
