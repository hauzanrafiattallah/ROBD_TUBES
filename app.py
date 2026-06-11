"""
=============================================================================
GUI Streamlit untuk Question Answer System
Studi Kasus: Rumah Sakit Sehat Selalu
=============================================================================

Cara menjalankan:
    streamlit run app.py

Prasyarat:
    1. OpenSearch sudah berjalan di localhost:9200 (jalankan docker compose up -d)
    2. Notebook QA_System_RumahSakit_OpenSearch.ipynb sudah dijalankan sampai
       seluruh data ter-index (Bagian 1 dan Bagian 2 selesai).
=============================================================================
"""

from __future__ import annotations

from typing import Any, Dict, List

import streamlit as st
from opensearchpy import OpenSearch
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------------------------
OPENSEARCH_HOST = "localhost"
OPENSEARCH_PORT = 9200
INDEX_NAME = "rs_sehat_selalu"
# Model multilingual yang mendukung Bahasa Indonesia secara native.
# Dimensi tetap 384 sehingga kompatibel dengan mapping index yang sudah ada.
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_TOP_K = 5
# Hybrid (kNN cosinesimil + BM25) menghasilkan skor non-normalized.
# Threshold rendah untuk filter hasil yang benar-benar tidak relevan.
SCORE_THRESHOLD = 0.20

st.set_page_config(
    page_title="QA System Rumah Sakit Sehat Selalu",
    page_icon=":hospital:",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Resource loaders (di-cache agar tidak di-reload setiap rerun)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Menghubungkan ke OpenSearch...")
def get_opensearch_client() -> OpenSearch:
    """Membuat koneksi OpenSearch dan memvalidasi ping."""
    client = OpenSearch(
        hosts=[{"host": OPENSEARCH_HOST, "port": OPENSEARCH_PORT}],
        http_compress=True,
        use_ssl=False,
        verify_certs=False,
        ssl_show_warn=False,
        timeout=30,
    )
    if not client.ping():
        raise ConnectionError(
            f"Tidak dapat terhubung ke OpenSearch di {OPENSEARCH_HOST}:{OPENSEARCH_PORT}. "
            "Pastikan `docker compose up -d` sudah dijalankan."
        )
    return client


@st.cache_resource(show_spinner="Memuat model embedding...")
def get_embedding_model() -> SentenceTransformer:
    """Memuat model SentenceTransformer (sekali saja, lalu di-cache)."""
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


# ---------------------------------------------------------------------------
# QA pipeline
# ---------------------------------------------------------------------------
def encode_query(text: str, model: SentenceTransformer) -> List[float]:
    """Encode pertanyaan ke vector ternormalisasi."""
    return model.encode([text], normalize_embeddings=True)[0].tolist()


def semantic_search(
    client: OpenSearch,
    query_vector: List[float],
    top_k: int,
    query_text: str = "",
) -> List[Dict[str, Any]]:
    """Hybrid search: gabungan kNN semantic + BM25 keyword.

    - `knn` query mendekati makna pertanyaan secara semantik.
    - `multi_match` memberi bobot tambahan ketika kata kunci eksplisit
      (misal: "jantung", "BPJS") muncul di field tekstual.
    Hasil keduanya digabung lewat `bool.should` sehingga skor akhir
    merepresentasikan relevansi semantik DAN kecocokan kata kunci.
    """
    should_clauses: List[Dict[str, Any]] = [
        {
            "knn": {
                "embedding": {"vector": query_vector, "k": top_k * 2}
            }
        }
    ]

    if query_text.strip():
        should_clauses.append(
            {
                "multi_match": {
                    "query": query_text,
                    "fields": [
                        "deskripsi^2",
                        "nama^3",
                        "spesialisasi^3",
                        "kategori^2",
                        "topik^2",
                        "judul^2",
                    ],
                    "type": "best_fields",
                    "operator": "or",
                }
            }
        )

    body = {
        "size": top_k,
        "_source": {"excludes": ["embedding"]},
        "query": {"bool": {"should": should_clauses, "minimum_should_match": 1}},
    }
    res = client.search(index=INDEX_NAME, body=body)
    return [
        {"score": hit["_score"], "source": hit["_source"]}
        for hit in res["hits"]["hits"]
    ]


def generate_answer(hits: List[Dict[str, Any]]) -> str:
    """Pilih dokumen Top-1 sebagai jawaban (extractive)."""
    if not hits:
        return "Maaf, tidak ditemukan informasi yang relevan untuk pertanyaan tersebut."
    top = hits[0]
    deskripsi = top["source"].get("deskripsi", "")
    if top["score"] < SCORE_THRESHOLD:
        return (
            "Sistem tidak menemukan jawaban yang cukup yakin. "
            "Berikut hasil paling mirip yang tersedia:\n\n" + deskripsi
        )
    return deskripsi


def qa_pipeline(
    pertanyaan: str,
    client: OpenSearch,
    model: SentenceTransformer,
    top_k: int,
) -> Dict[str, Any]:
    """Pipeline lengkap: embed → hybrid search → answer."""
    qvec = encode_query(pertanyaan, model)
    hits = semantic_search(client, qvec, top_k, query_text=pertanyaan)
    return {
        "pertanyaan": pertanyaan,
        "jawaban": generate_answer(hits),
        "top_k_hasil": hits,
    }


# ---------------------------------------------------------------------------
# Helper UI
# ---------------------------------------------------------------------------
def get_display_name(src: Dict[str, Any]) -> str:
    """Field nama yang paling representatif untuk ditampilkan."""
    for key in ("nama", "nama_layanan", "nama_obat", "judul"):
        if src.get(key):
            return str(src[key])
    return str(src.get("id", "(tanpa nama)"))


def render_reference(idx: int, hit: Dict[str, Any]) -> None:
    """Render satu kartu referensi di UI."""
    src = hit["source"]
    score = hit["score"]
    nama = get_display_name(src)
    tipe = src.get("tipe", "-").capitalize()
    doc_id = src.get("id", "-")

    with st.expander(f"[{idx}] {nama}  -  score: {score:.4f}", expanded=(idx == 1)):
        meta_cols = st.columns(3)
        meta_cols[0].markdown(f"**ID:** `{doc_id}`")
        meta_cols[1].markdown(f"**Tipe:** {tipe}")
        meta_cols[2].markdown(f"**Skor:** `{score:.4f}`")

        # Field-spesifik
        for field_label, key in [
            ("Spesialisasi", "spesialisasi"),
            ("Jadwal Praktek", "jadwal_praktek"),
            ("Ruang", "ruang"),
            ("Kategori", "kategori"),
            ("Lokasi", "lokasi"),
            ("Jam Operasional", "jam_operasional"),
            ("Biaya Estimasi", "biaya_estimasi"),
            ("Indikasi", "indikasi"),
            ("Harga", "harga"),
            ("Diagnosa Utama", "diagnosa_utama"),
            ("No. Rekam Medis", "no_rekam_medis"),
            ("Topik", "topik"),
        ]:
            if src.get(key):
                st.markdown(f"**{field_label}:** {src[key]}")

        st.markdown("**Deskripsi:**")
        st.write(src.get("deskripsi", "-"))


# ---------------------------------------------------------------------------
# Layout aplikasi
# ---------------------------------------------------------------------------
def main() -> None:
    if "history" not in st.session_state:
        st.session_state.history = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = ""

    # Pindahkan teks pending (dari klik tombol contoh) ke key widget
    # SEBELUM widget di-instantiate, agar tidak melanggar API session_state Streamlit.
    if st.session_state.pending_question:
        st.session_state.input_pertanyaan = st.session_state.pending_question
        st.session_state.pending_question = ""

    # --- Sidebar -----------------------------------------------------------
    with st.sidebar:
        st.title("QA System")
        st.caption("Rumah Sakit Sehat Selalu")
        st.markdown("---")

        st.subheader("Pengaturan")
        top_k = st.slider("Top-K hasil retrieval", 1, 10, DEFAULT_TOP_K)

        st.markdown("---")
        st.subheader("Status Sistem")
        try:
            client = get_opensearch_client()
            doc_count = client.count(index=INDEX_NAME)["count"]
            st.success("OpenSearch terhubung")
            st.metric("Dokumen ter-index", f"{doc_count:,}")
        except Exception as e:
            st.error(f"OpenSearch belum siap:\n\n{e}")
            st.stop()

        st.markdown("---")
        st.subheader("Riwayat Pertanyaan")
        if st.session_state.history:
            for item in reversed(st.session_state.history[-10:]):
                st.markdown(f"- {item}")
            if st.button("Bersihkan Riwayat", use_container_width=True):
                st.session_state.history = []
                st.rerun()
        else:
            st.caption("Belum ada pertanyaan.")

    # --- Konten utama ------------------------------------------------------
    st.title("Question Answer System - Rumah Sakit Sehat Selalu")
    st.markdown(
        "Sistem ini melakukan **semantic search** terhadap data Rumah Sakit Sehat Selalu "
        "yang telah diindeks ke OpenSearch, kemudian menyajikan jawaban paling relevan "
        "beserta dokumen referensi (Retrieval-Augmented Generation)."
    )

    model = get_embedding_model()

    contoh = [
        "Siapa dokter spesialis jantung di rumah sakit ini?",
        "Bagaimana cara mendaftar pasien baru?",
        "Berapa biaya cuci darah / hemodialisis?",
        "Apakah rumah sakit menerima BPJS?",
        "Jam besuk pasien rawat inap kapan?",
    ]

    col_input, col_quick = st.columns([3, 2])
    with col_input:
        pertanyaan = st.text_area(
            "Tulis pertanyaan Anda",
            placeholder="Contoh: Dokter anak praktek hari apa saja?",
            height=110,
            key="input_pertanyaan",
        )
    with col_quick:
        st.markdown("**Atau pilih contoh pertanyaan:**")
        for q in contoh:
            if st.button(q, key=f"quick_{q}", use_container_width=True):
                # Simpan ke pending state; akan dipindahkan ke widget pada rerun
                # SEBELUM widget di-instantiate (lihat awal main()).
                st.session_state.pending_question = q
                st.rerun()

    submit = st.button("Cari Jawaban", type="primary", use_container_width=True)

    if submit:
        if not pertanyaan.strip():
            st.warning("Masukkan pertanyaan terlebih dahulu.")
            st.stop()

        with st.spinner("Mencari jawaban..."):
            try:
                hasil = qa_pipeline(pertanyaan.strip(), client, model, top_k)
            except Exception as e:
                st.error(f"Terjadi kesalahan saat memproses pertanyaan: {e}")
                st.stop()

        st.session_state.history.append(pertanyaan.strip())

        # Bagian Jawaban
        st.markdown("## Jawaban")
        st.success(hasil["jawaban"])

        # Skor utama
        if hasil["top_k_hasil"]:
            top_score = hasil["top_k_hasil"][0]["score"]
            top_src = hasil["top_k_hasil"][0]["source"]
            score_cols = st.columns(3)
            score_cols[0].metric("Similarity Score", f"{top_score:.4f}")
            score_cols[1].metric("Sumber Utama", get_display_name(top_src))
            score_cols[2].metric("Jumlah Referensi", len(hasil["top_k_hasil"]))

        # Daftar referensi
        st.markdown("## Dokumen Referensi (Top-K)")
        for i, hit in enumerate(hasil["top_k_hasil"], start=1):
            render_reference(i, hit)


if __name__ == "__main__":
    main()
