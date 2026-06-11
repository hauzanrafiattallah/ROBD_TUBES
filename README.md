# QA System - Rumah Sakit Sehat Selalu (OpenSearch + RAG)

Question Answer System berbasis **OpenSearch** sebagai vector database dengan pendekatan **Retrieval-Augmented Generation (RAG)**. Studi kasus: data Rumah Sakit Sehat Selalu (dokter, pasien, layanan, obat, FAQ).

## Struktur Folder

```
ROBD TUBES/
├── docker-compose.yml                       # OpenSearch + Dashboards
├── requirements.txt                         # Dependensi Python
├── data/
│   └── rumah_sakit_sehat_selalu.json        # Dataset studi kasus
├── QA_System_RumahSakit_OpenSearch.ipynb    # Notebook utama (4 bagian)
├── app.py                                   # GUI Streamlit
└── README.md
```

## Prasyarat

- **Docker Desktop** ([download](https://www.docker.com/products/docker-desktop))
- **Python** ≥ 3.9
- RAM minimal 4 GB untuk container OpenSearch

## Instalasi

```bash
# 1. Jalankan OpenSearch + Dashboards
docker compose up -d

# 2. (Opsional) verifikasi
curl http://localhost:9200

# 3. Buat virtual environment & install dependensi
python -m venv .venv
.venv\Scripts\activate          # Windows PowerShell
# source .venv/bin/activate     # macOS/Linux
pip install -r requirements.txt
```

## Cara Menjalankan

1. **Buka notebook** dan jalankan seluruh cell secara berurutan:
   ```bash
   jupyter notebook QA_System_RumahSakit_OpenSearch.ipynb
   ```
   - Bagian 1 mengkonfigurasi koneksi & membuat index `knn_vector`
   - Bagian 2 melakukan ETL, embedding, dan bulk indexing
   - Bagian 3 menguji pipeline RAG end-to-end + evaluasi Hit@K

2. **Jalankan GUI Streamlit** setelah indexing selesai:
   ```bash
   streamlit run app.py
   ```
   Browser otomatis terbuka di `http://localhost:8501`.

3. **(Opsional) buka OpenSearch Dashboards** di `http://localhost:5601`.

## Komponen Sistem

| Komponen | Tools |
| --- | --- |
| Vector DB | OpenSearch 2.13 (single node, security disabled untuk lokal) |
| Embedding | `sentence-transformers/all-MiniLM-L6-v2` (384 dim) |
| Retrieval | k-NN HNSW (`cosinesimil`) |
| Answer Gen | Extractive Top-1 (siap di-swap ke LLM) |
| GUI | Streamlit |

## Troubleshooting

| Masalah | Solusi |
| --- | --- |
| `ConnectionError` ke `localhost:9200` | Jalankan `docker compose up -d`, cek `docker compose ps`. |
| Container OpenSearch keluar / OOM | Tambah memory Docker Desktop ≥ 4 GB. |
| Port 9200 / 5601 / 8501 bentrok | Ubah port di `docker-compose.yml` atau argumen `streamlit run`. |
| GUI menampilkan "OpenSearch belum siap" | Pastikan notebook telah dijalankan sampai cell indexing selesai. |
| Model embedding lambat saat pertama kali load | Wajar; akan di-cache di `~/.cache/huggingface`. |

## Catatan

Konfigurasi keamanan OpenSearch sengaja dimatikan agar mudah dipakai di lingkungan localhost untuk pembelajaran. **Jangan dipakai untuk production**. Untuk production: aktifkan security plugin, gunakan TLS, dan kelola kredensial via secret manager.
