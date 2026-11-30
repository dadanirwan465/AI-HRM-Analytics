# AI-HRM Analytics v5.0

Dashboard early warning turnover karyawan Generasi Z berbasis Random Forest dan TreeSHAP.
Prototipe Penelitian Hibah Kolaboratif UM.ID 2026.

## Isi folder

| Berkas | Fungsi |
|---|---|
| `app_hr_analytics.py` | Aplikasi utama (Streamlit) |
| `security.py` | Hash dan verifikasi password (PBKDF2-SHA256) |
| `data/` | Data bawaan dan template survei |
| `assets/logo_umid.png` | Logo UM Indonesia (halaman login dan sidebar) |
| `.streamlit/config.toml` | Tema dan pengaturan server |
| `.streamlit/secrets.toml.example` | Contoh konfigurasi akun (salin, jangan di-commit) |
| `scripts/buat_hash.py` | Membuat hash password untuk akun |
| `tests/test_smoke.py` | Uji asap: login dan semua halaman |
| `requirements.txt` | Versi dependensi yang sudah dikunci |
| `Dockerfile`, `.dockerignore` | Untuk hosting dengan container |

## Menjalankan lokal

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Akun demo (hanya untuk uji lokal):
HRM_DEMO_MODE=1 streamlit run app_hr_analytics.py
```

Akun demo: `admin / admin123` (Admin HR), `user / user123` (Karyawan). Ganti sebelum publikasi.

## Keamanan dan akun

Aplikasi tidak menyimpan password di dalam kode. Akun dibaca dari salah satu sumber berikut:

1. **`.streamlit/secrets.toml`** (lokal) atau **Secrets** di dashboard hosting.
2. **Variabel lingkungan `HRM_USERS_JSON`** (untuk container).

Membuat hash password:

```bash
python scripts/buat_hash.py
# masukkan password baru, lalu salin hasil "pbkdf2_sha256$..." ke secrets.toml
```

Contoh `secrets.toml`:

```toml
[users.admin_hr]
name = "Administrator HR & Tim Peneliti"
role = "admin"
password_hash = "pbkdf2_sha256$390000$..."

[users.karyawan01]
name = "Responden Gen Z #01"
role = "user"
password_hash = "pbkdf2_sha256$390000$..."
```

Jika tidak ada akun dan `HRM_DEMO_MODE` tidak aktif, halaman login menampilkan pesan bahwa akun belum dikonfigurasi. Aplikasi tidak akan terbuka tanpa akun.

Perlindungan lain yang sudah ada:
- Setelah 5 kali gagal login, percobaan dikunci selama 60 detik per sesi.
- Karyawan hanya melihat asesmen mandiri miliknya. Data responden lain hanya terlihat oleh admin.
- Berkas `secrets.toml` tidak ikut tersalin ke image Docker (lihat `.dockerignore`).

**Yang belum tercakup** (perlu ditangani tim IT sebelum data nyata dipakai):
- Lapisan HTTPS dan reverse proxy (lihat opsi B).
- Pembatasan percobaan login di tingkat jaringan.
- Audit log akses dan kebijakan retensi data.
- Persetujuan responden dan kesesuaian dengan UU No. 27 Tahun 2022.

## Opsi hosting

### A. Streamlit Community Cloud (paling cepat untuk demo)

1. Unggah folder ini ke repositori GitHub (pastikan `.streamlit/secrets.toml` tidak ikut).
2. Di [share.streamlit.io](https://share.streamlit.io), pilih repositori dan `app_hr_analytics.py` sebagai entry point.
3. Pada *Advanced settings*, pilih Python 3.12.
4. Pada *Secrets*, tempel isi `secrets.toml` (akun dengan `password_hash`).
5. Deploy. Dokumentasi resmi tersedia di docs.streamlit.io.

Catatan: data bawaan tetap berada di repositori. Data yang diunggah admin hanya hidup di sesinya.

### B. Docker di VPS (disarankan untuk data penelitian)

```bash
docker build -t aihrm-analytics:5.0 .

docker run -d --name aihrm -p 127.0.0.1:8501:8501 --restart unless-stopped \
  -v "$PWD/.streamlit/secrets.toml:/app/.streamlit/secrets.toml:ro" \
  aihrm-analytics:5.0
```

Port dibatasi ke `127.0.0.1` agar hanya bisa diakses melalui reverse proxy dengan HTTPS, misalnya Caddy atau Nginx. Contoh Caddyfile:

```
hrm.contoh-kampus.ac.id {
    reverse_proxy 127.0.0.1:8501
}
```

Setelah konfigurasi proxy, WebSocket Streamlit perlu diteruskan. Caddy melakukannya secara otomatis. Untuk Nginx, tambahkan `proxy_set_header Upgrade $http_upgrade;` dan `proxy_set_header Connection "upgrade";`.

Alternatif tanpa berkas secrets: `-e HRM_USERS_JSON='{"admin_hr":{"password_hash":"pbkdf2_sha256$...","role":"admin","name":"Admin HR"}}'`.

### Catatan Docker

Image ini belum diuji build di lingkungan pengembangan (Docker daemon tidak tersedia saat paket disiapkan). Jalankan `docker build` dan `docker run` sekali sebelum publikasi, lalu pastikan `/_stcore/health` mengembalikan status 200.

## Pengujian

```bash
pip install pytest
HRM_DEMO_MODE=1 python -m pytest -q tests
```

Uji mencakup: password salah ditolak, login admin dan karyawan, semua halaman admin dan karyawan berjalan tanpa exception, dan pesan konfigurasi akun muncul bila akun kosong.

## Data

- Dataset bawaan: `data/Data Statistik deskriptif Gen Z.xlsx` (skema baseline V1 sampai V4).
- Template: `data/Template_Survei_Full_Model_GenZ.xlsx` (skema lengkap FK, WLB, KK, KO, MW, TI). **Berisi data contoh sintetis**, sehingga metrik akurasinya tidak bermakna.
- Responden dengan jawaban seragam di semua item (straightlining) dikeluarkan otomatis.
- Label High Risk: rata-rata turnover intention > 3,0. Ambang ini perlu dikaji ulang oleh tim peneliti.

## Metodologi singkat

- Model: Random Forest (200 pohon, kedalaman maksimum 5), seed 42.
- Skor risiko pada watchlist dan diagnosis memakai **validasi silang out-of-fold**, sehingga setiap responden dinilai oleh model yang tidak melihat datanya sendiri.
- Penjelasan: TreeSHAP dari model penuh. Jumlah SHAP ditambah baseline sama dengan probabilitas model (sudah diverifikasi).
- Simulator dan asesmen mandiri memakai model penuh.

## Perubahan dari v4.4

**Tampilan dan pengalaman pengguna**
- Tata letak baru dengan beranda, navigasi sidebar, dan kartu yang konsisten.
- Panduan tiga langkah di beranda dan halaman metodologi.
- Watchlist dengan filter, bilah risiko, pencarian ID, dan unduhan CSV.
- Diagnosis dengan gauge dan grafik profil konstruk dibanding populasi.
- Asesmen mandiri menampilkan tiga area prioritas dengan bahasa yang lebih ramah.
- Grafik Plotly seragam; label dan margin yang sebelumnya terpotong sudah diperbaiki.

**Keamanan**
- Password tidak lagi tertanam di kode. Akun memakai hash PBKDF2 dari secrets atau variabel lingkungan.
- Penguncian sementara setelah percobaan login gagal berulang.
- Mode demo hanya aktif dengan `HRM_DEMO_MODE=1`.

**Akurasi**
- Probabilitas per responden sekarang berasal dari validasi silang out-of-fold. Versi sebelumnya memakai prediksi pada data latih sendiri, yang terlalu optimistis (AUC in-sample sekitar 0,95 dibanding 0,72 out-of-fold pada data baseline).
- Peringatan muncul ketika jumlah responden kurang dari 100.

**Hosting**
- Versi dependensi dikunci, ditambah Dockerfile, healthcheck, dan konfigurasi Streamlit.
- Fungsi hash dipisahkan ke `security.py` agar bisa dipakai skrip CLI.

## Pertanyaan terbuka untuk tim peneliti

1. **Arah item V1_8.** Skema menandai item ini sebagai reverse dan simulator membalik nilainya. Uji validasi data sebelumnya justru menunjukkan alpha komitmen turun ketika item ini dibalik. Arah ini perlu dikonfirmasi ke kuesioner asli.
2. **Ambang label High Risk (3,0).** Perlu dasar teoretis atau pertimbangan dari tim.
3. **Penghapusan straightlining.** Aplikasi memakai aturan standar deviasi baris < 0,25 (menghapus 4 responden). Skrip validasi memakai jawaban identik di semua item (3 responden). Sebaiknya satu aturan saja yang dipakai di seluruh analisis.
4. **Data bersama.** Unggahan admin hanya berlaku di sesinya. Jika tim ingin satu dataset untuk semua admin, diperlukan penyimpanan terpusat.
