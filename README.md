# Proyek 1 Analisis Numerik - Kelompok 1

**Debit Sungai dan Pengosongan Tandon** - kasus botol/tandon diselesaikan dengan **Runge-Kutta orde 4 (RK4)**.

- `index.html` : halaman web interaktif (simulator RK4, uji orde konvergensi, kalkulator tandon)
- `rk4_botol.py` : skrip Python lengkap untuk laporan (numpy, pandas, scipy, matplotlib)
- `data/` : dataset dari dosen (P1_eksperimen_botol.csv) dan parameter

Jalankan:
```
pip install numpy pandas scipy matplotlib
mkdir fig
python rk4_botol.py
```

Hasil utama: Cd hasil fit = 0,618 - orde konvergensi terukur 4,08 - botol 25 cm kosong ~228 s - tandon ~1000 L (kran 1/2") kosong ~83 menit.
