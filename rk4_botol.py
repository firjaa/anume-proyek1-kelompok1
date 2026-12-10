"""
Proyek 1 Analisis Numerik - Kelompok 1
Pengosongan Botol/Tandon (Hukum Torricelli) diselesaikan dengan Runge-Kutta orde 4 (RK4)

Model:  dh/dt = -k * sqrt(h),   k = Cd * (a/A) * sqrt(2g)
Solusi eksak: h(t) = (sqrt(h0) - k t / 2)^2  untuk t <= T_kosong = 2 sqrt(h0) / k
Satuan yang dipakai: cm dan detik (g = 981 cm/s^2)
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

# ------------------------------------------------------------------
# 1. Parameter (dari Parameter_semua_proyek.csv)
# ------------------------------------------------------------------
D_BOTOL = 10.0        # cm
D_LUBANG = 0.4        # cm (4 mm)
H0 = 25.0             # cm
G = 981.0             # cm/s^2
CD_DOSEN = 0.62

A_BOTOL = np.pi * (D_BOTOL / 2) ** 2      # luas penampang botol, cm^2
A_LUBANG = np.pi * (D_LUBANG / 2) ** 2    # luas lubang, cm^2


def konstanta_k(cd):
    """k = Cd * (a/A) * sqrt(2g)  [cm^0.5 / s]"""
    return cd * (A_LUBANG / A_BOTOL) * np.sqrt(2 * G)


def h_eksak(t, cd=1.0, h0=H0):
    """Solusi analitik Torricelli; setelah kosong tingginya tetap 0."""
    k = konstanta_k(cd)
    akar = np.sqrt(h0) - k * np.asarray(t, dtype=float) / 2
    return np.where(akar > 0, akar ** 2, 0.0)


def waktu_kosong(cd=1.0, h0=H0):
    return 2 * np.sqrt(h0) / konstanta_k(cd)


# ------------------------------------------------------------------
# 2. Implementasi RK4 (ditulis sendiri, bukan pustaka)
# ------------------------------------------------------------------
def rk4(f, t0, y0, t_akhir, h, batas_bawah=None):
    """RK4 klasik untuk dy/dt = f(t, y). Mengembalikan array t dan y.
    batas_bawah: jika diisi (mis. 0), nilai y tidak boleh turun di bawahnya
    (tinggi air secara fisik tidak bisa negatif)."""
    n = int(round((t_akhir - t0) / h))
    t = t0 + h * np.arange(n + 1)
    y = np.empty(n + 1)
    y[0] = y0
    for i in range(n):
        k1 = f(t[i], y[i])
        k2 = f(t[i] + h / 2, y[i] + h / 2 * k1)
        k3 = f(t[i] + h / 2, y[i] + h / 2 * k2)
        k4 = f(t[i] + h, y[i] + h * k3)
        y[i + 1] = y[i] + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if batas_bawah is not None and y[i + 1] < batas_bawah:
            y[i + 1] = batas_bawah
    return t, y


def f_torricelli(cd):
    k = konstanta_k(cd)
    # max(h,0) supaya akar tidak negatif ketika botol hampir kosong
    return lambda t, h: -k * np.sqrt(max(h, 0.0))


def main():
    hasil = {}
    data = pd.read_csv("data/P1_eksperimen_botol.csv")
    t_data = data["waktu_s"].to_numpy(float)
    h_data = data["tinggi_air_cm"].to_numpy(float)

    hasil["parameter"] = {
        "A_botol_cm2": A_BOTOL, "a_lubang_cm2": A_LUBANG,
        "rasio_a_A": A_LUBANG / A_BOTOL,
        "k_cd1": konstanta_k(1.0), "k_cd062": konstanta_k(CD_DOSEN),
        "T_kosong_cd1": waktu_kosong(1.0), "T_kosong_cd062": waktu_kosong(CD_DOSEN),
    }

    # ------------------------------------------------------------------
    # 3. Verifikasi pada fungsi uji y' = -y, y(0)=1 (eksak e^-t)
    # ------------------------------------------------------------------
    verif = []
    for h in [0.5, 0.25, 0.125, 0.0625]:
        t, y = rk4(lambda t, y: -y, 0, 1.0, 2.0, h)
        err = abs(y[-1] - np.exp(-2.0))
        verif.append({"h": h, "y_rk4": y[-1], "y_eksak": np.exp(-2.0), "galat": err})
    for i in range(1, len(verif)):
        verif[i]["orde"] = np.log(verif[i - 1]["galat"] / verif[i]["galat"]) / np.log(2)
    hasil["verifikasi_uji"] = verif

    # ------------------------------------------------------------------
    # 4. Variasi ukuran langkah pada model Torricelli (Cd = 0.62), t = 0..200 s
    # ------------------------------------------------------------------
    T_UJI = 200.0
    f = f_torricelli(CD_DOSEN)
    variasi = []
    for h in [20, 10, 5, 2, 1, 0.5]:
        t, y = rk4(f, 0, H0, T_UJI, h)
        ye = h_eksak(t, CD_DOSEN)
        g_akhir = abs(y[-1] - ye[-1])
        variasi.append({
            "h": h, "n_langkah": len(t) - 1, "h_rk4_t200": y[-1], "h_eksak_t200": ye[-1],
            "galat_mutlak_t200": g_akhir, "galat_relatif_persen_t200": 100 * g_akhir / ye[-1],
            "galat_maks": float(np.max(np.abs(y - ye))),
        })
    for i in range(1, len(variasi)):
        a, b = variasi[i - 1], variasi[i]
        b["orde_lokal"] = np.log(a["galat_maks"] / b["galat_maks"]) / np.log(a["h"] / b["h"])
    hs = np.array([v["h"] for v in variasi])
    es = np.array([v["galat_maks"] for v in variasi])
    slope = np.polyfit(np.log(hs), np.log(es), 1)[0]
    hasil["variasi_h"] = variasi
    hasil["orde_kemiringan_0_200"] = slope

    # Orde ketika integrasi melewati titik kosong (t = 0..300 s) -> akar tidak mulus
    variasi2 = []
    for h in [20, 10, 5, 2, 1, 0.5]:
        t, y = rk4(f, 0, H0, 300.0, h)
        variasi2.append({"h": h, "galat_maks": float(np.max(np.abs(y - h_eksak(t, CD_DOSEN))))})
    slope2 = np.polyfit(np.log(hs), np.log([v["galat_maks"] for v in variasi2]), 1)[0]
    hasil["variasi_h_lewat_kosong"] = variasi2
    hasil["orde_kemiringan_0_300"] = slope2

    # ------------------------------------------------------------------
    # 5. Pembanding pustaka: scipy solve_ivp (RK45, toleransi ketat)
    # ------------------------------------------------------------------
    sol = solve_ivp(lambda t, y: [-konstanta_k(CD_DOSEN) * np.sqrt(max(y[0], 0))],
                    (0, T_UJI), [H0], method="RK45", rtol=1e-10, atol=1e-12,
                    t_eval=np.arange(0, T_UJI + 1, 10))
    t10, y10 = rk4(f, 0, H0, T_UJI, 10)
    hasil["pembanding_scipy"] = {
        "selisih_maks_rk4h10_vs_scipy": float(np.max(np.abs(y10 - sol.y[0]))),
        "selisih_maks_scipy_vs_eksak": float(np.max(np.abs(sol.y[0] - h_eksak(sol.t, CD_DOSEN)))),
        "nfev_scipy": int(sol.nfev), "nfev_rk4_h10": 4 * 20,
    }

    # ------------------------------------------------------------------
    # 6. Bandingkan dengan data eksperimen (Cd = 1 vs Cd = 0.62 vs Cd hasil fit)
    # ------------------------------------------------------------------
    mask = t_data <= 200   # setelah ~200 s botol sudah kosong; sisa nilai = derau/sisa air
    def sse(cd):
        t, y = rk4(f_torricelli(cd), 0, H0, 200, 1.0)
        y_interp = np.interp(t_data[mask], t, y)
        return np.sum((y_interp - h_data[mask]) ** 2)
    fit = minimize_scalar(sse, bounds=(0.3, 1.2), method="bounded")
    cd_fit = fit.x

    # Artefak numerik: tanpa pembatas, RK4 bisa menghasilkan tinggi negatif setelah kosong
    hasil["artefak_negatif"] = {
        "cd1_h10": float(rk4(f_torricelli(1.0), 0, H0, 400, 10)[1].min()),
        "cd062_h10": float(rk4(f_torricelli(CD_DOSEN), 0, H0, 400, 10)[1].min()),
        "cd062_h1": float(rk4(f_torricelli(CD_DOSEN), 0, H0, 400, 1)[1].min()),
    }

    tabel = []
    for ti, hi in zip(t_data, h_data):
        r = {"t": ti, "h_data": hi}
        for nama, cd in [("cd1", 1.0), ("cd062", CD_DOSEN), ("cdfit", cd_fit)]:
            t, y = rk4(f_torricelli(cd), 0, H0, 400, 10, batas_bawah=0.0)   # h = 10 s, pas grid data
            r[f"h_{nama}"] = float(np.interp(ti, t, y))
        tabel.append(r)
    def rmse(key, m):
        return float(np.sqrt(np.mean([(r[key] - r["h_data"]) ** 2 for r, mm in zip(tabel, m) if mm])))
    def mape(key, m):
        return float(np.mean([abs(r[key] - r["h_data"]) / r["h_data"] * 100
                              for r, mm in zip(tabel, m) if mm and r["h_data"] >= 1.0]))
    hasil["data_vs_model"] = {
        "cd_fit": cd_fit, "T_kosong_cdfit": waktu_kosong(cd_fit),
        "rmse_cd1": rmse("h_cd1", mask), "rmse_cd062": rmse("h_cd062", mask), "rmse_cdfit": rmse("h_cdfit", mask),
        "mape_cd1": mape("h_cd1", mask), "mape_cd062": mape("h_cd062", mask), "mape_cdfit": mape("h_cdfit", mask),
        "tabel": tabel,
    }

    # Cd dari linearisasi: sqrt(h) = sqrt(h0) - (k/2) t  -> regresi linear (pembanding)
    m_lin = (t_data <= 170) & (h_data > 0)
    p = np.polyfit(t_data[m_lin], np.sqrt(h_data[m_lin]), 1)
    k_lin = -2 * p[0]
    hasil["cd_linearisasi"] = k_lin / konstanta_k(1.0)

    # ------------------------------------------------------------------
    # 7. Pengaruh derau: Monte Carlo, beri derau sigma ke data sintetis lalu fit Cd ulang
    # ------------------------------------------------------------------
    rng = np.random.default_rng(42)
    t_grid = np.arange(0, 201, 10.0)
    h_bersih = h_eksak(t_grid, CD_DOSEN)
    derau = {}
    for sigma in [0.0, 0.1, 0.2, 0.5, 1.0]:
        cds = []
        for _ in range(200):
            h_noisy = h_bersih + rng.normal(0, sigma, size=h_bersih.size)
            h_noisy[0] = H0
            def sse_n(cd):
                return np.sum((h_eksak(t_grid, cd) - h_noisy) ** 2)
            cds.append(minimize_scalar(sse_n, bounds=(0.3, 1.2), method="bounded").x)
        cds = np.array(cds)
        derau[str(sigma)] = {"cd_rata": float(cds.mean()), "cd_std": float(cds.std()),
                            "T_rata": float(np.mean(waktu_kosong(cds))), "T_std": float(np.std(waktu_kosong(cds)))}
    hasil["derau_montecarlo"] = derau
    resid = np.array([r["h_cdfit"] - r["h_data"] for r, m in zip(tabel, mask) if m])
    hasil["std_residu_data"] = float(resid.std(ddof=1))

    # Galat terhadap data untuk berbagai h (menunjukkan h kecil tidak selalu lebih akurat vs data)
    gvsdata = []
    for h in [20, 10, 5, 1, 0.5]:
        t, y = rk4(f_torricelli(cd_fit), 0, H0, 200, h)
        yi = np.interp(t_data[mask], t, y)
        gvsdata.append({"h": h, "rmse_vs_data": float(np.sqrt(np.mean((yi - h_data[mask]) ** 2))),
                        "galat_maks_vs_eksak": float(np.max(np.abs(y - h_eksak(t, cd_fit))))})
    hasil["h_vs_data"] = gvsdata

    # ------------------------------------------------------------------
    # 8. Interpretasi: tandon rumah (asumsi, lihat laporan)
    # ------------------------------------------------------------------
    D_T, H_T, D_KRAN = 100.0, 120.0, 1.27     # cm
    k_t = cd_fit * (np.pi * (D_KRAN / 2) ** 2) / (np.pi * (D_T / 2) ** 2) * np.sqrt(2 * G)
    T_t = 2 * np.sqrt(H_T) / k_t
    t_tandon, y_tandon = rk4(lambda t, h: -k_t * np.sqrt(max(h, 0)), 0, H_T, np.ceil(T_t / 60) * 60, 60)
    vol = np.pi * (D_T / 2) ** 2 * y_tandon / 1000   # liter
    idx_half = int(np.argmax(vol <= vol[0] / 2))
    hasil["tandon"] = {"D_cm": D_T, "H_cm": H_T, "D_kran_cm": D_KRAN, "cd": cd_fit,
                       "volume_L": float(vol[0]), "T_kosong_s": float(T_t), "T_kosong_menit": float(T_t / 60),
                       "menit_setengah_volume_rk4": float(t_tandon[idx_half] / 60),
                       "menit_setengah_volume_eksak": float((np.sqrt(H_T) - np.sqrt(H_T / 2)) * 2 / k_t / 60),
                       "debit_awal_L_per_menit": float(np.pi * (D_T / 2) ** 2 * k_t * np.sqrt(H_T) * 60 / 1000)}

    # ------------------------------------------------------------------
    # 9. Grafik
    # ------------------------------------------------------------------
    plt.rcParams.update({"font.size": 11, "figure.dpi": 150})
    tt = np.linspace(0, 380, 800)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(t_data, h_data, "ko", ms=5, label="Data eksperimen")
    for cd, st, lab in [(1.0, "--", "RK4, Cd = 1 (ideal)"), (CD_DOSEN, "-", "RK4, Cd = 0,62"),
                        (cd_fit, ":", f"RK4, Cd fit = {cd_fit:.3f}".replace(".", ","))]:
        t, y = rk4(f_torricelli(cd), 0, H0, 380, 1, batas_bawah=0.0)
        ax.plot(t, y, st, lw=2, label=lab)
    ax.axvspan(200, 380, color="0.9", zorder=0)
    ax.text(290, 18, "zona botol sudah kosong\n(sisa nilai = derau)", ha="center", fontsize=9)
    ax.set_xlabel("waktu (s)"); ax.set_ylabel("tinggi air h (cm)")
    ax.set_title("Pengosongan botol: data vs RK4"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig("fig/01_data_vs_rk4.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(tt, h_eksak(tt, CD_DOSEN), "k-", lw=1, label="Eksak")
    for h, mk in [(20, "s"), (10, "o"), (5, "^")]:
        t, y = rk4(f, 0, H0, 240, h)
        ax.plot(t, y, mk, ms=5, mfc="none", label=f"RK4 h = {h} s")
    ax.set_xlim(0, 240); ax.set_xlabel("waktu (s)"); ax.set_ylabel("h (cm)")
    ax.set_title("RK4 vs solusi eksak (Cd = 0,62)"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig("fig/02_rk4_vs_eksak.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.loglog(hs, es, "o-", lw=2, label=f"t = 0–200 s (kemiringan {slope:.2f})")
    ax.loglog(hs, [v["galat_maks"] for v in variasi2], "s--", lw=2,
              label=f"t = 0–300 s, lewat titik kosong (kemiringan {slope2:.2f})")
    ax.loglog(hs, es[-1] * (hs / hs[-1]) ** 4, "k:", label="acuan O(h⁴)")
    ax.set_xlabel("ukuran langkah h (s)"); ax.set_ylabel("galat maksimum (cm)")
    ax.set_title("Orde konvergensi RK4"); ax.legend(fontsize=9); ax.grid(alpha=.3, which="both")
    fig.tight_layout(); fig.savefig("fig/03_orde_konvergensi.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    res_all = [r["h_data"] - r["h_cdfit"] for r in tabel]
    ax.axhline(0, color="k", lw=1)
    ax.stem(t_data, res_all)
    ax.axvspan(200, 380, color="0.9", zorder=0)
    ax.set_xlabel("waktu (s)"); ax.set_ylabel("residu data − model (cm)")
    ax.set_title("Residu: derau pengukuran"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig("fig/04_residu.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    sig = [float(s) for s in derau]
    ax.errorbar(sig, [derau[s]["cd_rata"] for s in derau], yerr=[derau[s]["cd_std"] for s in derau],
                fmt="o-", capsize=4)
    ax.axhline(CD_DOSEN, color="k", ls=":", label="Cd sebenarnya 0,62")
    ax.set_xlabel("simpangan baku derau σ (cm)"); ax.set_ylabel("Cd hasil fit (rata ± std)")
    ax.set_title("Pengaruh derau terhadap estimasi Cd (200 simulasi)"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig("fig/05_derau_cd.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ax.plot(t_tandon / 60, vol, "-", lw=2)
    ax.axhline(vol[0] / 2, ls=":", color="k")
    ax.set_xlabel("waktu (menit)"); ax.set_ylabel("volume air (liter)")
    ax.set_title("Simulasi pengosongan tandon rumah (RK4, h = 60 s)"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig("fig/06_tandon.png"); plt.close(fig)

    with open("hasil.json", "w") as fp:
        json.dump(hasil, fp, indent=2, default=float)
    return hasil


if __name__ == "__main__":
    h = main()
    print(json.dumps({k: v for k, v in h.items() if k not in ("data_vs_model",)}, indent=1, default=float))
    print(json.dumps({k: v for k, v in h["data_vs_model"].items() if k != "tabel"}, indent=1))
