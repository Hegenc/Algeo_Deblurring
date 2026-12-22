import os
import time
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
})

COLORS = {
    "motion": "#0072B2",
    "gaussian": "#D55E00",
    "box": "#009E73",
    "mosaic": "#CC79A7",
    "bokeh": "#E69F00",
}

def load_font(size):
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()

def create_text_image(size=256):
    img = Image.new("L", (size, size), color=240)
    draw = ImageDraw.Draw(img)
    font_big = load_font(30)
    font_med = load_font(26)
    lines = [
        ("CONFIDENTIAL", font_big, 32),
        ("PIN: 482910", font_big, 88),
        ("IF2123 ITB", font_med, 144),
        ("DO NOT SHARE", font_med, 196),
    ]
    for text, font, y in lines:
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        draw.text(((size - tw) // 2, y), text, fill=18, font=font)
    return np.asarray(img, dtype=np.float64) / 255.0

def load_or_create_photo(size=256):
    for name in ("input_photo.png", "input_photo.jpg", "input_photo.jpeg"):
        if os.path.exists(name):
            im = Image.open(name).convert("RGB")
            w, h = im.size
            side = min(w, h)
            left = (w - side) // 2
            top = (h - side) // 2
            im = im.crop((left, top, left + side, top + side)).resize((size, size), Image.Resampling.LANCZOS)
            return np.asarray(im, dtype=np.float64) / 255.0, name
    y, x = np.mgrid[0:size, 0:size] / float(size)
    img = np.zeros((size, size, 3), dtype=np.float64)
    img[:, :, 0] = 0.25 + 0.55 * y
    img[:, :, 1] = 0.45 + 0.35 * (1.0 - y)
    img[:, :, 2] = 0.75 - 0.30 * y
    circle = ((x - 0.32) ** 2 + (y - 0.34) ** 2) <= 0.16 ** 2
    img[circle] = [0.92, 0.32, 0.20]
    rect = (x >= 0.55) & (x <= 0.88) & (y >= 0.22) & (y <= 0.78)
    img[rect] = [0.12, 0.20, 0.32]
    stripes = rect & (((np.floor(x * 40) + np.floor(y * 40)) % 2) == 0)
    img[stripes] = [0.94, 0.86, 0.30]
    tri = (y >= 0.58) & (y <= 0.88) & (np.abs(x - 0.30) <= (y - 0.58) * 0.75)
    img[tri] = [0.10, 0.62, 0.45]
    return img, "synthetic_geometric"

def create_video_secret_bitmap():
    glyphs = {
        "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
        "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
        "G": ["01110", "10001", "10000", "10111", "10001", "10001", "01110"],
        "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
        "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    }
    word = "ALGEO"
    small = np.ones((7, 29), dtype=np.float64)
    col = 0
    for ch in word:
        g = glyphs[ch]
        for r in range(7):
            for c in range(5):
                if g[r][c] == "1":
                    small[r, col + c] = 0.08
        col += 6
    scaled = np.repeat(np.repeat(small, 2, axis=0), 2, axis=1)
    canvas = np.ones((24, 64), dtype=np.float64) * 0.96
    canvas[5:19, 3:61] = scaled
    return canvas

def build_1d_blur_matrix(n, kernel):
    A = np.zeros((n, n), dtype=np.float64)
    r = len(kernel) // 2
    for i in range(n):
        for j in range(-r, r + 1):
            col = i + j
            if col < 0:
                col = -col
            elif col >= n:
                col = 2 * n - 2 - col
            col = max(0, min(n - 1, col))
            A[i, col] += kernel[j + r]
    return A

def build_mosaic_matrix(n, block_size):
    M = np.zeros((n, n), dtype=np.float64)
    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        M[start:end, start:end] = 1.0 / (end - start)
    return M

def make_gaussian_kernel(sigma, radius=None):
    if radius is None:
        radius = int(np.ceil(3 * sigma))
    x = np.arange(-radius, radius + 1)
    k = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    return k / k.sum()

def make_disk_psf(radius):
    r = int(np.ceil(radius))
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    psf = ((x ** 2 + y ** 2) <= radius ** 2).astype(np.float64)
    return psf / psf.sum()

def apply_separable(img, A1, A2):
    if img.ndim == 2:
        return A1 @ img @ A2.T
    return np.stack([A1 @ img[:, :, c] @ A2.T for c in range(img.shape[2])], axis=2)

def add_realistic_noise(img, noise_std=0.003, rng=None):
    if rng is None:
        rng = np.random.default_rng(42)
    noisy = img + rng.normal(0.0, noise_std, size=img.shape)
    clipped = np.clip(noisy, 0.0, 1.0)
    return np.round(clipped * 255.0) / 255.0

def deblur_separable_svd(blurred, A1, A2, mode="tikhonov", param=0.01):
    U1, s1, Vt1 = np.linalg.svd(A1)
    U2, s2, Vt2 = np.linalg.svd(A2)
    S = np.outer(s1, s2)

    def solve_ch(B):
        B_hat = U1.T @ B @ U2
        if mode == "naive":
            X_hat = np.where(S > 1e-12, B_hat / np.maximum(S, 1e-12), 0.0)
        elif mode == "tsvd":
            X_hat = np.where(S >= param, B_hat / np.maximum(S, 1e-12), 0.0)
        else:
            X_hat = (S / (S ** 2 + param ** 2)) * B_hat
        return Vt1.T @ X_hat @ Vt2

    if blurred.ndim == 2:
        return np.clip(solve_ch(blurred), 0.0, 1.0)
    out = np.stack([solve_ch(blurred[:, :, c]) for c in range(blurred.shape[2])], axis=2)
    return np.clip(out, 0.0, 1.0)

def fft_convolve2d_reflect(img, psf):
    ph, pw = psf.shape
    pad_h, pad_w = ph * 2, pw * 2

    def conv_ch(ch):
        padded = np.pad(ch, ((pad_h, pad_h), (pad_w, pad_w)), mode="reflect")
        H_p, W_p = padded.shape
        psf_p = np.zeros((H_p, W_p), dtype=np.float64)
        psf_p[:ph, :pw] = psf
        psf_p = np.roll(psf_p, -(ph // 2), axis=0)
        psf_p = np.roll(psf_p, -(pw // 2), axis=1)
        out = np.fft.ifft2(np.fft.fft2(padded) * np.fft.fft2(psf_p)).real
        return out[pad_h:pad_h + ch.shape[0], pad_w:pad_w + ch.shape[1]]

    if img.ndim == 2:
        return conv_ch(img)
    return np.stack([conv_ch(img[:, :, c]) for c in range(img.shape[2])], axis=2)

def wiener_deblur_2d(blurred, psf, K_w=0.002):
    ph, pw = psf.shape
    pad_h, pad_w = ph * 2, pw * 2

    def deconv_ch(ch):
        padded = np.pad(ch, ((pad_h, pad_h), (pad_w, pad_w)), mode="reflect")
        H_p, W_p = padded.shape
        psf_p = np.zeros((H_p, W_p), dtype=np.float64)
        psf_p[:ph, :pw] = psf
        psf_p = np.roll(psf_p, -(ph // 2), axis=0)
        psf_p = np.roll(psf_p, -(pw // 2), axis=1)
        H_f = np.fft.fft2(psf_p)
        B_f = np.fft.fft2(padded)
        W_f = np.conj(H_f) / (np.abs(H_f) ** 2 + K_w)
        rec = np.fft.ifft2(B_f * W_f).real
        return rec[pad_h:pad_h + ch.shape[0], pad_w:pad_w + ch.shape[1]]

    if blurred.ndim == 2:
        return np.clip(deconv_ch(blurred), 0.0, 1.0)
    out = np.stack([deconv_ch(blurred[:, :, c]) for c in range(blurred.shape[2])], axis=2)
    return np.clip(out, 0.0, 1.0)

def compute_psnr(ref, est):
    mse = float(np.mean((ref - est) ** 2))
    if mse < 1e-12:
        return 100.0
    return float(10.0 * np.log10(1.0 / mse))

def compute_ssim(img1, img2):
    if img1.ndim == 3:
        return float(np.mean([compute_ssim(img1[:, :, c], img2[:, :, c]) for c in range(img1.shape[2])]))
    h, w = img1.shape
    k = make_gaussian_kernel(1.5, radius=3)
    G1 = build_1d_blur_matrix(h, k)
    G2 = build_1d_blur_matrix(w, k)
    mu1 = G1 @ img1 @ G2.T
    mu2 = G1 @ img2 @ G2.T
    sig1_sq = np.maximum(G1 @ (img1 ** 2) @ G2.T - mu1 ** 2, 0.0)
    sig2_sq = np.maximum(G1 @ (img2 ** 2) @ G2.T - mu2 ** 2, 0.0)
    sig12 = G1 @ (img1 * img2) @ G2.T - mu1 * mu2
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    num = (2.0 * mu1 * mu2 + C1) * (2.0 * sig12 + C2)
    den = (mu1 ** 2 + mu2 ** 2 + C1) * (sig1_sq + sig2_sq + C2)
    return float(np.mean(num / den))

def build_frame_mosaic_system(H, W, block_size, dx, dy, bg_val=0.96):
    rows = []
    offsets = []
    inv_area = 1.0 / (block_size * block_size)
    for r0 in range(-dy, H, block_size):
        for c0 in range(-dx, W, block_size):
            row = np.zeros(H * W, dtype=np.float64)
            out_count = 0
            for dr in range(block_size):
                rr = r0 + dr
                for dc in range(block_size):
                    cc = c0 + dc
                    if 0 <= rr < H and 0 <= cc < W:
                        row[rr * W + cc] = inv_area
                    else:
                        out_count += 1
            if np.any(row > 0):
                rows.append(row)
                offsets.append(out_count * bg_val * inv_area)
    return np.asarray(rows, dtype=np.float64), np.asarray(offsets, dtype=np.float64)

def render_mosaic_frame(img, block_size, dx, dy, bg_val=0.96, noise_std=0.003, rng=None):
    H, W = img.shape
    out = np.zeros_like(img)
    for r0 in range(-dy, H, block_size):
        for c0 in range(-dx, W, block_size):
            vals = []
            for dr in range(block_size):
                rr = r0 + dr
                for dc in range(block_size):
                    cc = c0 + dc
                    if 0 <= rr < H and 0 <= cc < W:
                        vals.append(img[rr, cc])
                    else:
                        vals.append(bg_val)
            avg = float(np.mean(vals))
            if rng is not None:
                avg = float(np.clip(avg + rng.normal(0.0, noise_std), 0.0, 1.0))
                avg = np.round(avg * 255.0) / 255.0
            for dr in range(block_size):
                rr = r0 + dr
                for dc in range(block_size):
                    cc = c0 + dc
                    if 0 <= rr < H and 0 <= cc < W:
                        out[rr, cc] = avg
    return out

def main():
    os.makedirs("figures", exist_ok=True)
    rng = np.random.default_rng(2026)

    N = 256
    text_img = create_text_image(N)
    photo_img, photo_src = load_or_create_photo(N)

    I_N = np.eye(N, dtype=np.float64)
    A_motion = build_1d_blur_matrix(N, np.ones(15) / 15.0)
    A_gauss = build_1d_blur_matrix(N, make_gaussian_kernel(3.0))
    A_box = build_1d_blur_matrix(N, np.ones(9) / 9.0)
    A_mosaic = build_mosaic_matrix(N, 8)
    psf_bokeh = make_disk_psf(5.0)

    s_motion = np.linalg.svd(A_motion, compute_uv=False)
    s_gauss = np.linalg.svd(A_gauss, compute_uv=False)
    s_box = np.linalg.svd(A_box, compute_uv=False)
    s_mosaic = np.linalg.svd(A_mosaic, compute_uv=False)

    print("=== OPERATOR SPECTRAL PROPERTIES (1D Size 256) ===")
    for name, s in [("Motion (L=15)", s_motion), ("Gaussian (sigma=3.0)", s_gauss),
                    ("Box (k=9)", s_box), ("Static Mosaic (b=8)", s_mosaic)]:
        rank = int(np.sum(s > 1e-10))
        cond = s[0] / s[-1] if s[-1] > 1e-15 else np.inf
        print(f"{name:22s} | Rank: {rank:3d}/256 | s_max: {s[0]:.4f} | s_min: {s[-1]:.3e} | Cond: {cond:.3e}")

    plt.figure(figsize=(6.5, 4.0))
    idx = np.arange(1, N + 1)
    plt.semilogy(idx, np.maximum(s_motion, 1e-16), color=COLORS["motion"], lw=2.0, label="Motion Blur (L=15)")
    plt.semilogy(idx, np.maximum(s_gauss, 1e-16), color=COLORS["gaussian"], lw=2.0, label="Gaussian Blur (σ=3.0)")
    plt.semilogy(idx, np.maximum(s_box, 1e-16), color=COLORS["box"], lw=2.0, label="Box Blur (k=9)")
    plt.semilogy(idx, np.maximum(s_mosaic, 1e-16), color=COLORS["mosaic"], lw=2.0, ls="--", label="Static Mosaic (b=8)")
    plt.ylim(1e-16, 2.0)
    plt.xlabel("Singular Value Index $i$")
    plt.ylabel("Singular Value $\\sigma_i$ (log scale)")
    plt.title("Singular Value Decay of 1D Degradation Operators ($N=256$)")
    plt.legend(loc="lower left", fontsize=8.5)
    plt.tight_layout()
    plt.savefig("figures/fig1_singular_values.png", dpi=300)
    plt.close()

    def run_static_suite(img, label, fig_path):
        print(f"\n=== STATIC DEBLURRING RESULTS: {label} ===")
        specs = [
            ("Motion (L=15)", "sep", (I_N, A_motion), 0.04, 0.015),
            ("Gaussian (σ=3)", "sep", (A_gauss, A_gauss), 0.03, 0.012),
            ("Box (k=9)", "sep", (A_box, A_box), 0.05, 0.018),
            ("Bokeh (R=5)", "fft", psf_bokeh, None, 0.0015),
            ("Static Mosaic (b=8)", "sep", (A_mosaic, A_mosaic), 0.05, 0.01),
        ]
        fig, axes = plt.subplots(len(specs), 4, figsize=(10.0, 11.5))
        col_titles = ["Blurred + Noise", "Naive Inverse", "TSVD", "Tikhonov / Wiener"]
        for c, title in enumerate(col_titles):
            axes[0, c].set_title(title, fontsize=10, fontweight="bold")

        blurred_store = {}
        for r, (name, kind, op, tsvd_tau, reg_param) in enumerate(specs):
            t0 = time.perf_counter()
            if kind == "sep":
                A1, A2 = op
                B = add_realistic_noise(apply_separable(img, A1, A2), 0.003, rng)
                rec_naive = deblur_separable_svd(B, A1, A2, "naive")
                rec_tsvd = deblur_separable_svd(B, A1, A2, "tsvd", tsvd_tau)
                rec_reg = deblur_separable_svd(B, A1, A2, "tikhonov", reg_param)
            else:
                B = add_realistic_noise(fft_convolve2d_reflect(img, op), 0.003, rng)
                rec_naive = wiener_deblur_2d(B, op, K_w=1e-9)
                rec_tsvd = wiener_deblur_2d(B, op, K_w=0.01)
                rec_reg = wiener_deblur_2d(B, op, K_w=reg_param)
            dt = (time.perf_counter() - t0) * 1000.0
            blurred_store[name] = B

            p_b, s_b = compute_psnr(img, B), compute_ssim(img, B)
            p_n, s_n = compute_psnr(img, rec_naive), compute_ssim(img, rec_naive)
            p_t, s_t = compute_psnr(img, rec_tsvd), compute_ssim(img, rec_tsvd)
            p_r, s_r = compute_psnr(img, rec_reg), compute_ssim(img, rec_reg)
            print(f"{name:20s} | Blur: {p_b:5.2f} dB ({s_b:.3f}) | Naive: {p_n:5.2f} dB ({s_n:.3f}) | TSVD/W2: {p_t:5.2f} dB ({s_t:.3f}) | Reg: {p_r:5.2f} dB ({s_r:.3f}) | {dt:.1f} ms")

            panels = [B, rec_naive, rec_tsvd, rec_reg]
            for c, p_img in enumerate(panels):
                ax = axes[r, c]
                ax.imshow(p_img, cmap="gray" if img.ndim == 2 else None, vmin=0, vmax=1)
                ax.set_xticks([])
                ax.set_yticks([])
                if c == 0:
                    ax.set_ylabel(name, fontsize=9, fontweight="bold")
                if kind == "fft" and c == 2:
                    ax.set_xlabel(f"Wiener (K=0.01)\n{p_t:.2f} dB", fontsize=8)
                else:
                    vals = [p_b, p_n, p_t, p_r]
                    ax.set_xlabel(f"PSNR: {vals[c]:.2f} dB", fontsize=8)

        plt.tight_layout()
        plt.savefig(fig_path, dpi=300)
        plt.close()
        return blurred_store

    blurred_text = run_static_suite(text_img, "Redacted Text (256x256)", "figures/fig2_static_text_deblur.png")
    run_static_suite(photo_img, f"Photo ({photo_src}, 256x256)", "figures/fig3_static_photo_deblur.png")

    fig, axes = plt.subplots(1, 5, figsize=(11.5, 2.5))
    for ax, (name, B) in zip(axes, blurred_text.items()):
        F = np.fft.fftshift(np.fft.fft2(B - np.mean(B)))
        mag = np.log1p(np.abs(F))
        ax.imshow(mag, cmap="viridis")
        ax.set_title(name, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    plt.suptitle("2D DFT Log-Magnitude Spectral Fingerprints of Censorship Filters", fontsize=10.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig("figures/fig4_dft_fingerprints.png", dpi=300)
    plt.close()

    lambdas = np.logspace(-4, 0, 21)
    B_g_test = blurred_text["Gaussian (σ=3)"]
    B_m_test = blurred_text["Motion (L=15)"]
    B_b_test = blurred_text["Box (k=9)"]
    psnr_g = [compute_psnr(text_img, deblur_separable_svd(B_g_test, A_gauss, A_gauss, "tikhonov", lam)) for lam in lambdas]
    psnr_m = [compute_psnr(text_img, deblur_separable_svd(B_m_test, I_N, A_motion, "tikhonov", lam)) for lam in lambdas]
    psnr_b = [compute_psnr(text_img, deblur_separable_svd(B_b_test, A_box, A_box, "tikhonov", lam)) for lam in lambdas]

    print("\n=== TIKHONOV OPTIMAL LAMBDA (TEXT IMAGE) ===")
    for lbl, arr in [("Motion", psnr_m), ("Gaussian", psnr_g), ("Box", psnr_b)]:
        best_i = int(np.argmax(arr))
        print(f"{lbl:10s} | Best lambda: {lambdas[best_i]:.5f} | Peak PSNR: {arr[best_i]:.2f} dB")

    plt.figure(figsize=(6.5, 4.0))
    plt.semilogx(lambdas, psnr_m, marker="o", ms=4, color=COLORS["motion"], lw=2.0, label="Motion Blur (L=15)")
    plt.semilogx(lambdas, psnr_g, marker="s", ms=4, color=COLORS["gaussian"], lw=2.0, label="Gaussian Blur (σ=3.0)")
    plt.semilogx(lambdas, psnr_b, marker="^", ms=4, color=COLORS["box"], lw=2.0, label="Box Blur (k=9)")
    plt.xlabel("Tikhonov Regularization Parameter $\\lambda$ (log scale)")
    plt.ylabel("Reconstruction PSNR (dB)")
    plt.title("Bias-Variance Trade-off in Tikhonov Regularization (8-bit + Noise)")
    plt.legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig("figures/fig5_regularization_tradeoff.png", dpi=300)
    plt.close()

    secret = create_video_secret_bitmap()
    H_v, W_v = secret.shape
    N_v = H_v * W_v
    b_v = 4
    bg_val = 0.96
    x_true = secret.flatten()

    shifts_2d = [(dx, dy) for dy in range(b_v) for dx in range(b_v)] + [(1, 2), (2, 1), (3, 0), (0, 3)]
    shifts_1d = [(t % b_v, 0) for t in range(len(shifts_2d))]
    checkpoints = [1, 2, 4, 6, 8, 10, 12, 14, 16, 20]

    def eval_video_sequence(shifts, jitter=False, lam=0.01):
        A_list, b_list = [], []
        ranks, psnrs, snaps = [], [], {}
        for t, (dx, dy) in enumerate(shifts, start=1):
            M_true, off_true = build_frame_mosaic_system(H_v, W_v, b_v, dx, dy, bg_val)
            y_obs = M_true @ x_true + off_true
            y_noisy = np.round(np.clip(y_obs + rng.normal(0.0, 0.003, size=y_obs.shape), 0.0, 1.0) * 255.0) / 255.0
            if jitter and (t % 5 == 0):
                dx_est = (dx + 1) % b_v
                M_est, off_est = build_frame_mosaic_system(H_v, W_v, b_v, dx_est, dy, bg_val)
                if M_est.shape[0] != y_noisy.shape[0]:
                    M_est, off_est = M_true, off_true
            else:
                M_est, off_est = M_true, off_true
            A_list.append(M_est)
            b_list.append(y_noisy - off_est)

            if t in checkpoints:
                A_stack = np.vstack(A_list)
                b_stack = np.concatenate(b_list)
                rk = int(np.linalg.matrix_rank(A_stack, tol=1e-6))
                AtA = A_stack.T @ A_stack + (lam ** 2) * np.eye(N_v)
                x_rec = np.clip(np.linalg.solve(AtA, A_stack.T @ b_stack), 0.0, 1.0)
                rec_img = x_rec.reshape(H_v, W_v)
                psnr = compute_psnr(secret, rec_img)
                ranks.append(rk)
                psnrs.append(psnr)
                if t in (1, 4, 8, 16):
                    snaps[t] = rec_img
        return ranks, psnrs, snaps

    rk_2d, psnr_2d, snaps_2d = eval_video_sequence(shifts_2d, jitter=False, lam=0.015)
    rk_1d, psnr_1d, _ = eval_video_sequence(shifts_1d, jitter=False, lam=0.015)
    rk_jit, psnr_jit, _ = eval_video_sequence(shifts_2d, jitter=True, lam=0.05)

    print(f"\n=== VIDEO MOVING MOSAIC RECOVERY (ROI {H_v}x{W_v} = {N_v} unknowns, b={b_v}) ===")
    for t, r2, p2, r1, p1, pj in zip(checkpoints, rk_2d, psnr_2d, rk_1d, psnr_1d, psnr_jit):
        print(f"T={t:2d} frames | 2D Rank: {r2:4d}/{N_v} ({100*r2/N_v:5.1f}%) | 2D PSNR: {p2:5.2f} dB | 1D Rank: {r1:4d} ({p1:5.2f} dB) | Jitter PSNR: {pj:5.2f} dB")

    fig = plt.figure(figsize=(10.5, 6.2))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.35, 1.0])

    ax_rk = fig.add_subplot(gs[0, :2])
    ax_rk.plot(checkpoints, [100.0 * r / N_v for r in rk_2d], marker="o", color=COLORS["motion"], lw=2.0, label="2D Sub-Block Motion")
    ax_rk.plot(checkpoints, [100.0 * r / N_v for r in rk_1d], marker="s", color=COLORS["gaussian"], lw=2.0, ls="--", label="1D Horizontal Only")
    ax_rk.axhline(100.0, color="black", ls=":", lw=1.0)
    ax_rk.set_xlabel("Number of Video Frames $T$")
    ax_rk.set_ylabel("Matrix Rank (% of Unknowns)")
    ax_rk.set_title("(a) Rank Recovery vs. Frame Count")
    ax_rk.legend(fontsize=8)

    ax_ps = fig.add_subplot(gs[0, 2:])
    ax_ps.plot(checkpoints, psnr_2d, marker="o", color=COLORS["motion"], lw=2.0, label="2D Motion (Clean Tracking)")
    ax_ps.plot(checkpoints, psnr_jit, marker="^", color=COLORS["bokeh"], lw=2.0, ls="-.", label="2D Motion (Tracking Jitter)")
    ax_ps.plot(checkpoints, psnr_1d, marker="s", color=COLORS["gaussian"], lw=2.0, ls="--", label="1D Horizontal Only")
    ax_ps.set_xlabel("Number of Video Frames $T$")
    ax_ps.set_ylabel("Reconstruction PSNR (dB)")
    ax_ps.set_title("(b) Reconstruction Quality vs. Frame Count")
    ax_ps.legend(fontsize=8)

    sample_frame = render_mosaic_frame(secret, b_v, 0, 0, bg_val, 0.003, rng)
    vis_list = [
        ("Ground Truth", secret),
        ("1 Frame Mosaic", sample_frame),
        (f"T = 4 ({psnr_2d[2]:.1f} dB)", snaps_2d[4]),
        (f"T = 8 ({psnr_2d[4]:.1f} dB)", snaps_2d[8]),
        (f"T = 16 ({psnr_2d[8]:.1f} dB)", snaps_2d[16]),
    ]
    for i, (title, im) in enumerate(vis_list):
        ax = fig.add_subplot(gs[1, i])
        ax.imshow(im, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    plt.savefig("figures/fig6_video_mosaic_recovery.png", dpi=300)
    plt.close()

    print("\nAll 6 figures saved inside ./figures/")

if __name__ == "__main__":
    main()
