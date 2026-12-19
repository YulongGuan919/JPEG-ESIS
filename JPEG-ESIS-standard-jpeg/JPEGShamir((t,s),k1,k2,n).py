"""Edit testJPEGEncryption() below, then run this file without arguments."""

from fused_progressive import run_experiment


def testJPEGEncryption():
    # 固定核心门槛 t；总人数从 k1 增至 k2 时逐级恢复 AC。
    t = 2
    s = 4
    k1 = 4
    k2 = 6
    n = 8

    input_path = "data/bmp/LenaRGB.bmp"
    output_dir = None  # 自动保存到本项目 rst/standard_jpeg/ 参数目录。
    # 核心 ID 为 1..s。这里固定 2 个核心，逐步增加普通参与者。
    recover_groups = [[1, 2, 5, 6], [1, 2, 5, 6, 7], [1, 2, 5, 6, 7, 8]]
    encrypt_rle = False
    encrypt_dc = True  # 关闭时 DC 直接公开，不再由基础门限保护。
    ac_band_ends = [10, 32, 63]  # 对应 k1、k1+1、...、k2；None 时自动均分。
    alpha = 1.0

    return run_experiment(
        t, s, k1, k2, n, input_path, recover_groups=recover_groups,
        output_dir=output_dir, encrypt_rle=encrypt_rle,
        encrypt_dc=encrypt_dc, ac_band_ends=ac_band_ends, alpha=alpha,
    )


if __name__ == "__main__":
    testJPEGEncryption()
