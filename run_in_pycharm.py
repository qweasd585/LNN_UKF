"""在 PyCharm 右键运行本文件，按顺序处理所选 AUV。"""
from pathlib import Path
import subprocess
import sys

# 在这里修改参数，AUV 编号可以选择 1、2、3、4。
AUV_NUMBERS = [1, 2, 3, 4]
EPOCHS = 100
ABLATION_EPOCHS = 100
HIDDEN_DIM = 4
TAU_SCALE_SECONDS = 20.0  # 单位：秒，与数据 20 秒采样间隔同量级
LEARNING_RATE = 0.002
BATCH_SIZE = 1
THREADS = 2
RUN_ABLATIONS = True

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATASET = DATA / "auv_sparse.npz"


def main():
    csv_files = [DATA / f"AUV{i}_Sparse.csv" for i in range(1, 5)]
    missing = [str(path) for path in csv_files if not path.is_file()]
    if missing:
        raise FileNotFoundError("缺少数据文件：\n" + "\n".join(missing))
    if any(i not in (1, 2, 3, 4) for i in AUV_NUMBERS):
        raise ValueError("AUV_NUMBERS 只能包含 1、2、3、4")
    subprocess.run([sys.executable, str(ROOT / "tools" / "convert_auv_sparse.py"),
                    *map(str, csv_files), "--output", str(DATASET),
                    "--delay-to-metres", "1", "--velocity-timing", "start"],
                   check=True, cwd=ROOT)
    for number in AUV_NUMBERS:
        command = [sys.executable, str(ROOT / "run_experiment.py"),
                   "--data", str(DATASET), "--output", str(ROOT / "results" / "auv_tau20" / f"AUV{number}"),
                   "--temporal-trajectory-index", str(number - 1),
                   "--epochs", str(EPOCHS), "--ablation-epochs", str(ABLATION_EPOCHS),
                   "--train-all-epochs", "--hidden-dim", str(HIDDEN_DIM),
                   "--tau-scale-seconds", str(TAU_SCALE_SECONDS),
                   "--learning-rate", str(LEARNING_RATE), "--batch-size", str(BATCH_SIZE),
                   "--threads", str(THREADS)]
        if not RUN_ABLATIONS:
            command.append("--no-ablations")
        print(f"正在处理 AUV{number}，结果目录：results/auv_tau20/AUV{number}", flush=True)
        subprocess.run(command, check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
