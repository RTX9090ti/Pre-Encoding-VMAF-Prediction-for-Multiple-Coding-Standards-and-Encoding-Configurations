import subprocess
import numpy as np
import csv
import time
import traceback
from datetime import datetime
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

FFMPEG = r"D:\Hxg\FFmpeg\bin\ffmpeg.exe"
FFPROBE = r"D:\Hxg\FFmpeg\bin\ffprobe.exe"
ROOT = Path(r"E:\HxgVideos\SourceVideos")          # 源视频：4K / 1080
OUT_ROOT = Path(r"E:\HxgVideos\Slices")            # 切片输出根目录

# 源视频可能是 avi / mkv 等，按需增减
VIDEO_EXTS = {".mkv", ".avi", ".mp4"}

TOTAL_FRAMES = 500
FRAME_LABELS = [(7, 50), (8, 150), (9, 250), (10, 350), (11, 450)]  # 1-based 帧号
NEED_FILES = [f"{i}.npy" for i in range(1, 12)]  # 1.npy ~ 11.npy

# ==== 并行配置（按机器内存调整；4K 时每进程约 12GB 峰值）====
ENC_WORKERS = 6
FFMPEG_THREADS = 3

# ==== 错误日志 ====
ERR_CSV = OUT_ROOT / "_errors.csv"
ERR_LOG = OUT_ROOT / "_errors.log"


def fmt_sec(sec):
    """秒 -> hh:mm:ss"""
    if sec is None or sec < 0 or sec != sec:  # NaN
        return "--:--:--"
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def log_error(video_path, exc_type, exc_msg, tb):
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    write_header = not ERR_CSV.exists() or ERR_CSV.stat().st_size == 0
    with open(ERR_CSV, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["time", "video", "exc_type", "exc_msg"])
        w.writerow([now, str(video_path), exc_type, exc_msg.replace("\n", " ")])

    with open(ERR_LOG, "a", encoding="utf-8") as f:
        f.write(f"\n{'=' * 80}\n")
        f.write(f"[{now}] {video_path}\n")
        f.write(f"{exc_type}: {exc_msg}\n")
        f.write(tb)
        f.write("\n")


def is_under_slices(p: Path) -> bool:
    try:
        p.relative_to(OUT_ROOT)
        return True
    except ValueError:
        return False


def probe_wh(video):
    cmd = [FFPROBE, "-v", "error", "-select_streams", "v:0",
           "-show_entries", "stream=width,height", "-of", "csv=p=0", str(video)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    w, h = r.stdout.strip().split(",")[:2]
    return int(w), int(h)


def read_all_frames(video, w, h, total=TOTAL_FRAMES):
    """流式读取前 total 帧；不足 total 帧直接抛错"""
    frame_size = w * h * 3
    cmd = [FFMPEG, "-loglevel", "error",
           "-threads", str(FFMPEG_THREADS),
           "-i", str(video),
           "-frames:v", str(total),
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    frames = []
    while len(frames) < total:
        buf = p.stdout.read(frame_size)
        if len(buf) < frame_size:
            break
        frames.append(np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3).copy())
    p.stdout.close()
    p.wait()
    if len(frames) < total:
        raise RuntimeError(f"帧数不足: 期望 {total}，实际 {len(frames)}")
    return frames


def process_video(video: Path):
    w, h = probe_wh(video)

    # 输出：Slices\<4K|1080>\<视频名>
    # 源路径 SourceVideos\4K\VD001.avi -> rel.parent = 4K
    rel = video.relative_to(ROOT)
    out_dir = OUT_ROOT / rel.parent / video.stem

    # 续跑：11 个 npy 都齐了才跳过
    if out_dir.exists() and all((out_dir / n).exists() for n in NEED_FILES):
        return f"跳过（已完成）: {video.name}"

    frames = read_all_frames(video, w, h, TOTAL_FRAMES)  # 帧数不足会抛错
    out_dir.mkdir(parents=True, exist_ok=True)

    n = len(frames)
    ys = [h // 4, h // 2, (3 * h) // 4]
    xs = [w // 4, w // 2, (3 * w) // 4]

    # ==== 1~3：行切片 (N, W, 3) ====
    for label, y in zip([1, 2, 3], ys):
        img = np.stack([fr[y, :, :] for fr in frames], axis=0)
        np.save(out_dir / f"{label}.npy", img)

    # ==== 4~6：列切片 (H, N, 3) ====
    for label, x in zip([4, 5, 6], xs):
        img = np.stack([fr[:, x, :] for fr in frames], axis=0)
        img = np.transpose(img, (1, 0, 2))
        np.save(out_dir / f"{label}.npy", img)

    # ==== 7~11：完整帧 (H, W, 3) ====
    for label, fn in FRAME_LABELS:
        idx = fn - 1
        if idx >= n:
            continue
        np.save(out_dir / f"{label}.npy", frames[idx])

    # ==== 校验：11 个 npy 必须都存在且非空 ====
    missing, empty = [], []
    for name in NEED_FILES:
        f = out_dir / name
        if not f.exists():
            missing.append(name)
        elif f.stat().st_size == 0:
            empty.append(name)
    if missing or empty:
        raise RuntimeError(
            f"输出不完整: 缺失={missing or '无'}, 空文件={empty or '无'}"
        )

    return f"完成 {video.name} -> {out_dir}"


def worker(video_str: str):
    """
    返回 (路径, 是否成功, 消息, 异常类型, 异常消息, traceback)
    成功时后三项为空字符串。
    """
    try:
        msg = process_video(Path(video_str))
        return (video_str, True, msg, "", "", "")
    except Exception as e:
        tb = traceback.format_exc()
        return (video_str, False, f"{type(e).__name__}: {e}",
                type(e).__name__, str(e), tb)


def res_label_of(video: Path):
    parts = video.relative_to(ROOT).parts
    for p in parts:
        pl = p.lower()
        if pl == "4k":
            return "4K"
        if pl == "1080":
            return "1080"
    return "其他"


def main():
    videos = []
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() not in VIDEO_EXTS:
            continue
        if is_under_slices(p):
            continue
        videos.append(p)

    videos.sort(key=lambda p: (0 if "\\4K\\" in str(p) else 1, str(p)))

    total_counter = Counter(res_label_of(v) for v in videos)
    print(f"共 {len(videos)} 个视频（源目录 {ROOT}）")
    print(f"  4K  : {total_counter.get('4K', 0)}")
    print(f"  1080: {total_counter.get('1080', 0)}")
    if total_counter.get("其他", 0):
        print(f"  其他: {total_counter.get('其他', 0)}")

    done = 0
    pending = []
    for v in videos:
        rel = v.relative_to(ROOT)
        out_dir = OUT_ROOT / rel.parent / v.stem
        if out_dir.exists() and all((out_dir / n).exists() for n in NEED_FILES):
            done += 1
        else:
            pending.append(v)
    print(f"  已完成: {done}，待处理: {len(pending)}")
    print(f"  输出根目录: {OUT_ROOT}")
    print(f"  并行: {ENC_WORKERS} 进程 × ffmpeg {FFMPEG_THREADS} 线程\n")

    if not pending:
        print("没有需要处理的视频。")
        return

    total = len(pending)
    ok_cnt = fail_cnt = 0
    t_start = time.time()

    try:
        with ProcessPoolExecutor(max_workers=ENC_WORKERS) as pool:
            futures = {pool.submit(worker, str(v)): v for v in pending}
            for i, fut in enumerate(as_completed(futures), 1):
                try:
                    path, ok, msg, exc_type, exc_msg, tb = fut.result()
                except Exception as e:
                    # 子进程崩溃（被 kill、内存错误等）
                    path = str(futures[fut])
                    ok = False
                    exc_type = type(e).__name__
                    exc_msg = str(e)
                    tb = traceback.format_exc()
                    msg = f"{exc_type}: {exc_msg}"

                if ok:
                    ok_cnt += 1
                else:
                    fail_cnt += 1
                    log_error(path, exc_type, exc_msg, tb)
                    msg = f"失败: {msg}（已记录）"

                elapsed = time.time() - t_start
                avg_per_task = elapsed / i
                eta = avg_per_task * (total - i)
                print(f"[{i}/{total}] {msg} | 已用 {fmt_sec(elapsed)} | 剩余 {fmt_sec(eta)}")

    except KeyboardInterrupt:
        print("\n用户中断，已完成的视频下次运行会自动跳过。")
        return

    total_elapsed = time.time() - t_start
    print(f"\n全部结束：成功 {ok_cnt}，失败 {fail_cnt}，总耗时 {fmt_sec(total_elapsed)}。")
    if fail_cnt:
        print(f"错误明细: {ERR_CSV}")
        print(f"完整堆栈: {ERR_LOG}")


if __name__ == "__main__":
    main()