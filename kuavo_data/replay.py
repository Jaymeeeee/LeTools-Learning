"""
按照 episode_mapping.csv 恢复 Task2 仿真场景，
逐帧重放 LeRobot 连续动作，并保存头部相机视频。
"""

import argparse
import csv
import json
import logging
import os
import subprocess
import sys
import time

from contextlib import contextmanager
from uuid import uuid4
from pathlib import Path
from threading import Event

import numpy as np
import pyarrow.parquet as pq


# ==================== 1. 全局路径配置 ====================

ROOT = Path(__file__).resolve().parents[1] # 当前是LeTools-Learning目录

DATASET = ROOT.parent / "datasets/task2_continuous_285/lerobot" # 注意在ROOT的基础上又取了一个parent
OUTPUT = ROOT / "outputs/task2_replay_1000"
SCORE_CSV = OUTPUT / "scores.csv"  # 宿主机评分汇总文件，可单独指定绝对路径
SIM = ROOT.parent / "kuavo-ros-opensource" # 仿真代码目录

CONTAINER = os.getenv("SCENE1_CONTAINER", "kuavo-mpc-wbc") # 仿真容器名称

# 添加项目模块和 ROS 自定义消息的搜索路径
sys.path[:0] = [
    str(ROOT),
    str(SIM / "devel/lib/python3/dist-packages")
]

# 头部相机观测对应的 key
HEAD = "observation.images.head_cam_h"


# ==================== 2. 读取 LeRobot 数据集 ====================

def load_dataset(root):

    # 读取数据集元信息，获取 FPS
    info = json.loads(
        (root / "meta/info.json").read_text()
    )

    # 读取 Episode 与随机场景 seed 的映射关系，rows是一个字典列表，字典的key是csv的表头，value是对应的值
    with (root / "episode_mapping.csv").open(encoding="utf-8-sig") as stream:
        rows = sorted(
            csv.DictReader(stream), # 把csv文件读成一个字典列表
            key=lambda r: int(r["episode_index"]) # sorted函数按照key函数的返回值排序
        )

    # 从 Parquet 文件中提取动作及对应的轨迹编号、帧号
    table = pq.read_table(
        root / "data",
        columns=["episode_index", "frame_index", "action"]
    )

    ids = table["episode_index"].to_numpy()
    frames = table["frame_index"].to_numpy()

    # 先按照 episode_index 排序，再按照 frame_index 排序
    order = np.lexsort((frames, ids))

    # 将所有动作整理为 (total_frames, 39) 的数组
    actions = np.stack(
        table["action"].to_numpy()
    )[order].astype(np.float32)

    # 找到相邻 Episode 的分界点
    bounds = np.flatnonzero(np.diff(ids[order])) + 1

    # 将所有动作拆分为独立的 Episode
    episodes = np.split(actions, bounds)

    return rows, episodes, info["fps"]


# ==================== 3. 容器内部仿真入口 ====================

# 该字符串是一段独立的 Python 程序，
# 后续通过 docker exec 在仿真容器内部执行。

ENTRY = """
import os
import signal
import sys
import threading

from functools import partial

import model_entry as entry
from utils import model_score_store


# 每次启动使用独立的官方评分目录，避免与上次会话混淆。
model_score_store.ModelScoreStore = partial(
    model_score_store.ModelScoreStore,
    root=os.environ["TASK2_SCORE_DIR"]
)


# 获取需要重放的所有场景 seed
seeds = list(map(int, sys.argv.pop(1).split(',')))

# 建立当前 seed 到下一个 seed 的映射关系
following = dict(zip(seeds, seeds[1:]))


# 继承官方仿真协议，修改场景切换逻辑
class ReplayProtocol(entry.EvaluationProtocol):

    def _next_reset_seed(self):

        # 当前回合开始评分后，下一次 reset 切换场景；
        # 否则继续使用当前 seed。
        return (
            following[self.round_seed]
            if self.score_file is not None
            else self.round_seed
        )


# 运行时替换官方协议类，不修改原始源码
entry.EvaluationProtocol = ReplayProtocol


# 当宿主机关闭 stdin 管道时，结束容器内的仿真程序
def watch_client():
    sys.stdin.buffer.read()
    os.kill(os.getpid(), signal.SIGTERM)


threading.Thread(
    target=watch_client,
    daemon=True
).start()


# 启动官方仿真程序
try:
    entry.main()
except KeyboardInterrupt:
    pass
"""


# ==================== 4. 评分持久化与仿真管理 ====================

COMPONENTS = ("grasp", "base_arrivals", "place", "bonus", "time_penalty", "over_sec")
COLUMNS = ("session_id", "round", "episode_index", "original_round", "original_bag",
           "seed", "valid", "score", *COMPONENTS, "score_elapsed_s", "finish_reason",
           "dataset", "video", "source")


def save_scores(path, records, mapping, dataset, output, source="official_json"):
    """每次只追加已结算的新回合，按 seed 找回 LeRobot 编号。"""
    with path.open("a+", encoding="utf-8-sig", newline="") as f:
        f.seek(0)
        header = next(csv.reader(f), None)
        if header is not None and header != list(COLUMNS):
            raise ValueError(f"已有评分表的列名不匹配，请检查 {path}")
        f.seek(0, os.SEEK_END)
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if header is None:
            writer.writeheader()
        for record in records:
            row = mapping[int(record["seed"])]
            episode = int(row["episode_index"])
            values = record.get("score_values", {})
            valid = record.get("valid", True)
            parts = values.get("components", {})
            writer.writerow({
                "session_id": record["session_id"], "round": record["round"],
                "episode_index": episode, "original_round": row.get("original_round", ""),
                "original_bag": row.get("original_bag", ""), "seed": record["seed"],
                "valid": int(valid), "score": record["score"] if valid else "",
                **{key: parts.get(key, 0) if valid else "" for key in COMPONENTS},
                "score_elapsed_s": values.get("score_elapsed_s", ""),
                "finish_reason": record["finish_reason"], "dataset": dataset,
                "video": output / f"episode_{episode:03d}.mp4", "source": source
            })
            print(f"episode={episode:03d} 得分={record.get('score', '无效')}", flush=True)
        f.flush()
        os.fsync(f.fileno())


@contextmanager
def simulator(mapping, log_path, score_csv, dataset, output):

    import rosgraph

    seeds = list(mapping)
    score_dir = f"/tmp/task2_replay_scores/{uuid4().hex}"
    saved = 0

    def sync_scores():
        # score.json 每轮都会覆盖，average.json 的 all_rounds 包含本次所有已结算回合。
        nonlocal saved
        raw = subprocess.check_output(
            ["docker", "exec", CONTAINER, "cat", f"{score_dir}/task2/average.json"],
            timeout=15
        )
        records = json.loads(raw)["all_rounds"]
        if len(records) > saved:
            save_scores(score_csv, records[saved:], mapping, dataset, output)
            saved = len(records)

    # 构建 Docker 容器内部的仿真启动命令
    cmd = [
        "docker", "exec", "-i",

        "-e", "ROBOT_VERSION=400062",
        "-e", f"TASK2_SCORE_DIR={score_dir}",
        "-e", "DISPLAY=" + os.getenv("TASK2_DISPLAY", ":1"),

        CONTAINER,

        "bash", "-lc",

        "set -e; "
        "source /opt/ros/noetic/setup.bash; "
        "source /root/kuavo_ws/devel/setup.bash; "
        "cd /root/kuavo_ws/src/data_challenge_simulator/scripts; "
        'exec python3 -u -c "$@"',

        "bash",
        ENTRY,

        ",".join(map(str, seeds)),

        "--task-id", "2",
        "--seed", str(seeds[0]),
        "--model-name", "task2_replay",
        "--headless"
    ]

    with log_path.open("w") as log:

        # 在后台启动容器内部的仿真程序
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True
        )

        try:

            # 等待 ROS Master 启动
            while not rosgraph.is_master_online():
                if proc.poll() is not None:
                    raise RuntimeError(f"仿真启动失败，请查看 {log_path}")
                time.sleep(0.2)

            # 将控制权交给 with 语句内部的代码
            yield sync_scores

        finally:

            # 关闭 stdin，通知容器内部程序退出
            proc.stdin.close()

            # 等待仿真进程结束
            proc.wait(timeout=60)

            # 最后一轮没有 reset，官方在 shutdown 时才会结算未完成的回合。
            try:
                sync_scores()
            except (subprocess.SubprocessError, OSError) as exc:
                raise RuntimeError(f"评分同步失败，请检查容器中的 {score_dir}/task2/average.json") from exc
            if saved != len(seeds):
                print(f"注意：共结算 {saved}/{len(seeds)} 轮，请检查 {log_path}")


# ==================== 5. 仿真控制配置 ====================

def sim_config(fps):

    from kuavo_deploy.config import load_kuavo_config

    # 复用原有模型部署配置
    cfg = load_kuavo_config(
        str(ROOT / "configs/deploy/deploy.yaml"),
        task="auto_test"
    )

    e = cfg.env

    # 启用底盘移动，关闭全身控制模式
    e.enable_5w_base_move = True
    e.enable_5w_wholebody = False

    # 动作重放频率与数据集采样频率保持一致
    e.ros_rate = fps
    e.direct_to_wbc = False
    e.execution_mode = "inline"

    # 每只 SG100 灵巧手使用完整的 11 维关节动作
    e.sg100_dof_needed = 11
    e.sg100_dof_offset = 0

    # 使用连续动作，不进行二值化
    e.is_binary = False
    e.is_binary_sg100_action = False

    # 配置灵巧手关节限位
    e.limits["gripper"] = {
        "min": list(e.sg100_joint_min),
        "max": list(e.sg100_joint_max)
    }

    # 设置灵巧手观测数据的提取范围
    e.obs_key_map["gripper"]["handle"]["params"]["slice"] = (
        e.gripper_slice
    )

    e.recording_obs_key_map = e.obs_key_map.copy()

    return cfg


# ==================== 6. 单条动作轨迹重放 ====================

def replay(env, actions, start):

    import rospy

    # 初始化机器人环境接口
    env.reset()

    # 启动当前仿真回合
    result = start()
    if not result.success:
        raise RuntimeError(result.message)

    # 保存每个控制周期获得的头部图像
    frames = []

    # 重新初始化控制频率
    env.rate = rospy.Rate(env.ros_rate)

    t0 = time.monotonic()

    try:

        # 依次执行数据集中的每一帧 39 维动作
        for action in actions:

            # 发送双臂、双手及底盘控制指令
            # env.step() 内部负责控制周期的等待
            obs, _, _, _, _ = env.step(action)

            # 获取头部 RGB 图像
            # [1, 3, H, W] -> [3, H, W] -> [H, W, 3]
            rgb = (
                obs[HEAD]
                .squeeze(0)
                .permute(1, 2, 0)
                .cpu()
                .numpy()
            )

            # 将归一化图像转换为 uint8 RGB 图像
            frame = (rgb * 255).round().astype(np.uint8)

            frames.append(frame)

    finally:

        # 当前轨迹执行结束后停止底盘
        env.stop_base()

    seconds = time.monotonic() - t0

    return frames, seconds


# ==================== 7. 视频编码与保存 ====================

def save_video(path, frames, fps):

    # 获取图像的高度和宽度
    h, w, _ = frames[0].shape

    # 先写入临时视频文件
    temp = path.with_suffix(".part.mp4")

    # 使用 FFmpeg 将 RGB 图像序列编码为 H.264 视频
    command = [
        "/usr/bin/ffmpeg",
        "-v", "error",
        "-nostdin",
        "-y",

        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}",
        "-r", str(fps),
        "-i", "pipe:0",

        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "18",
        "-pix_fmt", "yuv420p",

        str(temp)
    ]

    with subprocess.Popen(
        command,
        stdin=subprocess.PIPE
    ) as proc:

        # 逐帧将图像字节写入 FFmpeg 输入管道
        with proc.stdin:
            for frame in frames:
                proc.stdin.write(frame.tobytes())

        # 等待视频编码结束
        if proc.wait():
            raise RuntimeError(f"视频编码失败：{temp}")

    # 编码完成后生成正式视频文件
    temp.replace(path)


# ==================== 8. 主函数 ====================

def main():

    # -------- 解析命令行参数 --------

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATASET
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT
    )

    parser.add_argument(
        "--episodes",
        type=int,
        nargs="+",
        help="指定需要重放的 Episode 编号，默认全部重放"
    )

    args = parser.parse_args()


    # -------- 读取数据集 --------

    rows, actions, fps = load_dataset(
        args.dataset.expanduser()
    )

    # 确定需要重放的 Episode
    ids = (
        list(range(len(rows)))
        if args.episodes is None
        else sorted(args.episodes)
    )

    if not ids or ids[0] < 0 or ids[-1] >= len(rows):
        parser.error("轨迹编号超出数据集范围")
    if len(actions) != len(rows) or any(int(r["episode_index"]) != i for i, r in enumerate(rows)):
        raise ValueError("动作轨迹与 episode_mapping.csv 不匹配")

    # 获取对应的随机场景 seed
    seeds = [
        int(rows[i]["seed"])
        for i in ids
    ]

    if len(set(seeds)) != len(ids):
        parser.error("本次重放的 seed 重复，无法唯一匹配轨迹")
    mapping = {seed: rows[i] for i, seed in zip(ids, seeds)}
    dataset = args.dataset.expanduser().resolve()

    # 创建视频输出目录
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    score_csv = Path(SCORE_CSV).expanduser().resolve()
    score_csv.parent.mkdir(parents=True, exist_ok=True)
    save_scores(score_csv, [], mapping, dataset, output)  # 启动前确认文件可写、表头一致
    print(f"评分汇总文件 {score_csv}")


    # -------- 加载仿真配置 --------

    cfg = sim_config(fps)

    import rospy
    from std_srvs.srv import Trigger, TriggerResponse
    from kuavo_deploy.kuavo_env.KuavoSimEnv import KuavoSimEnv

    logging.getLogger("robot").setLevel(logging.WARNING)

    # 设置仿真日志保存路径
    log_path = ROOT / "log/task2_replay/simulator.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"准备重放 {len(ids)} 条轨迹，"
        f"控制频率 {fps} Hz"
    )


    # -------- 启动仿真环境 --------

    with simulator(mapping, log_path, score_csv, dataset, output) as sync_scores:

        rospy.init_node(
            "task2_replay",
            anonymous=True,
            disable_signals=True
        )

        # 用于通知主线程当前场景初始化完成
        ready = Event()

        def on_init(_):
            ready.set()

            return TriggerResponse(
                success=True,
                message="ready"
            )

        # 注册初始化通知服务
        service = rospy.Service(
            "/simulator/init",
            Trigger,
            on_init
        )

        # 创建仿真启动和重置服务代理
        start = rospy.ServiceProxy(
            "/simulator/start",
            Trigger
        )

        reset = rospy.ServiceProxy(
            "/simulator/reset",
            Trigger
        )

        try:

            # -------- 逐条重放 Episode --------

            for count, (i, seed) in enumerate(
                zip(ids, seeds), 1
            ):

                print(
                    f"[{count}/{len(ids)}] "
                    f"episode={i:03d}, seed={seed}",
                    flush=True
                )

                # 等待当前随机场景初始化完成
                ready.wait()

                # 创建当前回合的机器人环境接口
                env = KuavoSimEnv(cfg)

                try:

                    # 重放当前 Episode 的全部动作
                    frames, seconds = replay(
                        env,
                        actions[i],
                        start
                    )

                finally:

                    # 释放当前回合的环境资源
                    env.close()


                # -------- 保存头部相机视频 --------

                path = output / f"episode_{i:03d}.mp4"

                save_video(path, frames, fps)

                print(
                    f"{path.name}  "
                    f"{len(frames)} 帧  "
                    f"{seconds:.2f}s  "
                    f"{len(frames) / seconds:.2f} Hz",
                    flush=True
                )

                # 释放当前回合的图像缓存
                del frames


                # -------- 切换至下一个随机场景 --------

                if count < len(ids):

                    # 清除当前场景初始化完成标志
                    ready.clear()

                    # 重置仿真，自动切换至下一个 seed
                    result = reset()
                    if not result.success:
                        raise RuntimeError(result.message)
                    sync_scores()

        finally:

            # 注销 ROS 初始化通知服务
            service.shutdown()


if __name__ == "__main__":
    main()