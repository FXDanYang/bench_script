import websocket
import uuid
import json
import copy
import urllib.request
import urllib.parse
import urllib.error
import time
import threading
import csv
import os
import gc
import random
import psutil
import platform
import subprocess
from datetime import datetime
from statistics import mean
from pynvml import *


# =================================================================================
# 1. [配置中心] — 与 Diffusers_benchmark_1.2.py 对齐
# =================================================================================
CONFIG = {
    # --- 服务器连接 ---
    "SERVER_ADDRESS": "127.0.0.1:8188",
    "OUTPUT_DIR": "./comfy_benchmark_results",
    # --- 硬件监控目标 GPU (根据 ComfyUI 实际运行的 GPU 修改此值) ---
    "GPU_INDEX": 0,  # 0=GPU0, 1=GPU1, 2=GPU2, ...

    # --- 工作流模板 (需从 ComfyUI 导出 API Format JSON) ---
    "WORKFLOW_JSON": "workflow_api.json",

    # --- 测试控制 ---
    "FIXED_SEED": 42,
    "CLEAR_CACHE_EACH_RUN": True,
    "WS_TIMEOUT_SEC": 300,

    # --- 提示词 (与 Diffusers_benchmark_0.2.py 对齐) ---
    "PROMPTS": [
        "一只黑白相间的中华田园犬",
        "一瓶高级香水静置于纯白背景前的透明亚克力块上，旁边有水滴溅起的瞬间，极简商业广告摄影风格，画质锐利，细节纤毫毕现，正面特写构图，平视视角。光影对比强烈而精致，柔和的光线塑造出瓶身优雅的质感，而锐利的轮廓光则清晰地勾勒出其边缘线条。被凝固的水花在空中绽放，每一颗水珠都折射出璀璨的光点，仿佛时间静止。整体氛围纯净、高级、充满张力，使用100mm微距镜头，f/16小光圈，1/2000秒高速快门。",
        "这张图片是一幅日式漫画风格的四格漫画，采用二乘二的网格布局，顶部中央用黑色卡通字体写着标题：[我们在另一个平行时空也会是朋友吗？]。左上角画格：白天的公园长椅。蓝色的机器猫哆啦A梦戴着黄色铃铛，面带微笑。身旁的大雄戴着圆形眼镜，身穿标志性的黄色Polo衫和蓝色短裤。大雄侧头看着哆啦A梦，对话气泡写着：“我们在另一个平行时空也会是朋友吗？”。背景是模糊的草地和树木。右上角画格：夜晚的哥谭市屋顶。蝙蝠侠身穿深灰与黑色战衣，胸前有黑色蝙蝠标志，戴着头罩。身旁的罗宾穿着红、绿、黄相间的经典制服。两人坐在石质长椅上，姿势与第一格完全一致。背景是哥特式建筑轮廓和远处的城市灯光。左下角画格：复仇者大厦内部，充满科技感。钢铁侠身穿红金相间的机械战甲，表面有金属光泽。美国队长穿着星条旗制服，圆形盾牌靠在长椅一侧。两人坐在金属长椅上，姿势不变，窗外是城市景象。右下角画格：场景回归最初的公园长椅。哆啦A梦温柔地看着大雄，对话气泡回应道：“我觉得肯定会”。画面温馨治愈，为故事画上句号。整体光线明亮，色彩饱和度高，线条清晰，阴影以简单色块表现，呈现温暖治愈的日式卡通风格。",
    ],

    # --- 测试用例 (与 Diffusers_benchmark_1.2.py 对齐) ---
    "BENCHMARK_CONFIGS": [
        {
            "name": "standard_1024",
            "height": 1024, "width": 1024,
            "steps": 28, "guidance_scale": 5.0,
            "repeat": 3,
        },
        {
            "name": "turbo_like",
            "height": 1024, "width": 1024,
            "steps": 8, "guidance_scale": 1.0,
            "repeat": 3,
        },
        {
            "name": "fast_768",
            "height": 768, "width": 768,
            "steps": 16, "guidance_scale": 4.0,
            "repeat": 3,
        },
    ],
}


# =================================================================================
# 2. 工具函数 & 环境信息 (与 Diffusers_benchmark_1.2.py 对齐)
# =================================================================================
def run_cmd(cmd):
    try:
        return subprocess.check_output(
            cmd, shell=True, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "N/A"


def bytes_to_gb(x):
    return round(x / 1024 / 1024 / 1024, 2)


def collect_environment_info():
    """采集运行环境信息，对齐 Diffusers 版本但适配 ComfyUI 上下文"""
    gpu_info = []
    try:
        nvmlInit()
        gpu_count = nvmlDeviceGetCount()
        for i in range(gpu_count):
            handle = nvmlDeviceGetHandleByIndex(i)
            name = nvmlDeviceGetName(handle)
            mem_info = nvmlDeviceGetMemoryInfo(handle)
            gpu_info.append({
                "gpu_index": i,
                "gpu_name": name if isinstance(name, str) else name.decode(),
                "gpu_total_vram_gb": bytes_to_gb(mem_info.total),
            })
    except Exception:
        gpu_count = 0
        gpu_info = []

    try:
        cuda_driver = run_cmd(
            "nvidia-smi --query-gpu=driver_version --format=csv,noheader"
        )
    except Exception:
        cuda_driver = "N/A"

    try:
        comfy_git = run_cmd("git log -1 --format=%H")
    except Exception:
        comfy_git = "N/A"

    return {
        "timestamp": str(datetime.now()),
        "platform": platform.platform(),
        "system": platform.system(),
        "cpu_model": platform.processor(),
        "memory_total_gb": round(psutil.virtual_memory().total / 1024**3, 2),
        "gpu_count": gpu_count,
        "gpu_info": gpu_info,
        "python_version": platform.python_version(),
        "comfyui_server": CONFIG["SERVER_ADDRESS"],
        "cuda_driver_version": cuda_driver,
        "comfyui_commit": comfy_git,
        "framework": "ComfyUI",
        "workflow_json": CONFIG["WORKFLOW_JSON"],
        "monitored_gpu_index": CONFIG["GPU_INDEX"],
    }


# =================================================================================
# 3. GPU 硬件监控 (NVML) — 增强对齐 Diffusers 的显存字段
# =================================================================================
class GpuTracker(threading.Thread):
    """持续采样 GPU 利用率、功耗、显存；返回 peak / reserved / avg"""

    def __init__(self, index=0, interval=0.1):
        super().__init__()
        nvmlInit()
        self.handle = nvmlDeviceGetHandleByIndex(index)
        self.interval = interval
        self.stopped = False
        self.results = {
            "peak_vram": 0,
            "last_vram": 0,          # 最后一次采样 → 对应 reserved_vram_gb
            "avg_pwr": [],
            "avg_util": [],
        }

    def run(self):
        while not self.stopped:
            info = nvmlDeviceGetMemoryInfo(self.handle)
            used_gb = info.used / 1024**3
            pwr = nvmlDeviceGetPowerUsage(self.handle) / 1000.0
            util = nvmlDeviceGetUtilizationRates(self.handle).gpu

            self.results["peak_vram"] = max(self.results["peak_vram"], used_gb)
            self.results["last_vram"] = used_gb
            self.results["avg_pwr"].append(pwr)
            self.results["avg_util"].append(util)
            time.sleep(self.interval)

    def stop(self):
        self.stopped = True
        return {
            "peak_vram_gb":      round(self.results["peak_vram"], 2),
            "reserved_vram_gb":  round(self.results["last_vram"], 2),
            "avg_power_w":       round(mean(self.results["avg_pwr"]), 2)
                                 if self.results["avg_pwr"] else 0,
            "gpu_util_pct":      round(mean(self.results["avg_util"]), 2)
                                 if self.results["avg_util"] else 0,
        }


# =================================================================================
# 4. ComfyUI API 通信
# =================================================================================
def queue_prompt(prompt_workflow, client_id):
    """向 ComfyUI 提交工作流"""
    p = {"prompt": prompt_workflow, "client_id": client_id}
    data = json.dumps(p).encode("utf-8")
    req = urllib.request.Request(
        f"http://{CONFIG['SERVER_ADDRESS']}/prompt", data=data
    )
    return json.loads(urllib.request.urlopen(req).read())


def track_progress(prompt_id, ws, timeout=None):
    """
    监听 WebSocket 直到推理完成。
    返回: output_images (list of dict) — ComfyUI 输出的图片元信息
    """
    if timeout is None:
        timeout = CONFIG["WS_TIMEOUT_SEC"]
    ws.settimeout(timeout)
    output_images = []

    while True:
        out = ws.recv()
        if isinstance(out, str):
            message = json.loads(out)

            if message["type"] == "executed":
                # 收集每个节点输出的图片
                data = message.get("data") or {}
                output = data.get("output") or {}
                images = output.get("images", [])
                if images:
                    output_images.extend(images)

            elif message["type"] == "executing":
                # 全局 done 信号: node is None 且 prompt_id 匹配
                data = message.get("data", {})
                if (data.get("node") is None
                        and data.get("prompt_id") == prompt_id):
                    break

            elif message["type"] == "execution_error":
                exc_msg = message.get("data", {}).get(
                    "exception_message", "Unknown"
                )
                raise RuntimeError(f"ComfyUI 执行错误: {exc_msg}")

    return output_images


def download_image(server_address, image_info, save_path):
    """从 ComfyUI /view 端点下载图片"""
    filename = image_info["filename"]
    subfolder = image_info.get("subfolder", "")
    img_type = image_info.get("type", "output")

    params = urllib.parse.urlencode({
        "filename": filename,
        "subfolder": subfolder,
        "type": img_type,
    })
    url = f"http://{server_address}/view?{params}"

    try:
        urllib.request.urlretrieve(url, save_path)
        return True
    except Exception as e:
        print(f"  警告: 图片下载失败 ({filename}): {e}")
        return False


def get_static_vram_used(gpu_index):
    """获取推理前的静态显存占用量 (GB)"""
    nvmlInit()
    handle = nvmlDeviceGetHandleByIndex(gpu_index)
    info = nvmlDeviceGetMemoryInfo(handle)
    return round(info.used / 1024**3, 2)


# =================================================================================
# 5. 单次推理 — 对齐 Diffusers_benchmark_1.2.py 的 run_single_inference
# =================================================================================
def run_single_inference(ws, client_id, workflow_template, prompt, config, run_name):
    """
    单次推理并采集所有指标。
    返回与 Diffusers 对齐的 result dict（额外包含 ComfyUI 特有的 gpu_util / power）。
    """
    global FIRST_IMAGE_AFTER_LOAD

    if CONFIG["CLEAR_CACHE_EACH_RUN"]:
        gc.collect()
        # 首帧跳过清理，以保留冷启动状态 (对齐 Diffusers 逻辑)

    # ---- 生成随机种子 (避免 ComfyUI 缓存命中) ----
    seed = random.randint(0, 2**31 - 1)

    # ---- 修改工作流参数 ----
    workflow = copy.deepcopy(workflow_template)

    for node_id in workflow:
        node = workflow[node_id]
        class_type = node.get("class_type", "")

        # KSampler: seed + steps + cfg (guidance_scale)
        if class_type == "KSampler":
            node["inputs"]["seed"] = seed
            node["inputs"]["steps"] = config["steps"]
            node["inputs"]["cfg"] = config["guidance_scale"]

        # EmptyLatentImage: 分辨率
        elif class_type == "EmptyLatentImage":
            node["inputs"]["width"] = config["width"]
            node["inputs"]["height"] = config["height"]

        # CLIPTextEncode (positive prompt)
        elif class_type == "CLIPTextEncode":
            node["inputs"]["text"] = prompt

        # PE 开关由用户在 ComfyUI GUI 中手动控制，脚本不再修改

    # ---- 静态显存 ----
    static_vram = get_static_vram_used(CONFIG["GPU_INDEX"])

    # ---- 启动硬件监控 ----
    tracker = GpuTracker(index=CONFIG["GPU_INDEX"])
    tracker.start()

    # ---- 提交并等待推理 (复用 WebSocket 连接的 client_id) ----
    start_time = time.perf_counter()
    prompt_res = queue_prompt(workflow, client_id)
    prompt_id = prompt_res["prompt_id"]

    output_images = track_progress(prompt_id, ws)
    end_time = time.perf_counter()
    hw_stats = tracker.stop()

    # ---- 计算指标 ----
    inference_time = end_time - start_time
    iter_per_sec = config["steps"] / inference_time
    images_per_sec = 1.0 / inference_time

    # ---- 保存图片 ----
    image_dir = os.path.join(CONFIG["OUTPUT_DIR"], "images")
    os.makedirs(image_dir, exist_ok=True)
    image_path = os.path.join(image_dir, f"{run_name}.png")

    if output_images:
        download_image(CONFIG["SERVER_ADDRESS"], output_images[0], image_path)
    else:
        image_path = "N/A"

    return {
        "run_name":           run_name,
        "is_first_run":       FIRST_IMAGE_AFTER_LOAD,
        "seed":               seed,
        "prompt":             prompt,
        "height":             config["height"],
        "width":              config["width"],
        "steps":              config["steps"],
        "guidance_scale":     config["guidance_scale"],
        "inference_time_sec": round(inference_time, 4),
        "iter_per_sec":       round(iter_per_sec, 4),
        "images_per_sec":     round(images_per_sec, 4),
        "gpu_util_pct":       hw_stats["gpu_util_pct"],
        "avg_power_w":        hw_stats["avg_power_w"],
        "reserved_vram_gb":   hw_stats["reserved_vram_gb"],
        "peak_vram_gb":       hw_stats["peak_vram_gb"],
        "static_vram_gb":     static_vram,
        "image_path":         image_path,
    }

    # 首帧标志翻转 (对齐 Diffusers)
    FIRST_IMAGE_AFTER_LOAD = False

    return result


# =================================================================================
# 6. 主程序 — 完全对齐 Diffusers_benchmark_1.2.py 输出
# =================================================================================
def main():
    # ---- 6.1 环境信息 ----
    print("=" * 80)
    print("ComfyUI Benchmark — 对齐 Diffusers_benchmark_1.2.py 指标")
    print("=" * 80)

    # 打印监控目标
    gpu_label = CONFIG["GPU_INDEX"]
    print(f"\n>>> 监控 GPU 索引: {gpu_label} (如不符请修改 CONFIG['GPU_INDEX'])")

    print("\n开始收集环境信息...\n")
    env_info = collect_environment_info()
    print(json.dumps(env_info, indent=2, ensure_ascii=False))

    os.makedirs(CONFIG["OUTPUT_DIR"], exist_ok=True)
    with open(
        os.path.join(CONFIG["OUTPUT_DIR"], "environment.json"),
        "w", encoding="utf-8",
    ) as f:
        json.dump(env_info, f, indent=2, ensure_ascii=False)

    # ---- 6.2 加载工作流模板 ----
    if not os.path.exists(CONFIG["WORKFLOW_JSON"]):
        print(f"\n错误: 找不到 {CONFIG['WORKFLOW_JSON']}")
        print("请在 ComfyUI 中通过 'Save (API Format)' 导出工作流。")
        return

    with open(CONFIG["WORKFLOW_JSON"], "r", encoding="utf-8") as f:
        workflow_template = json.load(f)

    # ---- 6.3 WebSocket 连接 ----
    client_id = str(uuid.uuid4())
    ws = websocket.WebSocket()
    ws.connect(f"ws://{CONFIG['SERVER_ADDRESS']}/ws?clientId={client_id}")

    # ---- 6.4 CSV 准备 (平均值格式) ----
    csv_path = os.path.join(CONFIG["OUTPUT_DIR"], "benchmark_results.csv")

    CN_HEADER = [
        "测试用例", "有效运行次数",
        "平均耗时(秒)", "平均每步耗时(秒)", "平均it/s", "平均图片吞吐量(img/s)",
        "平均GPU利用率(%)", "平均功耗(W)",
        "平均预留显存(GB)", "平均峰值显存(GB)", "平均静态显存(GB)",
    ]

    EN_HEADER = [
        "config_name", "run_count",
        "avg_time_sec", "avg_iter_per_sec", "avg_images_per_sec",
        "avg_gpu_util_pct", "avg_power_w",
        "avg_reserved_vram_gb", "avg_peak_vram_gb", "avg_static_vram_gb",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(CN_HEADER)
        writer.writerow(EN_HEADER)

        all_results = []

        # ---- 重置全局首帧标志 ----
        global FIRST_IMAGE_AFTER_LOAD
        FIRST_IMAGE_AFTER_LOAD = True

        # ---- 独立首帧推理 (不计入任何 config 的平均值) ----
        warmup_config = CONFIG["BENCHMARK_CONFIGS"][0]
        warmup_prompt = CONFIG["PROMPTS"][0]
        print("\n========== 首帧预热 ==========")
        warmup_result = run_single_inference(
            ws, client_id, workflow_template, warmup_prompt, warmup_config, "首帧"
        )
        first_row = [
            "首帧", 1,
            warmup_result["inference_time_sec"],
            warmup_result["iter_per_sec"],
            warmup_result["images_per_sec"],
            warmup_result["gpu_util_pct"],
            warmup_result["avg_power_w"],
            warmup_result["reserved_vram_gb"],
            warmup_result["peak_vram_gb"],
            warmup_result["static_vram_gb"],
        ]
        writer.writerow(first_row)
        f.flush()
        all_results.append(warmup_result)
        print("[首帧]", json.dumps(dict(zip(EN_HEADER, first_row), indent=2, ensure_ascii=False)))

        # ---- 6.5 核心测试循环 ----
        for config in CONFIG["BENCHMARK_CONFIGS"]:
            print(f"\n{'=' * 80}")
            print(f"开始 Benchmark: {config['name']}")
            print(f"{'=' * 80}")

            config_results = []

            for prompt_idx, prompt in enumerate(CONFIG["PROMPTS"]):
                print(f"\n  Prompt: {prompt}")

                for repeat_idx in range(config["repeat"]):
                    run_name = f"{config['name']}_p{prompt_idx}_r{repeat_idx}"
                    print(f"    运行: {repeat_idx + 1}/{config['repeat']} → {run_name}")

                    result = run_single_inference(
                        ws, client_id, workflow_template, prompt, config, run_name
                    )

                    config_results.append(result)
                    all_results.append(result)

            # ---- 6.6 统计摘要 & CSV 写入 ----
            if config_results:
                times      = [x["inference_time_sec"] for x in config_results]
                speed      = [x["iter_per_sec"]       for x in config_results]
                img_speed  = [x["images_per_sec"]     for x in config_results]
                utils      = [x["gpu_util_pct"]       for x in config_results]
                pwrs       = [x["avg_power_w"]        for x in config_results]
                res_vram   = [x["reserved_vram_gb"]   for x in config_results]
                peak_vram  = [x["peak_vram_gb"]       for x in config_results]
                stat_vram  = [x["static_vram_gb"]     for x in config_results]

                avg_row = [
                    config["name"],
                    len(config_results),
                    round(mean(times), 4),
                    round(mean(speed), 4),
                    round(mean(img_speed), 4),
                    round(mean(utils), 2),
                    round(mean(pwrs), 2),
                    round(mean(res_vram), 4),
                    round(mean(peak_vram), 4),
                    round(mean(stat_vram), 4),
                ]
                writer.writerow(avg_row)
                f.flush()

                summary = dict(zip(
                    ["config_name", "run_count",
                     "avg_time_sec", "avg_iter_per_sec", "avg_images_per_sec",
                     "avg_gpu_util_pct", "avg_power_w",
                     "avg_reserved_vram_gb", "avg_peak_vram_gb", "avg_static_vram_gb"],
                    avg_row
                ))
                print("\n  [摘要]", json.dumps(summary, indent=2, ensure_ascii=False))

    # ---- 6.7 保存完整 JSON ----
    ws.close()

    final_result = {
        "environment": env_info,
        "results": all_results,
    }
    with open(
        os.path.join(CONFIG["OUTPUT_DIR"], "benchmark_result.json"),
        "w", encoding="utf-8",
    ) as f:
        json.dump(final_result, f, indent=2, ensure_ascii=False)

    print(f"\n{'=' * 80}")
    print(f"ComfyUI Benchmark 完成！结果已保存至: {CONFIG['OUTPUT_DIR']}")
    print(f"{'=' * 80}")


if __name__ == "__main__":
    main()