# 使用说明
# 安装依赖：
# pip install torch torchvision diffusers accelerate pynvml
# 运行脚本：
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True accelerate launch --num_processes=<显卡数量> d_v2.py

import os

# 必须在 import torch 之前设置，减少显存碎片 (多卡场景下 31.36GB 非常紧张)
os.environ[
    "PYTORCH_CUDA_ALLOC_CONF"
] = "expandable_segments:True"

import gc
import csv
import json
import time
import threading
import torch
import random
import psutil
import platform
import subprocess
from datetime import datetime
from statistics import mean, stdev
from pynvml import *
import diffusers
from diffusers import ErnieImagePipeline
from accelerate import PartialState
from accelerate.utils import gather_object


# =================================================================================
# 1. [配置中心]
# =================================================================================
CONFIG = {
    # --- 模型与路径配置 ---
    "MODEL_PATH": "/mnt/sda3_data/home/user/models/ERNIE-Image",
    "OUTPUT_DIR": "./benchmark_outputs_multi",

    # --- 硬件与精度配置 ---
    "DEVICE": "cuda",
    "TORCH_DTYPE": "bfloat16",

    # --- 优化策略开关 ---
    "ENABLE_CPU_OFFLOAD": False,  # 显存不足时开启
    "ENABLE_ATTENTION_SLICING": True,   # 多卡场景显存紧张，默认开启

    # --- 测试控制 ---
    "CLEAR_CACHE_EACH_RUN": True,
    "PROMPTS": [
        "一只黑白相间的中华田园犬",
        "一瓶高级香水静置于纯白背景前的透明亚克力块上，旁边有水滴溅起的瞬间，极简商业广告摄影风格，画质锐利，细节纤毫毕现，正面特写构图，平视视角。光影对比强烈而精致，柔和的光线塑造出瓶身优雅的质感，而锐利的轮廓光则清晰地勾勒出其边缘线条。被凝固的水花在空中绽放，每一颗水珠都折射出璀璨的光点，仿佛时间静止。整体氛围纯净、高级、充满张力，使用100mm微距镜头，f/16小光圈，1/2000秒高速快门。",
        "这张图片是一幅日式漫画风格的四格漫画，采用二乘二的网格布局，顶部中央用黑色卡通字体写着标题：[我们在另一个平行时空也会是朋友吗？]。左上角画格：白天的公园长椅。蓝色的机器猫哆啦A梦戴着黄色铃铛，面带微笑。身旁的大雄戴着圆形眼镜，身穿标志性的黄色Polo衫和蓝色短裤。大雄侧头看着哆啦A梦，对话气泡写着：“我们在另一个平行时空也会是朋友吗？”。背景是模糊的草地和树木。右上角画格：夜晚的哥谭市屋顶。蝙蝠侠身穿深灰与黑色战衣，胸前有黑色蝙蝠标志，戴着头罩。身旁的罗宾穿着红、绿、黄相间的经典制服。两人坐在石质长椅上，姿势与第一格完全一致。背景是哥特式建筑轮廓和远处的城市灯光。左下角画格：复仇者大厦内部，充满科技感。钢铁侠身穿红金相间的机械战甲，表面有金属光泽。美国队长穿着星条旗制服，圆形盾牌靠在长椅一侧。两人坐在金属长椅上，姿势不变，窗外是城市景象。右下角画格：场景回归最初的公园长椅。哆啦A梦温柔地看着大雄，对话气泡回应道：“我觉得肯定会”。画面温馨治愈，为故事画上句号。整体光线明亮，色彩饱和度高，线条清晰，阴影以简单色块表现，呈现温暖治愈的日式卡通风格。",
    ],

    # --- 测试用例定义 ---
    "BENCHMARK_CONFIGS": [
        {
            "name": "standard_1024_pe_on",
            "height": 1024, "width": 1024,
            "steps": 28, "guidance_scale": 5.0,
            "use_pe": True, "repeat": 3,
        },
        {
            "name": "standard_1024_pe_off",
            "height": 1024, "width": 1024,
            "steps": 28, "guidance_scale": 5.0,
            "use_pe": False, "repeat": 3,
        },
        {
            "name": "turbo_like",
            "height": 1024, "width": 1024,
            "steps": 8, "guidance_scale": 1.0,
            "use_pe": True, "repeat": 3,
        },
        {
            "name": "fast_512",
            "height": 512, "width": 512,
            "steps": 16, "guidance_scale": 4.0,
            "use_pe": False, "repeat": 3,
        },
    ],
}


# =================================================================================
# 2. 工具函数与环境信息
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


def sync_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def collect_environment_info():
    gpu_info = []
    gpu_count = torch.cuda.device_count()
    for i in range(gpu_count):
        prop = torch.cuda.get_device_properties(i)
        gpu_info.append({
            "gpu_index": i,
            "gpu_name": prop.name,
            "gpu_total_vram_gb": bytes_to_gb(prop.total_memory),
        })
    return {
        "timestamp": str(datetime.now()),
        "platform": platform.platform(),
        "system": platform.system(),
        "cpu_model": platform.processor(),
        "memory_total_gb": round(psutil.virtual_memory().total / 1024**3, 2),
        "gpu_count": gpu_count,
        "gpu_info": gpu_info,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "diffusers_version": diffusers.__version__,
        "cuda_version_torch": torch.version.cuda,
        "framework": "Diffusers",
        "pipeline": "ErnieImagePipeline",
        "model_path": CONFIG["MODEL_PATH"],
    }


# =================================================================================
# 3. 核心逻辑：显存与推理
# =================================================================================
def get_gpu_memory_stats():
    return {
        "reserved_gb": bytes_to_gb(torch.cuda.memory_reserved()),
        "peak_allocated_gb": bytes_to_gb(torch.cuda.max_memory_allocated()),
    }


class GpuTracker(threading.Thread):
    """持续采样当前 GPU 的利用率和功耗"""

    def __init__(self, interval=0.1):
        super().__init__()
        nvmlInit()
        self.handle = nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
        self.interval = interval
        self.stopped = False
        self.util_samples = []
        self.pwr_samples = []

    def run(self):
        while not self.stopped:
            pwr = nvmlDeviceGetPowerUsage(self.handle) / 1000.0
            util = nvmlDeviceGetUtilizationRates(self.handle).gpu
            self.util_samples.append(util)
            self.pwr_samples.append(pwr)
            time.sleep(self.interval)

    def stop(self):
        self.stopped = True
        return {
            "gpu_util_pct": round(mean(self.util_samples), 2)
                            if self.util_samples else 0,
            "avg_power_w":  round(mean(self.pwr_samples), 2)
                            if self.pwr_samples else 0,
        }


def load_pipeline():
    print("\n" + "=" * 80)
    print(f"[GPU {torch.cuda.current_device()}] 开始加载 ERNIE-Image Pipeline")
    print("=" * 80)

    start_time = time.perf_counter()

    dtype = getattr(torch, CONFIG["TORCH_DTYPE"])

    pipe = ErnieImagePipeline.from_pretrained(
        CONFIG["MODEL_PATH"],
        torch_dtype=dtype,
        local_files_only=True,
    )

    # 显式绑定到当前进程的 GPU (accelerate 多进程下 cuda:0 即各自物理 GPU)
    pipe = pipe.to(f"cuda:{torch.cuda.current_device()}")

    if CONFIG["ENABLE_ATTENTION_SLICING"]:
        pipe.enable_attention_slicing()

    sync_cuda()
    load_time = time.perf_counter() - start_time
    print(f"[GPU {torch.cuda.current_device()}] Pipeline 加载完成 | 耗时: {load_time:.2f} 秒")
    return pipe, load_time


# --- 全局标志位：模型加载后生成的第一张图片 ---
FIRST_IMAGE_AFTER_LOAD = True


def run_single_inference(pipe, prompt, config, run_name):
    global FIRST_IMAGE_AFTER_LOAD

    if CONFIG["CLEAR_CACHE_EACH_RUN"]:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    seed = random.randint(0, 2**31 - 1)
    generator = torch.Generator(device=CONFIG["DEVICE"]).manual_seed(seed)
    static_mem = get_gpu_memory_stats()

    sync_cuda()

    # 启动 GPU 利用率/功耗采样
    tracker = GpuTracker()
    tracker.start()

    infer_begin = time.perf_counter()
    output = pipe(
        prompt=prompt,
        height=config["height"],
        width=config["width"],
        num_inference_steps=config["steps"],
        guidance_scale=config["guidance_scale"],
        generator=generator,
        use_pe=config["use_pe"],
    )
    sync_cuda()
    infer_end = time.perf_counter()
    hw_stats = tracker.stop()

    inference_time = infer_end - infer_begin
    iter_per_sec = config["steps"] / inference_time
    images_per_sec = 1.0 / inference_time

    gpu_mem = get_gpu_memory_stats()
    gpu_index = torch.cuda.current_device()

    # 保存图片
    image_dir = os.path.join(CONFIG["OUTPUT_DIR"], "images")
    os.makedirs(image_dir, exist_ok=True)
    image_path = os.path.join(image_dir, f"{run_name}.png")
    output.images[0].save(image_path)

    revised_prompt = (
        str(output.revised_prompts)
        if hasattr(output, "revised_prompts") else ""
    )

    result = {
        "run_name": run_name,
        "gpu_index": gpu_index,
        "is_first_run": FIRST_IMAGE_AFTER_LOAD,
        "seed": seed,
        "prompt": prompt,
        "revised_prompt": revised_prompt,
        "height": config["height"],
        "width": config["width"],
        "steps": config["steps"],
        "guidance_scale": config["guidance_scale"],
        "use_pe": config["use_pe"],
        "inference_time_sec": round(inference_time, 4),
        "iter_per_sec": round(iter_per_sec, 4),
        "images_per_sec": round(images_per_sec, 4),
        "reserved_vram_gb": gpu_mem["reserved_gb"],
        "peak_vram_gb": gpu_mem["peak_allocated_gb"],
        "static_vram_gb": static_mem["reserved_gb"],
        "gpu_util_pct": hw_stats["gpu_util_pct"],
        "avg_power_w": hw_stats["avg_power_w"],
        "image_path": image_path,
    }

    FIRST_IMAGE_AFTER_LOAD = False

    return result


# =================================================================================
# 4. 主程序
# =================================================================================
def main():
    distributed_state = PartialState()
    world_size = distributed_state.num_processes
    rank = distributed_state.process_index

    # ---- 4.1 环境信息 (仅主进程) ----
    if distributed_state.is_main_process:
        print("=" * 80)
        print(f"Diffusers 多卡并行 Benchmark V1.0  |  GPU 数: {world_size}")
        print("=" * 80)

        print("\n开始收集环境信息...\n")
        env_info = collect_environment_info()
        env_info["gpu_count_active"] = world_size
        print(json.dumps(env_info, indent=2, ensure_ascii=False))

        os.makedirs(CONFIG["OUTPUT_DIR"], exist_ok=True)
        with open(
            os.path.join(CONFIG["OUTPUT_DIR"], "environment.json"),
            "w", encoding="utf-8",
        ) as f:
            json.dump(env_info, f, indent=2, ensure_ascii=False)

    distributed_state.wait_for_everyone()

    # ---- 4.2 加载模型 (所有 GPU 并行) ----
    global FIRST_IMAGE_AFTER_LOAD
    FIRST_IMAGE_AFTER_LOAD = True

    service_start_begin = time.perf_counter()
    pipe, load_time = load_pipeline()
    service_start_time = time.perf_counter() - service_start_begin

    distributed_state.wait_for_everyone()

    # ---- 4.3 CSV 准备 (仅主进程) ----
    if distributed_state.is_main_process:
        csv_path = os.path.join(CONFIG["OUTPUT_DIR"], "benchmark_results.csv")

        CN_HEADER = [
            "测试用例", "GPU数", "有效运行次数",
            "真正并行吞吐量(img/s)", "单卡吞吐量(img/s)", "吞吐量损失(%)",
            "平均耗时(s)", "平均it/s",
            "平均GPU利用率(%)", "平均功耗(W)",
            "平均预留显存(GB)", "平均峰值显存(GB)", "平均静态显存(GB)",
        ]

        EN_HEADER = [
            "config_name", "gpu_count", "run_count",
            "true_parallel_throughput", "per_gpu_throughput", "throughput_loss_pct",
            "avg_time_sec", "avg_iter_per_sec",
            "avg_gpu_util_pct", "avg_power_w",
            "avg_reserved_vram_gb", "avg_peak_vram_gb", "avg_static_vram_gb",
        ]

        csv_f = open(csv_path, "w", newline="", encoding="utf-8-sig")
        writer = csv.writer(csv_f)
        writer.writerow(CN_HEADER)
        writer.writerow(EN_HEADER)

    distributed_state.wait_for_everyone()

    all_results = []

    # ---- 4.4 首帧预热 (所有 GPU 同时) ----
    FIRST_IMAGE_AFTER_LOAD = True

    warmup_config = CONFIG["BENCHMARK_CONFIGS"][0]
    warmup_prompt = CONFIG["PROMPTS"][0]
    distributed_state.wait_for_everyone()
    warmup_result = run_single_inference(
        pipe, warmup_prompt, warmup_config,
        f"首帧_gpu{rank}"
    )

    # 汇聚首帧数据
    all_warmup = gather_object([warmup_result])
    if distributed_state.is_main_process:
        flat_warmup = all_warmup  # gather_object 已自动展平
        first_row = [
            "首帧", world_size, world_size,
            round(sum(r["images_per_sec"] for r in flat_warmup), 4),
            round(mean(r["images_per_sec"] for r in flat_warmup), 4),
            "",
            round(mean(r["inference_time_sec"] for r in flat_warmup), 4),
            round(mean(r["iter_per_sec"] for r in flat_warmup), 4),
            round(mean(r["gpu_util_pct"] for r in flat_warmup), 2),
            round(mean(r["avg_power_w"] for r in flat_warmup), 2),
            round(mean(r["reserved_vram_gb"] for r in flat_warmup), 4),
            round(mean(r["peak_vram_gb"] for r in flat_warmup), 4),
            round(mean(r["static_vram_gb"] for r in flat_warmup), 4),
        ]
        writer.writerow(first_row)
        csv_f.flush()
        all_results.extend(flat_warmup)
        print("[首帧] ({} GPU 并行)".format(world_size),
              json.dumps(dict(zip(EN_HEADER, first_row)), indent=2, ensure_ascii=False))

    distributed_state.wait_for_everyone()

    # ---- 4.5 核心测试循环 ----
    for config in CONFIG["BENCHMARK_CONFIGS"]:
        if distributed_state.is_main_process:
            print(f"\n{'=' * 80}")
            print(f"开始 Benchmark: {config['name']}")
            print(f"{'=' * 80}")

        config_results = []

        for prompt_idx, prompt in enumerate(CONFIG["PROMPTS"]):
            if distributed_state.is_main_process:
                print(f"\n  Prompt: {prompt[:50]}...")

            for repeat_idx in range(config["repeat"]):
                run_name = f"{config['name']}_p{prompt_idx}_r{repeat_idx}_gpu{rank}"

                # 同步起跑
                distributed_state.wait_for_everyone()

                result = run_single_inference(pipe, prompt, config, run_name)

                if distributed_state.is_main_process:
                    print(f"    运行: {repeat_idx + 1}/{config['repeat']}  "
                          f"→ {result['inference_time_sec']:.2f}s  "
                          f"{result['iter_per_sec']:.2f}it/s")

                config_results.append(result)

        # 汇聚本 config 的所有 GPU 结果
        all_gpu = gather_object([config_results])
        if distributed_state.is_main_process:
            # all_gpu = [[dict×9], [dict×9], ...] → 需要展平
            flat = [item for sublist in all_gpu for item in sublist]

            # 排除首帧
            stable = [r for r in flat if not r.get("is_first_run")]
            if not stable:
                stable = flat

            if stable:
                times = [r["inference_time_sec"] for r in stable]
                speeds = [r["iter_per_sec"] for r in stable]
                img_s = [r["images_per_sec"] for r in stable]
                utils = [r["gpu_util_pct"] for r in stable]
                pwrs = [r["avg_power_w"] for r in stable]
                res_v = [r["reserved_vram_gb"] for r in stable]
                peak_v = [r["peak_vram_gb"] for r in stable]
                stat_v = [r["static_vram_gb"] for r in stable]

                per_gpu_throughput = round(mean(img_s), 4)
                true_parallel_throughput = round(world_size * per_gpu_throughput, 4)
                throughput_loss_pct = ""

                avg_row = [
                    config["name"], world_size, len(stable),
                    true_parallel_throughput,
                    per_gpu_throughput,
                    throughput_loss_pct,
                    round(mean(times), 4),
                    round(mean(speeds), 4),
                    round(mean(utils), 2),
                    round(mean(pwrs), 2),
                    round(mean(res_v), 4),
                    round(mean(peak_v), 4),
                    round(mean(stat_v), 4),
                ]
                writer.writerow(avg_row)
                csv_f.flush()
                all_results.extend(flat)

                summary = dict(zip(EN_HEADER, avg_row))
                print("\n  [摘要] {}".format(
                    json.dumps(summary, indent=2, ensure_ascii=False)))

        distributed_state.wait_for_everyone()

    # ---- 4.6 保存完整 JSON (仅主进程) ----
    if distributed_state.is_main_process:
        csv_f.close()

        final_result = {
            "environment": env_info,
            "startup_metrics": {
                "service_start_time_sec": round(service_start_time, 4),
                "model_load_time_sec": round(load_time, 4),
                "gpu_count": world_size,
            },
            "results": all_results,
        }
        with open(
            os.path.join(CONFIG["OUTPUT_DIR"], "benchmark_result.json"),
            "w", encoding="utf-8",
        ) as f:
            json.dump(final_result, f, indent=2, ensure_ascii=False)

        print(f"\n{'=' * 80}")
        print(f"多卡 Benchmark 完成！结果已保存至: {CONFIG['OUTPUT_DIR']}")
        print(f"{'=' * 80}")

    distributed_state.wait_for_everyone()


if __name__ == "__main__":
    main()
