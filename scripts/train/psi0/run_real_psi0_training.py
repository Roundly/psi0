#!/usr/bin/env python3

from __future__ import annotations

import argparse
import datetime as dt
import os
import resource
import shutil
import subprocess
import sys
import textwrap
import zipfile
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import hf_hub_download, snapshot_download


DATASET_REPO_ID = "USC-PSI-Lab/psi-data"
MODEL_REPO_ID = "USC-PSI-Lab/psi-model"
DEFAULT_TASK = "Pick_bottle_and_turn_and_pour_into_cup"
DEFAULT_PSI0_VLM_REMOTE_DIR = "psi0/pre.fast.1by1.2601091803.ckpt.ego200k.he30k"
DEFAULT_ACTION_HEADER_REMOTE_DIR = "psi0/postpre.1by1.pad36.2601131206.ckpt.he30k"
DEFAULT_MIRROR_ENDPOINT = "https://hf-mirror.com"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-end real-data Psi0 training launcher for the README fine-tuning flow.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--task", default=DEFAULT_TASK, help="Real-world task name from psi-data.")
    parser.add_argument("--exp", default=None, help="Experiment name prefix. Defaults to the first two task words.")
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7", help="CUDA_VISIBLE_DEVICES value.")
    parser.add_argument("--master-port", type=int, default=29500)
    parser.add_argument("--seed", type=int, default=292285)
    parser.add_argument("--max-training-steps", type=int, default=100)
    parser.add_argument("--validation-steps", type=int, default=20)
    parser.add_argument("--val-num-batches", type=int, default=4)
    parser.add_argument("--checkpointing-steps", type=int, default=50)
    parser.add_argument("--max-checkpoints-to-keep", type=int, default=2)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--train-batch-size", type=int, default=16)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--output-dir", default=None, help="Training output root. Defaults to $PSI_HOME/runs.")
    parser.add_argument(
        "--vlm-source",
        choices=("auto", "psi0", "local-qwen"),
        default="auto",
        help="How to resolve the VLM backbone checkpoint.",
    )
    parser.add_argument(
        "--action-header-source",
        choices=("auto", "psi0", "none"),
        default="auto",
        help="How to resolve the pretrained action header.",
    )
    parser.add_argument("--hf-endpoint", default=DEFAULT_MIRROR_ENDPOINT, help="Hugging Face endpoint or mirror.")
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip Hugging Face downloads and require local assets to already exist.",
    )
    parser.add_argument(
        "--timestamp",
        default=dt.datetime.utcnow().strftime("%y%m%d%H%M"),
        help="Stable timestamp passed into the training run name.",
    )
    return parser.parse_args()


def default_exp(task: str) -> str:
    words = task.lower().split("_")
    if len(words) >= 2:
        return f"{words[0]}-{words[1]}"
    return words[0]


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def psi_home() -> Path:
    value = os.environ.get("PSI_HOME") or "/hfm"
    return Path(value).resolve()


def set_runtime_env(args: argparse.Namespace) -> dict[str, str]:
    env = os.environ.copy()
    psi_root = psi_home()
    env.setdefault("PSI_HOME", str(psi_root))
    env.setdefault("DATA_HOME", str(psi_root / "data"))
    env.setdefault("HF_HOME", str(psi_root / "cache"))
    env.setdefault("TORCH_HOME", str(psi_root / "cache"))
    env.setdefault("UV_CACHE_DIR", str(psi_root / "cache"))
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("OMP_NUM_THREADS", "32")
    env.setdefault("CUDA_VISIBLE_DEVICES", args.gpus)
    env.setdefault("HF_ENDPOINT", args.hf_endpoint)
    env.setdefault("LEROBOT_VIDEO_BACKEND", "pyav")
    env.setdefault("WANDB_MODE", "offline")
    env.setdefault("WANDB_SILENT", "true")
    env.setdefault("WANDB_DIR", str(psi_root / "wandb"))
    return env


def set_nofile_limit() -> None:
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = min(max(soft, 65535), hard if hard != resource.RLIM_INFINITY else 65535)
    resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_downloaded_file(
    repo_id: str,
    filename: str,
    repo_type: str,
    local_dir: Path,
    env: dict[str, str],
) -> Path:
    ensure_dir(local_dir)
    return Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type=repo_type,
            local_dir=str(local_dir),
            token=env.get("HF_TOKEN") or None,
            endpoint=env.get("HF_ENDPOINT"),
        )
    )


def ensure_downloaded_dir(
    repo_id: str,
    remote_dir: str,
    repo_type: str,
    local_dir: Path,
    env: dict[str, str],
) -> Path:
    ensure_dir(local_dir)
    snapshot_download(
        repo_id=repo_id,
        repo_type=repo_type,
        allow_patterns=[f"{remote_dir}/*", f"{remote_dir}/**"],
        local_dir=str(local_dir),
        token=env.get("HF_TOKEN") or None,
        max_workers=8,
        endpoint=env.get("HF_ENDPOINT"),
    )
    return local_dir / remote_dir


def find_local_qwen_snapshot(env: dict[str, str]) -> Path | None:
    hub_root = Path(env["HF_HOME"]) / "hub" / "models--Qwen--Qwen3-VL-2B-Instruct" / "snapshots"
    if not hub_root.exists():
        return None
    snapshots = sorted((path for path in hub_root.iterdir() if path.is_dir()), key=lambda p: p.name)
    return snapshots[-1] if snapshots else None


def resolve_vlm_path(args: argparse.Namespace, env: dict[str, str]) -> Path:
    official_path = Path(env["PSI_HOME"]) / "cache" / "checkpoints" / DEFAULT_PSI0_VLM_REMOTE_DIR
    if args.vlm_source == "local-qwen":
        local_qwen = find_local_qwen_snapshot(env)
        if local_qwen is None:
            raise FileNotFoundError("No local Qwen/Qwen3-VL-2B-Instruct snapshot was found in HF_HOME.")
        return local_qwen

    if official_path.exists():
        return official_path

    if args.skip_download:
        if args.vlm_source == "psi0":
            raise FileNotFoundError(f"Missing required Psi0 VLM checkpoint: {official_path}")
        local_qwen = find_local_qwen_snapshot(env)
        if local_qwen is None:
            raise FileNotFoundError("Missing Psi0 VLM checkpoint and no local Qwen fallback is available.")
        return local_qwen

    if args.vlm_source in {"auto", "psi0"}:
        try:
            print(f"[launcher] Downloading Psi0 VLM backbone to {official_path}")
            return ensure_downloaded_dir(
                repo_id=MODEL_REPO_ID,
                remote_dir=DEFAULT_PSI0_VLM_REMOTE_DIR,
                repo_type="model",
                local_dir=Path(env["PSI_HOME"]) / "cache" / "checkpoints",
                env=env,
            )
        except Exception as exc:
            if args.vlm_source == "psi0":
                raise
            local_qwen = find_local_qwen_snapshot(env)
            if local_qwen is None:
                raise RuntimeError(
                    "Failed to download the Psi0 VLM checkpoint and no local Qwen fallback was found."
                ) from exc
            print(f"[launcher] Falling back to local Qwen snapshot: {local_qwen}")
            return local_qwen

    raise ValueError(f"Unsupported vlm_source: {args.vlm_source}")


def resolve_action_header_path(args: argparse.Namespace, env: dict[str, str]) -> Path | None:
    if args.action_header_source == "none":
        return None

    official_path = Path(env["PSI_HOME"]) / "cache" / "checkpoints" / DEFAULT_ACTION_HEADER_REMOTE_DIR
    expected_file = official_path / "action_header.safetensors"
    if expected_file.exists():
        return official_path

    if args.skip_download:
        if args.action_header_source == "psi0":
            raise FileNotFoundError(f"Missing required Psi0 action header checkpoint: {expected_file}")
        return None

    if args.action_header_source in {"auto", "psi0"}:
        try:
            print(f"[launcher] Downloading Psi0 action header to {official_path}")
            path = ensure_downloaded_dir(
                repo_id=MODEL_REPO_ID,
                remote_dir=DEFAULT_ACTION_HEADER_REMOTE_DIR,
                repo_type="model",
                local_dir=Path(env["PSI_HOME"]) / "cache" / "checkpoints",
                env=env,
            )
            return path
        except Exception as exc:
            if args.action_header_source == "psi0":
                raise
            print(f"[launcher] Continuing without pretrained action header because download failed: {exc}")
            return None

    raise ValueError(f"Unsupported action_header_source: {args.action_header_source}")


def ensure_dataset_ready(args: argparse.Namespace, env: dict[str, str]) -> Path:
    data_root = ensure_dir(Path(env["PSI_HOME"]) / "data")
    dataset_dir = data_root / "real" / args.task
    dataset_zip = data_root / "real" / f"{args.task}.zip"

    if not dataset_zip.exists():
        if args.skip_download:
            raise FileNotFoundError(f"Missing required dataset zip: {dataset_zip}")
        print(f"[launcher] Downloading dataset zip to {dataset_zip}")
        ensure_downloaded_file(
            repo_id=DATASET_REPO_ID,
            filename=f"real/{args.task}.zip",
            repo_type="dataset",
            local_dir=data_root,
            env=env,
        )

    if not dataset_dir.exists():
        print(f"[launcher] Extracting dataset into {dataset_dir.parent}")
        with zipfile.ZipFile(dataset_zip, "r") as zf:
            zf.extractall(dataset_dir.parent)

    patch_script = repo_root() / "scripts" / "data" / "patch_lerobot_meta.py"
    subprocess.run([sys.executable, str(patch_script), str(dataset_dir)], check=True, cwd=repo_root(), env=env)

    stats_json = dataset_dir / "meta" / "stats.json"
    stats_psi0_json = dataset_dir / "meta" / "stats_psi0.json"
    if stats_json.exists() and not stats_psi0_json.exists():
        shutil.copy2(stats_json, stats_psi0_json)

    return dataset_dir


def build_train_command(
    args: argparse.Namespace,
    env: dict[str, str],
    exp: str,
    vlm_path: Path,
    action_header_path: Path | None,
) -> list[str]:
    gpu_count = len([gpu for gpu in env["CUDA_VISIBLE_DEVICES"].split(",") if gpu.strip()])
    output_dir = Path(args.output_dir) if args.output_dir else Path(env["PSI_HOME"]) / "runs"

    command = [
        "torchrun",
        f"--nproc_per_node={gpu_count}",
        f"--master_port={args.master_port}",
        "scripts/train.py",
        "finetune_real_psi0_config",
        f"--seed={args.seed}",
        f"--exp={exp}",
        "--train.name=finetune",
        "--train.data_parallel=ddp",
        "--train.mixed_precision=bf16",
        f"--train.output_dir={output_dir}",
        f"--train.train_batch_size={args.train_batch_size}",
        f"--train.max_checkpoints_to_keep={args.max_checkpoints_to_keep}",
        f"--train.gradient_accumulation_steps={args.gradient_accumulation_steps}",
        f"--train.learning_rate={args.learning_rate}",
        f"--train.max_training_steps={args.max_training_steps}",
        "--train.warmup_ratio=None",
        f"--train.warmup_steps={args.warmup_steps}",
        f"--train.checkpointing_steps={args.checkpointing_steps}",
        f"--train.validation_steps={args.validation_steps}",
        f"--train.val_num_batches={args.val_num_batches}",
        "--train.max_grad_norm=1.0",
        "--train.lr_scheduler_type=cosine",
        "--train.lr_scheduler_kwargs.weight_decay=1e-6",
        "--train.lr_scheduler_kwargs.betas",
        "0.95",
        "0.999",
        "--log.report_to=wandb",
        "--data.root_dir=real",
        f"--data.train_repo_ids={args.task}",
        "--data.transform.repack.pad-action-dim=36",
        "--data.transform.repack.pad-state-dim=36",
        "--data.transform.field.stat-path=meta/stats_psi0.json",
        "--data.transform.field.stat-action-key=action",
        "--data.transform.field.stat-state-key=states",
        "--data.transform.field.action_norm_type=bounds",
        "--data.transform.field.no-use-norm-mask",
        "--data.transform.field.normalize-state",
        "--data.transform.field.pad-action-dim=36",
        "--data.transform.field.pad-state-dim=36",
        "--data.transform.model.img-aug",
        "--data.transform.model.resize.size",
        "240",
        "320",
        "--data.transform.model.center_crop.size",
        "240",
        "320",
        f"--model.model_name_or_path={vlm_path}",
        "--model.noise-scheduler=flow",
        "--model.train-diffusion-steps=1000",
        "--model.n_conditions=0",
        "--model.action-chunk-size=30",
        "--model.action-dim=36",
        "--model.action-exec-horizon=30",
        "--model.observation-horizon=1",
        "--model.odim=36",
        "--model.view_feature_dim=2048",
        "--model.no-tune-vlm",
        "--model.no-use_film",
        "--model.no-combined_temb",
        "--model.rtc",
        "--model.max-delay=8",
        f"--timestamp={args.timestamp}",
    ]
    if action_header_path is not None:
        command.append(f"--model.pretrained-action-header-path={action_header_path}")
    return command


def run_and_tee(command: list[str], cwd: Path, env: dict[str, str], log_path: Path) -> None:
    ensure_dir(log_path.parent)
    print("[launcher] Running command:")
    print("[launcher] " + " ".join(command))
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            command,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log_file.write(line)
        return_code = process.wait()
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, command)


def locate_run_dir(output_dir: Path, exp: str, timestamp: str) -> Path:
    finetune_root = output_dir / "finetune"
    if not finetune_root.exists():
        raise FileNotFoundError(f"Could not find training root: {finetune_root}")

    candidates = [
        path
        for path in finetune_root.iterdir()
        if path.is_dir() and path.name.startswith(exp) and path.name.endswith(timestamp)
    ]
    if not candidates:
        candidates = [path for path in finetune_root.iterdir() if path.is_dir() and path.name.endswith(timestamp)]
    if not candidates:
        raise FileNotFoundError(f"Could not find the run directory under {finetune_root} for timestamp {timestamp}")
    return sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True)[0]


def generate_plots(run_dir: Path, env: dict[str, str]) -> None:
    plot_script = repo_root() / "scripts" / "train" / "psi0" / "plot_real_psi0_metrics.py"
    subprocess.run([sys.executable, str(plot_script), "--run-dir", str(run_dir)], check=True, cwd=repo_root(), env=env)


def main() -> None:
    load_dotenv(repo_root() / ".env")
    args = parse_args()
    exp = args.exp or default_exp(args.task)
    env = set_runtime_env(args)
    os.environ.update(env)
    set_nofile_limit()

    print(
        textwrap.dedent(
            f"""
            [launcher] Repo root: {repo_root()}
            [launcher] PSI_HOME: {env['PSI_HOME']}
            [launcher] HF_ENDPOINT: {env['HF_ENDPOINT']}
            [launcher] Task: {args.task}
            [launcher] GPUs: {env['CUDA_VISIBLE_DEVICES']}
            [launcher] Timestamp: {args.timestamp}
            """
        ).strip()
    )

    dataset_dir = ensure_dataset_ready(args, env)
    vlm_path = resolve_vlm_path(args, env)
    action_header_path = resolve_action_header_path(args, env)

    output_dir = Path(args.output_dir) if args.output_dir else Path(env["PSI_HOME"]) / "runs"
    log_path = ensure_dir(output_dir / "launcher-logs") / f"{exp}.{args.timestamp}.log"
    command = build_train_command(args, env, exp, vlm_path, action_header_path)

    print(f"[launcher] Dataset ready: {dataset_dir}")
    print(f"[launcher] VLM path: {vlm_path}")
    print(f"[launcher] Action header path: {action_header_path or 'None (train from scratch)'}")
    run_and_tee(command, cwd=repo_root(), env=env, log_path=log_path)

    run_dir = locate_run_dir(output_dir, exp, args.timestamp)
    print(f"[launcher] Training run directory: {run_dir}")
    generate_plots(run_dir, env)
    print(f"[launcher] Metrics plot: {run_dir / 'plots' / 'metrics.html'}")
    print(f"[launcher] Summary json: {run_dir / 'plots' / 'summary.json'}")


if __name__ == "__main__":
    main()
