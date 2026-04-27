import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from diffusers import ControlNetModel, StableDiffusionControlNetPipeline, StableDiffusionPipeline
from diffusers.utils import load_image
from PIL import Image


os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DIFFUSERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

DEFAULT_MODEL_ROOT = Path(r"D:\homework\models")


def newest_snapshot(repo_cache_dir: Path) -> Path:
    snapshots_dir = repo_cache_dir / "snapshots"
    snapshots = [path for path in snapshots_dir.iterdir() if path.is_dir()]
    if not snapshots:
        raise FileNotFoundError(f"No snapshot found in {snapshots_dir}")
    return max(snapshots, key=lambda path: path.stat().st_mtime)


def resolve_model_paths(args):
    model_root = Path(args.model_root)
    base_model = Path(args.base_model) if args.base_model else newest_snapshot(model_root / "stable-diffusion-v1-5")
    controlnet_model = (
        Path(args.controlnet_model)
        if args.controlnet_model
        else newest_snapshot(model_root / "sd-controlnet-canny")
    )
    ip_adapter_model = (
        Path(args.ip_adapter_model)
        if args.ip_adapter_model
        else newest_snapshot(model_root / "IP-Adapter")
    )
    return base_model, controlnet_model, ip_adapter_model


def validate_paths(
    base_model: Path,
    controlnet_model: Path,
    ip_adapter_model: Path,
    ip_adapter_weight: str,
    use_controlnet: bool,
):
    required = [
        base_model / "model_index.json",
        base_model / "unet",
        base_model / "vae",
        base_model / "text_encoder",
        base_model / "tokenizer",
        ip_adapter_model / "models" / ip_adapter_weight,
        ip_adapter_model / "models" / "image_encoder",
    ]
    if use_controlnet:
        required.extend(
            [
                controlnet_model / "config.json",
                controlnet_model / "diffusion_pytorch_model.safetensors",
            ]
        )
    missing = [path for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(str(path) for path in missing))


def make_canny_control_image(image: Image.Image, low_threshold: int, high_threshold: int) -> Image.Image:
    image = image.convert("RGB")
    array = np.array(image)
    edges = cv2.Canny(array, low_threshold, high_threshold)
    edges = edges[:, :, None]
    edges = np.concatenate([edges, edges, edges], axis=2)
    return Image.fromarray(edges)


def load_pipeline(args, base_model: Path, controlnet_model: Path, ip_adapter_model: Path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    use_controlnet = args.control_image is not None

    print(f"Device: {device}")
    print(f"Base model: {base_model}")
    if use_controlnet:
        print(f"ControlNet: {controlnet_model}")
    else:
        print("ControlNet: disabled because --control-image was not provided")
    print(f"IP-Adapter: {ip_adapter_model}")

    if use_controlnet:
        controlnet = ControlNetModel.from_pretrained(
            controlnet_model,
            torch_dtype=dtype,
            local_files_only=True,
        )
        pipe = StableDiffusionControlNetPipeline.from_pretrained(
            base_model,
            controlnet=controlnet,
            torch_dtype=dtype,
            safety_checker=None,
            local_files_only=True,
        )
    else:
        pipe = StableDiffusionPipeline.from_pretrained(
            base_model,
            torch_dtype=dtype,
            safety_checker=None,
            local_files_only=True,
        )

    pipe.load_ip_adapter(
        ip_adapter_model,
        subfolder="models",
        weight_name=args.ip_adapter_weight,
        local_files_only=True,
    )
    pipe.set_ip_adapter_scale(args.ip_adapter_scale)

    if device == "cuda":
        pipe.enable_model_cpu_offload()
        try:
            pipe.enable_xformers_memory_efficient_attention()
        except Exception as error:
            print(f"xformers is not available, continuing without it: {error}")
    else:
        pipe.to(device)

    return pipe, device


def generate(args):
    base_model, controlnet_model, ip_adapter_model = resolve_model_paths(args)
    use_controlnet = args.control_image is not None
    validate_paths(base_model, controlnet_model, ip_adapter_model, args.ip_adapter_weight, use_controlnet)

    if args.check_only:
        print("Local model check passed.")
        print(f"Base model: {base_model}")
        if use_controlnet:
            print(f"ControlNet: {controlnet_model}")
        else:
            print("ControlNet: disabled because --control-image was not provided")
        print(f"IP-Adapter: {ip_adapter_model}")
        return

    if args.load_only:
        load_pipeline(args, base_model, controlnet_model, ip_adapter_model)
        print("Pipeline load passed.")
        return

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ip_adapter_image = load_image(args.reference_image).resize((args.width, args.height))
    control_image = None
    if use_controlnet:
        structure_source = load_image(args.control_image).resize((args.width, args.height))
        control_image = make_canny_control_image(structure_source, args.canny_low, args.canny_high)

    pipe, device = load_pipeline(args, base_model, controlnet_model, ip_adapter_model)
    generator = torch.Generator(device=device).manual_seed(args.seed)

    common_kwargs = {
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "ip_adapter_image": ip_adapter_image,
        "num_inference_steps": args.steps,
        "guidance_scale": args.guidance_scale,
        "generator": generator,
        "width": args.width,
        "height": args.height,
    }
    if use_controlnet:
        common_kwargs["image"] = control_image
        common_kwargs["controlnet_conditioning_scale"] = args.controlnet_scale

    image = pipe(**common_kwargs).images[0]

    output_path = output_dir / args.output_name
    #image.save(output_path)
    print(f"Saved: {output_path}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-image", default="ip_adapter.png")
    parser.add_argument("--control-image", default=None)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative-prompt", default="low quality, blurry, deformed, text, watermark")

    parser.add_argument("--model-root", default=str(DEFAULT_MODEL_ROOT))
    parser.add_argument("--base-model", default=None)
    parser.add_argument("--controlnet-model", default=None)
    parser.add_argument("--ip-adapter-model", default=None)
    parser.add_argument("--ip-adapter-weight", default="ip-adapter_sd15.bin")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--load-only", action="store_true")

    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--ip-adapter-scale", type=float, default=0.9)
    parser.add_argument("--controlnet-scale", type=float, default=0.8)
    parser.add_argument("--canny-low", type=int, default=100)
    parser.add_argument("--canny-high", type=int, default=200)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--output-name", default="result.png")
    return parser.parse_args()


if __name__ == "__main__":
    generate(parse_args())
