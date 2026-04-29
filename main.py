from pathlib import Path

from comfyhelper import ComfyClient, Workflow


def main() -> None:
    workflow = Workflow.from_file("basic_api.json")

    workflow.set_positive_prompt("a red apple on a white table, photorealistic")
    workflow.set_negative_prompt("blurry, low quality, distorted")
    workflow.set_seed(42)
    workflow.set_steps(20)
    workflow.set_cfg(7.5)
    workflow.set_dimensions(768, 768)
    workflow.set_filename_prefix("comfyhelper_example")

    print(f"Workflow: {workflow}")

    # Uncomment and edit these when your workflow/model setup needs them.
    # workflow.set_checkpoint("model.safetensors")
    # workflow.set_loras([
    #     ("detail_lora.safetensors", 0.8),
    #     ("style_lora.safetensors", 0.6),
    # ])
    # workflow.set_diffusion_model("flux1-dev.safetensors")
    # workflow.set_clips(["clip_l.safetensors", "t5xxl_fp16.safetensors"])
    # workflow.set_vae("ae.safetensors")

    client = ComfyClient(host="127.0.0.1", port=8188)
    result = client.run(workflow, timeout=300.0)

    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    for image_ref in result.images:
        image_bytes = client.download_image(image_ref)
        output_path = output_dir / image_ref.filename
        output_path.write_bytes(image_bytes)
        print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
