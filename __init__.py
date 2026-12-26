"""ComfyUI discovers these nodes when this repository is in custom_nodes."""

from .lora_xray.comfy_nodes import Probe, Switch

NODE_CLASS_MAPPINGS = {"LoRAXRayProbe": Probe, "LoRAXRaySwitch": Switch}
NODE_DISPLAY_NAME_MAPPINGS = {
    "LoRAXRayProbe": "LoRA-XRay Probe (FLUX.1)",
    "LoRAXRaySwitch": "LoRA-XRay Model Switch",
}
