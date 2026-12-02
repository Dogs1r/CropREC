from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import yaml
import torch
from PIL import Image
from src.data.roborefit import prepare
from src.vlm.qwen_vlm import Qwen

if __name__ == "__main__":
    cfg = yaml.safe_load(
        Path(
            sys.argv[1] if len(sys.argv) > 1 else "configs/phase1_default.yaml"
        ).read_text()
    )
    rows = prepare(cfg)
    print(f"{rows[0].split}: {len(rows)} records", flush=True)
    model = Qwen(cfg)
    r = rows[0]
    result = model.call(
        [Image.open(r.image_path).convert("RGB")],
        [128],
        r.expression + ' Return JSON {"bbox_2d":[x1,y1,x2,y2]} in 0-1000 coordinates.',
        [False],
    )
    result.update(
        device=torch.cuda.get_device_name(),
        peak_bytes=torch.cuda.max_memory_allocated(),
        patch_size=model.patch,
        merge_size=model.merge,
        sample_id=r.sample_id,
        split=r.split,
        count=len(rows),
    )
    (Path(cfg["project"]["output_dir"]) / "step0.json").write_text(
        json.dumps(result, indent=2)
    )
    print(result)
