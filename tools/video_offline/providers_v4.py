"""Optional WSL providers. No network requests during normal reconstruction."""
import argparse
import json
from pathlib import Path
import numpy as np

REPOS = {'depth':'depth-anything/Depth-Anything-V2-Small-hf',
         'labels':'nvidia/segformer-b0-finetuned-cityscapes-1024-1024'}
# Cityscapes road, sidewalk, building, wall, fence, pole, light, sign, vegetation,
# terrain, sky, person, rider, car, truck, bus, train, motorcycle, bicycle.
MAP = np.array([11,13,15,15,1,15,15,15,16,14,0,7,7,4,10,3,0,6,2],'uint8')


def fetch(root):
    from huggingface_hub import snapshot_download,model_info
    revisions = {}
    for key,name in REPOS.items():
        info = model_info(name)
        weights = 'model.safetensors' if any(f.rfilename=='model.safetensors' for f in info.siblings) else 'pytorch_model.bin'
        snapshot_download(name,revision=info.sha,local_dir=root/key,
                          allow_patterns=['config.json','preprocessor_config.json',weights])
        revisions[key] = dict(id=name,revision=info.sha,weights=weights)
    (root/'sources.json').write_text(json.dumps(revisions,indent=2))


def predict(root,frames):
    import torch
    from torch.nn.functional import interpolate
    from transformers import AutoImageProcessor,AutoModelForDepthEstimation,AutoModelForSemanticSegmentation
    metadata = json.loads((root/'sources.json').read_bytes())
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    outputs = {}
    with torch.inference_mode():
        for key,model_class in [('depth',AutoModelForDepthEstimation),('labels',AutoModelForSemanticSegmentation)]:
            if metadata[key]['id']!=REPOS[key]:
                raise ValueError('Unexpected checkpoint')
            processor = AutoImageProcessor.from_pretrained(root/key,local_files_only=True)
            model = model_class.from_pretrained(root/key,local_files_only=True,trust_remote_code=False).eval().to(device)
            rows = []
            for image in frames:
                result = model(**processor(images=image,return_tensors='pt').to(device))
                tensor = result.logits if key=='labels' else result.predicted_depth[:,None]
                resized = interpolate(tensor,size=image.shape[:2],mode='bilinear',align_corners=False)[0]
                if key=='labels':
                    rows.append(MAP[resized.argmax(0).cpu().numpy()])
                else:
                    rows.append(resized[0].clamp_min(.001).reciprocal().cpu().numpy())
            outputs[key] = np.stack(rows)
            del model
    return outputs['labels'],outputs['depth']


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('work/v4/models'))
    fetch(p.parse_args().out)
