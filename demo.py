"""Inference-only seasonal prediction and attention visualization."""
import argparse
import csv
import hashlib
import warnings
import json
from pathlib import Path
import numpy as np
import torch
from model import Sidecar, read_patch_tokens
from visualize import render_sample, render_group, render_season_mean

ROOT = Path(__file__).resolve().parent

def prepare_inputs(rows, spec):
    x = np.array([[float(r[s['feature']]) if r[s['feature']].strip() else np.nan
                   for s in spec['feature_stats']] for r in rows], dtype=np.float64)
    observed = np.isfinite(x)
    if np.isinf(x).any() or (x[observed] < 0).any():
        raise ValueError('Invalid sensor input')
    for j, s in enumerate(spec['feature_stats']):
        if s['transform'] == 'log1p':
            x[:, j] = np.log1p(x[:, j])
        elif s['transform'] != 'raw':
            raise ValueError('Unexpected feature transformation')
        x[:, j] = (x[:, j] - s['mean']) / s['sd']
    return torch.from_numpy(np.where(observed, x, 0).astype(np.float32)), torch.from_numpy(observed)

def preprocess(path, spec):
    from PIL import Image
    with Image.open(path) as im:
        if list(im.size) != spec['expected']:
            raise ValueError(f'Wrong image size: {path}')
        im = im.convert('RGB').crop((0, spec['banner'], im.width, im.height))
        im = im.resize(tuple(spec['resize']), Image.Resampling.BICUBIC)
        x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float()/255
    return (x - torch.tensor(spec['mean'])[:,None,None])/torch.tensor(spec['std'])[:,None,None]

def image_tokens(rows, spec, device, backbone_path=None):
    from transformers import AutoModel
    dtype = torch.bfloat16 if spec['dtype'] == 'bfloat16' and device == 'cuda' else torch.float32
    kwargs = {'revision':spec['revision']} if backbone_path is None else {'local_files_only':True}
    backbone = AutoModel.from_pretrained(backbone_path or spec['model'], torch_dtype=dtype, **kwargs).to(device).eval().requires_grad_(False)
    if backbone.config.hidden_size != 768 or backbone.config.patch_size != 16:
        raise ValueError('Expected DINOv3 ViT-B/16')
    tokens = []
    with torch.inference_mode():
        for r in rows:
            im = preprocess(ROOT/r['image'],spec)[None].to(device=device,dtype=dtype)
            early,late = read_patch_tokens(backbone,im)
            t = torch.stack((early[0],late[0]))
            # Match the original cache storage precision even on CPU.
            if spec['dtype'] == 'bfloat16': t=t.to(torch.bfloat16)
            tokens.append(t.float().cpu())
    return torch.stack(tokens)

def cached_tokens(rows):
    with np.load(ROOT/'examples/tokens.npz',allow_pickle=False) as f:
        if f['ids'].tolist() != [r['image_id'] for r in rows]:
            raise ValueError('Token and example ordering mismatch')
        z = torch.from_numpy(f['tokens'].copy())
    return (z.view(torch.bfloat16) if z.dtype==torch.int16 else z).float()

def verify_bundle():
    """Detect accidentally modified inputs, model weights, and image files."""
    checks = json.loads((ROOT/'checksums.json').read_text())
    for rel, expected in checks.items():
        path = (ROOT/rel).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise ValueError(f'Missing or unsafe bundle file: {rel}')
        with path.open('rb') as f:
            actual = hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()
        if actual != expected:
            raise ValueError(f'Bundle checksum mismatch: {rel}')


def write_csv(path, rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['cached','image'], default='cached')
    p.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    p.add_argument('--backbone-path', help='Optional local copy of the exact pinned DINOv3 revision')
    p.add_argument('--output',type=Path,default=ROOT/'outputs')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--alpha',type=float,default=.55)
    p.add_argument('--cross-percentile',type=float,default=99.)
    a=p.parse_args()
    if a.device=='cuda' and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        p.error('CUDA mode requires a BF16-capable GPU')
    if a.threads<1 or not 0<a.alpha<=1 or not 50<=a.cross_percentile<=100:p.error('Invalid threads, alpha or percentile')
    torch.set_num_threads(a.threads)
    verify_bundle()
    with (ROOT/'examples/samples.csv').open(newline='') as f: rows=list(csv.DictReader(f))
    expected_groups={('HOPB','dissolved_oxygen'),('FLNT','pH')}
    if len(rows)!=8 or len({r['image_id'] for r in rows})!=8 or {(r['site'],r['target']) for r in rows}!=expected_groups:
        raise ValueError('Expected eight seasonal examples from the two designated groups')
    vision=json.loads((ROOT/'weights/backbone_spec.json').read_text())
    tokens=cached_tokens(rows) if a.mode=='cached' else image_tokens(rows,vision,a.device,a.backbone_path)
    w,h=vision['resize']
    if tuple(tokens.shape)!=(len(rows),2,(w//16)*(h//16),768) or not torch.isfinite(tokens).all():raise ValueError('Unexpected token dimensions or values')
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    results=[];summaries=[]
    for site,target in [('HOPB','dissolved_oxygen'),('FLNT','pH')]:
        ii=[i for i,r in enumerate(rows) if (r['site'],r['target'])==(site,target)]
        group=[rows[i] for i in ii]
        if [r['season'] for r in group]!=['spring','summer','fall','winter']:raise ValueError('Missing or unordered seasonal examples')
        weight_dir=ROOT/'weights'/target
        ck=torch.load(weight_dir/'best_model.pt',map_location='cpu',weights_only=True)
        spec=ck['spec']
        if spec!=json.loads((weight_dir/'run_spec.json').read_text()) or (spec['target'],spec['transform'],spec['model'])!=(target,'raw','sidecar'):
            raise ValueError('Unexpected checkpoint metadata')
        names=[s['feature'] for s in spec['feature_stats']]
        if len(names)!=8 or len(set(names))!=8 or target in names:raise ValueError('Invalid features / target leakage')
        model=Sidecar(spec['dim'],spec['heads']).to(a.device).eval()
        model.load_state_dict(ck['model'],strict=True)
        x,obs=prepare_inputs(group,spec)
        unit='mg/L' if target=='dissolved_oxygen' else 'pH units'
        title=f'{site} - '+('Dissolved oxygen' if target=='dissolved_oxygen' else 'pH')
        folder=out/site/target;folder.mkdir(parents=True,exist_ok=True)
        rendered=[];group_results=[]
        # Use one sample per forward pass, as in the original seasonal analysis.
        with torch.inference_mode(), torch.autocast(device_type=a.device,dtype=torch.bfloat16,enabled=a.device=='cuda'):
            for j,(i,r) in enumerate(zip(ii,group)):
                t=tokens[i:i+1].to(a.device)
                z,maps=model(t[:,0],t[:,1],x[j:j+1].to(a.device),obs[j:j+1].to(a.device),collect=True)
                z=float(z.float().cpu().item());pred=z*spec['target_sd']+spec['target_mu']
                if spec['transform']=='log1p':pred=float(np.expm1(pred))
                gt=float(r['ground_truth']);old=float(r['archived_prediction'])
                if not np.isfinite([pred,gt,old]).all():raise ValueError('Nonfinite prediction')
                delta_z=(pred-old)/spec['target_sd'] if spec['transform']=='raw' else (np.log1p(pred)-np.log1p(old))/spec['target_sd']
                if abs(delta_z)>.05:warnings.warn(f"Large replay difference for {r['image_id']}: {delta_z:.4g} standardized units")
                record=dict(site=site,target=target,season=r['season'],date=r['date'],image_id=r['image_id'],ground_truth=gt,prediction=pred,archived_prediction=old,absolute_error=abs(pred-gt),replay_difference=pred-old,unit=unit,observed_sensors=int(obs[j].sum()),selection_target=r['selection_target'])
                print(f"{site:4s} | {target:16s} | {r['season']:6s} | GT={gt:.6f} | predicted={pred:.6f} | archived={old:.6f}")
                results.append(record);group_results.append(record)
                arrays={k:v[0].detach().float().cpu().numpy() for k,v in maps.items()}
                rendered.append(render_sample(folder/r['season'],ROOT/r['image'],arrays,obs[j].numpy(),names,vision,r['season'],a.alpha,a.cross_percentile))
        render_group(folder,rendered,names,title,a.alpha)
        render_season_mean(folder,rendered,names,title)
        errors=np.array([r['prediction']-r['ground_truth'] for r in group_results])
        summary=dict(site=site,target=target,n=len(errors),rmse=float(np.sqrt(np.mean(errors**2))),mae=float(np.mean(abs(errors))),unit=unit)
        summaries.append(summary)
        write_csv(folder/'predictions.csv',group_results)
        print(f"Subset RMSE: {summary['rmse']:.6f}; MAE: {summary['mae']:.6f} {unit}")
    write_csv(out/'predictions.csv',results);write_csv(out/'summary.csv',summaries)
    print('Saved results and attention visualizations to',out)

if __name__=='__main__': main()
