"""Render actual collected attention tensors with the original V3 conventions."""
from pathlib import Path
import csv
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

LABELS={'discharge':'Q','incoming_shortwave_radiation':'SWR','surface_PAR':'PAR',
        'turbidity':'Turbidity','pH':'pH','dissolved_oxygen':'DO',
        'specific_conductance':'SC','nitrate':'Nitrate','fDOM':'fDOM','__null__':'Null'}


def masked_attention(maps, observed, grid):
    """Mask missing queries and keys; preserve original (head-averaged) weights."""
    obs=np.r_[np.asarray(observed,dtype=bool), True]
    n=len(obs);valid=obs[:,None]&obs[None,:]
    out={k:np.array(maps[k],dtype=np.float64,copy=True) for k in ('input_cross','output_cross','input_self','output_self')}
    for k,v in out.items():
        expected=(n,grid[0]*grid[1]) if k.endswith('_cross') else (n,n)
        if v.shape!=expected or not np.isfinite(v).all():raise ValueError(f'Invalid attention tensor {k}')
        if k.endswith('_cross'):v[~obs]=np.nan
        else:v[~valid]=np.nan
    out['self_mean']=(out['input_self']+out['output_self'])/2
    return out,obs


def overlay(ax,image,patch,grid,banner,vmax,alpha):
    h,w=image.shape[:2]
    ax.imshow(image,extent=(0,w,h,0))
    ax.imshow(patch.reshape(grid),extent=(0,w,h,banner),interpolation='bilinear',
              cmap='magma',norm=Normalize(0,vmax,clip=True),alpha=alpha)
    ax.set(xlim=(0,w),ylim=(h,0));ax.axis('off')


def heatmap(ax,mat,names,vmax=None):
    """Display real sensor tokens only, without renormalizing after null removal."""
    a=mat[:-1,:-1];finite=a[np.isfinite(a)]
    vmax=max(float(finite.max()) if finite.size else 1.,1e-12) if vmax is None else vmax
    cmap=plt.get_cmap('viridis').copy();cmap.set_bad('#dddddd')
    im=ax.imshow(a,cmap=cmap,vmin=0,vmax=vmax)
    labels=[LABELS.get(n,n) for n in names]
    ax.set_xticks(range(len(labels)),labels,rotation=45,ha='right',fontsize=9)
    ax.set_yticks(range(len(labels)),labels,fontsize=9)
    for i,j in np.ndindex(a.shape):
        if np.isfinite(a[i,j]):
            ax.text(j,i,f'{a[i,j]:.2f}',ha='center',va='center',fontsize=8,
                    color='white' if a[i,j]<.45*vmax else 'black')
    ax.set(xlabel='Referenced sensor (key)',ylabel='Attending sensor (query)')
    return im


def matrix_csv(path, mat, names):
    with path.open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['query_feature']+names)
        for name,row in zip(names,mat):writer.writerow([name]+[float(v) if np.isfinite(v) else '' for v in row])


def render_sample(folder,path,maps,observed,names,vision,season,alpha=.55,percentile=99.):
    folder.mkdir(parents=True,exist_ok=True)
    with Image.open(path) as im:
        if list(im.size)!=vision['expected']:raise ValueError(f'Unexpected image geometry: {path}')
        image=np.asarray(im.convert('RGB')).copy()
    w,h=vision['resize'];grid=(h//16,w//16);banner=int(vision['banner'])
    if w%16 or h%16 or not 0<=banner<image.shape[0]:raise ValueError('Invalid geometry')
    maps,obs=masked_attention(maps,observed,grid)
    cross=maps['output_cross'];real=np.flatnonzero(obs[:-1])
    active=cross[real] if len(real) else cross[[-1]]
    mean=active.mean(axis=0);vmax=float(np.percentile(active,percentile))
    if vmax<=0:vmax=float(active.max())
    vmax=max(vmax,1e-12)
    Image.fromarray(image).save(folder/'original_image.png')
    fig,ax=plt.subplots(figsize=(7.5,5.5),layout='constrained')
    overlay(ax,image,mean,grid,banner,vmax,alpha)
    ax.set_title(f'{season.title()} - second cross-attention (mean of observed sensor queries)' if len(real) else f'{season.title()} - null query only')
    fig.colorbar(ScalarMappable(norm=Normalize(0,vmax),cmap='magma'),ax=ax,label=f'Attention weight (0 to P{percentile:g})')
    fig.savefig(folder/'cross_attention_output_mean_overlay.png',dpi=180);plt.close(fig)
    # Save the individual sensor-query overlays, as in the seasonal V3 analysis.
    fig,axs=plt.subplots(3,3,figsize=(12,9),layout='constrained')
    overlay(axs.flat[0],image,mean,grid,banner,vmax,alpha);axs.flat[0].set_title('Observed-query mean' if len(real) else 'Null query only')
    for j,name in enumerate(names):
        ax=axs.flat[j+1];ax.set_title(LABELS.get(name,name))
        if obs[j]:overlay(ax,image,cross[j],grid,banner,vmax,alpha)
        else:
            ax.imshow(image);ax.axis('off');ax.text(.5,.5,'MISSING / MASKED',transform=ax.transAxes,ha='center',va='center',color='white',bbox={'facecolor':'black','alpha':.7})
    fig.colorbar(ScalarMappable(norm=Normalize(0,vmax),cmap='magma'),ax=axs.ravel().tolist(),shrink=.8,label=f'Attention weight (0 to P{percentile:g})')
    fig.savefig(folder/'cross_attention_output_overlays.png',dpi=150);plt.close(fig)
    avg=maps['self_mean'];full_names=names+['__null__']
    fig,ax=plt.subplots(figsize=(7,6),layout='constrained');im=heatmap(ax,avg,names)
    ax.set_title(f'{season.title()} - mean of both self-attention layers')
    fig.colorbar(im,ax=ax,label='Original attention weight');fig.savefig(folder/'self_attention_mean.png',dpi=180);plt.close(fig)
    matrix_csv(folder/'self_attention_mean_sensors.csv',avg[:-1,:-1],names)
    matrix_csv(folder/'self_attention_mean_full.csv',avg,full_names)
    np.savez_compressed(folder/'selected_attention.npz',feature_names=np.asarray(full_names),observed=obs,
                        patch_grid=np.asarray(grid),banner_px=banner,cross_percentile=percentile,output_cross_vmax=vmax,**maps)
    return dict(image=image,mean=mean,grid=grid,banner=banner,vmax=vmax,season=season,self_mean=avg)


def render_group(folder,items,names,title,alpha):
    """Four-season original/overlay summary with a relative color scale."""
    fig,axs=plt.subplots(2,4,figsize=(13,5.6),layout='constrained')
    for i,item in enumerate(items):
        axs[0,i].imshow(item['image']);axs[0,i].axis('off')
        overlay(axs[1,i],item['image'],item['mean'],item['grid'],item['banner'],item['vmax'],alpha)
        axs[1,i].text(.5,-.04,item['season'].title(),transform=axs[1,i].transAxes,ha='center',va='top',fontsize=12)
    for r,label in enumerate(('Original','Attention')):
        axs[r,0].text(-.045,.5,label,transform=axs[r,0].transAxes,rotation=90,ha='right',va='center',fontsize=11)
    fig.suptitle(title+' - seasonal second cross-attention')
    fig.colorbar(ScalarMappable(norm=Normalize(0,1),cmap='magma'),ax=axs[1,:].tolist(),label='Relative attention weight',shrink=.9)
    fig.savefig(folder/'seasonal_cross_attention.png',dpi=200,bbox_inches='tight');plt.close(fig)
    # Common original-weight scale makes the four self-attention panels comparable.
    finite=np.concatenate([item['self_mean'][:-1,:-1][np.isfinite(item['self_mean'][:-1,:-1])] for item in items]);vmax=max(float(finite.max()) if finite.size else 1.,1e-12)
    fig,axs=plt.subplots(2,2,figsize=(12,10),layout='constrained')
    for ax,item in zip(axs.ravel(),items):
        im=heatmap(ax,item['self_mean'],names,vmax);ax.set_title(item['season'].title())
    fig.suptitle(title+' - seasonal mean self-attention')
    fig.colorbar(im,ax=axs.ravel().tolist(),label='Original attention weight',shrink=.8)
    fig.savefig(folder/'seasonal_self_attention.png',dpi=180);plt.close(fig)


def render_season_mean(folder,items,names,title):
    """Average both layers and all four samples, conditional on valid sensor pairs."""
    a=np.stack([item['self_mean'] for item in items]);count=np.isfinite(a).sum(axis=0)
    mean=np.divide(np.nansum(a,axis=0),count,out=np.full(a.shape[1:],np.nan),where=count>0)
    matrix_csv(folder/'four_season_self_attention_mean_full.csv',mean,names+['__null__'])
    matrix_csv(folder/'four_season_self_attention_counts_full.csv',count,names+['__null__'])
    fig,ax=plt.subplots(figsize=(7,6),layout='constrained');im=heatmap(ax,mean,names)
    ax.set_title(title+' - mean across four seasonal examples')
    fig.colorbar(im,ax=ax,label='Original attention weight')
    fig.savefig(folder/'four_season_self_attention_mean.png',dpi=180);plt.close(fig)
