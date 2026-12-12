"""SnapRef Moss's panel for Forge Neo: a character reference for MOSS-Image checkpoints."""
from collections import namedtuple
from contextlib import contextmanager
from pathlib import Path
import hashlib
import logging
import math
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))

import gradio as gr
import numpy as np
import torch
from modules import scripts, shared, processing
from modules.ui_components import InputAccordion
from snapref_forge.core import decode_image
from snapref_forge.integration import cleanup_after, refuse
from snapref_forge.moss import adapter as AD, compat, imaging as IM, matting, runtime as RT

log = logging.getLogger('snapref_moss')
CLEANUP = '_snapref_moss_cleanup'
# Forge's post_sample/postprocess callbacks are skipped when a sampler raises.
if not getattr(processing.process_images_inner,'_snapref_moss_guard',False):
    processing.process_images_inner = cleanup_after(processing.process_images_inner,CLEANUP,'_snapref_moss_guard')

MAX_REFERENCES = 4   # as the ComfyUI SnapRef Moss node
BACKGROUNDS = ('auto','remove','keep')
RELEASES = {
    'snapref_moss_v1_pre1.safetensors':'0ppxnhximxr/SnapRef-Moss-PRE1',
    'snapref_moss_v1_pre1_fp8.safetensors':'0ppxnhximxr/SnapRef-Moss-PRE1',
}
# size in bytes and SHA-256 of released files; a download that does not match is removed
CHECKSUMS = {
    'snapref_moss_v1_pre1.safetensors':(363411912,'6cb398e06bdf58772c2632e1677078ae18ec94d4caaca69c6bc7895b65e7a1ad'),
    'snapref_moss_v1_pre1_fp8.safetensors':(188261888,'b16bf3e9b7770bcb98caa2cfc5b565465b92d30857f518d9071ed923803baf80'),
}
DEFAULT_ORDER = tuple(RELEASES)
HINT = ('**Prompt:** write the scene. The character comes from the pictures: one to four pictures of the same '
        'character. For MOSS-Image checkpoints (for Anima use the SnapRef panel).')

Picture = namedtuple('Picture','rgb alpha weight label')   # PIL RGB, alpha uint8 [H, W] or None, float, str


def model_folders():
    folder = ROOT/'models'
    folder.mkdir(exist_ok=True)
    models = Path(getattr(shared,'models_path',None) or ROOT.parent.parent/'models')
    return [folder,models/'snapref_moss',Path(shared.cmd_opts.lora_dir),
            *(Path(p) for p in getattr(shared.cmd_opts,'lora_dirs',[]) or [])]


def model_files():
    found = {}
    for folder in model_folders():
        if folder.is_dir():
            for p in sorted(folder.rglob('*.safetensors')):
                if 'snapref_moss' in p.name.lower(): found.setdefault(p.name,p)
    return found


def default_adapter(found):
    """An installed release (BF16 first), else any installed file, else the release the Download button fetches."""
    return next((name for name in DEFAULT_ORDER if name in found),next(iter(found),DEFAULT_ORDER[0]))


def verify(path,name):
    """Size and SHA-256 of a released file; a mismatching file is removed so it is never loaded."""
    if name not in CHECKSUMS: return
    size,digest = CHECKSUMS[name]
    path = Path(path)
    h = hashlib.sha256()
    if path.stat().st_size == size:
        with open(path,'rb') as handle:
            for chunk in iter(lambda:handle.read(1<<24),b''): h.update(chunk)
    if path.stat().st_size != size or h.hexdigest() != digest:
        path.unlink()
        raise gr.Error(f'SnapRef Moss: the download of {name} is incomplete or damaged (size or SHA-256 mismatch) '
                       'and was removed. Download it again.')


def download(name):
    if name not in RELEASES: raise gr.Error('Choose a released SnapRef Moss filename to download.')
    from huggingface_hub import hf_hub_download
    try:
        path = hf_hub_download(RELEASES[name],name,local_dir=str(ROOT/'models'))
    except Exception as exc:
        raise gr.Error(f'SnapRef Moss: could not download {name} from https://huggingface.co/{RELEASES[name]} '
                       f'({type(exc).__name__}). Download the file yourself, put it in this extension\'s models/ or '
                       "Forge's models/snapref_moss/, and refresh.") from exc
    verify(path,name)
    return gr.update(choices=list(dict.fromkeys([*model_files(),*RELEASES])),value=name)


def picture(image,weight,label):
    """A panel slot (a picture, or base64 text in an API call) -> Picture. Transparency is kept as the foreground;
    the picture itself goes on white."""
    image = decode_image(image)
    from PIL import ImageOps
    rgb,alpha = IM.to_rgb(ImageOps.exif_transpose(image) or image)
    if alpha is not None: rgb = IM.whiten_transparent(rgb,alpha)
    return Picture(rgb,alpha,float(weight),label)


@contextmanager
def posterior_mean(vae):
    """While this is open, the VAE's encode gives the MEAN of its posterior. Forge's KL autoencoders (the Flux2 VAE of
    MOSS-Image among them) return a sample, mean + std * noise, from encode(); a reference is encoded as the mean, as
    in training and in the ComfyUI node. With the sample the reference's keys and values carry that noise (measured on
    a 592x880 picture: latent std 0.96 instead of 0.90, 38 % relative difference)."""
    module = sys.modules.get(type(vae.first_stage_model).__module__)
    distribution = getattr(module,'DiagonalGaussianDistribution',None)
    if distribution is None or not hasattr(distribution,'sample'):
        yield   # a VAE whose encode is the mean already (e.g. the Wan-type VAEs)
        return
    sample = distribution.sample
    distribution.sample = lambda self: self.mean
    try:
        yield
    finally:
        distribution.sample = sample


@torch.inference_mode()
def encode_reference(vae,dm,ref):
    """A PIL RGB picture (sides multiples of 16) -> its latent in the model's space [1, C, h, w] on the CPU: Forge's
    VAE encode and process_in (as backend/diffusion_engine/moss_image.py encode_vision), with the posterior's mean."""
    pixels = torch.from_numpy(IM.pixels(ref))[None]
    with posterior_mean(vae):
        latent = vae.first_stage_model.process_in(vae.encode(pixels[:,:,:,:3]))
    channels = getattr(dm,'latent_channels',None)
    if latent.ndim == 4 and channels is not None and latent.shape[1] < channels:
        latent = torch.nn.functional.pad(latent,(0,0,0,0,0,channels-latent.shape[1]))
    grid = IM.grid(*ref.size)
    if latent.ndim != 4 or tuple(latent.shape[-2:]) != tuple(grid) or (channels is not None and latent.shape[1] != channels):
        raise RuntimeError(f'SnapRef Moss: the VAE gave a latent of shape {tuple(latent.shape)} for a '
                           f'{ref.size[0]}x{ref.size[1]} picture; MOSS-Image needs {channels or "?"} channels on a '
                           f'{grid[1]}x{grid[0]} grid. Select the VAE that belongs to MOSS-Image.')
    return latent.detach().float().cpu()


_warned = set()


def prepare(vae,dm,pic,background):
    """One picture -> runtime.Reference: at most 0.5 MP, the foreground tokens only unless background is keep
    (transparency when there is one, else isnetis; as the ComfyUI node's _prepare)."""
    ref,geom = IM.fit_ref(pic.rgb)
    grid = IM.grid(*ref.size)
    keep,src = None,'every key'
    if background != 'keep':
        fg = None
        if pic.alpha is not None:
            fg,src = IM.fit_mask(pic.alpha,(geom[0],geom[1]),tuple(geom[2:])),'alpha'
        else:
            try:
                fg,src = matting.isnetis_mask(ref),'isnetis'
            except matting.Unavailable as exc:
                if background == 'remove':
                    raise RuntimeError(f"SnapRef Moss: background 'remove' needs a foreground mask. {exc}") from exc
                text = f'background not removed, every key of the picture is read: {exc}'
                if text not in _warned:
                    _warned.add(text)
                    log.warning('[SnapRef Moss] %s',text)
                src = 'every key, no background removal'
        if fg is not None:
            keep = np.flatnonzero(IM.token_mask_from_pixels(fg,IM.MASK_THRESHOLD))
            if not len(keep): keep,src = None,src+' found nothing, every key'   # training: no foreground token -> every key
    latent = encode_reference(vae,dm,ref)
    total = grid[0]*grid[1]
    note = f'{pic.label} {ref.size[0]}x{ref.size[1]}, keys {total if keep is None else len(keep)}/{total} ({src}), weight {pic.weight:g}'
    return RT.Reference(latent,None if keep is None else torch.from_numpy(keep),pic.weight,note)


class SnapRefMossScript(scripts.Script):
    def __init__(self):
        self.reader = None
        self.original_unet = self.patched_unet = self.dm = None

    def title(self): return 'SnapRef Moss'
    def show(self,is_img2img): return scripts.AlwaysVisible

    def ui(self,is_img2img):
        found = model_files()
        matting.search_dirs = [str(p) for p in model_folders()[:2]]+[str(Path(model_folders()[1]).parent/'onnx')]
        with InputAccordion(False,label='SnapRef Moss') as enabled:
            with gr.Group(elem_classes=['snapref-content','snapref-moss']):
                with gr.Row(equal_height=False,elem_classes=['snapref-toolbar']):
                    adapter = gr.Dropdown(list(dict.fromkeys([*found,*RELEASES])),value=default_adapter(found),label='SnapRef Moss adapter')
                    refresh = gr.Button('Refresh',scale=0,min_width=76,size='sm')
                    fetch = gr.Button('Download',scale=0,min_width=88,size='sm')
                refresh.click(lambda:gr.update(choices=list(dict.fromkeys([*model_files(),*RELEASES]))),outputs=[adapter],queue=False)
                fetch.click(download,inputs=[adapter],outputs=[adapter])
                with gr.Row(equal_height=False,elem_classes=['snapref-options']):
                    strength = gr.Slider(0,2,value=1.,step=.05,label='Strength',
                                         info='How strongly the pictures are read: 1 = as trained, 0 = off.')
                    fidelity = gr.Slider(0,1,value=1.,step=.05,label='Fidelity',
                                         info='1 keeps every detail; lower gives the prompt more room (e.g. the outfit).')
                    background = gr.Radio(list(BACKGROUNDS),value='auto',label='Background',
                                          info='auto / remove: read the character only. keep: the whole picture.')
                gr.Markdown(HINT,elem_classes=['snapref-hint'])
                images,weights = [],[]
                with gr.Row(elem_classes=['snapref-references']):
                    for i in range(MAX_REFERENCES):
                        with gr.Column(min_width=190,elem_classes=['snapref-reference']):
                            gr.Markdown(f'Reference {i+1}',elem_classes=['snapref-ref-title'])
                            images.append(gr.Image(type='pil',image_mode='RGBA',label=f'Reference {i+1}',
                                                   sources=['upload','clipboard'],height=200,show_label=False))
                            weights.append(gr.Slider(0,2,value=1.,step=.05,label=f'Weight {i+1}'))
        named = [(adapter,'Adapter'),(strength,'Strength'),(fidelity,'Fidelity'),(background,'Background')]
        named += [(w,f'Weight {i+1}') for i,w in enumerate(weights)]
        self.infotext_fields = [(component,'SnapRef Moss '+name) for component,name in named]
        self.infotext_fields.append((enabled,lambda d:'SnapRef Moss Adapter' in d))
        return [enabled,adapter,strength,fidelity,background,*(v for pair in zip(images,weights) for v in pair)]

    def detach(self,p=None):
        """Give Forge its own patcher back. The references' K/V stay: the next sampling pass of the same generation
        (Hires fix) reads the same pictures and finds them by content."""
        self.reader = None
        if p is not None and p.sd_model.forge_objects.unet is self.patched_unet:
            p.sd_model.forge_objects.unet = self.original_unet
        self.original_unet = self.patched_unet = None

    def release(self,p=None):
        """The generation ended (or failed, or the panel is off): detach, free the K/V and the adapter's copy on the
        GPU, and take the block patch off the model."""
        self.detach(p)
        dm,self.dm = self.dm,None
        if dm is not None:
            RT.release(dm)

    def process_before_every_sampling(self,p,enabled,adapter,strength=1.,fidelity=1.,background='auto',
                                      ref1=None,w1=1.,ref2=None,w2=1.,ref3=None,w3=1.,ref4=None,w4=1.,*args,**kwargs):
        self.detach(p)
        if not enabled: return self.release(p)
        setattr(p,CLEANUP,self.release)
        try:
            unet = p.sd_model.forge_objects.unet
            dm = unet.get_model_object('diffusion_model')
            compat.check_model(dm,RT.model_token(dm))
            for value,low,high,name in [(strength,0,2,'Strength'),(fidelity,0,1,'Fidelity'),
                                        *((w,0,2,f'Weight {i+1}') for i,w in enumerate((w1,w2,w3,w4)))]:
                if not math.isfinite(float(value)) or not low <= float(value) <= high:
                    raise ValueError(f'{name} must be between {low} and {high}')
            if background not in BACKGROUNDS: raise ValueError(f"Background must be one of {', '.join(BACKGROUNDS)}")
            if getattr(shared.opts,'moss_do_reference','Disable') not in ('Disable',None,False):
                raise ValueError('Set Settings → Stable Diffusion → [Moss-Image] Reference Method to Disable while using SnapRef Moss.')
            pictures = [picture(image,weight,f'reference {i+1}')
                        for i,(image,weight) in enumerate(((ref1,w1),(ref2,w2),(ref3,w3),(ref4,w4)))
                        if image is not None and float(weight) > 0]
            if not pictures or float(strength) == 0: return
            path = model_files().get(adapter)
            if path is None: raise ValueError('Download the selected SnapRef Moss adapter, then refresh.')
            try:
                ad = AD.load(str(path))
            except AD.AdapterError as exc:
                raise ValueError(str(exc)) from exc
            compat.check_adapter_fits(ad,dm)
            vae = p.sd_model.forge_objects.vae
            refs = [prepare(vae,dm,pic,background) for pic in pictures]
            self.reader = RT.Reader(ad,refs,strength=float(strength),uncond_scale=1.-min(1.,max(0.,float(fidelity))),
                                    base_model=unet.model)
            patched = self.reader.patch(unet)
            self.original_unet,self.patched_unet,self.dm = unet,patched,dm
            p.sd_model.forge_objects.unet = patched
            log.info('[SnapRef Moss] %s (%s): %d picture(s) [%s], strength %g, fidelity %g',ad.name,'/'.join(sorted(ad.stored)),
                     len(refs),'; '.join(r.note for r in refs),float(strength),float(fidelity))
            settings = {'Adapter':path.name,'Strength':float(strength),'Fidelity':float(fidelity),'Background':background}
            settings.update({f'Weight {i+1}':float(w) for i,w in enumerate((w1,w2,w3,w4))})
            settings['References'] = len(refs)
            settings['Reference keys'] = ','.join(str(n) for n in
                                                  (r.latent.shape[-2]*r.latent.shape[-1] if r.keep is None else int(r.keep.numel()) for r in refs))
            p.extra_generation_params.update({'SnapRef Moss '+k:v for k,v in settings.items()})
        except Exception as exc:
            self.release(p)
            shared.state.interrupt()
            message = str(exc)
            message = message if message.startswith('SnapRef Moss') else f'SnapRef Moss: {message}'
            refuse(p,message)   # shown by the UI and the API (Forge only logs an error raised in this callback)
            raise gr.Error(message) from exc

    def postprocess(self,p,processed,*args): self.release(p)
