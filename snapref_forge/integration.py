"""Forge-native model patches; no ComfyUI runtime dependency."""
from __future__ import annotations

import math
from functools import wraps
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .core import attention, block_map, first_block, _rope, _correct

KEY = 'snapref_forge'
OFF = 'snapref_forge_off'


ERROR = '_snapref_error'   # on p: the message of a panel that refused the generation


def refuse(p, message):
    """A panel refuses this generation: remember why. Forge reports an error raised inside a script callback to the
    console only and goes on, so the panel also interrupts the job, and cleanup_after raises the message from
    process_images_inner, where the UI and the API show it."""
    setattr(p,ERROR,message)


def cleanup_after(original, attr='_snapref_cleanup', flag='_snapref_guard'):
    """process_images_inner with a cleanup that also runs when a sampler raises: the panel leaves its release
    function on p under attr. A generation a panel refused (refuse) ends with the panel's message instead of whatever
    the interrupted job runs into. flag marks the wrapper, so a script that is loaded again does not wrap twice (the
    SnapRef Moss panel wraps once more under its own names)."""
    @wraps(original)
    def guarded(p,*args,**kwargs):
        try:
            result = original(p,*args,**kwargs)
        except Exception as exc:
            message = p.__dict__.pop(ERROR,None) if hasattr(p,'__dict__') else None
            if message is None: raise
            raise RuntimeError(message) from exc
        finally:
            cleanup = getattr(p,attr,None)
            if cleanup is not None:
                delattr(p,attr)
                cleanup(p)
        message = p.__dict__.pop(ERROR,None) if hasattr(p,'__dict__') else None
        if message is not None: raise RuntimeError(message)
        return result
    setattr(guarded,flag,True)
    return guarded


@torch.inference_mode()
def encode_image(image, vae, megapixels):
    scale = min(1., (megapixels * 1024**2 / (image.width*image.height))**.5)
    size = tuple(max(16, int(side*scale)//16*16) for side in image.size)
    image = image.resize(size, Image.Resampling.LANCZOS)
    pixels = torch.from_numpy(np.asarray(image,dtype=np.float32)/255.).unsqueeze(0)
    ref = vae.first_stage_model.process_in(vae.encode(pixels)).detach().cpu()
    return ref.unsqueeze(2) if ref.ndim == 4 else ref


class Session:
    """One sampling pass. Mode-gated branches (v2s and later, as the ComfyUI node and train/style_branch.py): a
    mode's reference-stream branches run while a reference of that mode is encoded, the target-stream branches only
    in target forwards that read the reference (only in the batch rows that read it). cs / char activate no branch,
    and with no branch active every patch computes exactly what it did before.

    mode: one mode for every reference, or a list with a mode per reference (Mix; with Two characters the character
    pictures are duo / char_duo). mix: a style picture is read from first_block on (core.STYLE_FROM), not before."""

    def __init__(self, adapter, refs, context, mode, weights, fidelity=1., in_uncond=False, mix=False):
        modes = [mode]*len(refs) if isinstance(mode,str) else list(mode)
        if len(modes) != len(refs) or len(weights) != len(refs): raise ValueError('One mode and one strength per reference')
        for m in dict.fromkeys(modes):
            adapter.check_mode(m)   # style / two characters: a clear error for adapters without the branch
            if adapter.row_mode(m) not in adapter.modes: raise ValueError(f'Adapter does not support mode {m}')
        if not math.isfinite(fidelity) or not 0 <= fidelity <= 1: raise ValueError('Fidelity must be between 0 and 1')
        self.adapter, self.refs, self.context = adapter, list(refs), context.detach().cpu()
        self.modes, self.mode, self.mix = modes, (modes[0] if modes else None), bool(mix)
        self.biases = [math.log(w) for w in weights]
        self.firsts = [0]*len(refs)   # the first block that reads each reference; set in patch (Mix)
        self.fidelity, self.in_uncond = fidelity, in_uncond
        # every branch of the modes in use, in metadata order; () for cs / char: no branch ever runs
        used = {name for m in modes for name in adapter.branches_for(m)}
        self.mode_branches = tuple(name for name in adapter.branches if name in used)
        self.cache = {}
        self.stream = self.record = self.kv = self.rows = self.row_biases = None
        # branches: the active branch names; reads_ref: this target forward reads the reference; ref_rows: only
        # these batch rows read it (target branches are masked to them), None = every row
        self.branches, self.reads_ref, self.ref_rows = (), False, None

    def clear(self):
        self.cache.clear()
        self.stream = self.record = self.kv = self.rows = self.row_biases = None
        self.branches, self.reads_ref, self.ref_rows = (), False, None

    def _on(self, weights, x):
        """(down, up) of a LoRA on x's device and dtype, copied once per sampling pass."""
        key = (id(weights[0]),x.device,x.dtype)
        if key not in self.cache: self.cache[key] = weights[0].to(x), weights[1].to(x)
        return self.cache[key]

    def linear(self, original, streams, branches=None):
        """streams: {stream: (down, up, scale)}; branches: {branch: (down, up, scale, stream)} of this mode."""
        branches = branches or {}
        def forward(x, *args, **kwargs):
            out = original(x, *args, **kwargs)
            if self.stream in streams:
                weights = streams[self.stream]
                down, up = self._on(weights, x)
                out = out + F.linear(F.linear(x,down),up)*weights[2]
            if not branches or not self.branches: return out
            # style_branch._forward: each active branch of this stream right after the stream LoRA; a target
            # branch only in forwards that read the reference, and only in the rows that read it
            for name in self.branches:
                b = branches.get(name)
                if b is None or b[3] != self.stream or (self.stream != 'ref' and not self.reads_ref): continue
                down, up = self._on(b, x)
                delta = F.linear(F.linear(x,down),up)*b[2]
                if self.ref_rows is not None and self.stream != 'ref':
                    mask = torch.zeros(delta.shape[0],device=delta.device,dtype=delta.dtype)
                    mask[list(self.ref_rows)] = 1
                    delta = delta*mask.view(-1,*([1]*(delta.ndim-1)))
                out = out + delta
            return out
        return forward

    def self_attention(self, attn, original, index):
        def forward(x, context=None, rope_emb=None, transformer_options=None):
            options = transformer_options or {}
            if self.record is None and self.kv is None:
                return original(x,context,rope_emb=rope_emb,transformer_options=options)
            q,k,v = attn.compute_qkv(x,context,rope_emb=rope_emb)
            if self.record is not None:
                self.record[index] = k,v
                return attn.compute_attention(q,k,v,transformer_options=options)
            # references are ordered by their first block, so the ones this block reads are a prefix (Mix: a style
            # picture's keys are left out of the call before its first block; every other case reads all of them)
            count = sum(first <= index for first in self.firsts)
            if not count:
                return attn.compute_attention(q,k,v,transformer_options=options)
            kv,sizes,biases = self.kv[index],self.sizes,self.biases
            if count < len(sizes):
                end = sum(sizes[:count])
                kv,sizes,biases = (kv[0][:,:end],kv[1][:,:end]),sizes[:count],biases[:count]
            out = attention(q,k,v,kv,sizes,biases,self.rows,self.row_biases)
            return attn.output_dropout(attn.output_proj(out))
        return forward

    @torch.inference_mode()
    def capture(self, dm, ref, x, mode=None):
        mode = self.mode if mode is None else mode
        from backend.utils import pad_to_patch_size
        ref = pad_to_patch_size(ref.to(x),(dm.patch_temporal,dm.patch_spatial,dm.patch_spatial))
        hidden,_,_ = dm.prepare_embedded_sequence(ref,padding_mask=None)
        _,_,h,w,_ = hidden.shape
        h0,w0 = (round((target//dm.patch_spatial-source)/2) for target,source in zip(x.shape[-2:],(h,w)))
        hh,ww = torch.meshgrid(torch.arange(h,device=x.device)+h0,torch.arange(w,device=x.device)+w0,indexing='ij')
        rope = _rope(dm.pos_embedder,torch.full_like(hh,self.adapter.ref_t).flatten(),hh.flatten(),ww.flatten())
        emb,adaln = dm.t_embedder[1](dm.t_embedder[0](torch.zeros(1,1,device=x.device)).to(hidden.dtype))
        emb = dm.t_embedding_norm(emb)
        if self.adapter.mode_embed is not None:
            row = self.adapter.modes.index(self.adapter.row_mode(mode))   # char_duo: the char row
            emb = emb + self.adapter.mode_embed[row].to(emb)[None,None,:]
        self.record = [None]*len(dm.blocks)
        self.stream = 'ref'
        self.branches, self.reads_ref, self.ref_rows = self.adapter.branches_for(mode), False, None   # () for cs / char
        hidden = hidden.float() if hidden.dtype == torch.float16 else hidden
        for block in dm.blocks:
            hidden = block(hidden,emb,self.context.to(x),rope_emb_L_1_1_D=rope.unsqueeze(1).unsqueeze(0),
                           adaln_lora_B_T_3D=adaln,extra_per_block_pos_emb=None,transformer_options={})
        kv = self.record
        self.record = None
        self.branches = ()
        return kv

    def patch(self, unet):
        dm = unet.get_model_object('diffusion_model')
        mapping = block_map(self.adapter.indices,len(dm.blocks))
        if self.mix:
            # stable: in every other case all firsts are 0 and nothing moves
            firsts = [first_block(mode,len(dm.blocks)) for mode in self.modes]
            order = sorted(range(len(firsts)),key=firsts.__getitem__)
            self.refs,self.modes,self.biases,self.firsts = ([seq[i] for i in order] for seq in (self.refs,self.modes,self.biases,firsts))
        m = unet.clone()
        # Resolve before mutating the patcher so unsupported checkpoints fail atomically.
        # Branch LoRAs of this session's mode only: cs / char patch exactly the stream-LoRA modules, as before.
        branched = {}   # module -> {branch: (down, up, scale, stream)}, metadata order
        for branch in self.mode_branches:
            spec = self.adapter.branches[branch]
            for name,weights in spec['modules'].items():
                branched.setdefault(name,{})[branch] = (*weights,spec['stream'])
        targets = []
        for name in [*self.adapter.lora,*sorted(set(branched)-set(self.adapter.lora))]:
            streams,branches = self.adapter.lora.get(name,{}),branched.get(name)
            if name.startswith('blocks.'):
                _,index,suffix = name.split('.',2)
                name = f'blocks.{mapping[int(index)]}.{suffix}'
            attr = f'diffusion_model.{name}.forward'
            targets.append((attr,self.linear(m.get_model_object(attr),streams,branches)))
        for attr,fn in targets: m.add_object_patch(attr,fn)
        for index,block in enumerate(dm.blocks):
            attr = f'diffusion_model.blocks.{index}.self_attn.forward'
            m.add_object_patch(attr,self.self_attention(block.self_attn,m.get_model_object(attr),index))
        original = m.get_model_object('diffusion_model.forward')
        token = object()

        def forward(x,timesteps,context,padding_mask=None,**kwargs):
            options = kwargs.get('transformer_options') or {}
            if options.get(KEY) is not token:
                return original(x,timesteps,context,padding_mask=padding_mask,**kwargs)
            try:
                flags = options.get('cond_or_uncond') or [0]
                count = x.shape[0]//len(flags)
                positive = [r for i,f in enumerate(flags) if f == 0 for r in range(i*count,(i+1)*count)]
                negative = [r for r in range(x.shape[0]) if r not in positive]
                self.rows = list(range(x.shape[0])) if self.in_uncond or self.fidelity < 1 else positive
                if options.get(OFF): self.rows = []
                if self.rows:
                    key = ('kv',tuple(x.shape[-2:]),x.device,x.dtype)
                    if key not in self.cache:
                        for old in list(self.cache):
                            if old[0] == 'kv': del self.cache[old]
                        records = [self.capture(dm,ref,x,mode) for ref,mode in zip(self.refs,self.modes)]
                        sizes = [r[0][0].shape[1] for r in records]
                        if len(records) == 1:
                            combined = records.pop()
                        else:
                            combined = []
                            for _ in dm.blocks:
                                parts = [r.pop(0) for r in records]
                                combined.append((torch.cat([p[0] for p in parts],1),torch.cat([p[1] for p in parts],1)))
                                del parts
                        del records
                        self.cache[key] = combined,sizes
                    self.kv,self.sizes = self.cache[key]
                    self.row_biases = [math.log(max(1-self.fidelity,1e-6)) if r in negative and not self.in_uncond else 0.
                                       for r in self.rows]
                self.stream = 'tgt'
                # The tgt LoRA is on in every target forward; the mode's target branches only when this call reads
                # the reference (cond rows by default, every row with Fidelity < 1 or the reference in the negative
                # branch, never in the reference-free call of extra guidance).
                self.branches, self.reads_ref = (self.mode_branches,True) if self.rows else ((),False)
                self.ref_rows = list(self.rows) if self.rows and len(self.rows) < x.shape[0] else None
                return original(x,timesteps,context,padding_mask=padding_mask,**kwargs)
            except BaseException:
                self.clear()
                raise
            finally:
                self.stream = self.record = self.kv = self.rows = self.row_biases = None
                self.branches, self.reads_ref, self.ref_rows = (), False, None

        m.add_object_patch('diffusion_model.forward',forward)
        m.set_transformer_option(KEY,token)
        dtype_size = torch.empty((),dtype=unet.model.computation_dtype).element_size()
        kv_bytes = sum(2*len(dm.blocks)*(r.shape[-2]//dm.patch_spatial)*(r.shape[-1]//dm.patch_spatial)*dm.blocks[0].x_dim*dtype_size for r in self.refs)
        weight_bytes = sum((a.numel()+b.numel())*dtype_size for streams in self.adapter.lora.values() for a,b,_ in streams.values())
        weight_bytes += sum((a.numel()+b.numel())*dtype_size for branch in self.mode_branches
                            for a,b,_ in self.adapter.branches[branch]['modules'].values())
        m.add_extra_preserved_memory_during_sampling(kv_bytes+kv_bytes//len(dm.blocks)+weight_bytes)
        return m


def add_reference_guidance(unet, guidance, correction, end, rescale_phi):
    from backend.sampling.sampling_function import calc_cond_uncond_batch
    def post_cfg(args):
        guided,pos = args['denoised'],args['cond_denoised']
        if guidance != 1 and (end >= 1 or float(args['sigma'].flatten()[0]) >= args['model'].predictor.percent_to_sigma(end)-1e-5):
            options = args['model_options'].copy()
            options['transformer_options'] = {**options.get('transformer_options',{}),OFF:True}
            if args['uncond'] and (not math.isclose(args['cond_scale'],1.) or options.get('disable_cfg1_optimization')):
                _,base = calc_cond_uncond_batch(args['model'],[],args['uncond'],args['input'],args['sigma'],options)
                ref = args['uncond_denoised']
            else:
                base,_ = calc_cond_uncond_batch(args['model'],args['cond'],None,args['input'],args['sigma'],options)
                ref = pos
            guided = guided+(guidance-1)*(ref-base)
        return _correct(guided,pos,correction,rescale_phi)
    unet.set_model_sampler_post_cfg_function(post_cfg)
    return unet
