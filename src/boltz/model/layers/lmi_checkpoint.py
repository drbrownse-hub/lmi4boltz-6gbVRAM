
"""Inference restart points. Only load checkpoint files you created yourself."""
import contextlib
import contextvars
import hashlib
import os
import pathlib
import random
import numpy as np
import torch

_ACTIVE = contextvars.ContextVar('lmi_checkpoint_active', default=None)
FORMAT = 2
MEMORY_KEYS = (
    "BOLTZ_REL_POS_ROWS", "BOLTZ_CONTACT_ROWS", "BOLTZ_RECYCLE_ROWS",
    "BOLTZ_TEMPLATE_ROWS", "BOLTZ_TEMPLATE_AGG_ROWS", "BOLTZ_TRANSITION_ROWS",
    "BOLTZ_TRANSITION_MIN_TOKENS", "BOLTZ_TRI_MIN_TOKENS", "BOLTZ_TRI_PROJECT_ROWS",
    "BOLTZ_TRI_ROWS", "BOLTZ_TRI_COLS", "BOLTZ_TRI_ATTN_MIN_TOKENS",
    "BOLTZ_TRI_ATTN_ROWS", "BOLTZ_TRI_ATTN_QUERIES", "BOLTZ_TRI_ATTN_BIAS_ROWS",
    "LMI_BULK_ROWS", "LMI_BULK_MSA_SEQS", "LMI_BULK_OPM_COLS",
    "LMI_BULK_ATTN_ROWS", "LMI_BULK_MAP_ROWS", "LMI_BULK_ATOM_WINDOWS",
    "LMI_BULK_RESIDENCY", "LMI_BULK_CPU_HEADS",
)

def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state() if torch.cuda.is_available() else None}

def restore_rng(r):
    random.setstate(r['python']); np.random.set_state(r['numpy']); torch.set_rng_state(r['torch'])
    if r['cuda'] is not None: torch.cuda.set_rng_state(r['cuda'])

def host(x):
    # Preserve dtype, values and original device, not GPU storage.
    if isinstance(x, torch.Tensor):
        return {'tensor': x.detach().cpu(), 'device': str(x.device)}
    raise TypeError(type(x))

def unhost(x):
    return x['tensor'].to(x['device'])

def snapshot_feats(feats):
    return {k:host(v) for k,v in feats.items() if isinstance(v,torch.Tensor)}

def restore_feats(feats,snapshot):
    # Keep record/metadata objects from this fresh input, not a stale record.
    for k in list(feats):
        if isinstance(feats[k],torch.Tensor): del feats[k]
    for k,v in snapshot.items(): feats[k]=unhost(v)

def tree_host(x):
    if isinstance(x,torch.Tensor): return ('tensor',host(x))
    if isinstance(x,dict): return ('dict',{k:tree_host(v) for k,v in x.items()})
    if isinstance(x,list): return ('list',[tree_host(v) for v in x])
    if isinstance(x,tuple): return ('tuple',[tree_host(v) for v in x])
    if x is None or isinstance(x,(bool,int,float,str)): return ('scalar',x)
    raise TypeError('Unsupported checkpoint output type: '+str(type(x)))

def tree_unhost(x):
    kind,v=x
    if kind=='tensor': return unhost(v)
    if kind=='dict': return {k:tree_unhost(a) for k,a in v.items()}
    if kind=='list': return [tree_unhost(a) for a in v]
    if kind=='tuple': return tuple(tree_unhost(a) for a in v)
    if kind=='scalar': return v
    raise ValueError(kind)

def file_hash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

def feat_hash(feats):
    h=hashlib.sha256()
    for k,v in sorted(feats.items()):
        if not isinstance(v,torch.Tensor): continue
        h.update(repr((k,tuple(v.shape),str(v.dtype))).encode())
        x=v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        h.update(memoryview(x)); del x
    return h.hexdigest()

def code_hash():
    root=pathlib.Path(__file__).resolve().parents[1]
    return {str(p.relative_to(root)):file_hash(p) for p in sorted(root.rglob('*.py'))}

def atomic_save(obj,path):
    tmp=path.with_name(path.name+'.tmp')
    # Same directory: rename is atomic. Old checkpoint survives a failed write.
    with tmp.open('wb') as f:
        torch.save(obj,f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)
    fd=os.open(path.parent,os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)

def load(path):
    return torch.load(path,map_location='cpu',weights_only=False)

class Session:
    def __init__(self, path, identity, code, knobs, cycles, device):
        self.path=pathlib.Path(path); self.path.mkdir(parents=True,exist_ok=True)
        self.identity=identity; self.code=code; self.knobs=knobs; self.cycles=cycles; self.device=device
        self.every=int(os.getenv('LMI_CKPT_EVERY','4'))
        if self.every<1: raise ValueError('LMI_CKPT_EVERY must be positive')
        self.state=None; self.start_cycle=0; self.start_layer=0; self.base=None
        self.sample_path=self.path/'sample.pt'; self.trunk_path=self.path/'trunk.pt'
        self.resume_sample=False
        # Explicitly opt in to reuse; never overwrite existing work by accident.
        found=self.sample_path if self.sample_path.exists() else self.trunk_path
        if found.exists():
            if os.getenv('LMI_CKPT_RESUME','0')!='1': raise RuntimeError('Checkpoint exists; set LMI_CKPT_RESUME=1 or use a new directory')
            p=load(found)
            if p.get("format") != FORMAT:
                raise RuntimeError(
                    "Unsupported restart checkpoint format. Use a fresh directory or "
                    "resume a trusted legacy checkpoint with its original code."
                )
            if p["identity"] != identity:
                raise RuntimeError("Checkpoint input, model, settings or runtime mismatch; refusing resume")
            if p['code']!=code or p['knobs']!=knobs:
                if os.getenv('LMI_CKPT_ALLOW_CODE_CHANGE','0')!='1': raise RuntimeError('Code or memory settings changed; inspect changes, then explicitly set LMI_CKPT_ALLOW_CODE_CHANGE=1')
                print('[lmi-ckpt] WARNING: resuming with changed code or memory settings; validate numerical implications',flush=True)
            self.state=p
            self.resume_sample=p['stage']=='sample'
            if not self.resume_sample:
                self.start_cycle=p['cycle']; self.start_layer=p['next_layer']
                if not 0<=self.start_cycle<cycles: raise RuntimeError('Invalid recycle index')
            print('[lmi-ckpt] loaded',found,'stage',p['stage'],'cycle',self.start_cycle,'next_layer',self.start_layer,flush=True)
        elif os.getenv('LMI_CKPT_RESUME','0')=='1':
            raise RuntimeError('Resume requested but no checkpoint exists')

    def envelope(self, stage):
        return dict(format=FORMAT,identity=self.identity,code=self.code,knobs=self.knobs,stage=stage,rng=rng_state())

    def save_layer(self,cycle,next_layer,total,s,z,feats):
        p=self.envelope('trunk')
        p.update(cycle=cycle,next_layer=next_layer,total_layers=total,s=host(s),z=host(z),feats=snapshot_feats(feats),base=self.base)
        atomic_save(p,self.trunk_path)
        print(f'[lmi-ckpt] saved recycle {cycle+1}/{self.cycles} layer {next_layer}/{total}',flush=True)

    def restore_layer(self,cycle,feats):
        p=self.state
        if p is None or p['stage']!='trunk' or cycle!=p['cycle']: raise RuntimeError('Invalid layer restore')
        restore_feats(feats,p['feats'])
        s,z=unhost(p['s']),unhost(p['z'])
        self.expected_layers=p['total_layers']; self.base=p['base']
        restore_rng(p['rng']); self.state=None
        return s,z

    def has_layer(self,cycle):
        return self.state is not None and not self.resume_sample and self.state['cycle']==cycle

    @contextlib.contextmanager
    def pairformer(self,cycle,feats):
        start=self.start_layer if cycle==self.start_cycle else 0
        token=_ACTIVE.set((self,cycle,feats,start))
        print(f'[lmi-ckpt] recycle {cycle+1}/{self.cycles}; main Pairformer starts at layer {start+1}',flush=True)
        try: yield
        finally: _ACTIVE.reset(token)

    def save_sample(self,s_inputs,s,dict_out,z_container,feats):
        p=self.envelope('sample')
        p.update(s_inputs=host(s_inputs),s=host(s),dict_out=tree_host(dict_out),z_container=tree_host(z_container),feats=snapshot_feats(feats))
        atomic_save(p,self.sample_path)
        print('[lmi-ckpt] saved diffusion output; confidence can be restarted independently',flush=True)

    def restore_sample(self,feats):
        p=self.state
        if p is None or p['stage']!='sample': raise RuntimeError('Invalid sample restore')
        restore_feats(feats,p['feats'])
        vals=(unhost(p['s_inputs']),unhost(p['s']),tree_unhost(p['dict_out']),tree_unhost(p['z_container']))
        restore_rng(p['rng']); self.state=None
        return vals

def start(model,feats,config,s_inputs,s_init,z_init):
    path=os.getenv('LMI_CKPT_DIR')
    if not path: return None
    if model.training or torch.is_grad_enabled() or model.affinity_prediction or not model.run_trunk_and_structure or model.skip_run_structure or not model.confidence_prediction:
        raise RuntimeError('Checkpoint patch supports structure+confidence inference only, no affinity')
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or feats['token_pad_mask'].shape[0]!=1:
        raise RuntimeError('Checkpoint patch supports one CUDA GPU and batch size 1')
    if os.getenv('LMI_BULK_RESIDENCY')!='1': raise RuntimeError('Checkpoint patch expects LMI_BULK_RESIDENCY=1')
    state = model.state_dict()
    if any(not isinstance(value, torch.Tensor) for value in state.values()):
        raise TypeError("Restart only supports tensor model state")
    # Explicitly restrict to one input and one process with this directory.
    identity={'features':feat_hash(feats),'weights':feat_hash(state),
              'config':config,'torch':str(torch.__version__),'cuda':torch.version.cuda,
              'gpu':torch.cuda.get_device_name(0)}
    knobs = {}
    for key in MEMORY_KEYS:
        if key in os.environ:
            try:
                knobs[key] = int(os.environ[key])
            except ValueError:
                raise ValueError(f"{key} must be an integer for restart checkpoints") from None
    sess=Session(path,identity,code_hash(),knobs,config['recycling_steps']+1,feats['token_pad_mask'].device)
    if sess.state is None: sess.base=tree_host((s_inputs,s_init,z_init))
    return sess

def skip_layer(i,total):
    a=_ACTIVE.get()
    if a is None: return False
    sess,cycle,feats,start=a
    if not 0<=start<=total: raise RuntimeError('Checkpoint layer index invalid')
    if cycle==sess.start_cycle and hasattr(sess,'expected_layers') and sess.expected_layers!=total:
        raise RuntimeError('Checkpoint layer count changed')
    return i<start

def layer_done(i,total,s,z):
    a=_ACTIVE.get()
    if a is None: return
    sess,cycle,feats,start=a
    print(f'[lmi-ckpt] recycle {cycle+1}/{sess.cycles} layer {i+1}/{total} complete',flush=True)
    if i==0 or (i+1)%sess.every==0 or i+1==total: sess.save_layer(cycle,i+1,total,s,z,feats)
