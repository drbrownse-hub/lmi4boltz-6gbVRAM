
import os
import torch

def active(module, x, key="LMI_BULK_ROWS"):
    return (not module.training and not torch.is_grad_enabled()
            and int(os.getenv(key, "8")) > 0)

def ranges(n, key="LMI_BULK_ROWS", default=8):
    step = max(1, int(os.getenv(key, str(default))))
    return ((i, min(i + step, n)) for i in range(0,n,step))

def pwa(module, m, z, mask, heads):
    # Each MSA sequence is independent; every query retains ALL key tokens.
    if not active(module,z):
        m.add_(module(m,z,mask,heads)); return
    B,S,N,C = m.shape
    H,D = module.num_heads,module.c_h
    # Build small global weight blocks in CPU memory, once per head.
    weights = None
    for i,j in ranges(N):
        zz = module.norm_z(z[:,i:j])
        if heads:
            ws=[]
            for h in range(H):
                b=(zz @ module.proj_z.weight[h:h+1].T).permute(0,3,1,2)
                b += (1-mask[:,None,i:j]) * -module.inf
                ws.append(b.softmax(-1).cpu())
            w=torch.cat(ws,dim=1)
        else:
            b=module.proj_z(zz).permute(0,3,1,2)
            b=b+(1-mask[:,None,i:j]) * -module.inf
            w=b.softmax(-1).cpu()
        if weights is None:
            weights=torch.empty((B,H,N,N),dtype=w.dtype,device='cpu')
        weights[:,:,i:j].copy_(w)
        del zz,b,w
    for a,b in ranges(S,"LMI_BULK_MSA_SEQS",16):
        mm=module.norm_m(m[:,a:b])
        # Do not mutate m until all its key tokens for this sequence block were read.
        if heads:
            vals=[(mm @ module.proj_m.weight[h*D:(h+1)*D].T).reshape(B,b-a,N,1,D).permute(0,3,1,2,4) for h in range(H)]
        else:
            vals=module.proj_m(mm).reshape(B,b-a,N,H,D).permute(0,3,1,2,4)
        for i,j in ranges(N):
            w=weights[:,:,i:j].to(m.device)
            if heads:
                out=None
                for h in range(H):
                    sl=slice(h*D,(h+1)*D)
                    v=vals[h]
                    g=(mm[:,:,i:j] @ module.proj_g.weight[sl].T).sigmoid()
                    o=torch.einsum('bhij,bhsjd->bhsid',w[:,h:h+1],v)
                    o=o.permute(0,2,3,1,4).reshape(B,b-a,j-i,D)
                    o *= g
                    term=o @ module.proj_o.weight[:,sl].T
                    if out is None: out=term
                    else: out += term
                    del v,g,o,term
            else:
                v=vals
                g=module.proj_g(mm[:,:,i:j]).sigmoid()
                o=torch.einsum('bhij,bhsjd->bhsid',w,v).permute(0,2,3,1,4).reshape(B,b-a,j-i,H*D)
                out=module.proj_o(g*o)
                del v,g,o
            m[:,a:b,i:j].add_(out)
            del out,w
        del mm,vals

def msa_transition(module,m,chunk):
    if not active(module,m):
        m.add_(module(m,chunk)); return
    for a,b in ranges(m.shape[1],"LMI_BULK_MSA_SEQS",16):
        m[:,a:b].add_(module(m[:,a:b],chunk))

def opm(module,z,m,mask,chunk):
    if not active(module,z):
        z.add_(module(m,mask,chunk)); return
    B,S,N,C=m.shape; H=module.c_hidden
    # Project in sequence blocks, then keep the two operands on host.
    aa=bb=None
    for l,r in ranges(S,"LMI_BULK_MSA_SEQS",16):
        mm=module.norm(m[:,l:r]); mk=mask[:,l:r].unsqueeze(-1).to(m)
        a=module.proj_a(mm)*mk; b=module.proj_b(mm)*mk
        if aa is None:
            aa=torch.empty((B,S,N,H),dtype=a.dtype,device='cpu')
            bb=torch.empty_like(aa)
            normdtype=mm.dtype
        aa[:,l:r].copy_(a); bb[:,l:r].copy_(b)
        del mm,mk,a,b
    # Retain ALL MSA sequences in each contraction; reduce denominator in same 64-sequence groups.
    mk=mask.to(m).unsqueeze(-1)
    for i,j in ranges(N):
        for k,l in ranges(N,"LMI_BULK_OPM_COLS",512):
            a=aa[:,:,i:j].to(m.device); b=bb[:,:,k:l].to(m.device)
            den=None
            if chunk is not None:
                for t in range(0,S,64):
                    q=(mk[:,t:t+64,i:j,None,:]*mk[:,t:t+64,None,k:l,:]).sum(1)
                    if den is None: den=q
                    else: den += q
                den=den.clamp(min=1)
                out=None
                for h in range(0,H,chunk):
                    v=torch.einsum('bsic,bsjd->bijcd',a[...,h:h+chunk],b).flatten(-2)/den
                    v=v.to(normdtype) @ module.proj_o.weight[:,h*H:min(h+chunk,H)*H].T
                    out=v if out is None else out+v
                out=out+module.proj_o.bias
            else:
                den=(mk[:,:,i:j,None,:]*mk[:,:,None,k:l,:]).sum(1).clamp(min=1)
                v=torch.einsum('bsic,bsjd->bijcd',a.float(),b.float()).flatten(-2)/den
                out=module.proj_o(v.to(normdtype))
            z[:,i:j,k:l].add_(out)
            del a,b,den,v,out

def add_host(z,other):
    for i,j in ranges(z.shape[1]): z[:,i:j].add_(other[:,i:j].to(z.device))

def pair_attention(module,s,z,mask,k_in):
    if not active(module,z): return module(s=s,z=z.float(),mask=mask,k_in=k_in)
    # Use v2 original forward with rectangular query/key domains.
    return torch.cat([module(s=s[:,i:j],z=z[:,i:j].float(),mask=mask,k_in=k_in)
        for i,j in ranges(s.shape[1],"LMI_BULK_ATTN_ROWS",32)],dim=1)

def distogram(module,z):
    if not active(module,z): return module(z)
    out=None
    for i,j in ranges(z.shape[1]):
        x=module.distogram(z[:,i:j]+z[:,:,i:j].transpose(1,2))
        x=x.reshape(z.shape[0],j-i,z.shape[2],module.num_distograms,module.num_bins)
        if out is None: out=torch.empty((z.shape[0],z.shape[1],*x.shape[2:]),dtype=x.dtype,device='cpu')
        out[:,i:j].copy_(x)
    return out

def relpos_cpu(module,feats):
    n=feats['asym_id'].shape[1]; out=None
    for i,j in ranges(n):
        x=module._forward_rows(feats,i,j)
        if out is None: out=torch.empty((x.shape[0],n,n,x.shape[-1]),dtype=x.dtype,device='cpu')
        out[:,i:j].copy_(x)
    return out

def condition_rows(module,ztr,rel):
    device=next(module.parameters()).device
    n=ztr['key'].shape[1]; out=None
    for i,j in ranges(n):
        x=module({'key':ztr['key'][:,i:j].to(device)}, {'key':rel['key'][:,i:j].to(device)})
        if out is None: out=torch.empty((x.shape[0],n,n,x.shape[-1]),dtype=x.dtype,device='cpu')
        out[:,i:j].copy_(x)
    rel.pop('key'); ztr['key']=ztr['key'].cpu()
    return out.to(device)

def bias_cpu(layers,z):
    # Keep FP32, as in original diffusion conditioning.
    n=z.shape[1]; out=None
    for i,j in ranges(n):
        b=torch.cat([layer(z[:,i:j]).float() for layer in layers],dim=-1)
        if out is None: out=torch.empty((b.shape[0],n,n,b.shape[-1]),dtype=b.dtype,device='cpu')
        out[:,i:j].copy_(b)
    return out

def norm_inplace(norm,z):
    for i,j in ranges(z.shape[1]): z[:,i:j].copy_(norm(z[:,i:j]))

def project_add(z,module,x):
    for i,j in ranges(z.shape[1]): z[:,i:j].add_(module(x[:,i:j].to(z.device)))

def atom_pair_add(p,module,z,atom_to_token,to_keys,W,H):
    # The atom-token map is one-hot or all-zero for padding. Validate before
    # replacing the dense one-hot contraction by direct indexed gathering.
    B,A,N=atom_to_token.shape
    indices=[]
    for i,j in ranges(A,"LMI_BULK_MAP_ROWS",128):
        x=atom_to_token[:,i:j]
        v,ind=x.max(-1)
        if not bool(((v==0)|(v==1)).all() and (x.min(-1).values==0).all() and (x.sum(-1)==v).all()):
            raise RuntimeError("atom-token map is not one-hot; disable bulk diffusion and inspect input")
        indices.append(torch.where(v==1,ind+1,0))
    idx=torch.cat(indices,dim=1)
    qi=idx.reshape(B,A//W,W).cpu()
    ki=to_keys(idx.unsqueeze(-1).float()).squeeze(-1).long().cpu()
    zz=None
    for i,j in ranges(N):
        x=module(z[:,i:j].float())
        if zz is None: zz=torch.empty((B,N,N,x.shape[-1]),dtype=x.dtype,device='cpu')
        zz[:,i:j].copy_(x)
    for i,j in ranges(A//W,"LMI_BULK_ATOM_WINDOWS",8):
        q=qi[:,i:j,:,None]; k=ki[:,i:j,None,:]
        x=zz[torch.arange(B)[:,None,None,None],(q-1).clamp(min=0),(k-1).clamp(min=0)]
        x=x*((q>0)&(k>0)).unsqueeze(-1)
        p[:,i:j].add_(x.to(p))

def confidence_product(z,mod,s):
    a=mod.s_to_z_prod_in1(s); b=mod.s_to_z_prod_in2(s)
    for i,j in ranges(z.shape[1]):
        z[:,i:j].add_(mod.s_to_z_prod_out(a[:,i:j,None,:]*b[:,None,:,:]))

def confidence_dist_add(z,embed,d,boundaries):
    for i,j in ranges(z.shape[1]):
        bins=(d[:,i:j].unsqueeze(-1)>boundaries).sum(-1).long()
        z[:,i:j].add_(embed(bins))

def confidence_heads_cpu(module,s,z,x_pred,d,feats,multiplicity,pred_distogram_logits):
    device=next(module.parameters()).device
    enabled=torch.is_autocast_enabled('cuda') if device.type=='cuda' else torch.is_autocast_enabled('cpu')
    # Keep outputs on the host. Confidence-only computation has no RNG.
    host_feats={k:v.cpu() if isinstance(v,torch.Tensor) else v for k,v in feats.items()}
    module.to('cpu')
    try:
        with torch.autocast('cpu',dtype=torch.bfloat16,enabled=enabled):
            out=module(s=s.cpu(),z=z.cpu(),x_pred=x_pred.cpu(),d=d.cpu(),feats=host_feats,multiplicity=multiplicity,pred_distogram_logits=pred_distogram_logits.cpu())
        if not isinstance(out.get('pair_chains_iptm'),dict):
            raise RuntimeError('CPU confidence calculation did not return valid pair-chain iPTM')
        return out
    finally:
        module.to(device)

def phase(model,name,device):
    # Single-GPU inference only. Keep complete original weights, moving
    # whole inactive modules, not parameters currently executing.
    if model.training or torch.is_grad_enabled() or os.getenv('LMI_BULK_RESIDENCY','0')!='1': return
    if getattr(model,'affinity_prediction',False): return
    torch.clear_autocast_cache()
    groups={
      'trunk':['input_embedder','s_init','z_init_1','z_init_2','token_bonds','token_bonds_type','contact_conditioning','s_norm','z_norm','s_recycle','z_recycle','template_module','msa_module','pairformer_module','distogram_module'],
      'condition':['diffusion_conditioning'],
      'sample':['structure_module'],
      'confidence':['confidence_module'],
    }
    # Keep rel_pos and optional B-factor head resident; they have shared call sites.
    for group,names in groups.items():
        if group!=name:
            for k in names:
                m=getattr(model,k,None)
                if isinstance(m,torch.nn.Module): m.to('cpu')
    for k in groups[name]:
        m=getattr(model,k,None)
        if isinstance(m,torch.nn.Module): m.to(device)
    torch.clear_autocast_cache()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    print('[lmi-bulk] phase',name,flush=True)
