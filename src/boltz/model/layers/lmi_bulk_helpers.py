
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

