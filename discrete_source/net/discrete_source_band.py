"""Source-band reconstruction with a binary cut over exposure-calibrated source proposals."""
import cv2
import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow, breadth_first_order


def minimum_cut_mask(low, high, target, edge_v, edge_i, pairs):
    # Energies in digital numbers with eight fractional bits.
    dn = lambda y: np.rint(y*(255*256)).astype(np.int64).ravel()
    lo, hi, goal, vis, ir = map(dn,(low,high,target,edge_v,edge_i))
    n = len(lo)
    p,q = pairs
    g_v, g_i = vis[q]-vis[p], ir[q]-ir[p]
    g = np.where(abs(g_v)>=abs(g_i),g_v,g_i)
    e00,e01 = abs(lo[q]-lo[p]-g),abs(hi[q]-lo[p]-g)
    e10,e11 = abs(lo[q]-hi[p]-g),abs(hi[q]-hi[p]-g)
    crossing = e01+e10-e00-e11
    if crossing.size and crossing.min()<0:
        raise ValueError("source proposals must be ordered")
    # One brightness observation per area represented by the three-level
    # Gaussian base. Source and sink correspond to low and high respectively.
    unary = ((abs(hi-goal)-abs(lo-goal))/64).round().astype(np.int64)
    np.add.at(unary,p,e10-e00)
    np.add.at(unary,q,e11-e10)
    pos,neg = np.flatnonzero(unary>0),np.flatnonzero(unary<0)
    arcs = crossing>0
    row=np.concatenate((p[arcs],np.full(len(pos),n),neg))
    col=np.concatenate((q[arcs],pos,np.full(len(neg),n+1)))
    cap=np.concatenate((crossing[arcs],unary[pos],-unary[neg]))
    graph=coo_matrix((cap,(row,col)),shape=(n+2,n+2)).tocsr()
    flow=maximum_flow(graph,n,n+1)
    residual=graph-flow.flow
    residual.eliminate_zeros()
    reached=breadth_first_order(residual,n,directed=True,return_predecessors=False)
    use_low=np.zeros(n+2,dtype=bool)
    use_low[reached]=True
    return use_low[:n].reshape(low.shape)


def neighbors(shape):
    ids=np.arange(np.prod(shape),dtype=np.int32).reshape(shape)
    return (np.r_[ids[:,:-1].ravel(),ids[:-1].ravel()],
            np.r_[ids[:,1:].ravel(),ids[1:].ravel()])


def illumination_classes(x):
    sizes = []
    low = x
    for _ in range(3):
        sizes.append(low.shape[::-1])
        low = cv2.pyrDown(low)
    for size in reversed(sizes):
        low = cv2.pyrUp(low,dstsize=size)
    guide = np.rint(low*255).clip(0,255).astype(np.uint8)
    labels = np.zeros_like(guide,dtype=np.int64)
    for _ in range(2):
        new = 2*labels
        for group in np.unique(labels):
            mask = labels==group
            vals = guide[mask]
            if vals.min()!=vals.max():
                threshold,_ = cv2.threshold(vals,0,1,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
                new[mask] += vals>threshold
        labels = new
    counts = np.maximum(np.bincount(labels.ravel()),1)
    mean = np.bincount(labels.ravel(),weights=x.ravel())/counts
    return labels,mean[labels]


def discrete_source_band(v,i,coefficients):
    pairs = torch.cat((v,i),1).detach().mul(255).round().cpu().numpy().astype(np.float64)/255
    labels,base_v,base_i = [],[],[]
    for a,b in pairs:
        va,lv = illumination_classes(a)
        ib,li = illumination_classes(b)
        labels.append(4*va+ib)
        base_v.append(lv)
        base_i.append(li)
    lv,li = [torch.as_tensor(np.stack(items),device=v.device,dtype=v.dtype).unsqueeze(1)
             for items in (base_v,base_i)]
    index = torch.as_tensor(np.stack(labels),device=v.device,dtype=torch.long).flatten(1)
    count = v.new_zeros(v.size(0),16).scatter_add_(1,index,torch.ones_like(v.flatten(1)))
    # Sixteen joint illumination states share exposure and source slopes
    # within a scene, so a calibrated source retains its texture ordering.
    coeff = coefficients.flatten(2)
    ix = index[:,None].expand_as(coeff)
    stats = coeff.new_zeros(v.size(0),3,16).scatter_add_(2,ix,coeff)/count[:,None].clamp_min(1)
    tone,gv,gi = stats.gather(2,ix).view_as(coefficients).chunk(3,dim=1)
    floor = torch.minimum(v.mean((2,3),True),i.mean((2,3),True))
    shared = torch.minimum(torch.minimum(lv,li),floor)
    base = lv+li-shared + tone*shared
    pv = (base+(1+gv)*(v-lv)).clamp(0,1)
    pi = (base+(1+gi)*(i-li)).clamp(0,1)
    proposals = torch.cat((pv,pi),1).detach().double().cpu().numpy()
    edges = neighbors(v.shape[-2:])
    masks = []
    for (a,b),(pa,pb) in zip(pairs,proposals):
        target = (np.maximum(a,b)+np.maximum(np.minimum(a,b)-min(a.mean(),b.mean()),0)).clip(0,1)
        low = minimum_cut_mask(np.minimum(pa,pb),np.maximum(pa,pb),target,a,b,edges)
        masks.append(np.where(low,pa<=pb,pa>=pb))
    choice = torch.as_tensor(np.stack(masks),device=v.device).unsqueeze(1)
    return torch.where(choice,pv,pi)
