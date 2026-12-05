"""Quantization-aware exposure and source-fidelity supervision."""
import math

import torch
from torch.nn import functional as F

from net.window_fidelity import information


def exposure(v, i, background):
    return (torch.maximum(v, i) + (torch.minimum(v, i)-background).clamp_min(0)).clamp_max(1)


def normalize_per_image(x):
    lo = x.detach().amin((2,3), keepdim=True)
    span = x.detach().amax((2,3), keepdim=True)-lo
    return ((x-lo)/torch.where(span>0,span,torch.ones_like(span))).clamp(0,1)


def digital_hist_entropy(y, source=None):
    # The deployment path truncates normalized intensities. Linear Parzen
    # windows provide the backward derivative at the actual continuous input.
    x = y.flatten(1)*255
    code = x.detach().long().clamp(0,255)
    centered = (x-.5).clamp(0,255)
    lo = centered.detach().floor().long()
    hi = (lo+1).clamp_max(255)
    frac = centered-lo
    bins = 256
    if source is not None:
        offset = (source.flatten(1)*255).round().long()*256
        code,lo,hi = code+offset,lo+offset,hi+offset
        bins = 65536
    def entropy_at(idx, weights):
        counts = x.new_zeros(x.size(0),bins)
        for index,weight in zip(idx,weights):
            counts.scatter_add_(1,index,weight)
        p = counts/x.size(1)
        return -(p*p.clamp_min(1e-12).log2()).sum(1)
    soft = entropy_at((lo,hi),(1-frac,frac))
    hard = entropy_at((code,),(torch.ones_like(x),))
    return hard + (soft-soft.detach())


def correlation(a,b):
    a,b = a.flatten(1),b.flatten(1)
    a,b = a-a.mean(1,True),b-b.mean(1,True)
    return (a*b).mean(1)/(a.square().mean(1)*b.square().mean(1)).clamp_min(1e-15).sqrt()


def retained_statistics(photo, v, i, source_entropy):
    h = digital_hist_entropy(photo)
    code = photo + (torch.floor(photo.detach()*255)/255-photo.detach())
    mi = 2*h+source_entropy-digital_hist_entropy(photo,v)-digital_hist_entropy(photo,i)
    scd = correlation(code-v,i)+correlation(code-i,v)
    # Offset the theoretical SCD lower bound to permit positive ratios in flat crops.
    return h,code,torch.stack((mi.clamp_min(0),scd+2,code.flatten(1).std(1,unbiased=False)*255),dim=1)


def edge_quality(v,i,y):
    # Strength and orientation transfer in valid Sobel neighborhoods.
    if min(y.shape[-2:]) < 3:
        return y.flatten(1).sum(1)*0
    kernel = y.new_tensor([[-1,0,1],[-2,0,2],[-1,0,1]])
    fields = F.conv2d(torch.cat((v,i,y)),torch.stack((kernel,-kernel.t()))[:,None])
    gx,gy = fields[:,0],fields[:,1]
    mag = (gx.square()+gy.square()).clamp_min(1e-12).sqrt()
    angle = torch.where(gx!=0,torch.atan(gy/torch.where(gx!=0,gx,torch.ones_like(gx))),
                        torch.full_like(gx,math.pi/2))
    mv,mi,my = mag.chunk(3,0)
    av,ai,ay = angle.chunk(3,0)
    def transfer(m,a):
        strength = torch.minimum(m,my)/torch.maximum(m,my)
        direction = 1-(a-ay).abs()/(math.pi/2)
        quality = .9994*torch.sigmoid(15*(strength-.5))*.9879*torch.sigmoid(22*(direction-.8))
        return (quality*m).flatten(1).sum(1)
    return (transfer(mv,av)+transfer(mi,ai))/(mv+mi).flatten(1).sum(1)


def band_information_loss(v,i,fused):
    y = normalize_per_image(fused)
    with torch.no_grad():
        anchor = normalize_per_image(exposure(v,i,torch.minimum(v.mean((2,3),True),i.mean((2,3),True))))
        # The sensor codes originate from uint8 files.
        h_s = digital_hist_entropy((v*255).round()/255) + digital_hist_entropy((i*255).round()/255)
        _,_,ref = retained_statistics(anchor,v,i,h_s)
    h,code,current = retained_statistics(y,v,i,h_s)
    quality = edge_quality(v,i,code)
    pair = torch.cat((v[0],i[0])).double()*255
    info = information(pair,code[0,0].double()*255).sum().to(y.dtype)
    improve = (h.log1p().mean()+quality.log1p().mean()+info.log1p())/3
    protect = F.relu(ref.log1p()-current.log1p()).mean()
    return protect-improve
