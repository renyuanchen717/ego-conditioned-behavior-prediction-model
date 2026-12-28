"""Two-frame oriented and center-distance overlap diagnostics at 10 Hz."""
import torch

def overlap(ego,trajectories,sizes,ego_size):
    # Current heading in agent coordinates is zero. Keep last heading when stopped.
    diff=torch.diff(trajectories,dim=-2,prepend=torch.zeros_like(trajectories[...,:1,:]))
    moving=diff.square().sum(-1)>.05**2
    index=torch.arange(1,81,device=diff.device)
    last=(moving*index).cummax(-1).values
    heading=torch.atan2(diff[...,1],diff[...,0])
    h=torch.nn.functional.pad(heading,(1,0)).gather(-1,last)
    e=ego[:,:,None]
    angle=e[...,2]
    dx,dy=(e[...,:2]-trajectories).unbind(-1)
    ec,es=angle.cos(),angle.sin()
    ac,ass=h.cos(),h.sin()
    c=(angle-h).cos().abs()
    s=(angle-h).sin().abs()
    el,ew=ego_size[0]/2,ego_size[1]/2
    al,aw=(sizes[None,:,None,None,:]/2).unbind(-1)
    hit=((ec*dx+es*dy).abs()<=el+al*c+aw*s)&((ec*dy-es*dx).abs()<=ew+al*s+aw*c)
    hit &= ((ac*dx+ass*dy).abs()<=al+el*c+ew*s)&((ac*dy-ass*dx).abs()<=aw+el*s+ew*c)
    return hit

def sustained(hit):
    def window(lo,hi):
        h=hit[...,lo:hi]
        return (h[...,1:]&h[...,:-1]).any(-1)
    return torch.stack([window(30,50),window(50,80)],-1)

def risks(ego,y,p,sizes,ego_size):
    box=sustained(overlap(ego,y,sizes,ego_size))
    center=sustained((y-ego[:,:,None,:,:2]).square().sum(-1)<=16)
    def mass(h):
        return (h*p[...,None]).sum(-2).amax(1)
    def highest(h):
        i=p.argmax(-1)[...,None,None].expand(-1,-1,1,2)
        return h.gather(2,i).squeeze(2).any(1).float()
    return dict(box=mass(box),center=mass(center),box_top=highest(box),
                center_top=highest(center))
