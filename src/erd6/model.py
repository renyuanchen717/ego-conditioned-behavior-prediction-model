import sys
from pathlib import Path

import torch
from torch import nn
from interaction_k12.model import InteractionK12,INPUT_KEYS
from interaction_k12.context import mlp
from interaction_k12.frames import to_local

class StagedDecoder(nn.Module):
    """NDPNet-inspired, not a copy: 4 recurrent 2s stages + map-conditioned residual refinement."""
    def __init__(self,c):
        super().__init__();h=c['hidden_dim'];self.h=h
        self.queries=nn.Parameter(torch.randn(6,h)*.02)
        self.map_key=nn.Linear(h,h);self.map_value=nn.Linear(h,h)
        self.plan_key=nn.Linear(h,h);self.plan_value=nn.Linear(h,h)
        self.query=nn.Linear(h,h)
        self.state=mlp(6,h,h);self.cell=nn.GRUCell(3*h,h)
        self.delta=mlp(h,2*h,40);self.stage_embedding=nn.Embedding(4,h)
        self.traj_embed=nn.GRU(2,h,batch_first=True)
        self.refine_cell=nn.GRUCell(3*h,h);self.refine=mlp(h,2*h,160)
        self.norm=nn.LayerNorm(h)
        self.proposal_scale=mlp(h,2*h,160);self.refine_scale=mlp(h,2*h,160);self.to_pi=mlp(h,h,1)
        nn.init.zeros_(self.delta[-1].weight);nn.init.zeros_(self.delta[-1].bias)
        nn.init.zeros_(self.refine[-1].weight);nn.init.zeros_(self.refine[-1].bias)
    def attend(self,q,keys,values,mask,bias=None):
        score=torch.einsum('bakd,bamd->bakm',self.query(q),keys)/(self.h**.5)
        if bias is not None:score=score+bias
        w=score.masked_fill(~mask[:,None,None],-1e4).softmax(-1)*mask[:,None,None]
        w=w/w.sum(-1,keepdim=True).clamp_min(1e-9)
        return torch.einsum('bakm,bamd->bakd',w,values)
    def forward(self,z,plans,modes,maps,x,planner_only=False):
        b,a,h=z.shape;q=self.norm(z[:,:,None]+modes+self.queries)
        vel=to_local(x['velocity'],torch.zeros_like(x['velocity']),x['yaw'])
        current=torch.zeros(b,a,6,2,device=z.device,dtype=z.dtype)
        velocity=vel[:,:,None].expand(-1,-1,6,-1)
        localmap=to_local(x['map_position'][:,None],x['origin'][:,:,None],x['yaw'][:,:,None])
        mapkeys=self.map_key(maps);mapvals=self.map_value(maps)
        pieces=[]
        for stage in range(4):
            end=current+velocity*2.
            rel=localmap[:,:,None]-end[:,:,:,None]
            angle=x['map_yaw'][:,None]-x['yaw'][:,:,None]
            # A spatial map prior at each predicted endpoint, never GT or route labels.
            bias=-rel.square().sum(-1)/(2*30.**2)
            mc=self.attend(q,mapkeys,mapvals,x['map_mask'],bias)
            pc=self.attend(q,self.plan_key(plans[:,:,stage*20:(stage+1)*20]),self.plan_value(plans[:,:,stage*20:(stage+1)*20]),torch.ones(b,20,device=z.device,dtype=torch.bool))
            state=self.state(torch.cat([current/30.,velocity/15.,torch.full_like(current,(stage+1)/4)],-1))
            inp=torch.cat([mc,pc,state],-1)
            q=self.cell(inp.reshape(-1,3*h),(q+self.stage_embedding.weight[stage]).reshape(-1,h)).reshape(b,a,6,h)
            increments=self.delta(q).reshape(b,a,6,20,2)+velocity[:,:,:,None]*.1
            seg=current[:,:,:,None]+increments.cumsum(-2)
            pieces.append(seg);current=seg[:,:,:,-1];velocity=increments[:,:,:,-1]*10
        proposal=torch.cat(pieces,-2)
        # Encode each proposed path, then revisit maps along its full extent.
        traj=self.traj_embed((proposal.detach()/30).reshape(b*a*6,80,2))[1][-1].reshape(b,a,6,h)
        landmarks=proposal.detach()[:,:,:,9::10]
        bias=-(localmap[:,:,None,None]-landmarks[:,:,:,:,None]).square().sum(-1).amin(-2)/(2*20.**2)
        mc=self.attend(traj,mapkeys,mapvals,x['map_mask'],bias)
        pc=self.attend(traj,self.plan_key(plans),self.plan_value(plans),torch.ones(b,80,device=z.device,dtype=torch.bool))
        ref=self.refine_cell(torch.cat([traj,mc,pc],-1).reshape(-1,3*h),q.reshape(-1,h)).reshape(b,a,6,h)
        refined=proposal.detach()+self.refine(ref).reshape(b,a,6,80,2)
        active=x['context_mask'][...,None,None,None]
        if planner_only:
            return {'new':refined*active,'logits':self.to_pi(ref).squeeze(-1)}
        return {'new':refined*active,'proposal':proposal*active,'scale_proposal':torch.nn.functional.elu(self.proposal_scale(q).reshape(b,a,6,80,2))+1.1,'scale_refine':torch.nn.functional.elu(self.refine_scale(ref).reshape(b,a,6,80,2))+1.1,'logits':self.to_pi(ref).squeeze(-1)}

class ERD6(InteractionK12):
    def __init__(self,config=None):
        super().__init__(config);self.decoder=StagedDecoder(self.config)
        self.ego.null.requires_grad_(not self.config['use_plan'])
        if not self.config['use_plan']:
            self.ego.plan.requires_grad_(False);self.ego.geometry.requires_grad_(False)
    def forward(self,inputs,planner_agents=None):
        # Reuse exactly the original input sanitation/context/ego/agent-interaction path.
        return self._staged_forward(inputs,planner_agents)
    def _staged_forward(self,inputs,planner_agents=None):
        if set(inputs)!=set(INPUT_KEYS):raise ValueError('Inference requires only documented inputs, never GT/future_valid')
        x=dict(inputs);native=x['native']
        if native.shape[-3:]!=(6,80,2):raise ValueError('Expected native [B,A,6,80,2]')
        if self.config['use_plan'] and not x['ego_plan_valid_mask'].all():raise ValueError('Incomplete supplied ego plan')
        active=x['context_mask']&x['agent_present_mask'];x['context_mask']=active
        # Ignore invalid/padded nodes before ANY encoder/geometry; padding may contain NaNs.
        for key in ['native','native_prob','agent_features','origin','yaw','velocity','history_mask','types','ego_role']:
            value=x[key];mask=active.reshape(*active.shape,*([1]*(value.ndim-2)))
            x[key]=torch.where(mask,value,torch.zeros_like(value))
        x['native_valid']=x['native_valid']&active&~x['ego_role']
        x['native']=torch.where(x['native_valid'][...,None,None,None],x['native'],torch.zeros_like(x['native']))
        x['native_prob']=torch.where(x['native_valid'][...,None],x['native_prob'],torch.zeros_like(x['native_prob']))
        for key in ['map_features','map_position','map_yaw']:
            value=x[key];mask=x['map_mask'].reshape(*x['map_mask'].shape,*([1]*(value.ndim-2)))
            x[key]=torch.where(mask,value,torch.zeros_like(value))
        z,modes,maps=self.context(x);z,plans=self.ego(x,z)
        z=z*active[...,None]
        # History-only ablation keeps static interactions; direct-plan bypasses these layers.
        if self.config['post_interaction']:
            for layer in self.interaction:z=layer(z,x)
        if planner_agents is None:
            decoded=self.decoder(z,plans,modes,maps,x)
        else:
            # Agent interactions are complete. Each decoder row now depends
            # only on its own agent context, plan encoding and map features.
            x=dict(x)
            for key in ('velocity','yaw','origin','context_mask'):
                x[key]=x[key].index_select(1,planner_agents)
            z,plans,modes,maps=(v.index_select(1,planner_agents) for v in (z,plans,modes,maps))
            decoded=self.decoder(z,plans,modes,maps,x,planner_only=True)
        return {**decoded,'probability':decoded['logits'].softmax(-1)}

