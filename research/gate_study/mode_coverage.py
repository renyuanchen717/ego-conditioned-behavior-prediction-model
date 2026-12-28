"""Descriptive paired behaviour and geometric coverage for all six modes."""
import os
from pathlib import Path
import numpy as np
import pandas as pd

out=Path(os.environ['RAD_OUTPUT'])/'gate_study/residual_247'
names=['近静止','向前','左偏移','右偏移','左转向','右转向','回转或反向']
def classify(x,turn=35,lat=3,stop=2):
    # Coordinates relative to initial position and heading. Use a spatial
    # chord to reduce heading noise when a trajectory stops before the end.
    end=x[...,-1,:]
    far=np.square(x-end[...,None,:]).sum(-1)>=16
    j=far.shape[-1]-1-far[...,::-1].argmax(-1)
    prior=np.take_along_axis(x,j[...,None,None],axis=-2)[...,0,:]
    dx,dy=np.moveaxis(end-np.where(far.any(-1)[...,None],prior,0),-1,0)
    angle=np.degrees(np.arctan2(dy,dx))
    y=end[...,1]
    still=np.square(x).sum(-1).max(-1)<=stop**2
    return np.select([still,abs(angle)>=145,angle>=turn,angle<=-turn,y>=lat,y<=-lat],[0,6,4,5,2,3],1)

def bits(x):return np.bitwise_or.reduce(1<<x,axis=1)
def rate(m):
    return f'{m.sum()}/{len(m)} ({100*m.mean():.2f}%)' if len(m) else '—'
def coverage(b,a):
    return [rate(b),rate(a),rate(a[~b]),rate(~a[b]),str((~a&~b).sum())]
def row(*items):return '|'+'|'.join(map(str,items))+'|'
def main():
    d=dict(np.load(out/'modes_test.npz'))
    n,a,g,v=[d[k] for k in ('native','a2','gt','valid')]
    assert n.shape==a.shape==(41060,6,80,2)
    tab=pd.DataFrame(dict(scene=[f'{s:016x}' for s in d['scene']],uid=d['uid'],agent_type=d['types'],valid8=v.all(1)))
    lines=['# A2_all 六模态覆盖检查','',
           '本地 WOMD_interaction 测试清单 31,500 个场景，30,120 个有效场景、41,060 个交互目标。使用记录的 Ego Plan 和冻结权重，逐目标复核 3、5、8 秒 minADE、minFDE 与原测试一致。比较全部六条轨迹，不按概率筛选。分母为目标数。','',
           '行为按目标初始朝向的局部坐标系定义。最大位移不超过 2 m 记近静止。取终点与最后一个距终点至少 4 m 的历史点之间的方向，找不到该点时用起点。偏航绝对值达到 145° 记回转或反向，达到 35° 记左右转向，其余按终点横向偏移是否达到 3 m 划分左偏移、右偏移和向前。这是运动形态近似，不能识别实际车道连接、意图或让行原因。','',
           '## 行为集合是否改变','','逐索引相同要求六条轨迹逐一同类。集合相同忽略重复次数和顺序。无新增还包括 A2 丢失原有类别的情况。GT 行为统计要求该窗口全部帧有效。','',
           row('时域或规则','逐索引相同','集合相同','A2 无新增','平均类别数 NDP → A2','两组均只有同一类'),row(*['---']*6)]
    gtrows=[]
    robust=np.ones(len(n),dtype=bool)
    for h,turn,lat,stop,label in [(30,35,3,2,'3s'),(50,35,3,2,'5s'),(80,25,2,1.5,'8s 细分阈值'),(80,45,4,2.5,'8s 宽阈值'),(80,35,3,2,'8s 主规则')]:
        b,c,t=[classify(x[...,:h,:],turn,lat,stop) for x in (n,a,g)]
        ok=v[:,:h].all(1)
        B,C=bits(b),bits(c)
        same=B==C
        no=(C&~B)==0
        exact=(b==c).all(1)
        unique=lambda z:1+(np.diff(np.sort(z,axis=1),axis=1)!=0).sum(1)
        ub,uc=unique(b),unique(c)
        lines.append(row(label,rate(exact),rate(same),rate(no),f'{ub.mean():.3f} → {uc.mean():.3f}',rate(same&(ub==1))))
        hit=(b==t[:,None]).any(1)
        new=(c==t[:,None]).any(1)
        if h==80:
            robust &= ok&same&~hit&~new
        gtrows.append(row(label,*coverage(hit[ok],new[ok]),rate(same[ok&~hit])))
    for i in range(6):
        tab[f'native_{i}']=np.array(names)[b[:,i]]
        tab[f'a2_{i}']=np.array(names)[c[:,i]]
    tab['gt8']=np.where(ok,np.array(names)[t],'')
    tab['same_set']=same
    tab['no_new']=no
    tab['same_index']=exact
    tab['native_hit']=np.where(ok,hit.astype(float),np.nan)
    tab['a2_hit']=np.where(ok,new.astype(float),np.nan)
    lines+=['','两套敏感性阈值分别使用 25°、2 m、1.5 m 及 45°、4 m、2.5 m，依次为转向、横向偏移和近静止阈值。',
            '','## 对真实行为的覆盖','','恢复率以原生漏掉的目标为分母，丢失率以原生覆盖的目标为分母。每个目标只有一个实际未来，不能据此测量所有可能未来的完整度。','',
            row('时域或分组','NDP 覆盖','A2 覆盖','恢复率','丢失率','共同漏掉','原生漏掉时集合仍相同'),row(*['---']*7)]+gtrows
    for k,mask in [(z,t==i) for i,z in enumerate(names)]+[(z,d['types']==i) for i,z in enumerate(['','车辆','行人','骑行者']) if i]:
        m=ok&mask
        lines.append(row('8s '+k,*coverage(hit[m],new[m]),rate(same[m&~hit])))
    miss=ok&~hit&~new
    tab['stable_miss']=robust
    def trend(x,labels):
        speed_delta=(np.linalg.norm(x[...,-1,:]-x[...,-21,:],axis=-1)-np.linalg.norm(x[...,19,:],axis=-1))/2
        return labels*3+np.where(speed_delta>2,2,np.where(speed_delta < -2,0,1))
    bn,an,gn=[trend(x,l) for x,l in [(n,b),(a,c),(g,t)]]
    sn=bits(bn)==bits(an)
    h0=(bn==gn[:,None]).any(1)
    h1=(an==gn[:,None]).any(1)
    lines.append(row('8s 主规则含速度趋势',*coverage(h0[ok],h1[ok]),rate(sn[ok&~h0])))
    lines+=['',f'附加速度趋势按首、末两秒净位移除以 2 得到的速率之差分为增加超过 2 m/s、下降超过 2 m/s 和其他。加入速度后集合相同 {rate(sn)}，无新增 {rate((bits(an)&~bits(bn))==0)}。转弯和停走会影响该近似。']
    lines+=['',f'8 秒共同漏掉中，集合完全相同 {rate(same[miss])}，逐索引同类 {rate(exact[miss])}。集合相同且共同漏掉占完整目标 {rate((same&miss)[ok])}。','',
            '## 几何覆盖交叉检查','','对 8 秒完整轨迹，要求同一条模态同时满足 ADE 和 FDE 上限。阈值仅作敏感性分析。','',
            row('ADE / FDE 上限 m','NDP 覆盖','A2 覆盖','恢复率','丢失率','共同漏掉'),row(*['---']*6)]
    def distances(x):
        e=np.linalg.norm(x-g[:,None],axis=-1)
        return e.mean(-1),e[:,:,-1]
    nd,nf=distances(n)
    ad,af=distances(a)
    for lim in [1,2,3]:
        hn=(nd<=lim)&(nf<=2*lim)
        ha=(ad<=lim)&(af<=2*lim)
        lines.append(row(f'{lim} / {2*lim}',*coverage(hn.any(1)[ok],ha.any(1)[ok])))
        if lim==2:
            recovered=ok&~hit&new
            details=[f'按 2/4 m 标准，行为恢复中有 {rate(((c==t[:,None])&ha).any(1)[recovered])} 的恢复模态同时接近真实轨迹。集合相同且共同漏掉行为的目标中，{rate((~hn.any(1)&~ha.any(1))[same&miss])} 两组均未达到几何标准。']
            joint=~hn.any(1)&~ha.any(1)
            tab['both_miss_geometry']=np.where(ok,joint.astype(float),np.nan)
            details+=['',f'三套方向阈值下均保持集合相同且均漏掉真实行为的目标有 {robust.sum()} 个，其中 {(robust&joint).sum()} 个两组均未达到 2/4 m 几何标准。']
    for name,x in [('native',nf),('a2',af)]:
        tab[name+'_minfde8']=np.where(ok,x.min(1),np.nan)
    lines+=['']+details+['','## 原生轨迹已明显偏离时','','以原生最小终点误差严格大于阈值选样。条件分组只作诊断。','',row('原生 minFDE8','数量','集合相同','A2 minFDE8 ≤ 4 m','A2 minFDE8 > 10 m'),row(*['---']*5)]
    for lim in (4,10,20):
        m=ok&(nf.min(1)>lim)
        lines.append(row(f'> {lim} m',m.sum(),rate(same[m]),rate(af[m].min(1)<=4),rate(af[m].min(1)>10)))
    lines+=['','[逐目标明细](../../../WOMD_interaction/gate_study/residual_247/mode_coverage.csv.gz) · [测试精度](HELDOUT.md)','',
            '复现时沿用 heldout.py 环境，依次运行 mode_cache.py 和 mode_coverage.py。缓存中保留原始轨迹和有效帧掩码。']
    tab.to_csv(out/'mode_coverage.csv.gz',index=False)
    Path(__file__).with_name('MODE_COVERAGE.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
