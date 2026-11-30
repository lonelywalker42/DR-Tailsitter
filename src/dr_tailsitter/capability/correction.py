"""Specified correction demands. Angles and derivatives are radians."""
from __future__ import annotations
import math
import numpy as np

def B(y, gravity=9.81):
    return np.diag([gravity, gravity / float(y[0])])

def reciprocal_speed_integral(v0, vf, h):
    if min(v0, vf) <= 0 or h <= 0:
        raise ValueError("constant maneuver requires positive speed and duration")
    z = (vf-v0)/v0
    ratio = 1-z/2+z*z/3-z**3/4 if abs(z)<1e-6 else math.log1p(z)/z
    return h/v0*ratio

def constant_flow(y,a,h,gravity=9.81):
    v,angle=np.asarray(y,float);vf=v+gravity*a[0]*h
    return np.array([vf,angle+gravity*a[1]*reciprocal_speed_integral(v,vf,h)])

def endpoint_demand(y,target,h,gravity=9.81):
    v,angle=np.asarray(y,float);vf,anglef=np.asarray(target,float)
    return np.array([(vf-v)/(gravity*h),(anglef-angle)/(gravity*reciprocal_speed_integral(v,vf,h))])


def k_demand(y,yr,yr_dot,K,gravity=9.81,disturbance_estimate=None):
    e=np.asarray(y)-np.asarray(yr)
    d=np.zeros(2) if disturbance_estimate is None else np.asarray(disturbance_estimate)
    rhs=np.asarray(yr_dot)-np.asarray(K)@e-d
    return np.array([rhs[0]/gravity,float(y[0])*rhs[1]/gravity])


def reference_state_jets(sample,gravity=9.81):
    """y through order four, from complete reference maneuver jets."""
    v=float(sample['V_mps'])
    a=np.array([sample['nx'],sample['nz']]);j=np.array([sample['jx'],sample['jz']])
    k=np.array([sample['kx'],sample['kz']]);ell=np.array([sample['ellx'],sample['ellz']])
    vd=gravity*np.array([a[0],j[0],k[0],ell[0]])
    gd=np.zeros(4)
    for order,nz in enumerate([a[1],j[1],k[1],ell[1]]):
        gd[order]=(gravity*nz-sum(math.comb(order,i)*vd[i-1]*gd[order-i] for i in range(1,order+1)))/v
    return np.vstack(([v,sample['gamma_rad']],np.column_stack((vd,gd))))

def smooth_k_jets(sample,e,K,gravity=9.81):
    """Complete jets along exact e'=-K e, preserving reference jets."""
    yr=reference_state_jets(sample,gravity);ejet=[np.asarray(e,float)]
    for _ in range(4):ejet.append(-np.asarray(K)@ejet[-1])
    yd=yr+np.asarray(ejet)
    return yd[0],maneuver_jets_from_state(yd,gravity)

def maneuver_jets_from_state(yd,gravity=9.81):
    ad=np.zeros((4,2))
    for order in range(4):
        ad[order,0]=yd[order+1,0]/gravity
        ad[order,1]=sum(math.comb(order,i)*yd[i,0]*yd[order-i+1,1] for i in range(order+1))/gravity
    return ad

def constraint_unit_factor(config,name):
    """Undo aircraft.dynamics.constraint_values' existing native normalization."""
    get=lambda key,default:getattr(config,key,default) if not isinstance(config,dict) else config.get(key,default)
    if name.startswith('thrust_rate'):return get('thrust_rate_limit_Nps',None) or 1.
    if name.startswith('thrust'):return max(1.,abs(get('thrust_max_N',80.)))
    if name.startswith('elevator_rate'):return math.radians(get('elevator_rate_limit_degps',300.) or 300.)
    if name.startswith('elevator'):return max(1.,abs(math.radians(get('elevator_max_deg',30.))))
    if name=='allocation_residual':return 1e-8
    return 1.

def physical_constraint_values(physics,query):
    values=physics.constraint_values(query)
    return {name:value*constraint_unit_factor(physics.config,name) for name,value in values.items()}

def margin_from_physical_values(config,raw):
    if any(not math.isfinite(value) for value in raw.values()):return math.nan,'model_unknown'
    if raw.get('allocation_residual',-1e-8)>0:return math.nan,'inverse_allocation_residual'
    get=lambda key,default:getattr(config,key,default) if not isinstance(config,dict) else config.get(key,default)
    scales={'thrust_rate':get('thrust_rate_limit_Nps',None),'thrust':80.,
        'elevator_rate':math.radians(300.),'elevator':math.radians(50.),'q_abs':get('q_limit_radps',None)}
    normalized={}
    for name,value in raw.items():
        if name=='allocation_residual':continue
        scale=next((s for prefix,s in scales.items() if name.startswith(prefix)),1.)
        if scale is not None:normalized[name]=value/scale
    if not normalized or any(not math.isfinite(v) for v in normalized.values()):return math.nan,'model_unknown'
    active=max(normalized,key=normalized.get)
    return -normalized[active],active

def physical_margin(physics,query):
    """Normalized physical constraints; regularity remains a separate status."""
    raw=physical_constraint_values(physics,query)
    if not query.model_valid:return math.nan,'model_unknown',raw
    margin,active=margin_from_physical_values(physics.config,raw)
    return margin,active,raw


