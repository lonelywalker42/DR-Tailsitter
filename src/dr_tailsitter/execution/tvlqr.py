"""Stateless, fixed-clock execution of a selected correction and task tail.

This is a new TVLQR execution interface. Historical controllers are unchanged.
Finite sample coverage is explicitly not a continuous invariant/robust tube.
"""
import math
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_discrete_are
from dr_tailsitter.aircraft.dynamics import execution_rhs,saturate_command

SX=np.array([1.,math.pi/36,math.pi/36,1.,80.,math.radians(50)])
SU=np.array([80.,math.radians(50)])
# SX/SU are fixed normalization units; physical bounds come from params.


class PlanCommand:
    """Optional exact right-sided trim command at a declared completion.

    Plans without hold_u retain the historical interpolator exactly. A legal
    command jump must not be smoothed across the maneuver/hold boundary.
    """
    def __init__(self,plan):
        self.completion=float(plan['completion_s'])
        self.hold=np.array(plan['hold_u']) if 'hold_u' in plan else None
        mask=plan['t']<=self.completion+1e-10 if self.hold is not None else np.ones(len(plan['t']),bool)
        self.spline=CubicSpline(plan['t'][mask],plan['u'][mask])

    def __call__(self,t):
        t=np.asarray(t)
        if self.hold is None:return self.spline(t)
        return np.where((t>=self.completion)[...,None],self.hold,self.spline(t))


def rhs_jacobians(x,u,physics):
    def f(x,u):return execution_rhs(x,u,None,physics.params,physics.aero)
    # One-sided commands at saturation limits preserve the declared actuator.
    A=np.empty((6,6));B=np.empty((6,2));f0=f(x,u)
    for i in range(6):
        h=1e-5*SX[i];d=np.zeros(6);d[i]=h
        low = [physics.params.thrust_min_N, physics.params.elevator_min_rad][i - 4] if i >= 4 else None
        if low is not None and x[i]-h<low:A[:,i]=(f(x+d,u)-f0)/h
        else:A[:,i]=(f(x+d,u)-f(x-d,u))/(2*h)
    for i in range(2):
        h=1e-5*SU[i];d=np.zeros(2);d[i]=h
        lo=[physics.params.thrust_min_N,physics.params.elevator_min_rad][i];hi=[physics.params.thrust_max_N,physics.params.elevator_max_rad][i]
        if u[i]-h<lo:B[:,i]=(f(x,u+d)-f0)/h
        elif u[i]+h>hi:B[:,i]=(f0-f(x,u-d))/h
        else:B[:,i]=(f(x,u+d)-f(x,u-d))/(2*h)
    return A*SX[None,:]/SX[:,None],B*SU[None,:]/SX[:,None]


class RecoveryPolicy:
    def __init__(self,plan,physics,config):
        self.plan=plan;self.physics=physics;self.dt=config['control_period_s']
        self.end=float(plan['t'][-1]);self.completion=float(plan['completion_s']);self.join=float(plan['join_s'])
        self.times=np.unique(np.r_[np.arange(float(plan['t'][0]),self.end,self.dt),self.join,self.completion,self.end])
        self.xs=CubicSpline(plan['t'],plan['X']);self.us=PlanCommand(plan)
        matrices=[]
        for t,dt in zip(self.times[:-1],np.diff(self.times)):
            A,B=rhs_jacobians(self.xs(t),self.us(t),physics)
            # second-order ZOH approximation; high frequency execution is checked.
            Ad=np.eye(6)+dt*A+.5*dt*dt*A@A;Bd=dt*B+.5*dt*dt*A@B
            matrices.append((Ad,Bd,dt))
        Q=np.diag(config['feedback']['Q']);R=np.diag(config['feedback']['R'])
        A,B,dt=matrices[-1];P=solve_discrete_are(A,B,Q*dt,R*dt);gains=[]
        for A,B,dt in reversed(matrices):
            K=np.linalg.solve(R*dt+B.T@P@B,B.T@P@A)
            P=Q*dt+A.T@P@(A-B@K);P=(P+P.T)/2;gains.append(K)
        self.gains=np.array(gains[::-1])

    @classmethod
    def from_saved(cls,values,physics,dt=.02,completion=None,join=None):
        """Rebuild a policy from its saved arrays (plan fields, gains, policy_times) without recomputing gains.

        completion/join default to the saved plan's values; pass them to override (nominal policies
        used the reference duration).
        """
        values=dict(values)
        policy=cls.__new__(cls)
        policy.gains=values.pop('gains');policy.times=values.pop('policy_times')
        policy.plan=values;policy.physics=physics;policy.dt=dt
        policy.end=float(values['t'][-1])
        policy.completion=float(values['completion_s'] if completion is None else completion)
        policy.join=float(values['join_s'] if join is None else join)
        policy.xs=CubicSpline(values['t'],values['X']);policy.us=PlanCommand(values)
        return policy

    def command(self,k,t,x):
        return self.us(t)-SU*(self.gains[k]@((x-self.xs(t))/SX))


def path_constraints(x,u,dx,physics):
    p=physics.params;alpha=x[2]-x[1]
    # Actual states, applied commands and actual rate; raw saturation is separate.
    return np.array([(p.minimum_speed_mps-x[0]),abs(x[1])-math.pi/2,
        physics.aero.domain.alpha_min_rad-alpha,alpha-physics.aero.domain.alpha_max_rad,
        (p.thrust_min_N-x[4])/SU[0],(x[4]-p.thrust_max_N)/SU[0],(p.elevator_min_rad-x[5])/math.radians(50),
        (x[5]-p.elevator_max_rad)/math.radians(50),(p.thrust_min_N-u[0])/SU[0],(u[0]-p.thrust_max_N)/SU[0],
        (p.elevator_min_rad-u[1])/math.radians(50),(u[1]-p.elevator_max_rad)/math.radians(50),
        abs(dx[5])/p.actuator.elevator_rate_limit_radps-1])


def execute(policy,initial,config,wind=None,save_curve=False,step=None,
            start_s=0.,stop_s=None,initial_position=None,jump_events=()):
    """Original six-state plant, measured air state; known current state only.

    For spatially uniform wind the air-state disturbance is -wdot projected
    onto tangential/normal axes. No future wind enters the policy.
    """
    physics=policy.physics;p=physics.params;x=np.array(initial,float)
    position=np.zeros(2) if initial_position is None else np.array(initial_position,float)
    end=policy.end if stop_s is None else min(float(stop_s),policy.end)
    event_times=[float(t) for t,dw in jump_events if start_s<t<=end]
    times=np.unique(np.r_[start_s,policy.times[(policy.times>start_s)&(policy.times<end)],event_times,end])
    event_records=[]
    maxc=-math.inf;maxerr=0.;sat=0;history=[];status='completed';join_ratio=None;terminal=None
    if step is None:step=config['integration_step_s']
    toler=np.array(config['local_terminal_tolerance']);hold_errors=[];hold_rates=[]
    def rhs(t,z,u):
        d=None
        if wind is not None:
            wd=wind.derivative(t);c,s=np.cos(z[1]),np.sin(z[1])
            d=np.array([-wd@[c,s],-wd@[-s,c],0.])
        return execution_rhs(z,u,d,p,physics.aero)
    for left,right in zip(times[:-1],times[1:]):
        k=min(max(0,int(np.searchsorted(policy.times,left,side='right')-1)),len(policy.gains)-1)
        raw=policy.command(k,left,x);u=saturate_command(raw,p);sat+=bool(np.max(abs(raw-u))>1e-9)
        n=max(1,int(np.ceil((right-left)/step)));dt=(right-left)/n
        for j in range(n):
            t=left+j*dt
            try:
                d1=rhs(t,x,u);maxc=max(maxc,float(max(path_constraints(x,u,d1,physics))))
                maxerr=max(maxerr,float(np.linalg.norm((x-policy.xs(t))/SX)))
                if abs(t-policy.join)<1e-9:join_ratio=float(np.max(abs(x-policy.xs(t))/toler))
                if t>=policy.completion-1e-10:
                    hold_errors.append(abs(x-policy.xs(policy.end))/toler)
                    hold_rates.append([abs(d1[0])/.1,abs(d1[1])/math.radians(1),abs(x[3])/math.radians(1)])
                    if terminal is None:terminal=x.copy()
                if save_curve:history.append(np.r_[t,x,u,d1,position,policy.xs(t),raw])
                k2=rhs(t+dt/2,x+dt*d1/2,u);k3=rhs(t+dt/2,x+dt*k2/2,u);k4=rhs(t+dt,x+dt*k3,u)
                ground=x[0]*np.array([np.cos(x[1]),np.sin(x[1])])+(np.zeros(2) if wind is None else wind.value(t))
                position+=dt*ground;x+=dt*(d1+2*k2+2*k3+k4)/6
                if maxc>1e-5:status='physical_constraint';break
            except ValueError as e:status='model_domain';break
        if status!='completed':break
        for et,dw in jump_events:
            if abs(right-et)>1e-10:continue
            before=x.copy();velocity=x[0]*np.array([np.cos(x[1]),np.sin(x[1])])-np.asarray(dw)
            x[:2]=[np.linalg.norm(velocity),np.arctan2(velocity[1],velocity[0])]
            residual=x[0]*np.array([np.cos(x[1]),np.sin(x[1])])+dw-before[0]*np.array([np.cos(before[1]),np.sin(before[1])])
            event_records.append(dict(time_s=float(et),wind_jump=np.asarray(dw),before=before,after=x.copy(),position=position.copy(),
                velocity_mapping_residual=float(np.max(abs(residual))),
                z_continuity=float(np.max(abs(x[2:]-before[2:])))))
    if status=='completed':
        try:
            d=rhs(end,x,u);maxc=max(maxc,float(max(path_constraints(x,u,d,physics))))
            if save_curve:history.append(np.r_[end,x,u,d,position,policy.xs(end),raw])
        except ValueError:status='model_domain_event'
    ratio=float(np.max(abs(x-policy.xs(policy.end))/toler)) if status=='completed' else None
    hold=float(np.max(hold_errors)) if hold_errors and status=='completed' else None
    steady=float(np.max(hold_rates)) if hold_rates and status=='completed' else None
    completion_ratio=float(np.max(abs(terminal-policy.xs(policy.completion))/toler)) if terminal is not None else None
    success=bool(status=='completed' and end>=policy.end-1e-10 and maxc<=1e-6 and ratio is not None and ratio<=1 and hold is not None and hold<=1 and steady is not None and steady<=1)
    result=dict(success=success,status=status,path_max=maxc,join_ratio=join_ratio,completion_ratio=completion_ratio,terminal_ratio=ratio,hold_ratio=hold,steady_ratio=steady,
        saturation_steps=sat,prediction_max_norm=maxerr,final_state=x,completion_state=terminal,
        end_observed_s=end if status=='completed' else float(t),position_displacement_m=position,jump_records=event_records,start_s=start_s,coverage_level='empirical finite initial samples',
        strict_certification=False)
    if save_curve:result['curve']=np.asarray(history)
    return result
