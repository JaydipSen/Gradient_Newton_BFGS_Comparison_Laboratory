import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

st.set_page_config(page_title="Gradient, Newton & BFGS Lab", page_icon="📉", layout="wide")
st.title("Gradient Descent vs Newton vs BFGS")
st.caption("A visual laboratory for first-order, second-order and quasi-Newton optimization")

def f(name,z):
    x,y=z
    if name=="Rosenbrock": return 100*(y-x*x)**2+(1-x)**2
    if name=="Himmelblau": return (x*x+y-11)**2+(x+y*y-7)**2
    if name=="Quadratic": return 4*x*x+2*x*y+3*y*y-8*x-6*y
    return (1.5-x+x*y)**2+(2.25-x+x*y*y)**2+(2.625-x+x*y**3)**2

def g(name,z):
    x,y=z
    if name=="Rosenbrock": return np.array([-400*x*(y-x*x)-2*(1-x),200*(y-x*x)])
    if name=="Himmelblau":
        u=x*x+y-11; v=x+y*y-7
        return np.array([4*x*u+2*v,2*u+4*y*v])
    if name=="Quadratic": return np.array([8*x+2*y-8,2*x+6*y-6])
    r=np.array([1.5-x+x*y,2.25-x+x*y*y,2.625-x+x*y**3])
    dx=np.array([-1+y,-1+y*y,-1+y**3])
    dy=np.array([x,2*x*y,3*x*y*y])
    return np.array([2*r@dx,2*r@dy])

def H(name,z):
    x,y=z
    if name=="Rosenbrock": return np.array([[1200*x*x-400*y+2,-400*x],[-400*x,200.]])
    if name=="Himmelblau": return np.array([[12*x*x+4*y-42,4*(x+y)],[4*(x+y),12*y*y+4*x-26]])
    if name=="Quadratic": return np.array([[8.,2.],[2.,6.]])
    e=1e-5; I=np.eye(2)
    return np.column_stack([(g(name,z+e*I[i])-g(name,z-e*I[i]))/(2*e) for i in range(2)])

def line_search(name,x,p,grad,alpha0=1.0):
    slope=float(grad@p)
    if slope>=0: return 0.,0
    alpha=alpha0; count=0
    for _ in range(60):
        count+=1
        if np.isfinite(f(name,x+alpha*p)) and f(name,x+alpha*p)<=f(name,x)+1e-4*alpha*slope:
            return alpha,count
        alpha*=0.5
    return 0.,count

def solve(name,method,x0,max_iter,tol,gd_step):
    x=np.array(x0,dtype=float); B=np.eye(2); rows=[]; fe=0; ge=0; alpha_prev=0.
    status="Maximum iterations reached"
    for k in range(max_iter+1):
        fx=f(name,x); grad=g(name,x); fe+=1; ge+=1
        norm=float(np.linalg.norm(grad))
        rows.append(dict(iteration=k,x=x[0],y=x[1],objective=fx,gradient_norm=norm,
                         step_size=alpha_prev,function_evaluations=fe))
        if not np.isfinite(fx) or not np.all(np.isfinite(grad)):
            status="Numerical failure"; break
        if norm<=tol:
            status="Converged"; break
        if k==max_iter: break
        if method=="Gradient Descent":
            p=-grad; alpha,nfe=line_search(name,x,p,grad,gd_step)
        elif method=="Newton":
            mat=H(name,x); shift=0.; p=None
            for _ in range(12):
                try:
                    q=-np.linalg.solve(mat+shift*np.eye(2),grad)
                    if np.all(np.isfinite(q)) and grad@q<0: p=q; break
                except np.linalg.LinAlgError: pass
                shift=1e-6 if shift==0 else shift*10
            if p is None: p=-grad
            alpha,nfe=line_search(name,x,p,grad)
        else:
            p=-B@grad
            if grad@p>=-1e-14:
                B=np.eye(2); p=-grad
            alpha,nfe=line_search(name,x,p,grad)
        fe+=nfe
        if alpha<=0:
            status="Line search failed"; break
        xn=x+alpha*p
        gn=g(name,xn); ge+=1
        if method=="BFGS":
            s=xn-x; yy=gn-grad; sy=float(yy@s)
            if sy>1e-12*np.linalg.norm(s)*np.linalg.norm(yy):
                rho=1/sy; I=np.eye(2)
                B=(I-rho*np.outer(s,yy))@B@(I-rho*np.outer(yy,s))+rho*np.outer(s,s)
            else: B=np.eye(2)
        x=xn; alpha_prev=alpha
    hist=pd.DataFrame(rows)
    return dict(method=method,history=hist,x=x,value=f(name,x),grad_norm=np.linalg.norm(g(name,x)),
                iterations=len(hist)-1,function_evaluations=fe,gradient_evaluations=ge,status=status)

st.sidebar.header("Problem settings")
problem=st.sidebar.selectbox("Objective function",["Rosenbrock","Himmelblau","Quadratic","Beale"])
default=(-1.2,1.) if problem=="Rosenbrock" else (0.,0.)
x0x=st.sidebar.number_input("Initial x",value=float(default[0]),step=.1)
x0y=st.sidebar.number_input("Initial y",value=float(default[1]),step=.1)
st.sidebar.divider()
max_iter=st.sidebar.slider("Maximum iterations",10,2000,500,10)
tol=st.sidebar.select_slider("Gradient norm tolerance",[1e-2,1e-3,1e-4,1e-5,1e-6,1e-7],value=1e-6,format_func=lambda v:f"{v:.0e}")
gd_step=st.sidebar.number_input("Gradient Descent initial step",min_value=.001,max_value=10.,value=1.,step=.1)
run=st.sidebar.button("Compare all three algorithms",type="primary",use_container_width=True)

descriptions={
"Rosenbrock":"Global minimum (1, 1), f = 0. A narrow curved valley makes steepest descent zig-zag.",
"Himmelblau":"Four global minima with f = 0. The initial point influences the basin reached.",
"Quadratic":"Strictly convex quadratic with unique minimum (9/11, 8/11), f = -60/11.",
"Beale":"Nonlinear polynomial benchmark with global minimum (3, 0.5), f = 0."
}
st.info(descriptions[problem])
if "results_cache" not in st.session_state: st.session_state.results_cache=None
if run:
    with st.spinner("Running all three optimizers..."):
        methods=["Gradient Descent","Newton","BFGS"]
        res=[solve(problem,m,[x0x,x0y],max_iter,tol,gd_step) for m in methods]
        st.session_state.results_cache=(problem,x0x,x0y,max_iter,tol,gd_step,res)
cache=st.session_state.results_cache
if cache is None or cache[:6]!=(problem,x0x,x0y,max_iter,tol,gd_step):
    st.warning("Configure the problem and select **Compare all three algorithms**.")
    st.stop()
results=cache[6]
summary=pd.DataFrame([{"Algorithm":r["method"],"Iterations":r["iterations"],"Final objective":r["value"],
 "Gradient norm":r["grad_norm"],"Function evaluations":r["function_evaluations"],
 "Gradient evaluations":r["gradient_evaluations"],"Status":r["status"]} for r in results])
st.subheader("Performance summary")
st.dataframe(summary.style.format({"Final objective":"{:.6g}","Gradient norm":"{:.3e}"}),use_container_width=True,hide_index=True)
cols=st.columns(3)
for c,r in zip(cols,results): c.metric(r["method"],f"{r['value']:.5g}",f"{r['iterations']} iterations")
tabs=st.tabs(["Optimization paths","Objective convergence","Gradient norm","Step sizes","Work comparison","Iteration data"])
with tabs[0]:
    coords=np.vstack([r["history"][["x","y"]].to_numpy() for r in results])
    pad=max(1.,.2*max(np.ptp(coords[:,0]),np.ptp(coords[:,1]),1.))
    xmin,xmax=coords[:,0].min()-pad,coords[:,0].max()+pad
    ymin,ymax=coords[:,1].min()-pad,coords[:,1].max()+pad
    xx=np.linspace(xmin,xmax,160); yy=np.linspace(ymin,ymax,160)
    X,Y=np.meshgrid(xx,yy); Z=np.array([[f(problem,[a,b]) for a in xx] for b in yy])
    lo=np.nanpercentile(Z,2); hi=np.nanpercentile(Z,90); Z=np.clip(Z,lo,hi)
    fig=go.Figure(go.Contour(x=xx,y=yy,z=Z,colorscale="Viridis",ncontours=35,colorbar=dict(title="f(x,y)")))
    for r in results:
        h=r["history"]
        fig.add_trace(go.Scatter(x=h.x,y=h.y,mode="lines+markers",name=r["method"],marker=dict(size=5)))
        fig.add_trace(go.Scatter(x=[h.x.iloc[-1]],y=[h.y.iloc[-1]],mode="markers",name=r["method"]+" endpoint",marker=dict(size=11,symbol="x")))
    fig.add_trace(go.Scatter(x=[x0x],y=[x0y],mode="markers",name="Start",marker=dict(size=13,symbol="star",color="white")))
    fig.update_layout(height=620,title="Objective contours and optimization trajectories",xaxis_title="x",yaxis_title="y")
    st.plotly_chart(fig,use_container_width=True)
with tabs[1]:
    fig=go.Figure()
    for r in results:
        h=r["history"]; fig.add_trace(go.Scatter(x=h.iteration,y=np.maximum(h.objective,1e-16),name=r["method"],mode="lines"))
    fig.update_yaxes(type="log",title="Objective (log scale)")
    fig.update_layout(height=430,xaxis_title="Iteration",title="Objective convergence")
    st.plotly_chart(fig,use_container_width=True)
with tabs[2]:
    fig=go.Figure()
    for r in results:
        h=r["history"]; fig.add_trace(go.Scatter(x=h.iteration,y=np.maximum(h.gradient_norm,1e-16),name=r["method"]))
    fig.update_yaxes(type="log",title="Gradient norm (log scale)")
    fig.update_layout(height=430,xaxis_title="Iteration",title="Stationarity progress")
    st.plotly_chart(fig,use_container_width=True)
with tabs[3]:
    fig=go.Figure()
    for r in results:
        h=r["history"]; fig.add_trace(go.Scatter(x=h.iteration,y=h.step_size,name=r["method"],mode="lines+markers"))
    fig.update_layout(height=430,xaxis_title="Iteration",yaxis_title="Accepted step length",title="Line-search step sizes")
    st.plotly_chart(fig,use_container_width=True)
with tabs[4]:
    fig=go.Figure()
    for metric in ["Iterations","Function evaluations","Gradient evaluations"]:
        fig.add_trace(go.Bar(x=summary.Algorithm,y=summary[metric],name=metric))
    fig.update_layout(barmode="group",height=430,title="Computational effort indicators",yaxis_title="Count")
    st.plotly_chart(fig,use_container_width=True)
    st.caption("Counts are work proxies, not wall-clock timings. Newton also computes Hessians and solves linear systems; BFGS performs matrix updates.")
with tabs[5]:
    selected=st.selectbox("Algorithm history",["Gradient Descent","Newton","BFGS"])
    r=next(q for q in results if q["method"]==selected)
    st.dataframe(r["history"],use_container_width=True,hide_index=True)
    st.download_button("Download history CSV",r["history"].to_csv(index=False),selected.lower().replace(" ","_")+"_history.csv","text/csv")
with st.expander("How the three methods work"):
    st.markdown(r"""
**Gradient Descent:** uses \(p_k=-\nabla f(x_k)\), the negative gradient, as its search direction. It is first-order and has low per-step cost, but can zig-zag in narrow valleys.

**Newton:** solves \(\nabla^2 f(x_k)p_k=-\nabla f(x_k)\). It uses exact local curvature and can converge rapidly near a well-behaved minimum. This app shifts the Hessian diagonally when necessary to obtain a descent direction.

**BFGS:** maintains an inverse-Hessian approximation updated from successive position and gradient differences. It learns curvature without explicitly computing the exact Hessian at every step.

All methods use Armijo backtracking. The stopping test is the Euclidean gradient norm; a low objective alone does not establish convergence.
""")
