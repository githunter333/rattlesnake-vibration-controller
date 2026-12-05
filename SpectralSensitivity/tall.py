"""M > N: how target cross terms affect the achieved diagonals, versus optimizing the drive directly."""
import numpy as np
fn=np.array([35.,120.,310.,640.,1150.,1800.]); zeta=np.array([.01,.04,.10,.01,.04,.10])
f=np.arange(4,4097,4.0); w_=2*np.pi*f; wn=2*np.pi*fn

def plant(M, N, seed):
    r=np.random.default_rng(seed); Pr=r.uniform(-1,1,(M,6)); Pd=r.uniform(-1,1,(N,6))
    return np.einsum('ir,qr,fr->fiq',Pr,Pd,1/(wn**2-w_[:,None]**2+2j*zeta*wn*w_[:,None]))*(2*np.pi*100)**2

def dres(H,X): return np.real(np.einsum('fiq,fqr,fir->fi',H,X,H.conj()))
def proj_psd(X):
    X=(X+X.conj().transpose(0,2,1))/2; l,V=np.linalg.eigh(X); return np.einsum('fij,fj,fkj->fik',V,np.maximum(l,0),V.conj())

def fit_diag(H, d, X0, iters=3000, passes=1):
    """min over X>=0 of sum((a-d)/d)^2 (passes>1: reweighted toward dB error). No drive cap."""
    nf,M,N=H.shape; R=np.einsum('fiq,fir->fiqr',H.conj(),H); X=X0.copy(); W=np.ones((nf,M))
    for p in range(passes):
        if p: a=np.maximum(dres(H,X),1e-6*d); W=np.minimum((d/a)**2,1e4)
        Lip=2*(W*np.linalg.norm(H,axis=2)**4/d**2).sum(1); Y=X.copy(); t=1.
        for _ in range(iters):
            a=dres(H,Y); g=np.einsum('fi,fiqr->fqr',2*W*(a-d)/d**2,R)
            Xn=proj_psd(Y-g/Lip[:,None,None]); tn=(1+np.sqrt(1+4*t*t))/2; Y=Xn+((t-1)/tn)*(Xn-X); X,t=Xn,tn
    return X

def report(M,N,seed=3):
    H=plant(M,N,seed); nf=len(f)
    Sb=H@H.conj().transpose(0,2,1); db=np.real(np.einsum('fii->fi',Sb))
    d=np.exp(np.log(db).mean(1))[:,None]*np.ones(M)               # flat target at the buzz geometric mean
    Hp=np.linalg.pinv(H, rcond=1e-3)
    T=np.sqrt(d/db); St_buzz=T[:,:,None]*Sb*T[:,None,:]           # buzz-coherence target, full M x M
    St_diag=np.zeros_like(Sb); St_diag[:,np.arange(M),np.arange(M)]=d  # diagonal-only target, zero cross terms
    Xb=Hp@St_buzz@Hp.conj().transpose(0,2,1); Xd=Hp@St_diag@Hp.conj().transpose(0,2,1)
    XL=fit_diag(H,d,Xb); XC=fit_diag(H,d,XL,iters=1500,passes=5)
    err=lambda X: 10*np.log10(np.maximum(dres(H,X),1e-300)/d)
    # how much of each target survives the projection P = H H+ (fraction of Frobenius energy in cross terms lost)
    P=H@Hp
    lost=lambda S: np.linalg.norm(S-P@S@P.conj().transpose(0,2,1),axis=(1,2))/np.linalg.norm(S,axis=(1,2))
    print(f"\nM={M} controls, N={N} drives: drive dof N^2={N*N} real vs M={M} diagonal targets; cross-term entries M(M-1)={M*(M-1)} real")
    print(f"  fraction of target (Frobenius) outside reach of H:  buzz-coherence target {np.median(lost(St_buzz)):.2f},  diagonal-only target {np.median(lost(St_diag)):.2f}  (median over lines)")
    print("  method                               | max|dB| median  95th  worst | max overshoot 95th worst | drive pwr median (x buzz)")
    for nm,X in [("pinv, buzz-coherence target",Xb),("pinv, diagonal-only target",Xd),("optimal X, linear relative LS",XL),("optimal X, dB-balanced",XC)]:
        e=err(X); m=np.abs(e).max(1); o=np.maximum(e,0).max(1)
        print(f"  {nm:36s} | {np.median(m):6.2f} {np.percentile(m,95):6.2f} {m.max():6.1f} | {np.percentile(o,95):6.2f} {o.max():6.1f}      | {np.median(np.real(np.einsum('fii->f',X))/N):7.1f}")
for M,N in [(3,3),(6,3),(12,3)]: report(M,N)
