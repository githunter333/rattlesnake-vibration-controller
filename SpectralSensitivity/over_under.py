import numpy as np
src=open('drive_limited.py').read()
exec(src.split("show = [")[0].replace("__file__","'drive_limited.py'"))
print("cap | method | max overshoot dB: median 95th worst | max undershoot dB: median 95th worst | lines >+3 dB")
for cap in [3,10,100]:
    P=3.0*cap; XA=solve_A(P); XB=solve_B(P,XA); XC=solve_C(P,XB)
    for nm,X in [("A",XA),("B",XB),("C",XC)]:
        e=10*np.log10(np.maximum(diag_resp(X),1e-300)/dt); o=np.maximum(e,0).max(1); u=np.maximum(-e,0).max(1)
        print(f"{cap:4d} | {nm} | {np.median(o):5.2f} {np.percentile(o,95):5.2f} {o.max():5.1f} | {np.median(u):5.2f} {np.percentile(u,95):5.2f} {u.max():5.1f} | {np.mean(o>3):5.1%}")
