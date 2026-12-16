# Derived from SPM Rating (Copyright (c) 2026 Ist1na), MIT License.
"""Chronological event clock and R127 kernel features."""
import numpy as np
from numba import njit
from scipy.linalg import solve


@njit(cache=True,inline='always')
def factors(d):
    return (np.exp(-(d/165.)**2),np.exp(-(d/800.)**2),np.exp(-(d/170.)**2),
            np.exp(-(d/100.)**2),1.-np.exp(-(d/32.)**2))


@njit(cache=True)
def table():
    a=np.empty((2400,5))
    for i in range(2400):a[i]=factors(float(i))
    return a


TABLE=table()


@njit(cache=True)
def loads(t,c,tail,end,mid):
    n=len(t)
    side=np.where(c==3,mid,np.sign(c-3))
    z=np.zeros((n,13));size=np.ones(n)
    for i in range(n):
        for j in range(i+1,n):
            d=t[j]-t[i]
            if d>=80.:break
            if side[i]==side[j]:
                a=np.exp(-(d/18.)**2);size[i]+=a;size[j]+=a
    for j in range(n):
        if tail[j] or end[j]<=t[j]:continue
        i=j
        while i>0 and t[i-1]>t[j]-600:i-=1
        while i<n and t[i]<end[j]+600:
            if c[i]!=c[j] and side[i]==side[j]:
                z[i,0]+=1/(1+np.exp(min(40.,(t[j]-t[i])/15)))-1/(1+np.exp(min(40.,(end[j]-t[i])/15)))
            i+=1
    mass=np.where(tail,.55,1.)
    for i in range(n):
        for j in range(i+1,n):
            d=t[j]-t[i]
            if d>=2400.:break
            k=int(d)
            if d==k:a,b,v,r,s=TABLE[k,0],TABLE[k,1],TABLE[k,2],TABLE[k,3],TABLE[k,4]
            else:a,b,v,r,s=factors(d)
            x=a*mass[j];y=a*mass[i];u=b*mass[j];w=b*mass[i]
            z[i,1]+=x;z[j,1]+=y;z[i,2]+=u;z[j,2]+=w
            if side[i]==side[j]:
                z[i,3]+=x;z[j,3]+=y;z[i,4]+=u;z[j,4]+=w
                z[i,5]+=x/size[j];z[j,5]+=y/size[i]
                z[i,6]+=u/size[j];z[j,6]+=w/size[i]
                if c[i]==c[j]:
                    z[i,7]+=v;z[j,7]+=v;z[i,8]+=u;z[j,8]+=w
                    if tail[i]!=tail[j]:z[i,9]+=r;z[j,9]+=r
                else:z[i,10]+=x*s;z[j,10]+=y*s
                if tail[i]!=tail[j]:z[i,11]+=x;z[j,11]+=y
            else:z[i,12]+=x*s;z[j,12]+=y*s
    return z


@njit(cache=True)
def summary(t,c,rel,ends):
    out=np.zeros(26)
    count=2 if np.any(c==3) else 1
    for k in range(count):
        a=loads(t,c,rel,ends,2*k-1)
        for i in range(len(t)):
            for j in range(13):
                u=a[i,j]
                out[j]+=u;out[j+13]+=u**5
    out/=count*len(t)
    for j in range(13):out[j+13]=out[j+13]**.2
    return np.log1p(out)


def clock(t,c,h,e,od,*_):
    idx=np.argsort(np.r_[t,e[h]],kind='stable')
    ts=np.r_[t,e[h]][idx];cs=np.r_[c,c[h]][idx].astype(np.int64)
    # Only LN beginnings constrain other lanes; pool both centre assignments.
    ends=np.r_[np.where(h,e,-1e6),e[h]][idx]
    rel=idx>=len(t)
    return np.r_[summary(ts,cs,rel,ends),np.log(len(t)),h.mean(),od]


@njit(cache=True)
def moments(t,c,scale):
    n=len(t)
    X=np.zeros((n,28))
    for i in range(n):
        j=i
        while j>0 and t[i]-t[j-1]<scale*4:j-=1
        while j<n and t[j]-t[i]<scale*.8:
            d=(t[i]-t[j])/scale
            for k in range(4):
                delta=(d-k)/(.22 if k==0 else .42)
                if abs(delta)<4:
                    X[i,k*7+c[j]]+=np.exp(-delta**2)*(1-(delta/4)**4)**2
            j+=1
    return X


def innovation(t,c,h,e,od,*_):
    out=[]
    for tau in [65.,105.,170.]:
        X=moments(t,c.astype(np.int64),tau)
        w=1/X[:,:7].sum(1)
        X-=np.average(X,axis=0,weights=w)
        A=X.T@(X*w[:,None])/w.sum()
        # Compare unconditional vs history-conditioned information per gesture.
        block=[]
        for n in (7,14,28):
            U=A[:7,:7]
            if n>7:
                B=A[7:n,:7]
                U=U-B.T@solve(A[7:n,7:n]+.015*np.eye(n-7),B,assume_a='pos')
            block.extend([np.trace(U),np.linalg.slogdet(np.eye(7)+U*20)[1]])
        out.extend(block)
    return np.array(out)


@njit(cache=True)
def repeated(t,c):
    # Sum over one unordered same-lane pair. The R45 pressure on each end
    # is multiplied by its total symmetric exposure before averaging.
    w=np.ones(len(t));r=np.zeros(len(t))
    for i in range(len(t)):
        j=i-1
        while j>=0 and t[i]-t[j]<7200:
            if c[i]==c[j]:
                dt=t[i]-t[j]
                a=dt/180
                g=(1+a)*np.exp(-a)
                w[i]+=g;w[j]+=g
                if dt<760:
                    motor=1/(1+(dt/130)**3)*(1-(dt/760)**4)**2
                    r[i]+=motor;r[j]+=motor
            j-=1
    return np.log1p(np.mean(w*r)/.72)


def extract(t,c,h,e,od):
    return np.r_[clock(t,c,h,e,od),innovation(t,c,h,e,od),repeated(t,c)]


def gram(X,Z):
    C=X[:,:29]@Z[:,:29].T/29.
    I=X[:,29:]@Z[:,29:].T/18.
    d=np.maximum(0.,np.mean(X*X,1)[:,None]+np.mean(Z*Z,1)-2.*(29.*C+18.*I)/47.)
    return C,I,np.exp(-.5*d)


def pair_features(x,mu,sd,rho):
    b,j=((x-mu)/sd).T
    p=np.tanh(j-rho*b)
    return np.c_[p,p*np.tanh(b)]


def adjust(x,m):
    z=(x-m['mu'])/m['sd']
    c,i,r=gram(np.atleast_2d(z),m['ref'])
    a,b,d=m['scale'][:3]
    # Within-family covariance and calibration offset have no test-time role.
    # Smoothly taper the correction if the query has no close training support.
    support=(r**4).sum(1)
    return ((a*c+b*i+d*r)@m['alpha'])*(support/(support+1.))
