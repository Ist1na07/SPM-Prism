# Derived from SPM Rating (Copyright (c) 2026 Ist1na), MIT License.
"""R127 native motor kernels and capacity root."""
import numpy as np
from numba import njit

LOSS = 1. - .96


@njit(cache=True)
def form(duration):
    return (-np.expm1(-max(0.,duration)/60.))**2


@njit(cache=True)
def rise(ed,er1,er2):
    # Literal ordered kernel. Its negative lobe at 1–2 ms is clipped
    # to zero; only the later positive rise drives inter-lane state.
    return max(0.,ed-2.*er1+er2)


@njit(cache=True)
def side(c):
    return -1 if c<3 else 1 if c>3 else 0


@njit(cache=True)
def step(x):
    z=max(0.,min(x,1.));return z*z*(3.-2.*z)


@njit(cache=True)
def psi(x,s):
    return np.expm1(.65*np.log1p(max(x,0.)/s))


@njit(cache=True)
def formation(duration):
    z=np.empty(len(duration))
    for j in range(len(duration)):z[j]=form(duration[j])
    return z


@njit(cache=True)
def envelope(g,t,l,w,width):
    """One allocation and two monotone window boundaries, as in the soft kernel."""
    n=len(t);lo=hi=0;z=np.zeros((len(g),7));span=3.*width
    for k,q in enumerate(g):
        while lo<n and t[lo]<q-span:lo+=1
        while hi<n and t[hi]<=q+span:hi+=1
        for j in range(lo,hi):
            r=abs(t[j]-q)/width
            z[k,l[j]]+=w[j]*np.exp(-.5*r*r)*(1.-step(r-2.))
        for i in range(7):z[k,i]/=1.+.30*z[k,i]
    return z


@njit(cache=True)
def shared_site_counts(g,t,l,e,ln,hi,ti):
    L=len(g);heads=np.zeros((L,7));tails=np.zeros((L,7));formed=np.empty(len(ln))
    for i in range(len(hi)):heads[hi[i],l[i]]+=1.
    for i in range(len(ln)):
        j=ln[i];formed[i]=form(e[j]-t[j]);tails[ti[i],l[j]]+=formed[i]
    hs=np.empty(L);ts=np.empty(L);mass=np.empty(L)
    for i in range(L):
        hs[i]=heads[i].sum();ts[i]=tails[i].sum();mass[i]=hs[i]+.5*ts[i]
    start=t[ln]
    return heads,tails,formed,hs,ts,mass,start,e[ln],l[ln],np.argsort(start)


@njit(cache=True)
def fields_v20(g,t,l,e,ln,hi,ti,H,k,envelope,counts=None):
    """W14 heavy hold/body fields, without no-longer-read cross-axis terms."""
    L=len(g);N=len(t)
    long=np.empty(len(ln))
    if counts is None:
        heads=np.zeros((L,7));tails=heads.copy();gate=np.empty(len(ln))
        for i in range(N):heads[hi[i],l[i]]+=1.
        for i in range(len(ln)):
            j=ln[i];gate[i]=form(e[j]-t[j]);tails[ti[i],l[j]]+=gate[i]
        start=t[ln];finish=e[ln];holdlane=l[ln];sorder=np.argsort(start)
        mass=np.empty(L);hit_sum=np.empty(0)
    else:
        heads,tails,gate,hit_sum,_,mass,start,finish,holdlane,sorder=counts
    for i in range(len(ln)):long[i]=1.-np.exp(-max(0.,finish[i]-start[i])/350.)
    clear=np.zeros(7);sh=clear.copy()
    body=np.zeros((L,2));bl_s=b2_s=0.
    active=np.empty(len(ln),np.int64);na=enter=i=r=0
    A=np.zeros((L,6));rows=np.empty(L);hold=0.;ln_rate=np.empty(L)
    ln_h=np.zeros(N)
    for z in range(len(ln)):ln_h[ln[z]]=gate[z]
    for m in range(L):
        q=g[m];dt=q-g[m-1] if m else 0.;a=np.exp(-dt/500.)
        d70=np.exp(-dt/70.);d800=np.exp(-dt/800.)
        for c in range(7):
            clear[c]*=d70;sh[c]*=d800
        while enter<len(ln) and start[sorder[enter]]<q:
            active[na]=sorder[enter];na+=1;enter+=1
        nnew=0;left=right=hL=hR=0.
        for z in range(na):
            j=active[z]
            if finish[j]>q:
                active[nnew]=j;nnew+=1
                fade_in=step((q-start[j])/25.);fade_out=step((finish[j]-q)/25.)
                w=gate[j]*fade_in*fade_out;wl=long[j]*fade_in*fade_out
                c=holdlane[j]
                if c<3:left+=w;hL+=wl
                elif c>3:right+=w;hR+=wl
                else:left+=.5*w;right+=.5*w;hL+=.5*wl;hR+=.5*wl
        na=nnew
        bl_s=bl_s*d800+(1.-d800)*(hL+hR)
        b2_s=b2_s*d800+(1.-d800)*(hL*hL+hR*hR)
        body[m,0]=bl_s/(1.+.25*bl_s);body[m,1]=b2_s/(1.+.50*b2_s)
        fL=k[m,3];fR=k[m,4]
        hold+=(1.-a)*(left*fL+right*fR+.35*(left*fR+right*fL)-hold)
        ln_rate[m]=hold
        chord=max(1.,envelope[m].sum());hit=heads[m].sum() if counts is None else hit_sum[m];rows[m]=hit/chord**.70
        if m:
            for c in (0,3,5):A[m,c]=A[m-1,c]*a
        A[m,0]+=rows[m];A[m,3]+=hit
        while i<N and hi[i]==m:
            A[m,5]+=ln_h[i]/np.sqrt(chord)
            i+=1
        while r<len(ti) and ti[r]==m:
            A[m,5]+=gate[r]/np.sqrt(chord);r+=1
        if counts is None:mass[m]=hit+.5*tails[m].sum()
        share=0.
        for c in range(7):
            sh[c]+=heads[m,c]*min(clear[c],1.)
            clear[c]+=tails[m,c]
            share+=sh[c]*sh[c]/(1.+.20*sh[c])
        k[m,6]=share
    return A*2.,mass,rows,ln_rate,heads,body


@njit(cache=True,nogil=True)
def micro_primitives_live(g,t,l,e,tail,c_rel,h_rel,hi,ti,od,envelope,releases,counts=None):
    L=len(g);N=len(t);T=len(tail)
    H=np.zeros((N,38)); R=np.zeros((T,38))
    if counts is None:
        ph=np.zeros((L,7));pt=np.zeros((L,7));tw=np.empty(T)
        for i in range(N):ph[hi[i],l[i]]+=1.
        for i in range(T):
            tw[i]=form(tail[i]-t[h_rel[i]]);pt[ti[i],c_rel[i]]+=tw[i]
        start=t[h_rel];finish=e[h_rel];holdlane=l[h_rel];sorder=np.argsort(start)
        head_sum=np.empty(L);tail_sum=np.empty(L)
        for k in range(L):head_sum[k]=ph[k].sum();tail_sum[k]=pt[k].sum()
    else:
        ph,pt,tw,head_sum,tail_sum,_,start,finish,holdlane,sorder=counts
    active=np.empty(T,np.int64);na=0;enter=0
    ld=np.full(7,-1e10); u=np.zeros(7);v=u.copy();ed=u.copy();er1=u.copy();er2=u.copy();clear=u.copy()
    mark=np.zeros((7,7)); cov=mark.copy(); seen=np.zeros(7);direc=np.zeros(2)
    vis=np.zeros(2); future=np.zeros((L,2));trend=np.zeros(4)
    u350=np.zeros(7); shield=np.zeros(7); previous_rise=np.zeros((L,7))
    recent=np.empty(7);occupied=np.empty(7);prior=np.empty(7);fingers_by_lane=np.empty(7)
    # Reuse identical scalar exponent results on frequent timing intervals.
    taus=np.array([180.,750.,350.,800.,140.,22.,11.,70.,3000.,2500.,1000.,500.])
    decay_lookup=np.zeros((513,len(taus)));seen_dt=np.zeros(513,np.bool_);decay=np.empty(len(taus))
    od_factor=34./(12.+3.*np.logaddexp(0.,(52.-3.*od)/3.))
    for j in range(L-2,-1,-1):
        dt=g[j+1]-g[j];a=head_sum[j+1]+tail_sum[j+1]
        future[j,0]=(a+future[j+1,0])*np.exp(-dt/350.)
        future[j,1]=(a+future[j+1,1])*np.exp(-dt/1000.)
    h0=r0=delay=recent_head=0
    ud=np.empty(7);vd=np.empty(7);md=np.empty((7,7));multi=np.empty(L)
    clock=-1e10;avg=90.;shock=var=0.
    for j in range(L):
        q=g[j];dt=q-g[j-1] if j else 0.
        if dt<=512. and dt==int(dt):
            ix=int(dt)
            if not seen_dt[ix]:
                for k in range(len(taus)):decay_lookup[ix,k]=np.exp(-dt/taus[k])
                seen_dt[ix]=True
            decay[:]=decay_lookup[ix]
        else:
            for k in range(len(taus)):decay[k]=np.exp(-dt/taus[k])
        u*=decay[0];v*=decay[1];u350*=decay[2];shield*=decay[3]
        ed*=decay[4];er1*=decay[5];er2*=decay[6]
        clear*=decay[7];seen*=decay[8]
        direc*=decay[0];mark*=decay[8];cov*=decay[9]
        for c in range(7):recent[c]=rise(ed[c],er1[c],er2[c])
        previous_rise[j]=recent
        s=envelope[j];rc=releases[j];rc_total=rc.sum()
        while recent_head<h0 and t[recent_head]<=q-39.:recent_head+=1
        ud[:]=u;vd[:]=v;md[:,:]=mark
        for b in range(recent_head,h0):
            d=q-t[b];c=l[b];fade=1.-step((d-12.)/27.)
            ud[c]-=fade*np.exp(-d/180.);vd[c]-=fade*np.exp(-d/750.)
            # Read only mature transition evidence; an earlier split sibling
            # cannot train the order model that predicts this head.
            delta=fade*np.exp(-d/3000.)
            for a in range(7):md[a,c]-=delta*previous_rise[hi[b],a]
        for c in range(7):
            ud[c]=max(0.,ud[c]);vd[c]=max(0.,vd[c])
        u_total=ud.sum()
        chord=s.sum();hit=head_sum[j];lift=tail_sum[j]
        left=s[0]+s[1]+s[2]+.5*s[3];right=s[4]+s[5]+s[6]+.5*s[3]
        # Delayed covariance update: 39 ms completes the entire visual
        # support of the previous snapshot without letting future notes
        # enter the causal state. Soft shape mass survives chord splitting.
        while delay<j and g[delay]<=q-39.:
            n=head_sum[delay]
            if n:
                S=envelope[delay];norm=S@S;ms=max(1.,S.sum())
                weight=np.exp(-(q-g[delay]-39.)/2500.)*n/ms
                lag=np.exp(-(q-g[delay]-39.)/180.)
                dnorm=max(norm,1e-12)
                for a in range(7):
                    for b in range(7):
                        if S[b]==0.:continue
                        if S[a]!=0.:cov[a,b]+=weight*S[a]*S[b]/dnorm
                        if a!=b and side(a)!=0 and side(a)==side(b):
                            direc[(side(a)+1)//2]+=.36*lag*(b-a)*previous_rise[delay,a]*S[b]*n/ms
            delay+=1
        dot=norm=0.
        for a in range(7):
            for b in range(7):
                dot+=s[a]*s[b]*cov[a,b];norm+=cov[a,b]**2
        novel=max(0.,1.-dot/max((s@s)*np.sqrt(norm),1e-9))*(1.-np.exp(-norm))
        occupied[:]=0.
        while enter<T and start[sorder[enter]]<q:
            active[na]=sorder[enter];na+=1;enter+=1
        nnew=0
        for a in range(na):
            k=active[a]
            if finish[k]>q:
                occupied[holdlane[k]]+=tw[k]*step((q-start[k])/25.)*step((finish[k]-q)/25.)
                active[nnew]=k;nnew+=1
        na=nnew
        for c in range(7):occupied[c]=min(occupied[c],1.)
        occ=occupied.sum();multi[j]=max(0.,occ-1.)
        vis[0]=vis[0]*decay[2]+hit+lift
        vis[1]=vis[1]*decay[10]+hit+lift
        trend[0]*=decay[11];trend[1]*=decay[8]
        trend[2]*=decay[5];trend[3]*=decay[6]
        a0=psi(vis[0]+future[j,0],9.);a1=psi(vis[1]+future[j,1],23.)
        short=rise(trend[0],trend[2],trend[3])/.50
        long=rise(trend[1],trend[2],trend[3])/3.
        change=psi(max(0.,short-long),25.)
        left_rate=vd[0]+vd[1]+vd[2]+.5*vd[3]
        right_rate=vd[4]+vd[5]+vd[6]+.5*vd[3]
        bottleneck=psi(np.sqrt(left_rate**2+right_rate**2),4.)
        chord_speed=(120./(avg+40.))**1.15*(.60+.40*chord)**.65
        for c in range(7):shield[c]+=ph[j,c]*min(clear[c],1.)
        gap=min(q-clock,2000.);gate=(-np.expm1(-(gap/25.)**2))**2 if hit else 0.
        gerr=np.log(max(gap,8.)/max(avg,8.));reliable=np.exp(-gap/3000.) if clock>-1e9 else 0.
        shock=shock*decay[3]+gate*reliable*min(2.5,abs(gerr))
        var=var*decay[3]+gate*reliable*min(4.,gerr*gerr)
        if hit:
            b=gate*reliable*(-np.expm1(-gap/800.))
            avg=avg*(1.-b)+min(gap,800.)*b
        for c in range(7):prior[c]=min(seen[c]+s[c],1.)
        mass=prior.sum(); chance=0.;sumr=recent.sum()
        if sumr>1e-10 and chord>1e-10:
            for a in range(7):
                if recent[a]==0.:continue
                den=0.
                for b in range(7):den+=max(md[a,b],0.)
                den=max(den+.24*mass,1e-12)
                for b in range(7):
                    if s[b]!=0.:chance+=recent[a]*s[b]*(max(md[a,b],0.)+.24*prior[b])/den
        info=min(3.4,max(0.,-np.log(max(chance/max(chord*sumr,1e-12),.03)))) if sumr>1e-10 and chord>1e-10 else 0.
        for c in range(7):fingers_by_lane[c]=-np.expm1(-u350[c])
        rw0=.38*np.tanh(shock*.55)*a0;rw1=.20*psi(var,1.)*a0
        at_head=h0
        for stream in range(2):
            while (h0<N and hi[h0]==j) if stream==0 else (r0<T and ti[r0]==j):
                i=h0 if stream==0 else r0; c=l[i] if stream==0 else c_rel[i]
                hand=side(c);adj=skip=rev=cross=thumb=span=card=lock=far=opp=0.
                for a in range(7):
                    if a==c:continue
                    d=abs(c-a);other=side(a)
                    if hand and other==hand:
                        span+=.5*d*s[a];card+=s[a]
                        if d==1:
                            adj+=recent[a];lock+=occupied[a]
                            rev+=recent[a]*max(0.,-(c-a)*direc[(hand+1)//2])
                        else:skip+=1.45*recent[a];far+=occupied[a]
                    elif hand and other:
                        cross+=recent[a];opp+=occupied[a]
                    elif d==1:thumb+=recent[a]
                z=H[i] if stream==0 else R[i]
                inhib=1.+.20*max(0.,u_total-ud[c])+.48*max(0.,chord-s[c])
                z[0]=psi(u[c],2.);z[1]=psi(v[c],5.)
                z[2]=(120./(q-ld[c]+45.))**1.15*(1.+.55*np.tanh(u[c]/3.))/inhib if ld[c]>-1e9 else 0.
                z[3]=psi(adj,1.);z[4]=psi(rev,.8);z[5]=psi(skip,.9);z[6]=psi(cross,1.5);z[7]=psi(thumb,1.)
                z[8]=psi(span,.63);z[9]=abs(left-right)/5.;z[10]=psi(max(0.,chord-s[c]),1.)
                z[11]=psi(lock,.80);z[12]=psi(far,1.);z[13]=psi(opp,1.);z[14]=psi(max(0.,occ-occupied[c]),1.)
                z[15]=a0;z[16]=a1;z[17]=psi(occ,1.8)
                z[18]=rw0;z[19]=rw1
                z[20]=.34*info;z[21]=.43*novel;z[22]=change
                z[23]=od_factor*(.16+.55*a0+.4*z[2]);z[31]=psi(card,.7)
                z[33]=bottleneck;z[34]=chord_speed;z[36]=psi(shield[c],.8)
                fingers=opposite=0.
                for a in range(7):
                    if hand and side(a)==hand:fingers+=fingers_by_lane[a]
                    if hand and side(a)==-hand:opposite+=s[a]
                    if not hand and a!=3:
                        opposite+=.5*s[a];fingers+=.50*fingers_by_lane[a]
                z[35]=fingers+(.5 if hand else 1.)*fingers_by_lane[3]
                z[37]=opposite
                if stream==0:
                    dur=e[i]-q;z[24]=od_factor*psi(clear[c],.79)
                    z[32]=form(dur);z[25]=.4*z[32]*od_factor*np.exp(-dur/180.)
                    h0+=1
                else:
                    dur=q-start[i];z[32]=tw[i];z[25]=tw[i]*od_factor*np.exp(-dur/180.);z[30]=tw[i]*np.tanh(dur/1200.)
                    for b in range(at_head,N):
                        if t[b]-q>240.:break
                        if l[b]==c:
                            z[26]=od_factor*np.exp(-(t[b]-q)/55.);break
                    z[27]=psi(max(0.,chord-s[c]),1.);z[28]=psi(max(0.,rc_total-rc[c]),.65);z[29]=psi(max(0.,occ-occupied[c]),1.)
                    r0+=1
        if hit:
            for a in range(7):
                for b in range(7):
                    mark[a,b]+=recent[a]*ph[j,b]
            clock=(1.-gate)*clock+gate*q
        for c in range(7):
            a=ph[j,c]
            u[c]+=a;v[c]+=a;u350[c]+=a;ed[c]+=a;er1[c]+=a;er2[c]+=a;clear[c]+=pt[j,c];seen[c]+=a
            if a>0.:ld[c]=q
        for c in range(4):trend[c]+=hit+lift
    return H,R,multi


@njit(cache=True)
def favor_mirror(t,l,h,e,ordered,mirror):
    for i in range(len(ordered)):
        a=ordered[i];b=mirror[i]
        if t[a]!=t[b]:return t[a]>t[b]
        if l[a]!=6-l[b]:return l[a]>6-l[b]
        if h[a]!=h[b]:return h[a]>h[b]
        if e[a]!=e[b]:return e[a]>e[b]
    return False


@njit(cache=True)
def fused_clock(head,tail):
    """Linear union and event indices on the original sorted clocks."""
    g=np.empty(len(head)+len(tail));dt=np.empty_like(g)
    hi=np.empty(len(head),np.intp);ti=np.empty(len(tail),np.intp)
    i=j=n=0
    while i<len(head) or j<len(tail):
        x=head[i] if j==len(tail) or (i<len(head) and head[i]<=tail[j]) else tail[j]
        g[n]=x;dt[n]=x-g[n-1] if n else 0.
        while i<len(head) and head[i]==x:hi[i]=n;i+=1
        while j<len(tail) and tail[j]==x:ti[j]=n;j+=1
        n+=1
    return g[:n],hi,ti,dt[:n]


def canonical_fast(time,lane,is_ln,end):
    t=np.asarray(time,dtype=np.float64);l=np.asarray(lane,dtype=np.int64)
    h=np.asarray(is_ln,dtype=np.bool_);e=np.where(h,end,t).astype(np.float64)
    if len(t)==0 or not (len(t)==len(l)==len(h)==len(e)) or np.any((l<0)|(l>6)) or np.any(e[h]<=t[h]):
        raise ValueError("invalid canonical chart events")
    if not np.isfinite(t).all() or not np.isfinite(e).all():raise ValueError("nonfinite chart")
    q=6-l;a=np.lexsort((e,h,l,t));b=np.lexsort((e,h,q,t))
    if favor_mirror(t,l,h,e,a,b):return t[b],q[b],h[b],e[b],b
    return t[a],l[a],h[a],e[a],a


@njit(cache=True)
def kinetic_v11(g,t,l,od):
    n=np.zeros(7,np.int64)
    for c in l:n[c]+=1
    tc=np.empty((7,max(1,n.max())));trip=np.zeros_like(tc);anch=np.zeros_like(tc)
    p=np.zeros(7,np.int64)
    for i in range(len(t)):
        c=l[i];tc[c,p[c]]=t[i];p[c]+=1
    for c in range(7):
        run=0.
        for i in range(n[c]-1):
            v=max(.012,(tc[c,i+1]-tc[c,i])/1000.)
            fast=step((.24-v)/.08);run=run*(.75*fast)+fast
            anch[c,i]=run/(run+2.5)
            if i+2<n[c]:trip[c,i]=max(0.,1.-(tc[c,i+2]-tc[c,i])/360.)
    p[:]=0
    j=np.zeros(7);w=j.copy();ja=j.copy()
    j8=j.copy();w8=j.copy();j3=j.copy();w3=j.copy();j1=j.copy();w1=j.copy();ja8=j.copy()
    od_s=(12.+3.*np.logaddexp(0.,(52.-3.*od)/3.))/1000.
    tm=.11*(od_s/.040)**.25;phi=right_phi=1.
    out=np.empty((len(g),9))
    for i,q in enumerate(g):
        dt=q-g[i-1] if i else 0.
        a=-np.expm1(-dt/800.);b=-np.expm1(-dt/300.);d=-np.expm1(-dt/120.)
        phi+=a*(right_phi-phi)
        right_phi=1.;last=fade0=0.
        J3=J1=JA=D8=D3=D1=0.
        for c in range(7):
            j8[c]+=a*(j[c]-j8[c]);w8[c]+=a*(w[c]-w8[c])
            j3[c]+=b*(j[c]-j3[c]);w3[c]+=b*(w[c]-w3[c])
            j1[c]+=d*(j[c]-j1[c]);w1[c]+=d*(w[c]-w1[c]);ja8[c]+=a*(ja[c]-ja8[c])
            z=p[c]
            while z+1<n[c] and tc[c,z+1]<=q:z+=1
            p[c]=z;j[c]=w[c]=ja[c]=0.
            if z+1<n[c] and q>=tc[c,z]:
                v=max(.012,(tc[c,z+1]-tc[c,z])/1000.)
                w[c]=step((3.-v)/.5)/v;base=w[c]/(v+tm)
                j[c]=base*(1.+.40*trip[c,z]);ja[c]=base*anch[c,z]
                f=step((.8-v)/.15)
                if f>0.:
                    if last>0.:
                        sync=np.exp(-((v-last)/.042)**2-max(0.,max(v,last)-.12)/.18)
                        right_phi*=1.-.25*sync*f*fade0
                    last=v;fade0=f
            y=j3[c]*j3[c];s=j1[c]*j1[c];h=ja8[c]*ja8[c]
            J3+=w3[c]*y*y*j3[c]
            J1+=w1[c]*s*s*j1[c];JA+=w8[c]*h*h*ja8[c]
            D8+=w8[c];D3+=w3[c];D1+=w1[c]
        # Reserved v10 layout slots; no slow-800ms jack powers are accumulated.
        out[i,0]=out[i,1]=0.
        out[i,2]=(J3/D3)**(1./6.) if D3>0. else 0.
        out[i,3]=np.sqrt(j8[0]+j8[1]+j8[2]+.5*j8[3]);out[i,4]=np.sqrt(j8[4]+j8[5]+j8[6]+.5*j8[3])
        out[i,5]=phi;out[i,6]=od_s
        out[i,7]=(J1/D1)**(1./6.) if D1>0. else 0.
        out[i,8]=(JA/D8)**(1./6.) if D8>0. else 0.
    return out


@njit(cache=True)
def delayed_fingers(t,l):
    """350 ms occupancy; do not let a split chord recruit its own fingers."""
    s=np.zeros(7);r=np.zeros(7);z=np.zeros(len(t));i=j=0;prev=t[0]
    while i<len(t):
        now=t[i];s*=np.exp(-(now-prev)/350.);prev=now
        k=i+1
        while k<len(t) and t[k]==now:k+=1
        while j<i and t[j]<=now-39.:j+=1
        r[:]=s
        for b in range(j,i):
            d=now-t[b];r[l[b]]-=np.exp(-d/350.)*(1.-step((d-12.)/27.))
        r=np.maximum(r,0.)
        for b in range(i,k):
            c=side(l[b]);z[b]=(-np.expm1(-r[3]))*(1. if c==0 else .5)
            for a in range(7):
                if a==3:continue
                if c==0 or side(a)==c:z[b]+=(-np.expm1(-r[a]))*(.5 if c==0 else 1.)
        for b in range(i,k):s[l[b]]+=1.
        i=k
    return z


@njit(cache=True, inline="always")
def floor_c1(x, floor, shoulder):
    # Cubic join: horizontal at floor, unit slope at floor+shoulder.
    u = (x-floor)/shoulder
    if u <= 0.:
        return floor
    if u >= 1.:
        return x
    return floor+shoulder*u*u*(2.-u)


@njit(cache=True, inline="always")
def smooth(x):
    """Flat C-infinity transition with exact endpoints."""
    if x<=0.:return 0.
    if x>=1.:return 1.
    a=np.exp(-1./x);b=np.exp(-1./(1.-x));return a/(a+b)


@njit(cache=True, inline="always")
def energy(vc,tm,boost,exponent):
    f=1./(1.+np.exp((vc-.85)/.18))
    return f*boost/(vc+tm)**exponent


@njit(cache=True, inline="always")
def peak_add(x,p):
    d=p-x
    # Algebraically identical stable positive part for a negative difference.
    h=np.sqrt(d*d+1.)
    return .425*((d+h) if d>=0. else 1./(h-d))+.10*p


@njit(cache=True, inline="always")
def matrix_kernel(age,od_s,fast):
    if age<=0. or age>=1200.:return 0.
    v=age*.001;n=(v/.020)**2
    f=n/(1.+n)*np.exp(-v/.26)*(1.-smooth((age-1160.)/40.))
    # A smooth short-time row identity guard keeps tiny split-chord
    # displacements from inserting extra fast transitions.
    f*=v*v/(v*v+.000064)
    if fast:return f/(v+.022+.3*od_s)**1.70
    return f/(v+.042+.4*od_s)**1.35


@njit(cache=True,inline="always")
def transition_pair(age,od_s,cached,lookup):
    if age<=0. or age>=1200.:return 0.,0.
    ix=int(age)
    exact=age==ix
    if exact and cached[ix]:return lookup[ix,0],lookup[ix,1]
    v=age*.001;n=(v/.020)**2
    f=n/(1.+n)*np.exp(-v/.26)*(1.-smooth((age-1160.)/40.))
    f*=v*v/(v*v+.000064)
    med=f/(v+.042+.4*od_s)**1.35
    fast=f/(v+.022+.3*od_s)**1.70
    if exact:
        cached[ix]=True;lookup[ix,0]=med;lookup[ix,1]=fast
    return med,fast


@njit(cache=True,nogil=True)
def calculus(g,l,hi,lh,ti,lc,soft,release_mass,duration,od_s,optimized=True):
    """Evolve causal per-lane jack, cross-lane impulse and long-hold pressure.

    Jack and pressure memories are single-pole and read post-deposit. A
    three-pole lane-activity envelope stabilizes hand routing and phase.
    """
    n=len(g);heads=np.zeros((n,7));tails=heads.copy();ln_heads=heads.copy()
    for j in range(len(hi)):heads[hi[j],l[j]]+=1.
    ln_ends=np.zeros((n,7));releases=np.zeros((n,7),np.bool_)
    for j in range(len(ti)):
        w=-np.expm1(-max(0.,duration[j])/240.)
        ln_heads[lh[j],lc[j]]+=w
        ln_ends[ti[j],lc[j]]+=w
        tails[ti[j],lc[j]]+=release_mass[j]*w
        releases[ti[j],lc[j]]=True
    nu=np.array([160.,420.,250.,800.]);nu_xp=np.array([180.,450.,500.,500.,500.])
    inv_nu=1./nu;inv_nu_xp=1./nu_xp
    jack=np.zeros((4,7))
    post=np.empty((n,4,7));deposit=np.zeros((n,4,7))
    activity=np.zeros((3,7));xp=np.zeros(5)
    xp_post=np.empty((n,5));xp_dep=np.zeros((n,5))
    tm=.028+.55*od_s;sc_imp=(.14+tm)**(1.85-1.65);sc_pk=(.14+tm)**(2.05-1.75)
    z=np.zeros((n,13))
    a=np.zeros(7);held=a.copy();sustain=a.copy();wl=a.copy()
    prev=np.full(7,-1.e8);p2=prev.copy();gap=np.full(7,1.e8);gap2=gap.copy()
    pr=prev.copy();pr2=pr.copy()
    at=0;upto=0;hp=0.;oldhold=0.
    age=np.empty(7);sv=np.empty(7);effective=np.empty(7);med=np.empty(7);burst=np.empty(7)
    cached=np.zeros(1200,np.bool_);lookup=np.empty((1200,2))
    decay_seen=np.zeros(513,np.bool_);decay_table=np.empty((513,11));row=np.empty(11)
    for i,x in enumerate(g):
        dt=x-g[i-1] if i else 0.
        decay=1.
        if not optimized or (i>0 and dt>0.):
            ix=int(dt) if optimized and dt<=512. else -1
            cached_dt=ix>=0 and dt==ix
            if cached_dt and decay_seen[ix]:
                row[:]=decay_table[ix]
            else:
                for j in range(4):row[j]=np.exp(-dt*inv_nu[j] if optimized else -dt/nu[j])
                for j in range(5):row[j+4]=np.exp(-dt*inv_nu_xp[j] if optimized else -dt/nu_xp[j])
                row[9]=np.exp(-dt/1000.);row[10]=np.exp(-dt/23.)
                if cached_dt:
                    decay_seen[ix]=True
                    decay_table[ix]=row
            for j in range(4):
                for c in range(7):jack[j,c]*=row[j]
            for j in range(5):xp[j]*=row[j+4]
            decay=row[9];r=row[10]
            for c in range(7):
                activity[0,c]*=decay;activity[1,c]*=decay*r;activity[2,c]*=decay*r*r
        for c in range(7):
            a[c]=max(0.,activity[0,c]-2.*activity[1,c]+activity[2,c])
        aL=a[0]+a[1]+a[2];aR=a[4]+a[5]+a[6];aa=aL+a[3]+aR
        wl[:3]=1.;wl[4:]=0.;wl[3]=1./(1.+np.exp((aL-aR)/(1.5+.25*(aL+aR))))
        ent=0.
        for c in range(7):
            u=a[c]/(aa+1e-20)
            ent-=u*np.log(u+1e-20)
        z[i,9]=floor_c1(np.exp(ent),1.5,.025)
        while at<n and g[at]<=x-12.:
            for c in range(7):sustain[c]+=ln_heads[at,c]-ln_ends[at,c]
            at+=1
        upto=max(upto,at)
        while upto<n and g[upto]<x+12.:upto+=1
        held[:]=sustain
        for j in range(at,upto):
            b=smooth((x-g[j]+12.)/24.)
            for c in range(7):held[c]+=(ln_heads[j,c]-ln_ends[j,c])*b
        hL=0.;hR=0.
        for c in range(7):
            held[c]=max(0.,held[c]);hL+=wl[c]*held[c];hR+=(1.-wl[c])*held[c]
        density=hL+hR;dr=decay
        hp=dr*hp+(1.-dr)*.5*(oldhold+density);oldhold=density
        z[i,7]=hp;z[i,10]=density
        sync=0.;ns=0.
        for c in range(7):
            age[c]=x-prev[c];sv[c]=smooth((age[c]-3.)/23.)
            effective[c]=sv[c]*prev[c]+(1.-sv[c])*p2[c]
        if aa>1.e-10:
            for c in range(7):
                for b in range(c):
                    w=a[c]*a[b];ns+=w
                    if w<=1.e-12:continue
                    acc=0.
                    for j in range(2):
                        wc=sv[c] if j==0 else 1.-sv[c]
                        if wc==0.:continue
                        tc=prev[c] if j==0 else p2[c];dc=gap[c] if j==0 else gap2[c]
                        for k in range(2):
                            wb=sv[b] if k==0 else 1.-sv[b]
                            if wb==0.:continue
                            tb=prev[b] if k==0 else p2[b];db=gap[b] if k==0 else gap2[b]
                            # Bounded phase/interval agreement suppresses synchronous walls.
                            u1=(tc-tb)/105.;u2=(dc-db)/42.;u3=(2.*x-tc-tb)/540.
                            e2=u1*u1+u2*u2+u3*u3
                            if optimized and e2>32.:continue
                            angle=2.*np.pi*(tc-tb)/floor_c1(.5*(dc+db),50.,8.)
                            val=np.exp(-e2)
                            acc+=wc*wb*val*(.5+.5*np.cos(angle))
                    sync+=w*acc
        z[i,8]=1.-.85*sync/(ns+.40)
        nh=heads[i].sum()
        inv_chord=chord_row=chord_note=1.
        if not optimized or nh>0.:
            chord=floor_c1(soft[i].sum(),1.,.09)
            inv_chord=1./chord**.35
            chord_row=chord**.65;chord_note=chord**.15
        if nh>0.:
            for b in range(7):
                if optimized:
                    ma,ba=transition_pair(age[b],od_s,cached,lookup)
                    if sv[b]!=1.:
                        mb,bb=transition_pair(x-p2[b],od_s,cached,lookup)
                        ma+=(1.-sv[b])*mb;ba+=(1.-sv[b])*bb
                    med[b]=ma;burst[b]=ba
                else:
                    med[b]=matrix_kernel(age[b],od_s,False)+(1.-sv[b])*matrix_kernel(x-p2[b],od_s,False)
                    burst[b]=matrix_kernel(age[b],od_s,True)+(1.-sv[b])*matrix_kernel(x-p2[b],od_s,True)
        for c in range(7):
            h=heads[i,c];r=tails[i,c]
            if optimized and h==0. and r==0.:continue
            w=wl[c];own=(w*w+(1.-w)*(1.-w))*held[c]
            same=max(0.,w*hL+(1.-w)*hR-own)
            opp=max(0.,(1.-w)*hL+w*hR-2.*w*(1.-w)*held[c])
            if h>0.:
                vc=floor_c1(age[c]*.001,.015,.003)
                stop=1.-smooth((vc-1.42)/.08)
                if stop>0.:
                    boost=1.+.50*np.tanh(.8*same)
                    e=h*stop*sc_imp*energy(vc,tm,boost,1.85);v=h*stop*sc_pk*energy(vc,tm,boost,2.05)
                    peak=peak_add(jack[2,c],v)*smooth((age[c]-2.)/13.)
                    jack[0,c]+=e;jack[1,c]+=e;jack[2,c]+=peak;jack[3,c]+=e
                    deposit[i,0,c]=e;deposit[i,1,c]=e;deposit[i,2,c]=peak;deposit[i,3,c]=e
                # Linear EMA commutes exactly with projecting the full 7×7
                # directed impulse matrix. All 42 off-diagonal cells contribute.
                xm=0.;xb=0.
                for b in range(7):
                    if b==c:continue
                    delta=abs(b-c)
                    gw=1. if delta==1 else 1.30 if delta==2 else 1.15
                    sw=w*wl[b]+(1.-w)*(1.-wl[b])
                    switch=smooth((abs(effective[c]-effective[b])-4.)/36.)
                    wx=(sw*gw+.28*(1.-sw))*switch
                    xm+=wx*med[b];xb+=wx*burst[b]
                ar=x-pr[c];ar2=x-pr2[c]
                sc=smooth((ar-4.)/18.)
                u=ar*.001;v=ar2*.001
                release=.15*h*(sc*np.exp(-u/.30)/(u+.045+.5*od_s)+(1.-sc)*np.exp(-v/.30)/(v+.045+.5*od_s))
                xp_dep[i,0]+=h*inv_chord*xb
                xp_dep[i,1]+=h*inv_chord*xm
                xp_dep[i,2]+=2.*h/chord_row
                xp_dep[i,3]+=release
                xp_dep[i,4]+=2.*h/chord_note
                for k in range(3):activity[k,c]+=h
            if r>0.:xp_dep[i,3]+=.50*r*(1.+1.5*same+.5*opp)
        xp+=xp_dep[i];xp_post[i]=xp
        for c in range(7):
            if heads[i,c]>0.:
                gap2[c]=gap[c];gap[c]=age[c];p2[c]=prev[c];prev[c]=x
            if releases[i,c]:pr2[c]=pr[c];pr[c]=x
        post[i]=jack
    # Compose a soft chord from its lane-wise post-hit states. This is
    # only a cross-lane readout: the same-lane recurrence above is causal
    # and carries its full deposit at its own timestamp. A second lane
    # within the +/-1 ms split support must not toggle a full L5 term.
    for i,x in enumerate(g):
        s0=soft[i].sum()
        j=i+1
        while j<n and g[j]-x<11.:
            dt=g[j]-x
            w=1.-smooth((dt-3.)/8.)
            for c in range(7):
                if deposit[j,0,c]>0.:
                    share=w*smooth((s0-soft[i,c]-.30)/.55)
                    for a0 in range(4):post[i,a0,c]+=share*np.exp(dt*inv_nu[a0] if optimized else dt/nu[a0])*deposit[j,a0,c]
            sh_xp=w*smooth((s0-.85)/.45)
            if sh_xp>0.:
                for a0 in range(5):xp_post[i,a0]+=sh_xp*np.exp(dt*inv_nu_xp[a0] if optimized else dt/nu_xp[a0])*xp_dep[j,a0]
            j+=1
        for a0 in range(4):
            acc=0.
            for c in range(7):
                v=post[i,a0,c]
                if optimized:
                    v2=v*v;acc+=v2*v2*v
                else:acc+=v**5
            z[i,a0]=acc**.20
        z[i,4:7]=xp_post[i,:3]
        z[i,11:13]=xp_post[i,3:]
    return z


@njit(cache=True)
def tail_ode2d(T,ti,dt,index):
    a=np.zeros((len(dt),len(index)+1));v=np.zeros(len(index)+1)
    for i in range(len(ti)):
        g=T[i,32];j=ti[i];a[j,0]+=g*.035
        for k in range(len(index)):a[j,k+1]+=g*T[i,index[k]]
    for i in range(len(dt)):
        d=np.exp(-dt[i]/500.)
        for k in range(len(v)):
            v[k]=v[k]*d+a[i,k];a[i,k]=v[k]/.5
    return a


@njit(cache=True)
def smooth_decay_response(a,dt):
    """Centered exponential convolution of a causal 500 ms response.

    Recover impulse mass from the exact left recursion, then add the right
    response without counting the current knot twice. No jump at a chord split.
    """
    s=a.copy();v=np.zeros(a.shape[1])
    for i in range(len(dt)-2,-1,-1):
        d=np.exp(-dt[i+1]/500.)
        v=d*(v+np.maximum(0.,a[i+1]-d*a[i]));s[i]+=v
    return .5*s


@njit(cache=True)
def cost(x):
    return x*x/(1.+.12*x)


@njit(cache=True)
def summary(H,T,hi,ti,dt,rows,S,heads,features,fingers,local_sites,macro_sites):
    # 350 ms (head/tail denominators and Local bases), 200 ms fast rows,
    # and common 500 ms support for the Macro intensive geometry.
    L=len(dt);z=np.zeros((L,40));n=np.zeros(L)
    for i in range(len(hi)):n[hi[i]]+=1.
    k=np.ones(L);hc=np.empty(L)
    for j in range(L):
        if rows[j]>0.:k[j]=(n[j]/rows[j])**(1./.70)
        s=S[j];z[j,20]=n[j]*k[j];z[j,21]=n[j];z[j,22]=rows[j]
        a=s[0]+s[1]+s[2];b=s[4]+s[5]+s[6];m=s[3]
        x=max(0.,a+.5*m-1.);y=max(0.,b+.5*m-1.);hc[j]=np.sqrt(x*x+y*y)
        scale=n[j]/max(a+m+b,1e-12)
        z[j,36]=min(1.,a+m)*scale;z[j,37]=min(1.,b)*scale
        z[j,38]=min(1.,a)*scale;z[j,39]=min(1.,b+m)*scale
        for c in range(7):z[j,29+c]=heads[j,c]
    hw=np.empty(len(hi));tw=T[:,32].copy()
    for i in range(len(hi)):
        j=hi[i];w=1./k[j];hw[i]=w;z[j,0]+=w;z[j,2]+=w
        for s in range(len(local_sites)):
            d=local_sites[s];z[j,3+s]+=w*(fingers[i] if d==35 else H[i,d])
        for s in range(len(macro_sites)):z[j,13+s]+=w*H[i,macro_sites[s]]
        z[j,19]+=(fingers[i]-H[i,35])*w;z[j,23]+=w*hc[j]
        for s in range(5):z[j,24+s]+=w*H[i,18+s]
    for i in range(len(ti)):z[ti[i],1]+=tw[i]
    state=np.zeros(40);o=z.copy()
    for i in range(1,L):
        b=np.exp(-dt[i]/350.);c=np.exp(-dt[i]/500.);d=np.exp(-dt[i]/200.)
        for j in range(40):
            a=b if j<2 or 3<=j<13 else d if j==22 else c
            state[j]=a*(state[j]+z[i-1,j]);o[i,j]+=state[j]
    state[:]=0.
    for i in range(L-2,-1,-1):
        b=np.exp(-dt[i+1]/350.);c=np.exp(-dt[i+1]/500.);d=np.exp(-dt[i+1]/200.)
        for j in range(40):
            a=b if j<2 or 3<=j<13 else d if j==22 else c
            state[j]=a*(state[j]+z[i+1,j]);o[i,j]+=state[j]
    out=np.empty((L,11));mh=np.empty((L,6));chord=np.empty(L);X=features.copy()
    extra=np.empty((L,3));read=np.empty((L,5))
    for i in range(L):
        d=max(o[i,0],1e-30);m=max(o[i,2],1e-30)
        for j in range(10):out[i,j]=o[i,j+3]/d
        out[i,10]=features[i,6]/10.
        for j in range(6):
            v=o[i,j+13]/m;mh[i,j]=v if j<3 else v/(1.+v)
        for j in range(5):read[i,j]=o[i,j+24]/m
        chord[i]=max(0.,o[i,20]/max(o[i,21],1e-30)-1.)**.65
        X[i,4]=max(0.,X[i,4]+o[i,19]);X[i,7]=max(0.,X[i,7]+o[i,19])
        extra[i,0]=o[i,22];extra[i,1]=o[i,23]/m
        row=o[i];r0,r1,r2,r3,r4,r5,r6=row[29:36]
        ml=max(r0,r1,r2);mr=max(r4,r5,r6)
        e0=max(cost(max(0.,row[36]-max(ml,r3))),cost(max(0.,row[37]-mr)))
        e1=max(cost(max(0.,row[38]-ml)),cost(max(0.,row[39]-max(mr,r3))))
        extra[i,2]=np.sqrt(.5*(e0*e0+e1*e1))
    return X,chord,out,mh,read,o[:,0].copy(),o[:,1].copy(),hw,tw,extra


OUTPUTS=("instant","hand","ln","read","jack_axis","flow_axis","throughput",
         "complexity","coord_share","od_precision","stamina","capacity","cap_sust")


@njit(cache=True)
def evaluate(x,h,b,d,reading,tail,od,dt,mass,v,p_out):
    n=len(dt);a=np.empty((len(OUTPUTS),n));integral=np.zeros(3)
    j0=.10**v[4];f0=.10**v[10];ln0=.25**v[12]
    x0=.10**v[18];odr=od[0]**v[29]
    alpha=v[25];beta=v[26]*alpha
    stamina=sustained=0.
    for i in range(n):
        sync=d[i,8];ke=d[i,9]
        jz=v[0]*d[i,0]+v[1]*d[i,1]+v[2]*d[i,2]+v[3]*d[i,3]
        jz=max(0.,(jz+.10)**v[4]-j0)
        jk=jz*sync**(v[5]/ke)
        pz=v[6]*d[i,6]+v[7]*d[i,12]+v[8]*d[i,7]+v[9]*d[i,11]
        flow=max(0.,(pz+.10)**v[10]-f0)*sync**v[11]
        tr=tail[i,0]+(tail[i,1]*v[44]+tail[i,2]*v[45]+tail[i,3]*v[46])
        z=(x[i,9]*v[35]+x[i,10]*v[36]+x[i,11]*v[37]+tr*v[38])+(h[i,3]*v[39]+h[i,4]*v[40]+h[i,5]*v[41])
        z+=b[i,0]*v[42]+b[i,1]*v[43]
        ln=max(0.,(z+.25)**v[12]-ln0)
        sm=.05+(jk**v[13]+flow**v[13]+1.e-8)**(1./v[13])
        S=(sm**v[14]+(v[15]*ln)**v[14])**(1./v[14])
        read=0.
        for j in range(5):read+=reading[i,j]*v[47+j]
        mz=v[16]*d[i,4]+v[17]*(d[i,5]+.13*d[i,11])
        xp=max(0.,(mz+.10)**v[18]-x0)
        X=v[19]*(2.*np.tanh(.5*read))+v[20]*ln+v[21]*b[i,0]+xp
        xc=X+1.5;xx=xc*xc;t=sync**(v[22]/ke)*X/(X+S+v[23])*xx/(xx+(v[24]*jk)**2)
        q=v[27]*(t+1.e-6)**beta
        ins=((q*S**alpha+v[28]*S)*(1.+v[30]*np.tanh(read))+v[31]*d[i,7])*odr
        hand=(q*sm**alpha+v[28]*sm)*odr
        ins=(ins+1.e-12)**p_out
        hand=(hand+1.e-12)**p_out
        ln_pool=(ln+1.e-12)**p_out
        stamina+=-np.expm1(-dt[i]/20000.)*(ins*x[i,12]-stamina)
        cap=ins*(1.+v[32]*np.tanh(stamina/v[33]))
        sustained+=-np.expm1(-dt[i]/2000.)*(cap-sustained)
        a[0,i]=ins;a[1,i]=hand;a[2,i]=ln;a[3,i]=read;a[4,i]=jk;a[5,i]=flow;a[6,i]=S
        a[7,i]=X;a[8,i]=t;a[9,i]=odr;a[10,i]=stamina;a[11,i]=cap;a[12,i]=sustained
        integral[0]+=mass[i]*cap**v[52]
        integral[1]+=mass[i]*sustained**v[53]
        integral[2]+=mass[i]*ln_pool**v[54]
    cnt=mass.sum()
    for j in range(3):integral[j]=(integral[j]/cnt)**(1./v[52+j])
    r=(integral[0]*v[55]+integral[1]*v[56]+integral[2]*v[57])*cnt/(cnt+v[34])
    return a,integral,r


@njit(cache=True,nogil=True)
def field(cap,sust,ln,s,l):
    h=np.empty(len(cap))
    for i in range(len(cap)):
        x=np.log1p(cap[i]);h[i]=x+s*(np.log1p(sust[i])-x)+l*(np.log1p(ln[i])-x)
    return h


@njit(cache=True,inline="always")
def dose(r):
    # Taylor of -expm1(-y), y=min(r,40)/64, then six applications
    # of L(2y)=L(y)*(2-L(y)). The discarded exponential tail is <4.3e-18.
    # The fixed coefficients let LLVM vectorize the reduction.
    y=min(40.,r)*.015625
    p=-1./3628800.
    p=1./362880.+y*p
    p=-1./40320.+y*p
    p=1./5040.+y*p
    p=-1./720.+y*p
    p=1./120.+y*p
    p=-1./24.+y*p
    p=1./6.+y*p
    p=-.5+y*p
    a=y*(1.+y*p);z=1.-a
    for _ in range(6):a*=1.+z;z*=z
    return a,z


@njit(cache=True,fastmath={"reassoc","contract"},error_model="numpy",inline="never")
def sums(x,w,q):
    a=b=0.
    for j in range(len(x)):
        r=x[j]*q
        loss,live=dose(r)
        a+=w[j]*loss;b+=w[j]*(r*live if r<40. else 0.)
    return a,b


@njit(cache=True,nogil=True)
def clog_root(x,w,b,floor):
    p=LOSS/(1.-floor);t0=-np.log1p(-p)
    lo=np.inf;hi=-np.inf;mean=n=0.;m=0
    for i in range(len(x)):
        if w[i]>0.:
            lo=min(lo,x[i]);hi=max(hi,x[i]);n+=w[i];mean+=w[i]*x[i];m+=1
    assert n>0.
    if lo==hi:return lo
    origin=hi;quick=b*(hi-lo)<590.;od=np.empty(m if quick else 0);weights=np.empty_like(od)
    j=0;mean_odds=0.
    if quick:
        for i in range(len(x)):
            if w[i]>0.:
                od[j]=np.exp(b*(x[i]-origin));weights[j]=w[i];mean_odds+=weights[j]*od[j];j+=1
    a=min(hi,max(lo,mean/n))
    if quick:a=min(hi,max(a,origin+np.log(mean_odds/n)/b))
    # Sign bracketing alone does not exclude a Newton two-cycle (R100).
    for it in range(72):
        if quick:
            v,d=sums(od,weights,t0*np.exp(b*(origin-a)))
        else:
            v=d=0.
            for i in range(len(x)):
                if w[i]<=0.:continue
                r=np.exp(min(5.,b*(x[i]-a)+np.log(t0)));v+=w[i]*(-np.expm1(-r));d+=w[i]*r*np.exp(-r)
        v-=n*p
        step=v/max(b*d,1.e-300)
        if abs(v)<=2.e-15*n and abs(step)<=1.e-13:return a
        if v>0.:lo=a
        else:hi=a
        nxt=a+step
        a=nxt if it<12 and lo<nxt<hi else .5*(lo+hi)
    return a
