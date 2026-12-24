"""Python source ports of MToP df73a9d8. See SOURCE_MAP.json for provenance.

Research-use adaptation of MToP, copyright Yanchi Li. Cite MToP and the
individual algorithm papers when using these implementations. NumPy's random
stream and sklearn's k-means are NOT bit-identical to MATLAB implementations.
"""
import numpy as np
from sklearn.cluster import KMeans


def donors(rng, n, rows=None, number=3):
    rows = np.arange(n) if rows is None else np.asarray(rows)
    out = rng.integers(0,n,(len(rows),number))
    for j in range(number):
        bad = out[:,j] == rows
        if j:
            bad |= (out[:,j,None] == out[:,:j]).any(axis=1)
        while bad.any():
            out[bad,j] = rng.integers(0,n,bad.sum())
            bad = out[:,j] == rows
            if j:
                bad |= (out[:,j,None] == out[:,:j]).any(axis=1)
    return out


def crossover(rng, mutant, parent, cr):
    mask = rng.random(mutant.shape) > cr
    mask[np.arange(len(mask)),rng.integers(0,mutant.shape[1],len(mask))] = False
    return np.where(mask,parent,mutant)


def de_generation(rng, pop, factor=0.5, cr=0.9):
    a,b,c = donors(rng,len(pop)).T
    return np.clip(crossover(rng,pop[a]+factor*(pop[b]-pop[c]),pop,cr),0,1)


def ga_generation(rng, pop, mu_c=2, mu_m=5):
    n,d = pop.shape
    order = rng.permutation(n)
    p,q = pop[order[:n//2]], pop[order[n//2:]]
    u = rng.random(p.shape)
    beta = np.where(u<=0.5,(2*u)**(1/(mu_c+1)),(2*(1-u))**(-1/(mu_c+1)))
    beta *= rng.choice([-1,1],p.shape)
    beta[rng.random(p.shape)<0.5] = 1
    children = np.empty_like(pop)
    children[::2] = .5*((1+beta)*p+(1-beta)*q)
    children[1::2] = .5*((1+beta)*q+(1-beta)*p)
    mask = rng.random(children.shape) < 1/d
    values = children[mask]
    u = rng.random(len(values))
    # Polynomial mutation uses unbounded SBX offspring in the official helper.
    delta = np.empty_like(values)
    lo = u<=.5
    delta[lo] = (2*u[lo]+(1-2*u[lo])*(1-values[lo])**(mu_m+1))**(1/(mu_m+1))-1
    delta[~lo] = 1-(2*(1-u[~lo])+2*(u[~lo]-.5)*values[~lo]**(mu_m+1))**(1/(mu_m+1))
    children[mask] += delta
    return np.clip(children,0,1)


def elitist(pop, values, trial, trial_values):
    merged = np.concatenate((pop,trial))
    score = np.r_[values,trial_values]
    order = np.argsort(score,kind='stable')[:len(pop)]
    return merged[order],score[order]


def initialize(ctx, rng, n):
    pop = [rng.random((n,max(ctx.dims))) for _ in ctx.tasks]
    values = [ctx.evaluate(t,x) for t,x in enumerate(pop)]
    return pop,values


def ga(ctx,rng,n=50):
    pop,y = initialize(ctx,rng,n)
    while ctx.remaining:
        for t in range(len(pop)):
            off = ga_generation(rng,pop[t])
            value = ctx.evaluate(t,off)
            pop[t],y[t] = elitist(pop[t],y[t],off[:len(value)],value)


def de(ctx,rng,n=50):
    pop,y = initialize(ctx,rng,n)
    while ctx.remaining:
        for t in range(len(pop)):
            off = de_generation(rng,pop[t])
            value = ctx.evaluate(t,off)
            k = len(value)
            chosen = value <= y[t][:k]
            pop[t][:k][chosen] = off[:k][chosen]
            y[t][:k][chosen] = value[chosen]


def blkt_de(ctx,rng,n=50):
    pop,y = initialize(ctx,rng,n)
    max_d = min(ctx.dims)
    div_d = int(rng.integers(1,max_d+1))
    div_k = int(rng.integers(2,n//2+1))
    while ctx.remaining:
        blocks, metadata = [],[]
        for t,d in enumerate(ctx.dims):
            nb = (d+div_d-1)//div_d
            padded = np.pad(pop[t][:,:d],((0,0),(0,nb*div_d-d)))
            blocks.append(padded.reshape(n*nb,div_d))
            metadata.extend((t,i,s,min(s+div_d,d)) for i in range(n) for s in range(0,d,div_d))
        blocks = np.concatenate(blocks)
        # MATLAB kmeans defaults: squared Euclidean, kmeans++, one start,
        # max 100 iterations. Numerical/random-start differences are documented.
        labels = KMeans(n_clusters=div_k,n_init=1,max_iter=100,tol=1e-4,
                        random_state=int(rng.integers(0,2**31-1))).fit_predict(blocks)
        changed = blocks.copy()
        for group in range(div_k):
            ids = np.flatnonzero(labels == group)
            if len(ids)<4:
                continue
            a,b,c = donors(rng,len(ids)).T
            v = np.clip(blocks[ids[a]]+.5*(blocks[ids[b]]-blocks[ids[c]]),0,1)
            changed[ids] = crossover(rng,v,blocks[ids],.7)
        transfer = [p.copy() for p in pop]
        for row,(t,i,s,e) in enumerate(metadata):
            transfer[t][i,s:e] = changed[row,:e-s]
        success = []
        for t in range(len(pop)):
            local = de_generation(rng,pop[t],.5,.7)
            pool = np.concatenate((local,transfer[t]))
            off = pool[rng.permutation(2*n)[:n]]
            old = ctx.tasks[t].best
            v = ctx.evaluate(t,off)
            # MToP's min_FP chooses the NEW candidate first on an exact tie.
            success.append(len(v)>0 and v.min()<=old)
            pop[t],y[t] = elitist(pop[t],y[t],off[:len(v)],v)
        if not any(success):
            div_d = int(rng.integers(1,max_d+1))
            div_k = int(rng.integers(2,n//2+1))
        elif not all(success):
            div_d = min(max_d,max(1,int(rng.integers(div_d-1,div_d+2))))
            div_k = min(n//2,max(2,int(rng.integers(div_k-1,div_k+2))))


class CMAState:
    def __init__(self,rng,d,n):
        self.d,self.n = d,n
        self.mu = (n+1)//2
        self.w = np.log(self.mu+.5)-np.log(np.arange(1,self.mu+1))
        self.w /= self.w.sum()
        self.eff = 1/(self.w@self.w)
        self.cs = (self.eff+2)/(d+self.eff+5)
        self.damp = 1+self.cs+2*max(np.sqrt((self.eff-1)/(d+1))-1,0)
        self.cc = (4+self.eff/d)/(4+d+2*self.eff/d)
        self.c1 = 2/((d+1.3)**2+self.eff)
        self.cmu = min(1-self.c1,2*(self.eff-2+1/self.eff)/((d+2)**2+self.eff))
        self.mean = rng.random(d)
        self.ps,self.pc = np.zeros(d),np.zeros(d)
        self.B,self.C,self.inv = np.eye(d),np.eye(d),np.eye(d)
        self.D,self.sigma = np.ones(d),.3
        self.fe,self.eigen_fe = 0,0
        self.chi = np.sqrt(d)*(1-1/(4*d)+1/(21*d*d))

    def sample(self,rng):
        return self.mean+self.sigma*((rng.normal(size=(self.n,self.d))*self.D)@self.B.T)

    def update(self,x,y):
        # Objective evaluates clipped points; distribution and covariance use
        # original (unclipped) samples, with the original squared violation rank.
        penalty = np.square(x-np.clip(x,0,1)).sum(axis=1)*max(1,float(np.max(np.abs(y))))
        selected = x[np.argsort(y+penalty,kind='stable')[:self.mu]]
        old = self.mean.copy()
        self.mean = self.w@selected
        shift = (self.mean-old)/self.sigma
        self.fe += len(x)
        self.ps = (1-self.cs)*self.ps+np.sqrt(self.cs*(2-self.cs)*self.eff)*(self.inv@shift)
        h = np.linalg.norm(self.ps)/np.sqrt(1-(1-self.cs)**(2*self.fe/self.n))/self.chi < 1.4+2/(self.d+1)
        self.pc = (1-self.cc)*self.pc+float(h)*np.sqrt(self.cc*(2-self.cc)*self.eff)*shift
        art = (selected-old)/self.sigma
        delta = (1-float(h))*self.cc*(2-self.cc)
        self.C = (1-self.c1-self.cmu)*self.C+self.c1*(np.outer(self.pc,self.pc)+delta*self.C)+self.cmu*((art.T*self.w)@art)
        self.sigma *= np.exp(self.cs/self.damp*(np.linalg.norm(self.ps)/self.chi-1))
        if self.fe-self.eigen_fe > self.n/(self.c1+self.cmu)/self.d/10:
            self.eigen_fe = self.fe
            self.C = np.triu(self.C)+np.triu(self.C,1).T
            eigen,self.B = np.linalg.eigh(self.C)
            if eigen.min()<=0:
                self.B,self.D,self.C = np.eye(self.d),np.ones(self.d),np.eye(self.d)
            else:
                self.D = np.sqrt(eigen)
            self.inv = (self.B/self.D)@self.B.T


def cma_es(ctx,rng,n=50):
    states = [CMAState(rng,d,n) for d in ctx.dims]
    while ctx.remaining:
        for t,state in enumerate(states):
            x = state.sample(rng)
            y = ctx.evaluate(t,x)
            if len(y)==n:
                state.update(x,y)


ALGORITHMS = {'GA':ga,'DE':de,'CMA-ES':cma_es,'BLKT-DE':blkt_de}
