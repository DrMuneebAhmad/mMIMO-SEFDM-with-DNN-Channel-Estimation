"""Independent verification of an adaptive SEFDM concept demo inspired by Ahmad et al.
IEEE Internet of Things Journal (2025), DOI: 10.1109/JIOT.2025.3554763.
Sample-domain detector, Monte Carlo, and analytic-policy checks.
"""
from pathlib import Path
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import csv
import json
import numpy as np
from scipy.io import loadmat
from scipy.special import erf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/'results'
if not (RESULTS/'adaptive_sefdm_results.mat').exists():
    RESULTS=ROOT/'results_octave'


def alphabet(u,v,m):
    q=int(np.sqrt(m))
    ar=np.floor(q*u).astype(int).clip(0,q-1)
    ai=np.floor(q*v).astype(int).clip(0,q-1)
    return ((2*ar-q+1)+1j*(2*ai-q+1))/np.sqrt(2*(m-1)/3),ar+q*ai


def decisions(x,m):
    q=int(np.sqrt(m));scale=np.sqrt(2*(m-1)/3)
    a=np.floor((x.real*scale+q-1)/2+.5).astype(int).clip(0,q-1)
    b=np.floor((x.imag*scale+q-1)/2+.5).astype(int).clip(0,q-1)
    return a+q*b


def basis(alpha,c):
    return np.exp(2j*np.pi*alpha*np.arange(int(c['samples']))[:,None]*np.arange(int(c['subcarriers']))[None,:]/c['samples'])/np.sqrt(c['samples'])


def sample_detector(f,s,noise,h,he,variance):
    # Operate on full received time samples and solve the KxK normal equations directly.
    y=h[None,:]*(f@s)+np.sqrt(variance)*noise
    gram=f.conj().T@f
    hh=abs(he)**2
    matrices=hh[:,None,None]*gram[None,:,:]+variance*np.eye(len(gram))[None,:,:]
    rhs=(he.conj()[None,:]*(f.conj().T@y)).T
    raw=np.linalg.solve(matrices,rhs[:,:,None])[:,:,0].T
    response=np.diagonal(np.linalg.solve(matrices,np.broadcast_to(gram,matrices.shape)),axis1=1,axis2=2).T*hh[None,:]
    return raw/response.real


def quantize(snr,c):
    db=10*np.log10(np.maximum(snr,np.finfo(float).tiny))
    index=np.floor((db-c['feedback_min_db'])/c['feedback_step_db']).clip(0,int(c['feedback_levels'])-1)
    return c['feedback_min_db']+index*c['feedback_step_db']


def select_mode(db,allowed,modes):
    selected=np.full(len(db),-1,int)
    for k in sorted(allowed,key=lambda k:-modes['nominal_loading'][k]):
        mask=(selected<0)&(db>=modes['snr_threshold_db'][k])
        selected[mask]=k
    return selected


def analytic_exact_policy(mean_db,modes):
    finite=np.unique(modes['snr_threshold_db'][np.isfinite(modes['snr_threshold_db'])])
    last_rate=0.;mean=0.
    for threshold in finite:
        admissible=modes['snr_threshold_db']<=threshold
        rate=np.max(modes['nominal_loading'][admissible])
        increment=rate-last_rate
        if increment>0:
            # |h|^2 is chi-square(1), so P(gamma >= t)=1-erf(sqrt(t/(2*mean_gamma))).
            probability=1-erf(np.sqrt(10.**(threshold/10)/(2*10.**(mean_db/10))))
            mean+=increment*probability
            last_rate=rate
    return mean


def main():
    o=loadmat(RESULTS/'adaptive_sefdm_results.mat',simplify_cells=True)['out']
    fx=loadmat(RESULTS/'detector_fixtures.mat',simplify_cells=True)['fixture']
    c=o['config'];m=o['modes'];d=o['fading']
    (ROOT/'validation').mkdir(exist_ok=True)
    maximum=0.;decision_difference=0
    for j,snr in enumerate(fx['snr_db']):
        variance=10.**(-snr/10)
        he=fx['h']+np.sqrt(variance/c['pilot_observations'])*fx['pilot_noise']
        for k,(alpha,order) in enumerate(zip(m['alpha'],m['order'])):
            f=basis(alpha,c);s,_=alphabet(fx['uniform_real'],fx['uniform_imag'],int(order))
            predicted=sample_detector(f,s,fx['sample_noise'],fx['h'],he,variance)
            native=fx['soft'][:,:,j,k]
            maximum=max(maximum,float(np.max(abs(predicted-native))))
            decision_difference+=int(np.count_nonzero(decisions(predicted,order)!=decisions(native,order)))
    assert maximum<1e-9,maximum
    assert decision_difference==0
    analytic=np.array([analytic_exact_policy(db,m) for db in d['mean_snr_db']])
    az=(d['mean_nominal_loading'][:,3]-analytic)/d['loading_standard_error'][:,3]
    assert np.max(abs(az))<4,az
    assert o['gram_identity_error']<1e-12
    n=18000; rng=np.random.default_rng(41003)
    h=abs(rng.normal(size=n))*np.exp(2j*np.pi*rng.random(n))
    pilot_noise=(rng.normal(size=n)+1j*rng.normal(size=n))/np.sqrt(2)
    u,v=rng.random((int(c['subcarriers']),n)),rng.random((int(c['subcarriers']),n))
    noise=(rng.normal(size=(int(c['samples']),n))+1j*rng.normal(size=(int(c['samples']),n)))/np.sqrt(2)
    const={int(q):alphabet(u,v,int(q)) for q in c['qam']}
    allowed=[np.flatnonzero(np.isclose(m['alpha'],1)),np.flatnonzero(np.isclose(m['alpha'],.8)),np.arange(len(m['alpha'])),np.arange(len(m['alpha']))]
    rows=[];max_loading_z=0.;max_ser_z=0.
    for j,mean_db in enumerate(d['mean_snr_db']):
        variance=10.**(-mean_db/10)
        he=h+np.sqrt(variance/c['pilot_observations'])*pilot_noise
        radius=np.sqrt(-np.log(c['pilot_confidence_failure_probability'])*variance/c['pilot_observations'])
        conservative=quantize(np.maximum(abs(he)-radius,0)**2/variance,c)
        exact=quantize(abs(h)**2/variance,c)
        for p,ids in enumerate(allowed):
            chosen=select_mode(exact if p==3 else conservative,ids,m)
            active=chosen>=0;error=np.zeros(n);nominal=np.zeros(n)
            for k in ids:
                block=np.flatnonzero(chosen==k)
                if not len(block):continue
                order=int(m['order'][k]);s,labels=const[order];f=basis(m['alpha'][k],c)
                for start in range(0,len(block),1000):
                    b=block[start:start+1000]
                    soft=sample_detector(f,s[:,b],noise[:,b],h[b],he[b],variance)
                    error[b]=np.sum(decisions(soft,order)!=labels[:,b],axis=0)
                nominal[block]=m['nominal_loading'][k]
            mean=nominal.mean();mean_se=nominal.std(ddof=1)/np.sqrt(n)
            ser=error.sum()/(c['subcarriers']*active.sum())
            ser_se=(error/c['subcarriers']-ser*active).std(ddof=1)/np.sqrt(n)/active.mean()
            rate_z=(mean-d['mean_nominal_loading'][j,p])/np.hypot(mean_se,d['loading_standard_error'][j,p])
            error_z=(ser-d['ser'][j,p])/np.hypot(ser_se,d['ser_standard_error'][j,p])
            max_loading_z=max(max_loading_z,abs(float(rate_z)))
            max_ser_z=max(max_ser_z,abs(float(error_z)))
            rows.append({'mean_snr_db':mean_db,'scheme':d['scheme_names'][p],
                         'python_nominal_loading':mean,'octave_nominal_loading':d['mean_nominal_loading'][j,p],
                         'loading_difference_standard_errors':rate_z,'python_ser':ser,'octave_ser':d['ser'][j,p],
                         'ser_difference_standard_errors':error_z,'python_outage':1-active.mean()})
        print(f'Independent mean Es/N0 {mean_db:g} dB complete.',flush=True)
    assert max_loading_z<4,max_loading_z
    assert max_ser_z<4,max_ser_z
    assert np.all(d['ser'][:,:3]+1.96*d['ser_standard_error'][:,:3]<c['target_ser'])
    assert np.all(d['mean_nominal_loading'][:,2]>=d['mean_nominal_loading'][:,0]-1e-12)
    assert np.all(d['mean_nominal_loading'][:,2]>=d['mean_nominal_loading'][:,1]-1e-12)
    with (ROOT/'validation/independent_monte_carlo.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    summary={'sample_domain_fixture_max_abs_error':maximum,'fixture_cases':16*4*8,
             'fixture_symbol_decision_disagreements':decision_difference,
             'exact_selection_nominal_loading_theory':analytic.tolist(),
             'exact_selection_theory_difference_standard_errors':az.tolist(),
             'independent_fading_blocks':n,'main_fading_blocks':int(c['n_test']),
             'max_independent_loading_difference_standard_errors':max_loading_z,
             'max_independent_ser_difference_standard_errors':max_ser_z,
             'max_pilot_policies_ser':float(np.max(d['ser'][:,:3])),
             'pilot_policies_ser_target':float(c['target_ser']),
             'main_mean_channel_power':float(o['sample_channel_power']),
             'runtime':'MATLAB-compatible code executed in GNU Octave 9.4.0; independent NumPy/SciPy sample-domain verification. Native MATLAB not executed.'}
    (ROOT/'validation/FINAL_VALIDATION.json').write_text(json.dumps(summary,indent=2))
    make_plots(o)
    print(json.dumps(summary,indent=2))


def make_plots(o):
    destination=ROOT/'figures';destination.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    c=o['config'];m=o['modes'];a=o['calibration'];d=o['fading']
    colors=['#3458a4','#087e8b','#dc8e1c','#a94f75'];markers=['o','s','D','^']
    fig,axes=plt.subplots(1,2,figsize=(11.3,4.8),layout='constrained')
    for panel,(ax,q) in enumerate(zip(axes,c['qam'])):
        for ai,alpha in enumerate(c['alpha']):
            k=ai*len(c['qam'])+panel
            keep=a['error_counts'][:,k]>=20
            label=f'α = {alpha:g}'+(' (OFDM)' if alpha==1 else '')
            ax.semilogy(a['snr_db'][keep],a['ser'][keep,k],color=colors[ai],marker=markers[ai],lw=1.5,ms=8,markevery=2,label=label)
        ax.axhline(c['target_ser'],color='#475569',ls='--',lw=1.1,label='SER target = 0.05')
        ax.set(xlabel='Received Es/N0 (dB)',ylabel='Symbol error rate',title=f'{int(q)}-QAM',xlim=(0,36),ylim=(1e-4,1))
        ax.grid(True,which='both',alpha=.18);ax.legend(fontsize=9,loc='upper right')
    fig.suptitle('Compression increases ICI: same energy, pilots, and LMMSE detector',fontsize=13,weight='bold')
    fig.supxlabel('Only points with at least 20 symbol errors are shown; curves use noisy pilot CSI.',fontsize=9,color='#475569')
    for ext in ['png','pdf']:fig.savefig(destination/f'paper4_compression_ser.{ext}',dpi=200)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.9),layout='constrained')
    labels=['OFDM: adapt M','Fixed α = 0.8: adapt M','Joint α/M: pilot CSI','Joint α/M: exact selection CSI']
    for p in range(4):
        x=d['mean_snr_db'];value=d['mean_nominal_loading'][:,p];se=d['loading_standard_error'][:,p]
        axes[0].fill_between(x,value-1.96*se,value+1.96*se,color=colors[p],alpha=.12,linewidth=0)
        axes[0].plot(x,value,color=colors[p],marker=markers[p],ms=8,lw=1.5,ls='--' if p==3 else '-',label=labels[p])
        value=d['ser'][:,p];se=d['ser_standard_error'][:,p]
        axes[1].fill_between(x,np.maximum(0,value-1.96*se),value+1.96*se,color=colors[p],alpha=.12,linewidth=0)
        axes[1].plot(x,value,color=colors[p],marker=markers[p],ms=8,lw=1.5,ls='--' if p==3 else '-')
    axes[0].set(xlabel='Mean Es/N0 (dB)',ylabel='Mean nominal data loading (bits/s/Hz)',title='Loading averaged over all fading blocks',ylim=(0,None))
    axes[1].axhline(c['target_ser'],color='#475569',ls=':',lw=1.3,label='SER target = 0.05')
    axes[1].set(xlabel='Mean Es/N0 (dB)',ylabel='SER among transmitted symbols',title='Held-out reliability check',ylim=(0,.055))
    axes[0].legend(fontsize=8.5,loc='upper left');axes[1].legend(fontsize=9,loc='upper right')
    for ax in axes:ax.grid(True,alpha=.18);ax.set_xticks(d['mean_snr_db'])
    fig.suptitle('Channel-adaptive compression and modulation under Nakagami-m fading (m = 0.5)',fontsize=12.5,weight='bold')
    fig.supxlabel('Outages contribute zero loading. Nominal allocation bandwidth is used; pilot/feedback overhead is excluded.',fontsize=9,color='#475569')
    for ext in ['png','pdf']:fig.savefig(destination/f'paper4_adaptive_loading.{ext}',dpi=200)
    plt.close(fig)


if __name__=='__main__':main()
