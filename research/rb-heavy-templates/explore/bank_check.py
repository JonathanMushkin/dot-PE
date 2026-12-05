import json, sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/projects/barakz/jonatahm/dot-pe-future-rbheavy')
from cogwheel.data import EventData
from dot_pe import config
from dot_pe.waveform_banks import get_waveform
from dot_pe.utils import waveform_generator_from_config
rows=json.load(open('/home/projects/barakz/jonatahm/dot-pe-future-rbfix/artifacts/research/rb-reference-time/e1_solution/rows_GW231102_052214.json'))
kw=json.load(open(rows['rundir']+'/run_kwargs.json'))
s=pd.read_feather(rows['rundir']+'/samples.feather')
ed=EventData.gaussian_noise("", **config.EVENT_DATA_KWARGS, seed=1)
for name in ['drawn_13','drawn_14','drawn_5','drawn_6','drawn_18']:
    x=rows['rows'][name]; bid=int(str(x['bank_id']).split('_')[-1]); bf=kw['bank_folder'][bid]
    cfg=json.load(open(bf+'/bank_config.json')); wfg=waveform_generator_from_config(ed,cfg)
    bank=pd.read_feather(bf+'/intrinsic_sample_bank.feather'); i=x['i']; bs=cfg['blocksize']
    amp=np.load(f"{bf}/waveforms/amplitudes_block_{i//bs}.npy", mmap_mode='r')[i%bs]
    ph=np.load(f"{bf}/waveforms/phase_block_{i//bs}.npy", mmap_mode='r')[i%bs]
    a2,p2=get_waveform(wfg, bank.iloc[i].to_dict(), np.array(cfg['fbin']))
    h1=amp*np.exp(1j*ph); h2=a2*np.exp(1j*p2)
    rel=np.abs(h1-h2).max()/np.abs(h2).max()
    print(name, bf.split('/')[-1], 'max rel diff stored vs fresh', f"{rel:.2e}", 'row vs bank m1', s.loc[x['idx'],'m1'], bank.iloc[i]['m1'])
