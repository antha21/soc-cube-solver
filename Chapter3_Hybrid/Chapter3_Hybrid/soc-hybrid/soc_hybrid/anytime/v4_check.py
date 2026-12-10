"""Verify the proof segments in order and transport the final solution to the input."""
from states import verify
from v4_core import inverse_state,inverse_word

def check_stages(core,row,partial,independent):
    from check_certificate import check
    from v4_core import V4Core
    if not isinstance(core,V4Core):
        raise ValueError('V4 evidence requires the matching core')
    raw=bytes.fromhex(row['state'])
    p=row['proof']
    parts=p['segments']
    if [s['stage'] for s in parts] not in (['prepass'],['prepass','main']):
        raise ValueError('invalid V4 segments')
    lower=None
    word=None
    for i,segment in enumerate(parts):
        cert=segment['certificate']
        meta=cert['perimeter']
        if meta['format']!='SOC-V4-prefix2':
            raise ValueError('incorrect segment format')
        core.configure(meta['tt_mib'],meta['filter_enabled'])
        direction=segment['orientation']
        if direction not in ('forward','inverse') or (i==0 and direction!='forward'):
            raise ValueError('invalid search orientation')
        state=inverse_state(raw) if direction=='inverse' else raw
        if i:
            if lower is None or (word is not None and lower==len(word)):
                raise ValueError('unnecessary continuation')
            probe=p['orientation_probe']
            if probe['bound']!=lower or probe['selected']!=direction:
                raise ValueError('orientation decision mismatch')
            if core.orientation(raw,lower,probe['prefixes'] is not None)!=probe:
                raise ValueError('orientation probes differ')
            if word is not None and (cert['initial_incumbent'] is None or len(cert['initial_incumbent'])>len(word)):
                raise ValueError('lost incumbent')
        check(core,dict(state=state.hex(),proof=cert),partial,independent,prior_lower=lower)
        lower=cert['lower']
        word=inverse_word(cert['solution']) if direction=='inverse' else cert['solution']
        if word is not None:
            verify(raw,word)
    if len(parts)==1 and (p['orientation_probe'] is not None or not parts[0]['certificate']['optimal']):
        raise ValueError('invalid pre-pass termination')
    upper=len(word) if word is not None else None
    expected=dict(lower=lower,upper=upper,solution=word,optimal=upper is not None and lower==upper)
    if any(p[k]!=v or row.get(k,v)!=v for k,v in expected.items()):
        raise ValueError('invalid composite interval')
