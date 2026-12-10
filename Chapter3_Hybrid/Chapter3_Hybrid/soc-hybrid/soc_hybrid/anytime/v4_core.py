"""V4 reuses the pinned V3 tables and keeps inverse traversal out of the metric."""
import ctypes as C
from bidir import inverse_matrix
from v3_core import V3Core

def inverse_state(raw):
    return inverse_matrix(raw).tobytes()

def inverse_word(word):
    if word is None:
        return None
    suffix = {"": "'", "'": "", "2": "2"}
    return [move[0]+suffix[move[1:]] for move in reversed(word)]

class V4Core(V3Core):
    def __init__(self,pdb,balls,radius,threads,filters):
        super().__init__(pdb,balls,radius,threads,filters,tt_mib=0,v4=True)
        self.api.configure_v4.argtypes=[C.c_void_p,C.c_uint,C.c_int]
        self.api.probe_v4.argtypes=[C.c_void_p,C.c_void_p,C.c_void_p,C.c_char_p,C.c_int,C.POINTER(C.c_int)]
        self.perimeter.update(format='SOC-V4-prefix2',filter_enabled=True)
        self.configure(0,True)

    def configure(self,mib,filter_enabled=True):
        if not 0<=mib<=2048:
            raise ValueError('TT size must be in [0,2048] MiB')
        if self.api.configure_v4(self.aux,mib,int(filter_enabled))<0:
            raise RuntimeError(self.api.last_error().decode())
        self.perimeter.update(tt_mib=mib,filter_enabled=filter_enabled)

    def orientation(self,raw,bound,enabled=True):
        if not enabled or bound<2:
            return dict(bound=bound,selected='forward',prefixes=None)
        counts=(C.c_int*6)()
        if self.api.probe_v4(self.ptr,self.ball,self.aux,raw,bound,counts)<0:
            raise ValueError('invalid orientation probe')
        rows=[list(counts[:3]),list(counts[3:])]
        if any(row[0]!=243 for row in rows):
            raise RuntimeError('incomplete two-move coverage')
        # Compare open counts first, then total remaining heuristic slack.
        selected='inverse' if rows[1][1:]<rows[0][1:] else 'forward'
        return dict(bound=bound,selected=selected,prefixes=rows)

def contours(proof):
    if proof.get('format')=='SOC-anytime-v4':
        return [row for part in proof['segments'] for row in part['certificate']['contours']]
    return proof.get('contours',[])
