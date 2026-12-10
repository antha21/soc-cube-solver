"""One-factor controls keep the V4 cold-process protocol fixed."""
PROFILES=('full','no_prepass','tt512','forward_tree','fp32','no_beam_join','no_boundary','forward_beam','wide_8192')
def add_v4_args(parser):
    parser.add_argument('--v4-profile',choices=PROFILES,default='full')
    parser.add_argument('--v4-prepass',type=float,default=2.)
    parser.add_argument('--v4-beam-seconds',type=float,default=8.75)
    parser.add_argument('--v4-tt-mib',type=int,default=2048)
def settings(cfg):
    profile=cfg.get('v4_profile','full')
    if profile not in PROFILES:
        raise ValueError('unknown V4 profile')
    pre=float(cfg.get('v4_prepass',2.))
    beam=float(cfg.get('v4_beam_seconds',8.75))
    tt=int(cfg.get('v4_tt_mib',2048))
    if not 0<=pre<=2 or not 0<=beam<=9 or not 0<=tt<=2048:
        raise ValueError('invalid V4 stage budgets or TT capacity')
    return dict(pre=0. if profile=='no_prepass' else pre,beam=beam,tt_mib=512 if profile=='tt512' else tt,
                fp16=profile!='fp32',join=profile!='no_beam_join',boundary=profile!='no_boundary',
                inverse=profile!='forward_tree',back_depth=0 if profile=='forward_beam' else 14,
                width=8192 if profile=='wide_8192' else int(cfg.get('v3_width',32768)))
