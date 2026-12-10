"""Shared CUDA and native V3 configuration."""
from exact import BASE

def add_v3_args(parser):
    parser.add_argument('--v3-width',type=int,default=32768)
    parser.add_argument('--eval-chunk',type=int,default=8192)
    parser.add_argument('--tt-mib',type=int,default=512)
    parser.add_argument('--stage1-seconds',type=float,default=22.)
    parser.add_argument('--transport-seconds',type=float,default=0.)
    parser.add_argument('--phase-seconds',type=float,default=4.)
    parser.add_argument('--warm-seconds',type=float,default=4.)
    parser.add_argument('--boundary-dir',default=str(BASE/'boundary-cache'))
