from exact import BASE

def add_v2_args(parser):
    parser.add_argument('--ball-dir',default=str(BASE/'balls'))
    parser.add_argument('--ball-radius',type=int,choices=range(8),default=7)
    parser.add_argument('--omp-threads',type=int,choices=range(1,19),default=8)
    parser.add_argument('--bidir-width',type=int,choices=range(1,16385),metavar='1..16384',default=16384)
    parser.add_argument('--bidir-depth',type=int,choices=range(1,15),default=14)
    parser.add_argument('--beam-fraction',type=float,default=.5)
