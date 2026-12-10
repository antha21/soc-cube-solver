"""Independent sticker replay: integer geometry, no env-v2 move tables."""
FACES = {'U': (1, 1), 'D': (1, -1), 'R': (0, 1), 'L': (0, -1), 'F': (2, 1), 'B': (2, -1)}
def identity():
    out = []
    for axis in range(3):
        for sign in (-1, 1):
            for a in (-1, 0, 1):
                for b in (-1, 0, 1):
                    p, n = [0]*3, [0]*3
                    p[axis] = n[axis] = sign
                    p[(axis+1)%3], p[(axis+2)%3] = a, b
                    out.append((tuple(p), tuple(n)))
    return out

def rotate(v, axis, sign):
    w = list(v); i, j = (axis+1)%3, (axis+2)%3
    w[i], w[j] = -sign*v[j], sign*v[i]
    return tuple(w)

def replay(scramble, solution):
    state = identity(); omega = 0
    for m in list(scramble) + list(solution):
        if m not in [f+s for f in FACES for s in ('', '2', "'")]:
            raise ValueError('Invalid move '+repr(m))
        axis, sign = FACES[m[0]]
        turns = 2 if m.endswith('2') else 3 if m.endswith("'") else 1
        if m[0] == 'U': omega = (omega + turns) % 4
        for _ in range(turns):
            state = [(rotate(p,axis,sign), rotate(n,axis,sign)) if p[axis]==sign else (p,n) for p,n in state]
    return {'stickers_solved': state == identity(), 'u_center': omega,
            'passed': state == identity() and omega == 0}
