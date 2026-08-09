features = LSE

--------
cmpxchg al, bl
cmpxchg ch, dl
cmpxchg ax, bp
cmpxchg dx, bx
lock cmpxchg byte [rdi], bl
cmpxchg byte [rdi + 1], dl
lock cmpxchg word [rdi + 2], bx
cmpxchg word [rdi + 4], cx
hlt
