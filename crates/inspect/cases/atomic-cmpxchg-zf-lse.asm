features = LSE
--------
mov eax, r12d
mov esi, 0x55667788
xor r10d, r10d
lock cmpxchg dword [rax + 4], esi
setz r10b
hlt
