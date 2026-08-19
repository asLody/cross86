; A successful x87 copy-push immediately popped from ST0 has no stack-state
; effect beyond clearing C1.

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 32

[expect.mem]
0x10000000 = 00 00 00 00 00 00 F0 3F

--------
fld1
fld st0
fstp st0
fstp qword [rdi]
hlt
