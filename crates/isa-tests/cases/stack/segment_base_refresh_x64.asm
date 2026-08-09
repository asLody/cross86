; FS selector writes must refresh the effective FS base before the next block.
; Covers:
;   mov fs, r16
;   pop fs
;   fs-relative loads after selector changes

@stack

[init.reg]
rbx = 0x10010000
rsp = 0x10001000

[init.map]
0x10010000 = rw, 4096

[init.segbase]
fs:0x1357 = 0x20
fs:0x2468 = 0x40

[init.mem]
0x10010020 = u64:0x1122334455667788
0x10010040 = u64:0x8877665544332211

[expect.reg]
rsp = 0x0000000010001000
fs = 0x0000000000002468
fs_base = 0x0000000000000040
rax = 0x1122334455667788
rcx = 0x8877665544332211

--------
mov eax, 0x1357
mov fs, ax
mov rax, [fs:rbx]

push 0x2468
pop fs
mov rcx, [fs:rbx]

hlt
