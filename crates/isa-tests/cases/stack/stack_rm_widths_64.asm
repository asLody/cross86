; Test 16-bit / 32-bit rm memory stack forms in x86 mode.
; Covers: push_rm16, pop_rm16, push_rm32, pop_rm32

@guest_mode x86
@stack

[init.reg]
rbx = 0x10000040
rcx = 0x10000044
rdx = 0x10000048
rsi = 0x1000004C
rsp = 0x10001000

[init.mem]
0x10000040 = 78 56
0x10000048 = EF CD AB 89

[expect.reg]
rsp = 0x0000000010001000

[expect.mem]
0x10000044 = 78 56
0x1000004C = EF CD AB 89

--------
push word [ebx]
pop word [ecx]

push dword [edx]
pop dword [esi]

hlt
