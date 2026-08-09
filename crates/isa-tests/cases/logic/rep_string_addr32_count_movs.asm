; In 64-bit mode, 67h changes REP string count from RCX to ECX.
; Covers a32 rep movsb/stosb/lodsb.

[init.map]
0x10000000 = rw, 4096
0x10002000 = rw, 4096
0x10004000 = rw, 4096
0x10006000 = rw, 4096

[init.mem]
0x10000ffe = 4d
0x10000fff = 55
0x10006ffe = 7c
0x10006fff = 66

[init.reg]
r15 = 0x10000ffe
r14 = 0x10002ffe
r13 = 0x10004ffe
r12 = 0x10006ffe

[expect.reg]
r8  = 0x0000000100000000
r9  = 0x0000000000ff0fff
r10 = 0x0000000000ee0fff
r11 = 0
rbx = 0x10000fff
rbp = 0x10002fff
rdx = 0
r13 = 0x10004fff
rax = 0x112233445566777c
rcx = 0
rsi = 0x10006fff

[expect.mem]
0x10002ffe = 4d
0x10004ffe = 5a

--------
cld

; ECX=0, RCX high32!=0: must do zero iterations and must not fault.
mov rcx, 0x0000000100000000
mov esi, 0x00ff0fff
mov edi, 0x00ee0fff
a32 rep movsb
mov r8, rcx
mov r9, rsi
mov r10, rdi

; ECX=1, RCX high32!=0: must execute exactly one iteration and then stop.
mov rcx, 0x0000000100000001
mov rsi, r15
mov rdi, r14
a32 rep movsb
mov r11, rcx
mov rbx, rsi
mov rbp, rdi

mov rcx, 0x0000000100000001
mov rdi, r13
mov al, 0x5a
a32 rep stosb
mov rdx, rcx
mov r13, rdi

mov rcx, 0x0000000100000001
mov rsi, r12
mov rax, 0x1122334455667700
a32 rep lodsb

hlt
