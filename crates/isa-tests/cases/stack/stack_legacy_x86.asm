; Test newly added 16-bit / 32-bit stack-width operations in x86 mode.
; Covers: push_r16, pop_r16, push_r32, pop_r32,
;         push_imm16, pushd_imm32, pushw_imm8, pushd_imm8

@guest_mode x86
@stack

[init.reg]
rsp = 0x10001000

[expect.reg]
rax = 0x0000000089AB1357
rbx = 0x00000000FFFFFFFD
rcx = 0x000000002468ACE0
rdx = 0x0000000089ABCDEF
rsi = 0x0000000000001234
rdi = 0x000000000000FFFE
rsp = 0x0000000010001000

--------
mov ax, 0x1234
push ax
pop si

mov eax, 0x89ABCDEF
push eax
pop edx

push word 0x1357
pop ax

push dword 0x2468ACE0
pop ecx

o16 push byte -2
pop di

push byte -3
pop ebx

hlt
