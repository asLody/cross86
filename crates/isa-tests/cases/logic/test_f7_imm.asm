; Test F7-group TEST imm32 forms.
; Covers: test_rm32_imm32_f7r1, test_rm64_imm32_f7r1

[init.reg]
rbx = 0
rcx = 0

[expect.reg]
rbx = 1
rcx = 1

--------
mov eax, 0x00008000
test eax, 0x0000F000
setnz bl

mov rax, 0xFFFFFFFF00000000
test rax, 0x80000000
sets cl

hlt
