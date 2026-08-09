--------
ucomiss xmm0, [rax]
setb al
ucomiss xmm1, xmm1
sete al
comiss xmm2, [rax]
setp al
ucomisd xmm3, [rax]
setb al
comisd xmm4, xmm5
setp al
cvtsi2ss xmm6, ecx
cvtsi2ss xmm7, dword [rax]
cvtsi2ss xmm8, rdx
cvtsi2ss xmm9, qword [rax]
cvtsi2sd xmm10, ecx
cvtsi2sd xmm11, dword [rax]
cvtsi2sd xmm12, rdx
cvtsi2sd xmm13, qword [rax]
hlt
