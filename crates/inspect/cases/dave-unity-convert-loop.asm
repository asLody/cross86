features = LSE RCPC RCPC2 FRINTTS
tso = relaxed
--------
.loop:
movaps xmm0, xmm2
movaps xmm1, xmm2
mulss xmm0, dword [rdx]
mulss xmm1, dword [rdx+r13*4]
cvttss2si eax, xmm0
cvttss2si ecx, xmm1
mov dword [rsp], eax
movaps xmm0, xmm2
movaps xmm1, xmm2
mulss xmm0, dword [rdx+r11*4]
mov dword [rsp+4], ecx
mulss xmm1, dword [rdx+r14*4]
cvttss2si r8d, xmm0
cvttss2si r9d, xmm1
mov dword [rsp+8], r8d
mov dword [rsp+12], r9d

cmp eax, -32768
jge .eax_low_ok
mov eax, -32768
jmp .eax_ready
.eax_low_ok:
cmp eax, 32767
mov eax, 32767
jg .eax_ready
movsx eax, word [rsp]
.eax_ready:
mov word [r10], ax

cmp ecx, -32768
jge .ecx_low_ok
mov ecx, -32768
mov eax, ecx
jmp .ecx_ready
.ecx_low_ok:
cmp ecx, 32767
mov eax, 32767
mov ecx, -32768
jg .ecx_ready
movsx eax, word [rsp+4]
.ecx_ready:
mov word [r10+r12*2], ax

cmp r8d, ecx
jge .r8_low_ok
mov eax, ecx
jmp .r8_ready
.r8_low_ok:
mov eax, 32767
cmp r8d, 32767
jg .r8_ready
movsx eax, word [rsp+8]
.r8_ready:
mov word [r10+rdi*4], ax

cmp r9d, ecx
jge .r9_low_ok
mov eax, ecx
jmp .r9_ready
.r9_low_ok:
mov eax, 32767
cmp r9d, 32767
jg .r9_ready
movsx eax, word [rsp+12]
.r9_ready:
mov word [r10+r15*2], ax

add rdx, rsi
add r10, rbp
add ebx, -1
jne .loop
ret
