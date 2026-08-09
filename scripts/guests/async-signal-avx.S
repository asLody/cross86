.text
.globl async_signal_avx
.type async_signal_avx,@function
async_signal_avx:
    vmovdqu 0(%rdi), %ymm0
    vmovdqu 32(%rdi), %ymm1
    vmovdqu 64(%rdi), %ymm2
    vmovdqu 96(%rdi), %ymm3
    vmovdqu 128(%rdi), %ymm4
    vmovdqu 160(%rdi), %ymm5
    vmovdqu 192(%rdi), %ymm6
    vmovdqu 224(%rdi), %ymm7
    vmovdqu 256(%rdi), %ymm8
    vmovdqu 288(%rdi), %ymm9
    vmovdqu 320(%rdi), %ymm10
    vmovdqu 352(%rdi), %ymm11
    vmovdqu 384(%rdi), %ymm12
    vmovdqu 416(%rdi), %ymm13
    vmovdqu 448(%rdi), %ymm14
    vmovdqu 480(%rdi), %ymm15
    mov %esi, %ecx
.Lavx_loop:
    vpaddd %ymm8, %ymm0, %ymm0
    vpxor %ymm9, %ymm1, %ymm1
    vpaddd %ymm10, %ymm2, %ymm2
    vpxor %ymm11, %ymm3, %ymm3
    vpaddd %ymm12, %ymm4, %ymm4
    vpxor %ymm13, %ymm5, %ymm5
    vpaddd %ymm14, %ymm6, %ymm6
    vpxor %ymm15, %ymm7, %ymm7
    vpxor %ymm0, %ymm8, %ymm8
    vpaddd %ymm1, %ymm9, %ymm9
    vpxor %ymm2, %ymm10, %ymm10
    vpaddd %ymm3, %ymm11, %ymm11
    vpxor %ymm4, %ymm12, %ymm12
    vpaddd %ymm5, %ymm13, %ymm13
    vpxor %ymm6, %ymm14, %ymm14
    vpaddd %ymm7, %ymm15, %ymm15
    dec %ecx
    jne .Lavx_loop
    vmovdqu %ymm0, 0(%rdx)
    vmovdqu %ymm1, 32(%rdx)
    vmovdqu %ymm2, 64(%rdx)
    vmovdqu %ymm3, 96(%rdx)
    vmovdqu %ymm4, 128(%rdx)
    vmovdqu %ymm5, 160(%rdx)
    vmovdqu %ymm6, 192(%rdx)
    vmovdqu %ymm7, 224(%rdx)
    vmovdqu %ymm8, 256(%rdx)
    vmovdqu %ymm9, 288(%rdx)
    vmovdqu %ymm10, 320(%rdx)
    vmovdqu %ymm11, 352(%rdx)
    vmovdqu %ymm12, 384(%rdx)
    vmovdqu %ymm13, 416(%rdx)
    vmovdqu %ymm14, 448(%rdx)
    vmovdqu %ymm15, 480(%rdx)
    vzeroupper
    ret
.size async_signal_avx, .-async_signal_avx
.section .note.GNU-stack,"",@progbits
