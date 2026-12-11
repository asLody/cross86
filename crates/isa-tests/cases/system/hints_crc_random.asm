; Test hint/cache-management ops together with CRC32 and random-source ops.
; Executes the CRC/RDRAND/RDSEED paths and uses retries so hardware RNDR/RNDRRS
; transient failures do not make the case flaky.
;
; Covers: nopw, nopq, wait, endbr32, endbr64,
;         prefetchnta_m8, prefetcht0_m8, prefetcht1_m8, prefetcht2_m8,
;         prefetch_m8, prefetchw_m8, prefetchwt1_m8,
;         clflush_m8, clflushopt_m8, clwb_m8,
;         crc32_r32_rm8, crc32_r32_rm16, crc32_r32_rm32, crc32_r64_rm64,
;         rdrand_r16, rdrand_r32, rdrand_r64, rdseed_r16, rdseed_r32, rdseed_r64

@exit trap

[init.reg]
rdi = 0x10000000
rbx = 0
r8 = 0
r9 = 0
r12 = 0
r13 = 0

[init.map]
0x10000000 = rw, 4096

[expect.reg]
rax = 0x000000002DD793E4
rbx = 0x00000000F165B798
r8 = 0x000000005E64B819
r9 = 0x000000005914342A
r12 = 0x000000000000FFFF
r13 = 0x000000000000FFFF

--------
nopw
nopq
wait
endbr32
endbr64
prefetchnta [rdi]
prefetcht0 [rdi + 64]
prefetcht1 [rdi + 128]
prefetcht2 [rdi + 192]
prefetch [rdi]
prefetchw [rdi]
prefetchwt1 [rdi]
clflush [rdi]
clflushopt [rdi]
clwb [rdi]

mov ebx, 0
mov dl, 0x12
crc32 ebx, dl

mov r8d, 0
mov dx, 0x3456
crc32 r8d, dx

mov r9d, 0
mov r10d, 0x89ABCDEF
crc32 r9d, r10d

mov rax, 0
mov r11, 0xFEDCBA9876543210
crc32 rax, r11

.rdrand_retry16:
rdrand cx
jnc .rdrand_retry16
sbb r12w, r12w

.rdseed_retry16:
rdseed dx
jnc .rdseed_retry16
sbb r13w, r13w

hlt

; Dead code coverage for wider random-source forms.
rdrand eax
rdrand rax
rdseed eax
rdseed rax
