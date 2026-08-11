.text
.p2align 2

.global BTCpuSimulate
.seh_proc BTCpuSimulate
BTCpuSimulate:
  sub sp, sp, #0x390
  .seh_stackalloc 0x390
  stp x29, x30, [sp, #-0x10]!
  .seh_save_fplr_x 16
  .seh_endprologue
  add x0, sp, #0x10
  bl RtlCaptureContext
  add x0, sp, #0x10
  bl cross86_wow64_simulate
  ldp x29, x30, [sp], #0x10
  add sp, sp, #0x390
  ret
.seh_endproc

.global cross86_wow64_raise_fault
cross86_wow64_raise_fault:
  brk #0xc0df
  ret

.global __CxxFrameHandler3
__CxxFrameHandler3:
  mov w0, wzr
  ret

.global memcpy
memcpy:
  mov x3, x0
  cmp x2, #16
  b.lo 2f
1:
  ldr q0, [x1], #16
  str q0, [x3], #16
  sub x2, x2, #16
  cmp x2, #16
  b.hs 1b
2:
  cbz x2, 4f
3:
  ldrb w4, [x1], #1
  strb w4, [x3], #1
  subs x2, x2, #1
  b.ne 3b
4:
  ret

.global memmove
memmove:
  cmp x0, x1
  b.ls 5f
  add x3, x1, x2
  cmp x0, x3
  b.hs 5f
  add x3, x0, x2
  add x1, x1, x2
  cmp x2, #16
  b.lo 2f
1:
  sub x1, x1, #16
  sub x3, x3, #16
  ldr q0, [x1]
  str q0, [x3]
  sub x2, x2, #16
  cmp x2, #16
  b.hs 1b
2:
  cbz x2, 4f
3:
  ldrb w4, [x1, #-1]!
  strb w4, [x3, #-1]!
  subs x2, x2, #1
  b.ne 3b
4:
  ret
5:
  b memcpy

.global memset
memset:
  mov x3, x0
  dup v0.16b, w1
  cmp x2, #16
  b.lo 2f
1:
  str q0, [x3], #16
  sub x2, x2, #16
  cmp x2, #16
  b.hs 1b
2:
  cbz x2, 4f
3:
  strb w1, [x3], #1
  subs x2, x2, #1
  b.ne 3b
4:
  ret

.global memcmp
memcmp:
  cbz x2, 3f
1:
  ldrb w3, [x0], #1
  ldrb w4, [x1], #1
  cmp w3, w4
  b.ne 2f
  subs x2, x2, #1
  b.ne 1b
3:
  mov w0, wzr
  ret
2:
  sub w0, w3, w4
  ret

.global strlen
strlen:
  mov x1, x0
1:
  ldrb w2, [x1], #1
  cbnz w2, 1b
  sub x0, x1, x0
  sub x0, x0, #1
  ret

.global strncmp
strncmp:
  cbz x2, 3f
1:
  ldrb w3, [x0], #1
  ldrb w4, [x1], #1
  cmp w3, w4
  b.ne 2f
  cbz w3, 3f
  subs x2, x2, #1
  b.ne 1b
3:
  mov w0, wzr
  ret
2:
  sub w0, w3, w4
  ret
