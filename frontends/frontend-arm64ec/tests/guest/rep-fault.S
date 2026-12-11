.text
.p2align 4
.globl rep_movs_fault
rep_movs_fault:
  pushq %rsi
  pushq %rdi
  movq %rcx, %rsi
  movq %rdx, %rdi
  movq %r8, %rcx
  cld
.globl rep_movs_fault_ip
rep_movs_fault_ip:
  rep movsb
  popq %rdi
  popq %rsi
  retq

.p2align 4
.globl rep_scas_fault
rep_scas_fault:
  pushq %rdi
  movq %r8, %r10
  movq %r9, %r11
  movq %rcx, %rdi
  movq %rdx, %rcx
  xorl %eax, %eax
  cld
.globl rep_scas_fault_ip
rep_scas_fault_ip:
  repne scasb
  movq %rdi, (%r10)
  movq %rcx, (%r11)
  popq %rdi
  retq

.p2align 4
.globl rep_lods_fault
rep_lods_fault:
  pushq %rsi
  movq %rcx, %rsi
  movq %rdx, %rcx
  movabsq $0x1122334455667788, %rax
  cld
.globl rep_lods_fault_ip
rep_lods_fault_ip:
  rep lodsb
  movq %rcx, %rax
  popq %rsi
  retq

.p2align 4
.globl rep_stos_fault
rep_stos_fault:
  pushq %rdi
  movq %rcx, %rdi
  movq %rdx, %rcx
  movb %r8b, %al
  cld
.globl rep_stos_fault_ip
rep_stos_fault_ip:
  rep stosb
  movq %rcx, %rax
  popq %rdi
  retq

.p2align 4
.globl rep_cmps_fault
rep_cmps_fault:
  pushq %rsi
  pushq %rdi
  movq %rcx, %rsi
  movq %rdx, %rdi
  movq %r8, %rcx
  cld
.globl rep_cmps_fault_ip
rep_cmps_fault_ip:
  repe cmpsb
  movq %rcx, %rax
  popq %rdi
  popq %rsi
  retq
