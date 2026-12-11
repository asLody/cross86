.text
.p2align 4
.globl call_on_guarded_stack
call_on_guarded_stack:
  pushq %r14
  pushq %r15
  movq %rsp, %r15
  movq %rcx, %r14
  movq %rcx, %rsp
  callq guarded_target
  cmpq %r14, %rsp
  setne %al
  movzbl %al, %eax
  movq %r15, %rsp
  popq %r15
  popq %r14
  retq

.p2align 4
guarded_target:
  retq
