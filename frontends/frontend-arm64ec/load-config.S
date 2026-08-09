/**
 * This file has no copyright assigned and is placed in the Public Domain.
 * This file is part of the mingw-w64 runtime package.
 * No warranty is given; refer to the file DISCLAIMER.PD within that project.
 */

#define PTR .8byte
#define ALIGN 16
#define EXPORT_SYM(x) .globl x; x:
#define SYM(x) x

.text
.balign ALIGN

EXPORT_SYM(__icall_helper_arm64ec)
.seh_proc "__icall_helper_arm64ec"
  stp fp, lr, [sp, #-16]!
.seh_save_fplr_x 16
  mov fp, sp
.seh_set_fp
.seh_endprologue
  adrp x16, __os_arm64x_check_icall
  ldr x16, [x16, #:lo12:__os_arm64x_check_icall]
  blr x16
.seh_startepilogue
  ldp fp, lr, [sp], #16
.seh_save_fplr_x 16
.seh_endepilogue
  br x11
.seh_endproc

SYM(__guard_check_icall_dummy):
  ret

.section .00cfg, "dr"
.balign ALIGN
EXPORT_SYM(__os_arm64x_dispatch_call_no_redirect)
  PTR 0
EXPORT_SYM(__os_arm64x_dispatch_ret)
  PTR 0
EXPORT_SYM(__os_arm64x_check_icall)
EXPORT_SYM(__os_arm64x_dispatch_icall)
  PTR 0
EXPORT_SYM(__os_arm64x_check_call)
EXPORT_SYM(__os_arm64x_dispatch_call)
  PTR 0
EXPORT_SYM(__os_arm64x_check_icall_cfg)
EXPORT_SYM(__os_arm64x_check_dispatch_cfg)
  PTR 0
EXPORT_SYM(__os_arm64x_rdtsc)
EXPORT_SYM(__os_arm64x_get_x64_information)
  PTR 0
EXPORT_SYM(__os_arm64x_set_x64_information)
EXPORT_SYM(__os_arm64x_cpuidex)
  PTR 0
EXPORT_SYM(__os_arm64x_x64_jump)
EXPORT_SYM(__os_arm64x_dispatch_fptr)
  PTR 0
EXPORT_SYM(__os_arm64x_helper0)
  PTR 0
EXPORT_SYM(__os_arm64x_helper1)
  PTR 0
EXPORT_SYM(__os_arm64x_helper2)
  PTR 0
EXPORT_SYM(__os_arm64x_helper3)
  PTR 0
EXPORT_SYM(__os_arm64x_helper4)
  PTR 0
EXPORT_SYM(__os_arm64x_helper5)
  PTR 0
EXPORT_SYM(__os_arm64x_helper6)
  PTR 0
EXPORT_SYM(__os_arm64x_helper7)
  PTR 0
EXPORT_SYM(__os_arm64x_helper8)
  PTR 0
EXPORT_SYM(__guard_check_icall_fptr)
  PTR SYM(__guard_check_icall_dummy)

.section .rdata,"dr"
.balign ALIGN
EXPORT_SYM(__chpe_metadata)
  .4byte 1
  .4byte __hybrid_code_map@IMGREL
  .4byte __hybrid_code_map_count
  .4byte __x64_code_ranges_to_entry_points@IMGREL
  .4byte __arm64x_redirection_metadata@IMGREL
  .4byte __os_arm64x_dispatch_call_no_redirect@IMGREL
  .4byte __os_arm64x_dispatch_ret@IMGREL
  .4byte __os_arm64x_check_call@IMGREL
  .4byte __os_arm64x_check_icall@IMGREL
  .4byte __os_arm64x_check_icall_cfg@IMGREL
  .4byte __arm64x_native_entrypoint@IMGREL
  .4byte __hybrid_auxiliary_iat@IMGREL
  .4byte __x64_code_ranges_to_entry_points_count
  .4byte __arm64x_redirection_metadata_count
  .4byte __os_arm64x_get_x64_information@IMGREL
  .4byte __os_arm64x_set_x64_information@IMGREL
  .4byte __arm64x_extra_rfe_table@IMGREL
  .4byte __arm64x_extra_rfe_table_size
  .4byte __os_arm64x_x64_jump@IMGREL
  .4byte __hybrid_auxiliary_iat_copy@IMGREL
  .4byte __os_arm64x_helper0@IMGREL
  .4byte __os_arm64x_helper1@IMGREL
  .4byte __os_arm64x_helper2@IMGREL
  .4byte __os_arm64x_helper3@IMGREL
  .4byte __os_arm64x_helper4@IMGREL
  .4byte __os_arm64x_helper5@IMGREL
  .4byte __os_arm64x_helper6@IMGREL
  .4byte __os_arm64x_helper7@IMGREL
  .4byte __os_arm64x_helper8@IMGREL

.section .rdata,"dr"
.globl SYM(_load_config_used)
.balign ALIGN
SYM(_load_config_used):
  .4byte SYM(_load_config_used__end) - SYM(_load_config_used)
  .4byte 0
  .2byte 0
  .2byte 0
  .4byte 0
  .4byte 0
  .4byte 0
  PTR 0
  PTR 0
  PTR 0
  PTR 0
  PTR 0
  PTR 0
  .4byte 0
  .2byte 0
  .2byte 0
  PTR 0
  PTR 0
  PTR 0
  PTR 0
  PTR SYM(__guard_check_icall_fptr)
  PTR 0
  PTR SYM(__guard_fids_table)
  PTR SYM(__guard_fids_count)
  .4byte SYM(__guard_flags)
  .2byte 0
  .2byte 0
  .4byte 0
  .4byte 0
  PTR SYM(__guard_iat_table)
  PTR SYM(__guard_iat_count)
  PTR SYM(__guard_longjmp_table)
  PTR SYM(__guard_longjmp_count)
  PTR 0
  PTR SYM(__chpe_metadata)
  PTR 0
  PTR 0
  .4byte 0
  .2byte 0
  .2byte 0
  PTR 0
  .4byte 0
  .4byte 0
  PTR 0
  PTR 0
  PTR SYM(__guard_eh_cont_table)
  PTR SYM(__guard_eh_cont_count)
  PTR 0
  PTR 0
  PTR 0
  PTR 0
SYM(_load_config_used__end):
