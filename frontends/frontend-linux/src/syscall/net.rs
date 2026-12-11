use alloc::vec;
use alloc::vec::Vec;
use core::ffi::c_void;
use core::mem::size_of;
use core::ptr;

use super::*;

pub(super) trait NetworkSyscalls {
    fn handle_socket(&self, domain: i32, kind: i32, protocol: i32) -> Result<i32, i32>;
    fn handle_connect(&self, fd: i32, addr: u64, len: u64) -> Result<(), i32>;
    fn handle_sendto(
        &self,
        fd: i32,
        guest_buf_addr: u64,
        guest_buf_len: u64,
        flags: i32,
        guest_addr: u64,
        guest_addr_len: u64,
    ) -> Result<usize, i32>;
    fn handle_recvfrom(
        &self,
        fd: i32,
        guest_buf_addr: u64,
        guest_buf_len: u64,
        flags: i32,
        guest_addr: u64,
        guest_addr_len_addr: u64,
    ) -> Result<usize, i32>;
    fn handle_sendmsg(&self, fd: i32, msg_addr: u64, flags: i32) -> Result<usize, i32>;
    fn handle_recvmsg(&self, fd: i32, msg_addr: u64, flags: i32) -> Result<usize, i32>;
    fn handle_sendmsg32(&self, fd: i32, msg_addr: u64, flags: i32) -> Result<usize, i32>;
    fn handle_recvmsg32(&self, fd: i32, msg_addr: u64, flags: i32) -> Result<usize, i32>;
    fn handle_sendmmsg(
        &self,
        fd: i32,
        msgvec_addr: u64,
        vlen: u64,
        flags: i32,
    ) -> Result<usize, i32>;
    fn handle_recvmmsg(
        &self,
        fd: i32,
        msgvec_addr: u64,
        vlen: u64,
        flags: i32,
        timeout_addr: u64,
    ) -> Result<usize, i32>;
    fn handle_sendmmsg32(
        &self,
        fd: i32,
        msgvec_addr: u64,
        vlen: u64,
        flags: i32,
    ) -> Result<usize, i32>;
    fn handle_recvmmsg32(
        &self,
        fd: i32,
        msgvec_addr: u64,
        vlen: u64,
        flags: i32,
        timeout_addr: u64,
    ) -> Result<usize, i32>;
    fn handle_accept(&self, fd: i32, addr: u64, len_addr: u64) -> Result<i32, i32>;
    fn handle_accept4(&self, fd: i32, addr: u64, len_addr: u64, flags: i32) -> Result<i32, i32>;
    fn handle_shutdown(&self, fd: i32, how: i32) -> Result<(), i32>;
    fn handle_bind(&self, fd: i32, addr: u64, len: u64) -> Result<(), i32>;
    fn handle_listen(&self, fd: i32, backlog: i32) -> Result<(), i32>;
    fn handle_getsockname(&self, fd: i32, addr: u64, len_addr: u64) -> Result<(), i32>;
    fn handle_getpeername(&self, fd: i32, addr: u64, len_addr: u64) -> Result<(), i32>;
    fn handle_socketpair(
        &self,
        domain: i32,
        kind: i32,
        protocol: i32,
        guest_addr: u64,
    ) -> Result<(), i32>;
    fn handle_setsockopt(
        &self,
        fd: i32,
        level: i32,
        name: i32,
        value_addr: u64,
        value_len: u64,
    ) -> Result<(), i32>;
    fn handle_getsockopt(
        &self,
        fd: i32,
        level: i32,
        name: i32,
        value_addr: u64,
        len_addr: u64,
    ) -> Result<(), i32>;
}

#[derive(Clone, Copy)]
struct GuestMsgParts {
    name: u64,
    namelen: u32,
    iov: u64,
    iovlen: u64,
    control: u64,
    controllen: u64,
    flags: i32,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum GuestControlLayout {
    Native,
    I386,
}

trait GuestMsgHeader: Copy {
    type Iov: GuestIovec + Copy;
    const CONTROL_LAYOUT: GuestControlLayout;

    fn parts(self) -> GuestMsgParts;
    fn set_recv_results(&mut self, namelen: u32, controllen: usize, flags: i32) -> Result<(), i32>;
}

impl GuestMsgHeader for GuestMsgHdr32 {
    type Iov = GuestIovec32;
    const CONTROL_LAYOUT: GuestControlLayout = GuestControlLayout::I386;

    fn parts(self) -> GuestMsgParts {
        GuestMsgParts {
            name: u64::from(self.msg_name),
            namelen: self.msg_namelen,
            iov: u64::from(self.msg_iov),
            iovlen: u64::from(self.msg_iovlen),
            control: u64::from(self.msg_control),
            controllen: u64::from(self.msg_controllen),
            flags: self.msg_flags,
        }
    }

    fn set_recv_results(&mut self, namelen: u32, controllen: usize, flags: i32) -> Result<(), i32> {
        self.msg_namelen = namelen;
        self.msg_controllen = u32::try_from(controllen).map_err(|_| ERRNO_EINVAL)?;
        self.msg_flags = flags;
        Ok(())
    }
}

impl GuestMsgHeader for GuestMsgHdr64 {
    type Iov = GuestIovec64;
    const CONTROL_LAYOUT: GuestControlLayout = GuestControlLayout::Native;

    fn parts(self) -> GuestMsgParts {
        GuestMsgParts {
            name: self.msg_name,
            namelen: self.msg_namelen,
            iov: self.msg_iov,
            iovlen: self.msg_iovlen,
            control: self.msg_control,
            controllen: self.msg_controllen,
            flags: self.msg_flags,
        }
    }

    fn set_recv_results(&mut self, namelen: u32, controllen: usize, flags: i32) -> Result<(), i32> {
        self.msg_namelen = namelen;
        self.msg_controllen = controllen as u64;
        self.msg_flags = flags;
        Ok(())
    }
}

trait GuestMMsgHeader: Copy {
    type Msg: GuestMsgHeader;

    fn msg_hdr(self) -> Self::Msg;
    fn msg_hdr_mut(&mut self) -> &mut Self::Msg;
    fn set_msg_len(&mut self, len: u32);
}

impl GuestMMsgHeader for GuestMMsgHdr32 {
    type Msg = GuestMsgHdr32;

    fn msg_hdr(self) -> Self::Msg {
        self.msg_hdr
    }

    fn msg_hdr_mut(&mut self) -> &mut Self::Msg {
        &mut self.msg_hdr
    }

    fn set_msg_len(&mut self, len: u32) {
        self.msg_len = len;
    }
}

impl GuestMMsgHeader for GuestMMsgHdr64 {
    type Msg = GuestMsgHdr64;

    fn msg_hdr(self) -> Self::Msg {
        self.msg_hdr
    }

    fn msg_hdr_mut(&mut self) -> &mut Self::Msg {
        &mut self.msg_hdr
    }

    fn set_msg_len(&mut self, len: u32) {
        self.msg_len = len;
    }
}

impl LinuxSyscallDispatcher {
    fn read_guest_control<Msg>(&self, guest_addr: u64, guest_len: u64) -> Result<Vec<u8>, i32>
    where
        Msg: GuestMsgHeader,
    {
        let control = self.read_guest_optional_bytes(guest_addr, guest_len)?;
        if Msg::CONTROL_LAYOUT == GuestControlLayout::I386 {
            return guest32_control_to_host(&control);
        }
        Ok(control)
    }

    fn handle_sendmsg_typed<Msg>(&self, fd: i32, msg_addr: u64, flags: i32) -> Result<usize, i32>
    where
        Msg: GuestMsgHeader,
    {
        let guest_msg = read_guest_pod::<Msg>(&self.process, msg_addr)?;
        let parts = guest_msg.parts();
        let name = self.read_guest_optional_bytes(parts.name, u64::from(parts.namelen))?;
        let control = self.read_guest_control::<Msg>(parts.control, parts.controllen)?;
        let mut iovecs = GuestInputIovecs::<Msg::Iov>::new(&self.process, parts.iov, parts.iovlen)?;
        let host_msg = libc::msghdr {
            msg_name: name
                .as_ptr()
                .cast_mut()
                .cast::<c_void>()
                .wrapping_byte_add(0),
            msg_namelen: parts.namelen,
            msg_iov: iovecs.as_mut_ptr(),
            msg_iovlen: iovecs.len(),
            msg_control: input_control_ptr(&control),
            msg_controllen: control.len(),
            msg_flags: parts.flags,
        };
        hostcalls::sendmsg(fd, &host_msg, flags)
    }

    fn handle_recvmsg_typed<Msg>(&self, fd: i32, msg_addr: u64, flags: i32) -> Result<usize, i32>
    where
        Msg: GuestMsgHeader,
    {
        let mut guest_msg = read_guest_pod::<Msg>(&self.process, msg_addr)?;
        let parts = guest_msg.parts();
        let mut name = GuestOutputBuffer::new(&self.process, parts.name, u64::from(parts.namelen))?;
        let mut control = GuestControlOutput::new(
            &self.process,
            Msg::CONTROL_LAYOUT,
            parts.control,
            parts.controllen,
        )?;
        let mut iovecs =
            GuestOutputIovecs::<Msg::Iov>::new(&self.process, parts.iov, parts.iovlen)?;
        let mut host_msg = libc::msghdr {
            msg_name: name.as_mut_ptr(),
            msg_namelen: parts.namelen,
            msg_iov: iovecs.as_mut_ptr(),
            msg_iovlen: iovecs.len(),
            msg_control: control.as_mut_ptr(),
            msg_controllen: control.host_capacity(),
            msg_flags: 0,
        };
        let count = hostcalls::recvmsg(fd, &mut host_msg, flags)?;
        let controls = core::slice::from_ref(&control);
        let controllens = [host_msg.msg_controllen];
        let mut pending = PendingReceivedRights::new(controls, &controllens);
        name.commit(&self.process, host_msg.msg_namelen as usize)?;
        pending.mark_control_taken();
        let (controllen, msg_flags, delivered_fds) =
            control.commit(&self.process, host_msg.msg_controllen, host_msg.msg_flags)?;
        pending.track_delivered(delivered_fds);
        guest_msg.set_recv_results(host_msg.msg_namelen, controllen, msg_flags)?;
        iovecs.commit(&self.process, count)?;
        write_guest_pod(&self.process, msg_addr, &guest_msg)?;
        pending.disarm();
        Ok(count)
    }

    fn handle_sendmmsg_typed<MMsg>(
        &self,
        fd: i32,
        msgvec_addr: u64,
        vlen: u64,
        flags: i32,
    ) -> Result<usize, i32>
    where
        MMsg: GuestMMsgHeader,
    {
        let vlen = guest_iov_count_usize(vlen)?;
        let mut guest_msgs = Vec::with_capacity(vlen);
        let mut names = Vec::with_capacity(vlen);
        let mut controls = Vec::with_capacity(vlen);
        let mut iovecs = Vec::with_capacity(vlen);
        let mut host_msgs = Vec::with_capacity(vlen);

        for index in 0..vlen {
            let addr = msgvec_entry_addr::<MMsg>(msgvec_addr, index)?;
            let guest_msg = read_guest_pod::<MMsg>(&self.process, addr)?;
            let parts = guest_msg.msg_hdr().parts();
            let name = self.read_guest_optional_bytes(parts.name, u64::from(parts.namelen))?;
            let control = self.read_guest_control::<MMsg::Msg>(parts.control, parts.controllen)?;
            let mut guest_iovecs = GuestInputIovecs::<<MMsg::Msg as GuestMsgHeader>::Iov>::new(
                &self.process,
                parts.iov,
                parts.iovlen,
            )?;
            host_msgs.push(libc::mmsghdr {
                msg_hdr: libc::msghdr {
                    msg_name: name.as_ptr().cast_mut().cast::<c_void>(),
                    msg_namelen: parts.namelen,
                    msg_iov: guest_iovecs.as_mut_ptr(),
                    msg_iovlen: guest_iovecs.len(),
                    msg_control: input_control_ptr(&control),
                    msg_controllen: control.len(),
                    msg_flags: parts.flags,
                },
                msg_len: 0,
            });
            guest_msgs.push(guest_msg);
            names.push(name);
            controls.push(control);
            iovecs.push(guest_iovecs);
        }

        let count = hostcalls::sendmmsg(fd, host_msgs.as_mut_ptr(), vlen as u32, flags)?;
        for index in 0..count {
            guest_msgs[index].set_msg_len(host_msgs[index].msg_len);
            let addr = msgvec_entry_addr::<MMsg>(msgvec_addr, index)?;
            write_guest_pod(&self.process, addr, &guest_msgs[index])?;
        }
        Ok(count)
    }

    fn handle_recvmmsg_typed<MMsg>(
        &self,
        fd: i32,
        msgvec_addr: u64,
        vlen: u64,
        flags: i32,
        timeout_addr: u64,
        compat_timeout: bool,
    ) -> Result<usize, i32>
    where
        MMsg: GuestMMsgHeader,
    {
        let vlen = guest_iov_count_usize(vlen)?;
        let mut guest_msgs = Vec::with_capacity(vlen);
        let mut names = Vec::with_capacity(vlen);
        let mut controls = Vec::with_capacity(vlen);
        let mut iovecs = Vec::with_capacity(vlen);
        let mut host_msgs = Vec::with_capacity(vlen);

        for index in 0..vlen {
            let addr = msgvec_entry_addr::<MMsg>(msgvec_addr, index)?;
            let guest_msg = read_guest_pod::<MMsg>(&self.process, addr)?;
            let parts = guest_msg.msg_hdr().parts();
            let mut name =
                GuestOutputBuffer::new(&self.process, parts.name, u64::from(parts.namelen))?;
            let mut control = GuestControlOutput::new(
                &self.process,
                <MMsg::Msg as GuestMsgHeader>::CONTROL_LAYOUT,
                parts.control,
                parts.controllen,
            )?;
            let mut guest_iovecs = GuestOutputIovecs::<<MMsg::Msg as GuestMsgHeader>::Iov>::new(
                &self.process,
                parts.iov,
                parts.iovlen,
            )?;
            host_msgs.push(libc::mmsghdr {
                msg_hdr: libc::msghdr {
                    msg_name: name.as_mut_ptr(),
                    msg_namelen: parts.namelen,
                    msg_iov: guest_iovecs.as_mut_ptr(),
                    msg_iovlen: guest_iovecs.len(),
                    msg_control: control.as_mut_ptr(),
                    msg_controllen: control.host_capacity(),
                    msg_flags: 0,
                },
                msg_len: 0,
            });
            guest_msgs.push(guest_msg);
            names.push(name);
            controls.push(control);
            iovecs.push(guest_iovecs);
        }

        let mut timeout = read_recvmmsg_timeout(&self.process, timeout_addr, compat_timeout)?;
        let count = hostcalls::recvmmsg(
            fd,
            host_msgs.as_mut_ptr(),
            vlen as u32,
            flags,
            timeout.as_mut().map_or(ptr::null_mut(), |value| {
                value as *mut HostTimespec as *mut libc::timespec
            }),
        )?;

        let controllens: Vec<usize> = host_msgs[..count]
            .iter()
            .map(|msg| msg.msg_hdr.msg_controllen)
            .collect();
        let mut pending = PendingReceivedRights::new(&controls[..count], &controllens);
        for index in 0..count {
            let host_msg = &host_msgs[index];
            guest_msgs[index].set_msg_len(host_msg.msg_len);
            names[index].commit(&self.process, host_msg.msg_hdr.msg_namelen as usize)?;
            pending.mark_control_taken();
            let (controllen, msg_flags, delivered_fds) = controls[index].commit(
                &self.process,
                host_msg.msg_hdr.msg_controllen,
                host_msg.msg_hdr.msg_flags,
            )?;
            pending.track_delivered(delivered_fds);
            guest_msgs[index].msg_hdr_mut().set_recv_results(
                host_msg.msg_hdr.msg_namelen,
                controllen,
                msg_flags,
            )?;
            iovecs[index].commit(&self.process, host_msg.msg_len as usize)?;
            let addr = msgvec_entry_addr::<MMsg>(msgvec_addr, index)?;
            write_guest_pod(&self.process, addr, &guest_msgs[index])?;
        }

        if let Some(timeout) = timeout {
            write_recvmmsg_timeout(&self.process, timeout_addr, timeout, compat_timeout)?;
        }

        pending.disarm();
        Ok(count)
    }
}

const GUEST32_CMSG_HEADER_LEN: usize = 12;
const GUEST32_CMSG_ALIGN: usize = 4;
const HOST_CMSG_HEADER_LEN: usize = 16;
const HOST_CMSG_ALIGN: usize = size_of::<usize>();
const MSG_CTRUNC: i32 = 0x8;

enum GuestControlOutput {
    Native {
        buffer: GuestOutputBuffer,
        capacity: usize,
    },
    I386 {
        guest_addr: u64,
        guest_capacity: usize,
        buffer: Vec<u8>,
    },
}

impl GuestControlOutput {
    fn new(
        process: &LinuxProcess,
        layout: GuestControlLayout,
        guest_addr: u64,
        guest_len: u64,
    ) -> Result<Self, i32> {
        let guest_capacity = guest_len_usize(guest_len)?;
        if layout == GuestControlLayout::Native {
            return Ok(Self::Native {
                buffer: GuestOutputBuffer::new(process, guest_addr, guest_len)?,
                capacity: guest_capacity,
            });
        }

        if guest_capacity == 0 || guest_addr == 0 {
            return Ok(Self::I386 {
                guest_addr,
                guest_capacity,
                buffer: Vec::new(),
            });
        }
        if !guest_range_has_perms(process, guest_addr, guest_len, MappingPerms::WRITE) {
            return Err(ERRNO_EFAULT);
        }
        Ok(Self::I386 {
            guest_addr,
            guest_capacity,
            buffer: vec![0_u8; host_control_capacity_for_guest32(guest_capacity)?],
        })
    }

    fn as_mut_ptr(&mut self) -> *mut c_void {
        match self {
            Self::Native { buffer, .. } => buffer.as_mut_ptr(),
            Self::I386 { buffer, .. } if buffer.is_empty() => ptr::null_mut(),
            Self::I386 { buffer, .. } => buffer.as_mut_ptr().cast(),
        }
    }

    const fn host_capacity(&self) -> usize {
        match self {
            Self::Native { capacity, .. } => *capacity,
            Self::I386 { buffer, .. } => buffer.len(),
        }
    }

    fn close_received_rights(&self, host_written_len: usize) {
        match self {
            Self::Native { buffer, .. } => {
                close_host_control_rights(buffer.as_slice(host_written_len));
            }
            Self::I386 { buffer, .. } => {
                let host_len = host_written_len.min(buffer.len());
                close_host_control_rights(&buffer[..host_len]);
            }
        }
    }

    fn commit(
        &self,
        process: &LinuxProcess,
        host_written_len: usize,
        host_flags: i32,
    ) -> Result<(usize, i32, Vec<i32>), i32> {
        match self {
            Self::Native { buffer, .. } => {
                let mut delivered_fds = Vec::new();
                collect_host_control_rights(buffer.as_slice(host_written_len), &mut delivered_fds);
                if let Err(errno) = buffer.commit(process, host_written_len) {
                    for fd in delivered_fds {
                        hostcalls::close_quietly(fd);
                    }
                    return Err(errno);
                }
                Ok((host_written_len, host_flags, delivered_fds))
            }
            Self::I386 {
                guest_addr,
                guest_capacity,
                buffer,
            } => {
                let host_len = host_written_len.min(buffer.len());
                let converted = match host_control_to_guest32(&buffer[..host_len], *guest_capacity)
                {
                    Ok(converted) => converted,
                    Err(errno) => {
                        close_host_control_rights(&buffer[..host_len]);
                        return Err(errno);
                    }
                };
                for fd in converted.dropped_fds {
                    hostcalls::close_quietly(fd);
                }
                if *guest_addr != 0 && !converted.bytes.is_empty() {
                    if let Err(errno) = process
                        .write_memory(*guest_addr, &converted.bytes)
                        .map_err(map_memory_error_for_guest)
                    {
                        for fd in converted.delivered_fds {
                            hostcalls::close_quietly(fd);
                        }
                        return Err(errno);
                    }
                }
                let flags = if converted.truncated {
                    host_flags | MSG_CTRUNC
                } else {
                    host_flags
                };
                Ok((converted.written_len, flags, converted.delivered_fds))
            }
        }
    }
}

struct PendingReceivedRights<'a> {
    controls: &'a [GuestControlOutput],
    host_controllens: &'a [usize],
    next_unclaimed: usize,
    delivered_fds: Vec<i32>,
}

impl<'a> PendingReceivedRights<'a> {
    fn new(controls: &'a [GuestControlOutput], host_controllens: &'a [usize]) -> Self {
        Self {
            controls,
            host_controllens,
            next_unclaimed: 0,
            delivered_fds: Vec::new(),
        }
    }

    fn mark_control_taken(&mut self) {
        self.next_unclaimed = self.next_unclaimed.saturating_add(1);
    }

    fn track_delivered(&mut self, mut fds: Vec<i32>) {
        self.delivered_fds.append(&mut fds);
    }

    fn disarm(&mut self) {
        self.next_unclaimed = self.controls.len();
        self.delivered_fds.clear();
    }
}

impl Drop for PendingReceivedRights<'_> {
    fn drop(&mut self) {
        for fd in self.delivered_fds.drain(..) {
            hostcalls::close_quietly(fd);
        }
        for index in self.next_unclaimed..self.controls.len() {
            self.controls[index].close_received_rights(self.host_controllens[index]);
        }
    }
}

fn input_control_ptr(control: &[u8]) -> *mut c_void {
    if control.is_empty() {
        ptr::null_mut()
    } else {
        control.as_ptr().cast_mut().cast()
    }
}

fn guest32_control_to_host(input: &[u8]) -> Result<Vec<u8>, i32> {
    let mut out = Vec::new();
    let mut offset = 0;
    while input.len().saturating_sub(offset) >= GUEST32_CMSG_HEADER_LEN {
        let cmsg_len = read_u32(input, offset)? as usize;
        let level = read_i32(input, offset + 4)?;
        let kind = read_i32(input, offset + 8)?;
        if cmsg_len < GUEST32_CMSG_HEADER_LEN || cmsg_len > input.len() - offset {
            return Err(ERRNO_EINVAL);
        }

        let data = &input[offset + GUEST32_CMSG_HEADER_LEN..offset + cmsg_len];
        push_host_cmsg(&mut out, level, kind, data)?;
        offset = align_up(offset + cmsg_len, GUEST32_CMSG_ALIGN)?;
    }
    Ok(out)
}

const SOL_SOCKET: i32 = 1;
const SCM_RIGHTS: i32 = 1;

struct Guest32ControlResult {
    bytes: Vec<u8>,
    written_len: usize,
    truncated: bool,
    delivered_fds: Vec<i32>,
    dropped_fds: Vec<i32>,
}

fn extract_scm_rights_fds(data: &[u8], start_index: usize, out: &mut Vec<i32>) {
    let mut pos = start_index * size_of::<i32>();
    while pos + size_of::<i32>() <= data.len() {
        let fd = i32::from_ne_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
        out.push(fd);
        pos += size_of::<i32>();
    }
}

fn collect_host_control_rights(input: &[u8], out: &mut Vec<i32>) {
    let mut offset = 0;
    while input.len().saturating_sub(offset) >= HOST_CMSG_HEADER_LEN {
        let Ok(cmsg_len) = read_u64(input, offset) else {
            break;
        };
        let cmsg_len = cmsg_len as usize;
        let Ok(level) = read_i32(input, offset + 8) else {
            break;
        };
        let Ok(kind) = read_i32(input, offset + 12) else {
            break;
        };
        if cmsg_len < HOST_CMSG_HEADER_LEN || cmsg_len > input.len() - offset {
            break;
        }
        if level == SOL_SOCKET && kind == SCM_RIGHTS {
            let data = &input[offset + HOST_CMSG_HEADER_LEN..offset + cmsg_len];
            extract_scm_rights_fds(data, 0, out);
        }
        let Ok(next) = align_up(offset + cmsg_len, HOST_CMSG_ALIGN) else {
            break;
        };
        offset = next;
    }
}

fn close_host_control_rights(input: &[u8]) {
    let mut fds = Vec::new();
    collect_host_control_rights(input, &mut fds);
    for fd in fds {
        hostcalls::close_quietly(fd);
    }
}

fn host_control_to_guest32(
    input: &[u8],
    guest_capacity: usize,
) -> Result<Guest32ControlResult, i32> {
    let mut out = Vec::new();
    let mut offset = 0;
    let mut truncated = false;
    let mut stopped = false;
    let mut delivered_fds = Vec::new();
    let mut dropped_fds = Vec::new();

    while input.len().saturating_sub(offset) >= HOST_CMSG_HEADER_LEN {
        let cmsg_len = read_u64(input, offset)? as usize;
        let level = read_i32(input, offset + 8)?;
        let kind = read_i32(input, offset + 12)?;
        if cmsg_len < HOST_CMSG_HEADER_LEN || cmsg_len > input.len() - offset {
            return Err(ERRNO_EINVAL);
        }

        let data = &input[offset + HOST_CMSG_HEADER_LEN..offset + cmsg_len];
        if level == SOL_SOCKET && kind == SCM_RIGHTS {
            let fd_count = data.len() / size_of::<i32>();
            if !stopped {
                let avail = guest_capacity.saturating_sub(out.len());
                let max_fds = avail.saturating_sub(GUEST32_CMSG_HEADER_LEN) / size_of::<i32>();
                let deliver = fd_count.min(max_fds);
                if deliver > 0 {
                    let deliver_bytes = deliver * size_of::<i32>();
                    push_guest32_cmsg(&mut out, level, kind, &data[..deliver_bytes])?;
                    extract_scm_rights_fds(&data[..deliver_bytes], 0, &mut delivered_fds);
                }
                if deliver < fd_count {
                    truncated = true;
                    stopped = true;
                    extract_scm_rights_fds(data, deliver, &mut dropped_fds);
                }
            } else {
                extract_scm_rights_fds(data, 0, &mut dropped_fds);
            }
        } else if !stopped {
            let next_len = guest32_cmsg_space(data.len())?;
            if out.len().checked_add(next_len).ok_or(ERRNO_EINVAL)? > guest_capacity {
                truncated = true;
                stopped = true;
            } else {
                push_guest32_cmsg(&mut out, level, kind, data)?;
            }
        }
        offset = align_up(offset + cmsg_len, HOST_CMSG_ALIGN)?;
    }
    let written_len = out.len();
    Ok(Guest32ControlResult {
        bytes: out,
        written_len,
        truncated,
        delivered_fds,
        dropped_fds,
    })
}

fn host_control_capacity_for_guest32(guest_capacity: usize) -> Result<usize, i32> {
    guest_capacity
        .checked_add(guest_capacity / 3)
        .and_then(|value| value.checked_add(HOST_CMSG_HEADER_LEN))
        .ok_or(ERRNO_EINVAL)
}

fn push_host_cmsg(out: &mut Vec<u8>, level: i32, kind: i32, data: &[u8]) -> Result<(), i32> {
    let cmsg_len = HOST_CMSG_HEADER_LEN
        .checked_add(data.len())
        .ok_or(ERRNO_EINVAL)?;
    out.extend_from_slice(&(cmsg_len as u64).to_ne_bytes());
    out.extend_from_slice(&level.to_ne_bytes());
    out.extend_from_slice(&kind.to_ne_bytes());
    out.extend_from_slice(data);
    out.resize(align_up(out.len(), HOST_CMSG_ALIGN)?, 0);
    Ok(())
}

fn push_guest32_cmsg(out: &mut Vec<u8>, level: i32, kind: i32, data: &[u8]) -> Result<(), i32> {
    let cmsg_len = GUEST32_CMSG_HEADER_LEN
        .checked_add(data.len())
        .ok_or(ERRNO_EINVAL)?;
    let cmsg_len32 = u32::try_from(cmsg_len).map_err(|_| ERRNO_EINVAL)?;
    out.extend_from_slice(&cmsg_len32.to_ne_bytes());
    out.extend_from_slice(&level.to_ne_bytes());
    out.extend_from_slice(&kind.to_ne_bytes());
    out.extend_from_slice(data);
    out.resize(align_up(out.len(), GUEST32_CMSG_ALIGN)?, 0);
    Ok(())
}

fn guest32_cmsg_space(data_len: usize) -> Result<usize, i32> {
    align_up(
        GUEST32_CMSG_HEADER_LEN
            .checked_add(data_len)
            .ok_or(ERRNO_EINVAL)?,
        GUEST32_CMSG_ALIGN,
    )
}

fn align_up(value: usize, alignment: usize) -> Result<usize, i32> {
    let mask = alignment.checked_sub(1).ok_or(ERRNO_EINVAL)?;
    value
        .checked_add(mask)
        .map(|value| value & !mask)
        .ok_or(ERRNO_EINVAL)
}

fn read_u32(input: &[u8], offset: usize) -> Result<u32, i32> {
    let bytes = input
        .get(offset..offset + 4)
        .ok_or(ERRNO_EINVAL)?
        .try_into()
        .map_err(|_| ERRNO_EINVAL)?;
    Ok(u32::from_ne_bytes(bytes))
}

fn read_u64(input: &[u8], offset: usize) -> Result<u64, i32> {
    let bytes = input
        .get(offset..offset + 8)
        .ok_or(ERRNO_EINVAL)?
        .try_into()
        .map_err(|_| ERRNO_EINVAL)?;
    Ok(u64::from_ne_bytes(bytes))
}

fn read_i32(input: &[u8], offset: usize) -> Result<i32, i32> {
    let bytes = input
        .get(offset..offset + 4)
        .ok_or(ERRNO_EINVAL)?
        .try_into()
        .map_err(|_| ERRNO_EINVAL)?;
    Ok(i32::from_ne_bytes(bytes))
}

fn msgvec_entry_addr<T>(base: u64, index: usize) -> Result<u64, i32> {
    let offset = (index as u64)
        .checked_mul(size_of::<T>() as u64)
        .ok_or(ERRNO_EINVAL)?;
    base.checked_add(offset).ok_or(ERRNO_EINVAL)
}

fn read_recvmmsg_timeout(
    process: &LinuxProcess,
    timeout_addr: u64,
    compat: bool,
) -> Result<Option<HostTimespec>, i32> {
    if timeout_addr == 0 {
        return Ok(None);
    }

    if compat {
        return read_guest_pod::<GuestTimespec32>(process, timeout_addr)
            .map(|value| Some(value.to_host()));
    }

    read_guest_pod::<GuestTimespec>(process, timeout_addr).map(|value| Some(value.to_host()))
}

fn write_recvmmsg_timeout(
    process: &LinuxProcess,
    timeout_addr: u64,
    timeout: HostTimespec,
    compat: bool,
) -> Result<(), i32> {
    if compat {
        let guest = GuestTimespec32::from_host(timeout);
        return write_guest_pod(process, timeout_addr, &guest);
    }

    write_guest_pod(process, timeout_addr, &GuestTimespec::from_host(timeout))
}

impl NetworkSyscalls for LinuxSyscallDispatcher {
    fn handle_socket(&self, domain: i32, kind: i32, protocol: i32) -> Result<i32, i32> {
        hostcalls::socket(domain, kind, protocol)
    }

    fn handle_connect(&self, fd: i32, addr: u64, len: u64) -> Result<(), i32> {
        self.with_guest_in_ptr(addr, len, |ptr, len| hostcalls::connect(fd, ptr, len))
    }

    fn handle_sendto(
        &self,
        fd: i32,
        guest_buf_addr: u64,
        guest_buf_len: u64,
        flags: i32,
        guest_addr: u64,
        guest_addr_len: u64,
    ) -> Result<usize, i32> {
        self.with_guest_input_buffer(guest_buf_addr, guest_buf_len, |buffer| {
            self.with_guest_in_ptr(guest_addr, guest_addr_len, |addr, addr_len| {
                hostcalls::sendto(fd, buffer.as_ptr(), buffer.len(), flags, addr, addr_len)
            })
        })
    }

    fn handle_recvfrom(
        &self,
        fd: i32,
        guest_buf_addr: u64,
        guest_buf_len: u64,
        flags: i32,
        guest_addr: u64,
        guest_addr_len_addr: u64,
    ) -> Result<usize, i32> {
        let len = guest_len_usize(guest_buf_len)?;
        if len == 0 {
            return self.with_guest_out_len_buf(
                guest_addr,
                guest_addr_len_addr,
                |addr, addr_len| hostcalls::recvfrom(fd, ptr::null_mut(), 0, flags, addr, addr_len),
            );
        }

        if let Some(host_addr) =
            host_output_address_for_guest_range(&self.process, guest_buf_addr, guest_buf_len)?
        {
            return self.with_guest_out_len_buf(
                guest_addr,
                guest_addr_len_addr,
                |addr, addr_len| {
                    hostcalls::recvfrom(fd, host_addr as *mut u8, len, flags, addr, addr_len)
                },
            );
        }

        self.ensure_guest_output_range(guest_buf_addr, guest_buf_len)?;
        let mut buffer = vec![0_u8; len];
        let count =
            self.with_guest_out_len_buf(guest_addr, guest_addr_len_addr, |addr, addr_len| {
                hostcalls::recvfrom(fd, buffer.as_mut_ptr(), len, flags, addr, addr_len)
            })?;
        let copy_len = count.min(len);
        self.process
            .write_memory(guest_buf_addr, &buffer[..copy_len])
            .map_err(map_memory_error_for_guest)?;
        Ok(count)
    }

    fn handle_sendmsg(&self, fd: i32, msg_addr: u64, flags: i32) -> Result<usize, i32> {
        self.handle_sendmsg_typed::<GuestMsgHdr64>(fd, msg_addr, flags)
    }

    fn handle_recvmsg(&self, fd: i32, msg_addr: u64, flags: i32) -> Result<usize, i32> {
        self.handle_recvmsg_typed::<GuestMsgHdr64>(fd, msg_addr, flags)
    }

    fn handle_sendmsg32(&self, fd: i32, msg_addr: u64, flags: i32) -> Result<usize, i32> {
        self.handle_sendmsg_typed::<GuestMsgHdr32>(fd, msg_addr, flags)
    }

    fn handle_recvmsg32(&self, fd: i32, msg_addr: u64, flags: i32) -> Result<usize, i32> {
        self.handle_recvmsg_typed::<GuestMsgHdr32>(fd, msg_addr, flags)
    }

    fn handle_sendmmsg(
        &self,
        fd: i32,
        msgvec_addr: u64,
        vlen: u64,
        flags: i32,
    ) -> Result<usize, i32> {
        self.handle_sendmmsg_typed::<GuestMMsgHdr64>(fd, msgvec_addr, vlen, flags)
    }

    fn handle_recvmmsg(
        &self,
        fd: i32,
        msgvec_addr: u64,
        vlen: u64,
        flags: i32,
        timeout_addr: u64,
    ) -> Result<usize, i32> {
        self.handle_recvmmsg_typed::<GuestMMsgHdr64>(
            fd,
            msgvec_addr,
            vlen,
            flags,
            timeout_addr,
            false,
        )
    }

    fn handle_sendmmsg32(
        &self,
        fd: i32,
        msgvec_addr: u64,
        vlen: u64,
        flags: i32,
    ) -> Result<usize, i32> {
        self.handle_sendmmsg_typed::<GuestMMsgHdr32>(fd, msgvec_addr, vlen, flags)
    }

    fn handle_recvmmsg32(
        &self,
        fd: i32,
        msgvec_addr: u64,
        vlen: u64,
        flags: i32,
        timeout_addr: u64,
    ) -> Result<usize, i32> {
        self.handle_recvmmsg_typed::<GuestMMsgHdr32>(
            fd,
            msgvec_addr,
            vlen,
            flags,
            timeout_addr,
            true,
        )
    }

    fn handle_accept(&self, fd: i32, addr: u64, len_addr: u64) -> Result<i32, i32> {
        self.with_guest_out_len_buf(addr, len_addr, |ptr, len| hostcalls::accept(fd, ptr, len))
    }

    fn handle_accept4(&self, fd: i32, addr: u64, len_addr: u64, flags: i32) -> Result<i32, i32> {
        self.with_guest_out_len_buf(addr, len_addr, |ptr, len| {
            hostcalls::accept4(fd, ptr, len, flags)
        })
    }

    fn handle_shutdown(&self, fd: i32, how: i32) -> Result<(), i32> {
        hostcalls::shutdown(fd, how)
    }

    fn handle_bind(&self, fd: i32, addr: u64, len: u64) -> Result<(), i32> {
        self.with_guest_in_ptr(addr, len, |ptr, len| hostcalls::bind(fd, ptr, len))
    }

    fn handle_listen(&self, fd: i32, backlog: i32) -> Result<(), i32> {
        hostcalls::listen(fd, backlog)
    }

    fn handle_getsockname(&self, fd: i32, addr: u64, len_addr: u64) -> Result<(), i32> {
        self.with_guest_out_len_buf(addr, len_addr, |ptr, len| {
            hostcalls::getsockname(fd, ptr, len)
        })
    }

    fn handle_getpeername(&self, fd: i32, addr: u64, len_addr: u64) -> Result<(), i32> {
        self.with_guest_out_len_buf(addr, len_addr, |ptr, len| {
            hostcalls::getpeername(fd, ptr, len)
        })
    }

    fn handle_socketpair(
        &self,
        domain: i32,
        kind: i32,
        protocol: i32,
        guest_addr: u64,
    ) -> Result<(), i32> {
        let mut sv = [0_i32; 2];
        hostcalls::socketpair(domain, kind, protocol, &mut sv)?;
        let mut bytes = [0_u8; 8];
        bytes[..4].copy_from_slice(&sv[0].to_le_bytes());
        bytes[4..].copy_from_slice(&sv[1].to_le_bytes());
        if let Err(errno) = self
            .process
            .write_memory(guest_addr, &bytes)
            .map_err(map_memory_error_for_guest)
        {
            hostcalls::close_quietly(sv[0]);
            hostcalls::close_quietly(sv[1]);
            return Err(errno);
        }
        Ok(())
    }

    fn handle_setsockopt(
        &self,
        fd: i32,
        level: i32,
        name: i32,
        value_addr: u64,
        value_len: u64,
    ) -> Result<(), i32> {
        self.with_guest_in_ptr(value_addr, value_len, |ptr, len| {
            hostcalls::setsockopt(fd, level, name, ptr, len)
        })
    }

    fn handle_getsockopt(
        &self,
        fd: i32,
        level: i32,
        name: i32,
        value_addr: u64,
        len_addr: u64,
    ) -> Result<(), i32> {
        self.with_guest_out_len_buf(value_addr, len_addr, |ptr, len| {
            hostcalls::getsockopt(fd, level, name, ptr, len)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guest32_control_expands_to_host_layout() {
        let mut guest = Vec::new();
        push_guest32_cmsg(&mut guest, 1, 1, &0x1234_5678_i32.to_ne_bytes()).unwrap();

        let host = guest32_control_to_host(&guest).unwrap();

        assert_eq!(host.len(), 24);
        assert_eq!(read_u64(&host, 0).unwrap(), 20);
        assert_eq!(read_i32(&host, 8).unwrap(), 1);
        assert_eq!(read_i32(&host, 12).unwrap(), 1);
        assert_eq!(&host[16..20], &0x1234_5678_i32.to_ne_bytes());
    }

    #[test]
    fn host_scm_rights_truncation_delivers_prefix_and_reports_dropped_fds() {
        let mut host = Vec::new();
        let mut data = [0_u8; 8];
        data[0..4].copy_from_slice(&101_i32.to_ne_bytes());
        data[4..8].copy_from_slice(&202_i32.to_ne_bytes());
        push_host_cmsg(&mut host, SOL_SOCKET, SCM_RIGHTS, &data)
            .unwrap_or_else(|err| panic!("push failed: {err}"));

        let res = host_control_to_guest32(&host, 16)
            .unwrap_or_else(|err| panic!("convert failed: {err}"));
        assert!(res.truncated);
        assert_eq!(res.written_len, 16);
        assert_eq!(res.delivered_fds, alloc::vec![101]);
        assert_eq!(res.dropped_fds, alloc::vec![202]);
        assert_eq!(read_u32(&res.bytes, 0), Ok(16));
        assert_eq!(read_i32(&res.bytes, 12), Ok(101));
    }

    #[test]
    fn host_control_compacts_to_guest32_layout() {
        let mut host = Vec::new();
        push_host_cmsg(&mut host, 1, 1, &0x1234_5678_i32.to_ne_bytes()).unwrap();

        let result = host_control_to_guest32(&host, 16).unwrap();

        assert!(!result.truncated);
        assert_eq!(result.written_len, 16);
        assert_eq!(result.bytes.len(), 16);
        assert_eq!(read_u32(&result.bytes, 0).unwrap(), 16);
        assert_eq!(read_i32(&result.bytes, 4).unwrap(), 1);
        assert_eq!(read_i32(&result.bytes, 8).unwrap(), 1);
        assert_eq!(&result.bytes[12..16], &0x1234_5678_i32.to_ne_bytes());
    }
}
