# AVX2 cap eliminates the AVX-512 table helper; ordinary tree parser assembly follows.

000000000005cdf0 <<pivco::tree::PivcoTree>::parse_for_decode_into>:
   5cdf0:	55                   	push   rbp
   5cdf1:	48 89 e5             	mov    rbp,rsp
   5cdf4:	41 57                	push   r15
   5cdf6:	41 56                	push   r14
   5cdf8:	41 55                	push   r13
   5cdfa:	41 54                	push   r12
   5cdfc:	53                   	push   rbx
   5cdfd:	48 81 ec 58 0b 00 00 	sub    rsp,0xb58
   5ce04:	49 89 f4             	mov    r12,rsi
   5ce07:	48 89 fb             	mov    rbx,rdi
   5ce0a:	48 85 c9             	test   rcx,rcx
   5ce0d:	0f 84 75 05 00 00    	je     5d388 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x598>
   5ce13:	49 89 c9             	mov    r9,rcx
   5ce16:	49 89 d6             	mov    r14,rdx
   5ce19:	80 3a 0a             	cmp    BYTE PTR [rdx],0xa
   5ce1c:	0f 85 b7 05 00 00    	jne    5d3d9 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x5e9>
   5ce22:	49 81 f9 80 00 00 00 	cmp    r9,0x80
   5ce29:	0f 86 68 0e 00 00    	jbe    5dc97 <<pivco::tree::PivcoTree>::parse_for_decode_into+0xea7>
   5ce2f:	49 81 f9 81 00 00 00 	cmp    r9,0x81
   5ce36:	0f 85 02 0f 00 00    	jne    5dd3e <<pivco::tree::PivcoTree>::parse_for_decode_into+0xf4e>
   5ce3c:	49 8d 7e 01          	lea    rdi,[r14+0x1]
   5ce40:	48 8d 35 4c e7 fb ff 	lea    rsi,[rip+0xfffffffffffbe74c]        # 1b593 <pivco::simd::x86::P16REV_TABB0+0x21d3>
   5ce47:	ba 80 00 00 00       	mov    edx,0x80
   5ce4c:	ff 15 0e e5 08 00    	call   QWORD PTR [rip+0x8e50e]        # eb360 <bcmp@GLIBC_2.2.5>
   5ce52:	85 c0                	test   eax,eax
   5ce54:	0f 84 77 0f 00 00    	je     5ddd1 <<pivco::tree::PivcoTree>::parse_for_decode_into+0xfe1>
   5ce5a:	49 89 dd             	mov    r13,rbx
   5ce5d:	c5 f8 57 c0          	vxorps xmm0,xmm0,xmm0
   5ce61:	c5 fc 11 85 70 fe ff 	vmovups YMMWORD PTR [rbp-0x190],ymm0
   5ce68:	ff 
   5ce69:	c5 fc 11 85 50 fe ff 	vmovups YMMWORD PTR [rbp-0x1b0],ymm0
   5ce70:	ff 
   5ce71:	c5 fc 11 85 30 fe ff 	vmovups YMMWORD PTR [rbp-0x1d0],ymm0
   5ce78:	ff 
   5ce79:	c5 fc 11 85 10 fe ff 	vmovups YMMWORD PTR [rbp-0x1f0],ymm0
   5ce80:	ff 
   5ce81:	c5 fc 11 85 f0 fd ff 	vmovups YMMWORD PTR [rbp-0x210],ymm0
   5ce88:	ff 
   5ce89:	c5 fc 11 85 d0 fd ff 	vmovups YMMWORD PTR [rbp-0x230],ymm0
   5ce90:	ff 
   5ce91:	c5 fc 11 85 b0 fd ff 	vmovups YMMWORD PTR [rbp-0x250],ymm0
   5ce98:	ff 
   5ce99:	c5 fc 11 85 90 fd ff 	vmovups YMMWORD PTR [rbp-0x270],ymm0
   5cea0:	ff 
   5cea1:	48 8b 1d 98 e5 08 00 	mov    rbx,QWORD PTR [rip+0x8e598]        # eb440 <_DYNAMIC+0x3a8>
   5cea8:	48 8b 03             	mov    rax,QWORD PTR [rbx]
   5ceab:	48 85 c0             	test   rax,rax
   5ceae:	0f 84 21 16 00 00    	je     5e4d5 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x16e5>
   5ceb4:	c5 fc 11 85 70 ff ff 	vmovups YMMWORD PTR [rbp-0x90],ymm0
   5cebb:	ff 
   5cebc:	c5 fc 11 85 50 ff ff 	vmovups YMMWORD PTR [rbp-0xb0],ymm0
   5cec3:	ff 
   5cec4:	c5 fc 11 85 30 ff ff 	vmovups YMMWORD PTR [rbp-0xd0],ymm0
   5cecb:	ff 
   5cecc:	c5 fc 11 85 10 ff ff 	vmovups YMMWORD PTR [rbp-0xf0],ymm0
   5ced3:	ff 
   5ced4:	31 c0                	xor    eax,eax
   5ced6:	66 2e 0f 1f 84 00 00 	cs nop WORD PTR [rax+rax*1+0x0]
   5cedd:	00 00 00 
   5cee0:	41 0f b6 4c 06 01    	movzx  ecx,BYTE PTR [r14+rax*1+0x1]
   5cee6:	89 ca                	mov    edx,ecx
   5cee8:	c1 ea 04             	shr    edx,0x4
   5ceeb:	83 e1 0f             	and    ecx,0xf
   5ceee:	88 8c 45 90 fd ff ff 	mov    BYTE PTR [rbp+rax*2-0x270],cl
   5cef5:	88 94 45 91 fd ff ff 	mov    BYTE PTR [rbp+rax*2-0x26f],dl
   5cefc:	48 ff 84 cd 10 ff ff 	inc    QWORD PTR [rbp+rcx*8-0xf0]
   5cf03:	ff 
   5cf04:	48 ff 84 d5 10 ff ff 	inc    QWORD PTR [rbp+rdx*8-0xf0]
   5cf0b:	ff 
   5cf0c:	41 0f b6 4c 06 02    	movzx  ecx,BYTE PTR [r14+rax*1+0x2]
   5cf12:	89 ca                	mov    edx,ecx
   5cf14:	c1 ea 04             	shr    edx,0x4
   5cf17:	83 e1 0f             	and    ecx,0xf
   5cf1a:	88 8c 45 92 fd ff ff 	mov    BYTE PTR [rbp+rax*2-0x26e],cl
   5cf21:	88 94 45 93 fd ff ff 	mov    BYTE PTR [rbp+rax*2-0x26d],dl
   5cf28:	48 83 c0 02          	add    rax,0x2
   5cf2c:	48 ff 84 cd 10 ff ff 	inc    QWORD PTR [rbp+rcx*8-0xf0]
   5cf33:	ff 
   5cf34:	48 ff 84 d5 10 ff ff 	inc    QWORD PTR [rbp+rdx*8-0xf0]
   5cf3b:	ff 
   5cf3c:	48 3d 80 00 00 00    	cmp    rax,0x80
   5cf42:	75 9c                	jne    5cee0 <<pivco::tree::PivcoTree>::parse_for_decode_into+0xf0>
   5cf44:	c5 fe 6f 85 70 ff ff 	vmovdqu ymm0,YMMWORD PTR [rbp-0x90]
   5cf4b:	ff 
   5cf4c:	c4 e2 7d 17 c0       	vptest ymm0,ymm0
   5cf51:	0f 85 97 15 00 00    	jne    5e4ee <<pivco::tree::PivcoTree>::parse_for_decode_into+0x16fe>
   5cf57:	b8 00 01 00 00       	mov    eax,0x100
   5cf5c:	48 2b 85 10 ff ff ff 	sub    rax,QWORD PTR [rbp-0xf0]
   5cf63:	48 89 85 f0 fe ff ff 	mov    QWORD PTR [rbp-0x110],rax
   5cf6a:	48 83 f8 01          	cmp    rax,0x1
   5cf6e:	0f 86 4d 0f 00 00    	jbe    5dec1 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x10d1>
   5cf74:	c5 f9 ef c0          	vpxor  xmm0,xmm0,xmm0
   5cf78:	c5 fe 7f 85 d0 fe ff 	vmovdqu YMMWORD PTR [rbp-0x130],ymm0
   5cf7f:	ff 
   5cf80:	c5 fe 7f 85 b0 fe ff 	vmovdqu YMMWORD PTR [rbp-0x150],ymm0
   5cf87:	ff 
   5cf88:	c5 fe 7f 85 90 fe ff 	vmovdqu YMMWORD PTR [rbp-0x170],ymm0
   5cf8f:	ff 
   5cf90:	48 8d 45 90          	lea    rax,[rbp-0x70]
   5cf94:	48 8d 8d 10 ff ff ff 	lea    rcx,[rbp-0xf0]
   5cf9b:	48 89 8d 88 f8 ff ff 	mov    QWORD PTR [rbp-0x778],rcx
   5cfa2:	48 89 85 90 f8 ff ff 	mov    QWORD PTR [rbp-0x770],rax
   5cfa9:	48 c7 85 98 f8 ff ff 	mov    QWORD PTR [rbp-0x768],0x0
   5cfb0:	00 00 00 00 
   5cfb4:	48 c7 85 a0 f8 ff ff 	mov    QWORD PTR [rbp-0x760],0xc
   5cfbb:	0c 00 00 00 
   5cfbf:	48 c7 85 a8 f8 ff ff 	mov    QWORD PTR [rbp-0x758],0x1
   5cfc6:	01 00 00 00 
   5cfca:	be 01 00 00 00       	mov    esi,0x1
   5cfcf:	31 db                	xor    ebx,ebx
   5cfd1:	4c 8d bd 88 f8 ff ff 	lea    r15,[rbp-0x778]
   5cfd8:	48 85 f6             	test   rsi,rsi
   5cfdb:	0f 84 9f 00 00 00    	je     5d080 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x290>
   5cfe1:	eb 7a                	jmp    5d05d <<pivco::tree::PivcoTree>::parse_for_decode_into+0x26d>
   5cfe3:	66 66 66 66 2e 0f 1f 	data16 data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
   5cfea:	84 00 00 00 00 00 
   5cff0:	48 ff c8             	dec    rax
   5cff3:	48 89 85 a0 f8 ff ff 	mov    QWORD PTR [rbp-0x760],rax
   5cffa:	48 8b 95 88 f8 ff ff 	mov    rdx,QWORD PTR [rbp-0x778]
   5d001:	48 3b 95 90 f8 ff ff 	cmp    rdx,QWORD PTR [rbp-0x770]
   5d008:	74 24                	je     5d02e <<pivco::tree::PivcoTree>::parse_for_decode_into+0x23e>
   5d00a:	48 8d 42 08          	lea    rax,[rdx+0x8]
   5d00e:	48 89 85 88 f8 ff ff 	mov    QWORD PTR [rbp-0x778],rax
   5d015:	48 8b 85 98 f8 ff ff 	mov    rax,QWORD PTR [rbp-0x768]
   5d01c:	48 8d 48 01          	lea    rcx,[rax+0x1]
   5d020:	48 89 8d 98 f8 ff ff 	mov    QWORD PTR [rbp-0x768],rcx
   5d027:	48 85 d2             	test   rdx,rdx
   5d02a:	75 09                	jne    5d035 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x245>
   5d02c:	eb 62                	jmp    5d090 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x2a0>
   5d02e:	31 d2                	xor    edx,edx
   5d030:	48 85 d2             	test   rdx,rdx
   5d033:	74 5b                	je     5d090 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x2a0>
   5d035:	48 83 f8 0c          	cmp    rax,0xc
   5d039:	0f 83 2c 15 00 00    	jae    5e56b <<pivco::tree::PivcoTree>::parse_for_decode_into+0x177b>
   5d03f:	48 8b 0a             	mov    rcx,QWORD PTR [rdx]
   5d042:	48 89 8c c5 90 fe ff 	mov    QWORD PTR [rbp+rax*8-0x170],rcx
   5d049:	ff 
   5d04a:	48 85 c9             	test   rcx,rcx
   5d04d:	48 0f 45 d8          	cmovne rbx,rax
   5d051:	48 8b b5 a8 f8 ff ff 	mov    rsi,QWORD PTR [rbp-0x758]
   5d058:	48 85 f6             	test   rsi,rsi
   5d05b:	74 23                	je     5d080 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x290>
   5d05d:	48 c7 85 a8 f8 ff ff 	mov    QWORD PTR [rbp-0x758],0x0
   5d064:	00 00 00 00 
   5d068:	4c 89 ff             	mov    rdi,r15
   5d06b:	c5 f8 77             	vzeroupper
   5d06e:	e8 ad e5 00 00       	call   6b620 <<core::iter::adapters::take::Take<core::iter::adapters::enumerate::Enumerate<core::slice::iter::Iter<usize>>> as core::iter::traits::iterator::Iterator>::nth>
   5d073:	48 85 d2             	test   rdx,rdx
   5d076:	75 bd                	jne    5d035 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x245>
   5d078:	eb 16                	jmp    5d090 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x2a0>
   5d07a:	66 0f 1f 44 00 00    	nop    WORD PTR [rax+rax*1+0x0]
   5d080:	48 8b 85 a0 f8 ff ff 	mov    rax,QWORD PTR [rbp-0x760]
   5d087:	48 85 c0             	test   rax,rax
   5d08a:	0f 85 60 ff ff ff    	jne    5cff0 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x200>
   5d090:	4d 89 e7             	mov    r15,r12
   5d093:	be 01 00 00 00       	mov    esi,0x1
   5d098:	c4 62 e1 f7 f6       	shlx   r14,rsi,rbx
   5d09d:	4c 89 75 b0          	mov    QWORD PTR [rbp-0x50],r14
   5d0a1:	48 c7 45 c8 00 00 00 	mov    QWORD PTR [rbp-0x38],0x0
   5d0a8:	00 
   5d0a9:	48 8d 85 f0 fe ff ff 	lea    rax,[rbp-0x110]
   5d0b0:	48 8d 4b 01          	lea    rcx,[rbx+0x1]
   5d0b4:	48 8d 95 90 fe ff ff 	lea    rdx,[rbp-0x170]
   5d0bb:	48 89 95 88 f8 ff ff 	mov    QWORD PTR [rbp-0x778],rdx
   5d0c2:	48 89 85 90 f8 ff ff 	mov    QWORD PTR [rbp-0x770],rax
   5d0c9:	48 c7 85 98 f8 ff ff 	mov    QWORD PTR [rbp-0x768],0x0
   5d0d0:	00 00 00 00 
   5d0d4:	48 89 8d a0 f8 ff ff 	mov    QWORD PTR [rbp-0x760],rcx
   5d0db:	48 c7 85 a8 f8 ff ff 	mov    QWORD PTR [rbp-0x758],0x1
   5d0e2:	01 00 00 00 
   5d0e6:	45 31 e4             	xor    r12d,r12d
   5d0e9:	48 85 f6             	test   rsi,rsi
   5d0ec:	0f 84 9e 00 00 00    	je     5d190 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x3a0>
   5d0f2:	eb 6d                	jmp    5d161 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x371>
   5d0f4:	66 66 66 2e 0f 1f 84 	data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
   5d0fb:	00 00 00 00 00 
   5d100:	48 ff c8             	dec    rax
   5d103:	48 89 85 a0 f8 ff ff 	mov    QWORD PTR [rbp-0x760],rax
   5d10a:	48 8b 95 88 f8 ff ff 	mov    rdx,QWORD PTR [rbp-0x778]
   5d111:	48 3b 95 90 f8 ff ff 	cmp    rdx,QWORD PTR [rbp-0x770]
   5d118:	74 24                	je     5d13e <<pivco::tree::PivcoTree>::parse_for_decode_into+0x34e>
   5d11a:	48 8d 42 08          	lea    rax,[rdx+0x8]
   5d11e:	48 89 85 88 f8 ff ff 	mov    QWORD PTR [rbp-0x778],rax
   5d125:	48 8b 85 98 f8 ff ff 	mov    rax,QWORD PTR [rbp-0x768]
   5d12c:	48 8d 48 01          	lea    rcx,[rax+0x1]
   5d130:	48 89 8d 98 f8 ff ff 	mov    QWORD PTR [rbp-0x768],rcx
   5d137:	48 85 d2             	test   rdx,rdx
   5d13a:	75 09                	jne    5d145 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x355>
   5d13c:	eb 62                	jmp    5d1a0 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x3b0>
   5d13e:	31 d2                	xor    edx,edx
   5d140:	48 85 d2             	test   rdx,rdx
   5d143:	74 5b                	je     5d1a0 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x3b0>
   5d145:	89 d9                	mov    ecx,ebx
   5d147:	29 c1                	sub    ecx,eax
   5d149:	c4 e2 f1 f7 02       	shlx   rax,QWORD PTR [rdx],rcx
   5d14e:	49 01 c4             	add    r12,rax
   5d151:	4c 89 65 c8          	mov    QWORD PTR [rbp-0x38],r12
   5d155:	48 8b b5 a8 f8 ff ff 	mov    rsi,QWORD PTR [rbp-0x758]
   5d15c:	48 85 f6             	test   rsi,rsi
   5d15f:	74 2f                	je     5d190 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x3a0>
   5d161:	48 c7 85 a8 f8 ff ff 	mov    QWORD PTR [rbp-0x758],0x0
   5d168:	00 00 00 00 
   5d16c:	48 8d bd 88 f8 ff ff 	lea    rdi,[rbp-0x778]
   5d173:	c5 f8 77             	vzeroupper
   5d176:	e8 a5 e4 00 00       	call   6b620 <<core::iter::adapters::take::Take<core::iter::adapters::enumerate::Enumerate<core::slice::iter::Iter<usize>>> as core::iter::traits::iterator::Iterator>::nth>
   5d17b:	48 85 d2             	test   rdx,rdx
   5d17e:	75 c5                	jne    5d145 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x355>
   5d180:	eb 1e                	jmp    5d1a0 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x3b0>
   5d182:	66 66 66 66 66 2e 0f 	data16 data16 data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
   5d189:	1f 84 00 00 00 00 00 
   5d190:	48 8b 85 a0 f8 ff ff 	mov    rax,QWORD PTR [rbp-0x760]
   5d197:	48 85 c0             	test   rax,rax
   5d19a:	0f 85 60 ff ff ff    	jne    5d100 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x310>
   5d1a0:	4d 39 f4             	cmp    r12,r14
   5d1a3:	0f 85 5a 0d 00 00    	jne    5df03 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x1113>
   5d1a9:	31 c0                	xor    eax,eax
   5d1ab:	4d 89 fc             	mov    r12,r15
   5d1ae:	66 90                	xchg   ax,ax
   5d1b0:	66 c7 84 c5 80 f4 ff 	mov    WORD PTR [rbp+rax*8-0xb80],0x0
   5d1b7:	ff 00 00 
   5d1ba:	66 c7 84 c5 88 f4 ff 	mov    WORD PTR [rbp+rax*8-0xb78],0x0
   5d1c1:	ff 00 00 
   5d1c4:	66 c7 84 c5 90 f4 ff 	mov    WORD PTR [rbp+rax*8-0xb70],0x0
   5d1cb:	ff 00 00 
   5d1ce:	66 c7 84 c5 98 f4 ff 	mov    WORD PTR [rbp+rax*8-0xb68],0x0
   5d1d5:	ff 00 00 
   5d1d8:	66 c7 84 c5 a0 f4 ff 	mov    WORD PTR [rbp+rax*8-0xb60],0x0
   5d1df:	ff 00 00 
   5d1e2:	66 c7 84 c5 a8 f4 ff 	mov    WORD PTR [rbp+rax*8-0xb58],0x0
   5d1e9:	ff 00 00 
   5d1ec:	66 c7 84 c5 b0 f4 ff 	mov    WORD PTR [rbp+rax*8-0xb50],0x0
   5d1f3:	ff 00 00 
   5d1f6:	66 c7 84 c5 b8 f4 ff 	mov    WORD PTR [rbp+rax*8-0xb48],0x0
   5d1fd:	ff 00 00 
   5d200:	48 83 c0 08          	add    rax,0x8
   5d204:	48 3d 80 00 00 00    	cmp    rax,0x80
   5d20a:	75 a4                	jne    5d1b0 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x3c0>
   5d20c:	c5 f9 ef c0          	vpxor  xmm0,xmm0,xmm0
   5d210:	c5 fe 7f 85 68 fd ff 	vmovdqu YMMWORD PTR [rbp-0x298],ymm0
   5d217:	ff 
   5d218:	c5 fe 7f 85 48 fd ff 	vmovdqu YMMWORD PTR [rbp-0x2b8],ymm0
   5d21f:	ff 
   5d220:	c5 fe 7f 85 28 fd ff 	vmovdqu YMMWORD PTR [rbp-0x2d8],ymm0
   5d227:	ff 
   5d228:	c5 fe 7f 85 08 fd ff 	vmovdqu YMMWORD PTR [rbp-0x2f8],ymm0
   5d22f:	ff 
   5d230:	c5 fe 7f 85 e8 fc ff 	vmovdqu YMMWORD PTR [rbp-0x318],ymm0
   5d237:	ff 
   5d238:	c5 fe 7f 85 c8 fc ff 	vmovdqu YMMWORD PTR [rbp-0x338],ymm0
   5d23f:	ff 
   5d240:	c5 fe 7f 85 a8 fc ff 	vmovdqu YMMWORD PTR [rbp-0x358],ymm0
   5d247:	ff 
   5d248:	c5 fe 7f 85 88 fc ff 	vmovdqu YMMWORD PTR [rbp-0x378],ymm0
   5d24f:	ff 
   5d250:	4c 8d bd 88 f8 ff ff 	lea    r15,[rbp-0x778]
   5d257:	48 8d b5 80 f4 ff ff 	lea    rsi,[rbp-0xb80]
   5d25e:	ba 00 04 00 00       	mov    edx,0x400
   5d263:	4c 89 ff             	mov    rdi,r15
   5d266:	c5 f8 77             	vzeroupper
   5d269:	ff 15 f1 e1 08 00    	call   QWORD PTR [rip+0x8e1f1]        # eb460 <memcpy@GLIBC_2.14>
   5d26f:	66 c7 85 88 fd ff ff 	mov    WORD PTR [rbp-0x278],0x0
   5d276:	00 00 
   5d278:	48 8d bd 90 fd ff ff 	lea    rdi,[rbp-0x270]
   5d27f:	48 8d b5 90 fe ff ff 	lea    rsi,[rbp-0x170]
   5d286:	48 89 da             	mov    rdx,rbx
   5d289:	4c 89 f9             	mov    rcx,r15
   5d28c:	e8 2f dd ff ff       	call   5afc0 <pivco::tree::build_flat_aware_from_code_lens::<128>>
   5d291:	48 83 bd 10 ff ff ff 	cmp    QWORD PTR [rbp-0xf0],0x0
   5d298:	00 
   5d299:	89 c3                	mov    ebx,eax
   5d29b:	41 0f 94 84 24 09 09 	sete   BYTE PTR [r12+0x909]
   5d2a2:	00 00 
   5d2a4:	41 c6 84 24 0a 09 00 	mov    BYTE PTR [r12+0x90a],0x0
   5d2ab:	00 00 
   5d2ad:	4d 8d bc 24 02 07 00 	lea    r15,[r12+0x702]
   5d2b4:	00 
   5d2b5:	41 0f b7 94 24 02 09 	movzx  edx,WORD PTR [r12+0x902]
   5d2bc:	00 00 
   5d2be:	48 85 d2             	test   rdx,rdx
   5d2c1:	74 22                	je     5d2e5 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x4f5>
   5d2c3:	81 fa 01 02 00 00    	cmp    edx,0x201
   5d2c9:	0f 83 ec 11 00 00    	jae    5e4bb <<pivco::tree::PivcoTree>::parse_for_decode_into+0x16cb>
   5d2cf:	4c 89 ff             	mov    rdi,r15
   5d2d2:	31 f6                	xor    esi,esi
   5d2d4:	ff 15 b6 e1 08 00    	call   QWORD PTR [rip+0x8e1b6]        # eb490 <memset@GLIBC_2.2.5>
   5d2da:	66 41 c7 84 24 02 09 	mov    WORD PTR [r12+0x902],0x0
   5d2e1:	00 00 00 00 
   5d2e5:	4d 8d 84 24 00 01 00 	lea    r8,[r12+0x100]
   5d2ec:	00 
   5d2ed:	66 41 c7 84 24 00 07 	mov    WORD PTR [r12+0x700],0x0
   5d2f4:	00 00 00 00 
   5d2f8:	48 8d bd 88 f8 ff ff 	lea    rdi,[rbp-0x778]
   5d2ff:	45 31 f6             	xor    r14d,r14d
   5d302:	89 de                	mov    esi,ebx
   5d304:	31 d2                	xor    edx,edx
   5d306:	4c 89 f9             	mov    rcx,r15
   5d309:	e8 52 cd ff ff       	call   5a060 <pivco::tree::compile_arena_subtree::<128, false>>
   5d30e:	66 41 c7 84 24 07 09 	mov    WORD PTR [r12+0x907],0x0
   5d315:	00 00 00 00 
   5d319:	c5 f9 ef c0          	vpxor  xmm0,xmm0,xmm0
   5d31d:	c5 fe 7f 85 60 f5 ff 	vmovdqu YMMWORD PTR [rbp-0xaa0],ymm0
   5d324:	ff 
   5d325:	c5 fe 7f 85 40 f5 ff 	vmovdqu YMMWORD PTR [rbp-0xac0],ymm0
   5d32c:	ff 
   5d32d:	c5 fe 7f 85 20 f5 ff 	vmovdqu YMMWORD PTR [rbp-0xae0],ymm0
   5d334:	ff 
   5d335:	c5 fe 7f 85 00 f5 ff 	vmovdqu YMMWORD PTR [rbp-0xb00],ymm0
   5d33c:	ff 
   5d33d:	c5 fe 7f 85 e0 f4 ff 	vmovdqu YMMWORD PTR [rbp-0xb20],ymm0
   5d344:	ff 
   5d345:	c5 fe 7f 85 c0 f4 ff 	vmovdqu YMMWORD PTR [rbp-0xb40],ymm0
   5d34c:	ff 
   5d34d:	c5 fe 7f 85 a0 f4 ff 	vmovdqu YMMWORD PTR [rbp-0xb60],ymm0
   5d354:	ff 
   5d355:	41 0f b7 bc 24 00 07 	movzx  edi,WORD PTR [r12+0x700]
   5d35c:	00 00 
   5d35e:	c5 fe 7f 85 80 f4 ff 	vmovdqu YMMWORD PTR [rbp-0xb80],ymm0
   5d365:	ff 
   5d366:	48 85 ff             	test   rdi,rdi
   5d369:	0f 84 00 0f 00 00    	je     5e26f <<pivco::tree::PivcoTree>::parse_for_decode_into+0x147f>
   5d36f:	48 8d 04 7f          	lea    rax,[rdi+rdi*2]
   5d373:	48 ff cf             	dec    rdi
   5d376:	49 8d 04 44          	lea    rax,[r12+rax*2]
   5d37a:	48 05 fd 00 00 00    	add    rax,0xfd
   5d380:	4c 89 eb             	mov    rbx,r13
   5d383:	e9 66 07 00 00       	jmp    5daee <<pivco::tree::PivcoTree>::parse_for_decode_into+0xcfe>
   5d388:	ff 15 aa df 08 00    	call   QWORD PTR [rip+0x8dfaa]        # eb338 <_DYNAMIC+0x2a0>
   5d38e:	bf 18 00 00 00       	mov    edi,0x18
   5d393:	be 01 00 00 00       	mov    esi,0x1
   5d398:	ff 15 a2 df 08 00    	call   QWORD PTR [rip+0x8dfa2]        # eb340 <_DYNAMIC+0x2a8>
   5d39e:	48 85 c0             	test   rax,rax
   5d3a1:	0f 84 b4 11 00 00    	je     5e55b <<pivco::tree::PivcoTree>::parse_for_decode_into+0x176b>
   5d3a7:	c5 fa 6f 05 76 e1 fb 	vmovdqu xmm0,XMMWORD PTR [rip+0xfffffffffffbe176]        # 1b525 <pivco::simd::x86::P16REV_TABB0+0x2165>
   5d3ae:	ff 
   5d3af:	c5 fa 7f 00          	vmovdqu XMMWORD PTR [rax],xmm0
   5d3b3:	48 b9 6d 65 74 61 64 	movabs rcx,0x617461646174656d
   5d3ba:	61 74 61 
   5d3bd:	48 89 48 10          	mov    QWORD PTR [rax+0x10],rcx
   5d3c1:	48 c7 03 18 00 00 00 	mov    QWORD PTR [rbx],0x18
   5d3c8:	48 89 43 08          	mov    QWORD PTR [rbx+0x8],rax
   5d3cc:	48 c7 43 10 18 00 00 	mov    QWORD PTR [rbx+0x10],0x18
   5d3d3:	00 
   5d3d4:	e9 ea 0e 00 00       	jmp    5e2c3 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x14d3>
   5d3d9:	c5 f9 ef c0          	vpxor  xmm0,xmm0,xmm0
   5d3dd:	c5 fe 7f 85 90 fd ff 	vmovdqu YMMWORD PTR [rbp-0x270],ymm0
   5d3e4:	ff 
   5d3e5:	41 c6 84 24 0a 09 00 	mov    BYTE PTR [r12+0x90a],0x0
   5d3ec:	00 00 
   5d3ee:	49 8d 84 24 02 07 00 	lea    rax,[r12+0x702]
   5d3f5:	00 
   5d3f6:	48 89 85 08 ff ff ff 	mov    QWORD PTR [rbp-0xf8],rax
   5d3fd:	41 0f b7 94 24 02 09 	movzx  edx,WORD PTR [r12+0x902]
   5d404:	00 00 
   5d406:	48 85 d2             	test   rdx,rdx
   5d409:	4c 89 4d d0          	mov    QWORD PTR [rbp-0x30],r9
   5d40d:	74 2e                	je     5d43d <<pivco::tree::PivcoTree>::parse_for_decode_into+0x64d>
   5d40f:	81 fa 01 02 00 00    	cmp    edx,0x201
   5d415:	0f 83 a0 10 00 00    	jae    5e4bb <<pivco::tree::PivcoTree>::parse_for_decode_into+0x16cb>
   5d41b:	49 8d bc 24 02 07 00 	lea    rdi,[r12+0x702]
   5d422:	00 
   5d423:	31 f6                	xor    esi,esi
   5d425:	c5 f8 77             	vzeroupper
   5d428:	ff 15 62 e0 08 00    	call   QWORD PTR [rip+0x8e062]        # eb490 <memset@GLIBC_2.2.5>
   5d42e:	66 41 c7 84 24 02 09 	mov    WORD PTR [r12+0x902],0x0
   5d435:	00 00 00 00 
   5d439:	4c 8b 4d d0          	mov    r9,QWORD PTR [rbp-0x30]
   5d43d:	48 89 5d c0          	mov    QWORD PTR [rbp-0x40],rbx
   5d441:	49 8d 9c 24 00 01 00 	lea    rbx,[r12+0x100]
   5d448:	00 
   5d449:	66 41 c7 84 24 00 07 	mov    WORD PTR [r12+0x700],0x0
   5d450:	00 00 00 00 
   5d454:	c6 85 80 f4 ff ff 02 	mov    BYTE PTR [rbp-0xb80],0x2
   5d45b:	66 c7 85 82 f4 ff ff 	mov    WORD PTR [rbp-0xb7e],0x0
   5d462:	00 00 
   5d464:	c6 85 84 f4 ff ff 02 	mov    BYTE PTR [rbp-0xb7c],0x2
   5d46b:	66 c7 85 86 f4 ff ff 	mov    WORD PTR [rbp-0xb7a],0x0
   5d472:	00 00 
   5d474:	c6 85 88 f4 ff ff 02 	mov    BYTE PTR [rbp-0xb78],0x2
   5d47b:	66 c7 85 8a f4 ff ff 	mov    WORD PTR [rbp-0xb76],0x0
   5d482:	00 00 
   5d484:	c6 85 8c f4 ff ff 02 	mov    BYTE PTR [rbp-0xb74],0x2
   5d48b:	66 c7 85 8e f4 ff ff 	mov    WORD PTR [rbp-0xb72],0x0
   5d492:	00 00 
   5d494:	c6 85 90 f4 ff ff 02 	mov    BYTE PTR [rbp-0xb70],0x2
   5d49b:	66 c7 85 92 f4 ff ff 	mov    WORD PTR [rbp-0xb6e],0x0
   5d4a2:	00 00 
   5d4a4:	c6 85 94 f4 ff ff 02 	mov    BYTE PTR [rbp-0xb6c],0x2
   5d4ab:	66 c7 85 96 f4 ff ff 	mov    WORD PTR [rbp-0xb6a],0x0
   5d4b2:	00 00 
   5d4b4:	c6 85 98 f4 ff ff 02 	mov    BYTE PTR [rbp-0xb68],0x2
   5d4bb:	66 c7 85 9a f4 ff ff 	mov    WORD PTR [rbp-0xb66],0x0
   5d4c2:	00 00 
   5d4c4:	c6 85 9c f4 ff ff 02 	mov    BYTE PTR [rbp-0xb64],0x2
   5d4cb:	66 c7 85 9e f4 ff ff 	mov    WORD PTR [rbp-0xb62],0x0
   5d4d2:	00 00 
   5d4d4:	c6 85 a0 f4 ff ff 02 	mov    BYTE PTR [rbp-0xb60],0x2
   5d4db:	66 c7 85 a2 f4 ff ff 	mov    WORD PTR [rbp-0xb5e],0x0
   5d4e2:	00 00 
   5d4e4:	c6 85 a4 f4 ff ff 02 	mov    BYTE PTR [rbp-0xb5c],0x2
   5d4eb:	66 c7 85 a6 f4 ff ff 	mov    WORD PTR [rbp-0xb5a],0x0
   5d4f2:	00 00 
   5d4f4:	c6 85 a8 f4 ff ff 02 	mov    BYTE PTR [rbp-0xb58],0x2
   5d4fb:	66 c7 85 aa f4 ff ff 	mov    WORD PTR [rbp-0xb56],0x0
   5d502:	00 00 
   5d504:	48 c7 45 c8 00 00 00 	mov    QWORD PTR [rbp-0x38],0x0
   5d50b:	00 
   5d50c:	45 31 ed             	xor    r13d,r13d
   5d50f:	41 bb 01 00 00 00    	mov    r11d,0x1
   5d515:	48 c7 45 a0 00 00 00 	mov    QWORD PTR [rbp-0x60],0x0
   5d51c:	00 
   5d51d:	45 31 ff             	xor    r15d,r15d
   5d520:	48 c7 45 98 00 00 00 	mov    QWORD PTR [rbp-0x68],0x0
   5d527:	00 
   5d528:	4c 89 75 90          	mov    QWORD PTR [rbp-0x70],r14
   5d52c:	43 0f b6 0c 3e       	movzx  ecx,BYTE PTR [r14+r15*1]
   5d531:	88 4d b0             	mov    BYTE PTR [rbp-0x50],cl
   5d534:	83 f9 02             	cmp    ecx,0x2
   5d537:	73 27                	jae    5d560 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x770>
   5d539:	0f b6 85 91 f8 ff ff 	movzx  eax,BYTE PTR [rbp-0x76f]
   5d540:	49 8d 7f 01          	lea    rdi,[r15+0x1]
   5d544:	0f b6 c9             	movzx  ecx,cl
   5d547:	48 8d 15 b2 df fb ff 	lea    rdx,[rip+0xfffffffffffbdfb2]        # 1b500 <pivco::simd::x86::P16REV_TABB0+0x2140>
   5d54e:	48 63 0c 8a          	movsxd rcx,DWORD PTR [rdx+rcx*4]
   5d552:	48 01 d1             	add    rcx,rdx
   5d555:	ff e1                	jmp    rcx
   5d557:	66 0f 1f 84 00 00 00 	nop    WORD PTR [rax+rax*1+0x0]
   5d55e:	00 00 
   5d560:	83 f9 0a             	cmp    ecx,0xa
   5d563:	75 2b                	jne    5d590 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x7a0>
   5d565:	0f b6 85 91 f8 ff ff 	movzx  eax,BYTE PTR [rbp-0x76f]
   5d56c:	49 8d 7f 01          	lea    rdi,[r15+0x1]
   5d570:	b1 03                	mov    cl,0x3
   5d572:	0f b6 c9             	movzx  ecx,cl
   5d575:	48 8d 15 84 df fb ff 	lea    rdx,[rip+0xfffffffffffbdf84]        # 1b500 <pivco::simd::x86::P16REV_TABB0+0x2140>
   5d57c:	48 63 0c 8a          	movsxd rcx,DWORD PTR [rdx+rcx*4]
   5d580:	48 01 d1             	add    rcx,rdx
   5d583:	ff e1                	jmp    rcx
   5d585:	66 66 2e 0f 1f 84 00 	data16 cs nop WORD PTR [rax+rax*1+0x0]
   5d58c:	00 00 00 00 
   5d590:	8d 41 fe             	lea    eax,[rcx-0x2]
   5d593:	3c 07                	cmp    al,0x7
   5d595:	73 11                	jae    5d5a8 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x7b8>
   5d597:	c6 85 90 f8 ff ff 02 	mov    BYTE PTR [rbp-0x770],0x2
   5d59e:	88 8d 91 f8 ff ff    	mov    BYTE PTR [rbp-0x76f],cl
   5d5a4:	b1 02                	mov    cl,0x2
   5d5a6:	eb 91                	jmp    5d539 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x749>
   5d5a8:	48 8d 45 b0          	lea    rax,[rbp-0x50]
   5d5ac:	48 89 85 90 fe ff ff 	mov    QWORD PTR [rbp-0x170],rax
   5d5b3:	48 8b 05 5e de 08 00 	mov    rax,QWORD PTR [rip+0x8de5e]        # eb418 <_DYNAMIC+0x380>
   5d5ba:	48 89 85 98 fe ff ff 	mov    QWORD PTR [rbp-0x168],rax
   5d5c1:	48 8d bd 88 f8 ff ff 	lea    rdi,[rbp-0x778]
   5d5c8:	48 8d 35 f1 52 fb ff 	lea    rsi,[rip+0xfffffffffffb52f1]        # 128c0 <anon.e73ff94a9e80cde64eb70bfb1094555c.24.llvm.8852629815384774019+0xbb6>
   5d5cf:	48 8d 95 90 fe ff ff 	lea    rdx,[rbp-0x170]
   5d5d6:	c5 f8 77             	vzeroupper
   5d5d9:	ff 15 89 de 08 00    	call   QWORD PTR [rip+0x8de89]        # eb468 <_DYNAMIC+0x3d0>
   5d5df:	48 8b 95 88 f8 ff ff 	mov    rdx,QWORD PTR [rbp-0x778]
   5d5e6:	0f b6 8d 90 f8 ff ff 	movzx  ecx,BYTE PTR [rbp-0x770]
   5d5ed:	0f b6 85 91 f8 ff ff 	movzx  eax,BYTE PTR [rbp-0x76f]
   5d5f4:	48 83 fa ff          	cmp    rdx,0xffffffffffffffff
   5d5f8:	0f 85 01 0e 00 00    	jne    5e3ff <<pivco::tree::PivcoTree>::parse_for_decode_into+0x160f>
   5d5fe:	49 8d 7f 01          	lea    rdi,[r15+0x1]
   5d602:	0f b6 c9             	movzx  ecx,cl
   5d605:	48 8d 15 f4 de fb ff 	lea    rdx,[rip+0xfffffffffffbdef4]        # 1b500 <pivco::simd::x86::P16REV_TABB0+0x2140>
   5d60c:	48 63 0c 8a          	movsxd rcx,DWORD PTR [rdx+rcx*4]
   5d610:	48 01 d1             	add    rcx,rdx
   5d613:	4c 8b 4d d0          	mov    r9,QWORD PTR [rbp-0x30]
   5d617:	41 bb 01 00 00 00    	mov    r11d,0x1
   5d61d:	ff e1                	jmp    rcx
   5d61f:	90                   	nop
   5d620:	4c 39 cf             	cmp    rdi,r9
   5d623:	0f 83 93 09 00 00    	jae    5dfbc <<pivco::tree::PivcoTree>::parse_for_decode_into+0x11cc>
   5d629:	43 0f b6 4c 3e 01    	movzx  ecx,BYTE PTR [r14+r15*1+0x1]
   5d62f:	88 8d 90 fe ff ff    	mov    BYTE PTR [rbp-0x170],cl
   5d635:	49 83 c7 02          	add    r15,0x2
   5d639:	89 c8                	mov    eax,ecx
   5d63b:	c1 e8 06             	shr    eax,0x6
   5d63e:	48 8b 94 c5 90 fd ff 	mov    rdx,QWORD PTR [rbp+rax*8-0x270]
   5d645:	ff 
   5d646:	48 0f a3 ca          	bt     rdx,rcx
   5d64a:	0f 82 b2 0a 00 00    	jb     5e102 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x1312>
   5d650:	c4 c2 f1 f7 f3       	shlx   rsi,r11,rcx
   5d655:	48 09 d6             	or     rsi,rdx
   5d658:	48 89 b4 c5 90 fd ff 	mov    QWORD PTR [rbp+rax*8-0x270],rsi
   5d65f:	ff 
   5d660:	41 0f b7 84 24 02 09 	movzx  eax,WORD PTR [r12+0x902]
   5d667:	00 00 
   5d669:	48 3d 00 02 00 00    	cmp    rax,0x200
   5d66f:	0f 83 0a 0e 00 00    	jae    5e47f <<pivco::tree::PivcoTree>::parse_for_decode_into+0x168f>
   5d675:	4c 89 7d b8          	mov    QWORD PTR [rbp-0x48],r15
   5d679:	41 88 8c 04 02 07 00 	mov    BYTE PTR [r12+rax*1+0x702],cl
   5d680:	00 
   5d681:	45 0f b7 bc 24 02 09 	movzx  r15d,WORD PTR [r12+0x902]
   5d688:	00 00 
   5d68a:	41 ff c7             	inc    r15d
   5d68d:	66 45 89 bc 24 02 09 	mov    WORD PTR [r12+0x902],r15w
   5d694:	00 00 
   5d696:	4c 8b 75 c8          	mov    r14,QWORD PTR [rbp-0x38]
   5d69a:	4d 85 f6             	test   r14,r14
   5d69d:	0f 84 f1 0a 00 00    	je     5e194 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x13a4>
   5d6a3:	45 31 c0             	xor    r8d,r8d
   5d6a6:	49 8d 7e ff          	lea    rdi,[r14-0x1]
   5d6aa:	49 83 fe 0b          	cmp    r14,0xb
   5d6ae:	0f 86 76 02 00 00    	jbe    5d92a <<pivco::tree::PivcoTree>::parse_for_decode_into+0xb3a>
   5d6b4:	e9 89 0e 00 00       	jmp    5e542 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x1752>
   5d6b9:	0f 1f 80 00 00 00 00 	nop    DWORD PTR [rax+0x0]
   5d6c0:	88 85 90 fe ff ff    	mov    BYTE PTR [rbp-0x170],al
   5d6c6:	4c 8b 75 c8          	mov    r14,QWORD PTR [rbp-0x38]
   5d6ca:	0f b6 f0             	movzx  esi,al
   5d6cd:	4a 8d 0c 36          	lea    rcx,[rsi+r14*1]
   5d6d1:	48 83 f9 0c          	cmp    rcx,0xc
   5d6d5:	0f 83 84 09 00 00    	jae    5e05f <<pivco::tree::PivcoTree>::parse_for_decode_into+0x126f>
   5d6db:	c4 42 f9 f7 fb       	shlx   r15,r11,rax
   5d6e0:	4c 89 c9             	mov    rcx,r9
   5d6e3:	48 29 f9             	sub    rcx,rdi
   5d6e6:	ba 00 00 00 00       	mov    edx,0x0
   5d6eb:	48 0f 43 d1          	cmovae rdx,rcx
   5d6ef:	4c 39 fa             	cmp    rdx,r15
   5d6f2:	0f 82 bd 09 00 00    	jb     5e0b5 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x12c5>
   5d6f8:	49 8d 0c 3f          	lea    rcx,[r15+rdi*1]
   5d6fc:	48 89 4d b8          	mov    QWORD PTR [rbp-0x48],rcx
   5d700:	4c 39 c9             	cmp    rcx,r9
   5d703:	0f 87 45 0d 00 00    	ja     5e44e <<pivco::tree::PivcoTree>::parse_for_decode_into+0x165e>
   5d709:	48 89 b5 00 ff ff ff 	mov    QWORD PTR [rbp-0x100],rsi
   5d710:	4c 89 ad f8 fe ff ff 	mov    QWORD PTR [rbp-0x108],r13
   5d717:	24 3f                	and    al,0x3f
   5d719:	48 8b 4d 90          	mov    rcx,QWORD PTR [rbp-0x70]
   5d71d:	48 89 7d a8          	mov    QWORD PTR [rbp-0x58],rdi
   5d721:	48 8d 34 39          	lea    rsi,[rcx+rdi*1]
   5d725:	84 c0                	test   al,al
   5d727:	0f 84 0e 01 00 00    	je     5d83b <<pivco::tree::PivcoTree>::parse_for_decode_into+0xa4b>
   5d72d:	31 c0                	xor    eax,eax
   5d72f:	31 c9                	xor    ecx,ecx
   5d731:	66 66 66 66 66 66 2e 	data16 data16 data16 data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
   5d738:	0f 1f 84 00 00 00 00 
   5d73f:	00 
   5d740:	0f b6 14 0e          	movzx  edx,BYTE PTR [rsi+rcx*1]
   5d744:	89 d7                	mov    edi,edx
   5d746:	c4 42 c1 f7 c3       	shlx   r8,r11,rdi
   5d74b:	c1 ea 06             	shr    edx,0x6
   5d74e:	4c 8b 8c d5 90 fd ff 	mov    r9,QWORD PTR [rbp+rdx*8-0x270]
   5d755:	ff 
   5d756:	4d 21 c8             	and    r8,r9
   5d759:	49 0f ab f9          	bts    r9,rdi
   5d75d:	4c 89 8c d5 90 fd ff 	mov    QWORD PTR [rbp+rdx*8-0x270],r9
   5d764:	ff 
   5d765:	0f b6 54 0e 01       	movzx  edx,BYTE PTR [rsi+rcx*1+0x1]
   5d76a:	89 d7                	mov    edi,edx
   5d76c:	c4 42 c1 f7 cb       	shlx   r9,r11,rdi
   5d771:	c1 ea 06             	shr    edx,0x6
   5d774:	4c 8b 94 d5 90 fd ff 	mov    r10,QWORD PTR [rbp+rdx*8-0x270]
   5d77b:	ff 
   5d77c:	4d 21 d1             	and    r9,r10
   5d77f:	4d 09 c1             	or     r9,r8
   5d782:	41 0f 95 c0          	setne  r8b
   5d786:	44 08 c0             	or     al,r8b
   5d789:	49 0f ab fa          	bts    r10,rdi
   5d78d:	4c 89 94 d5 90 fd ff 	mov    QWORD PTR [rbp+rdx*8-0x270],r10
   5d794:	ff 
   5d795:	48 83 c1 02          	add    rcx,0x2
   5d799:	49 39 cf             	cmp    r15,rcx
   5d79c:	75 a2                	jne    5d740 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x950>
   5d79e:	a8 01                	test   al,0x1
   5d7a0:	0f 84 bc 00 00 00    	je     5d862 <<pivco::tree::PivcoTree>::parse_for_decode_into+0xa72>
   5d7a6:	e9 f0 0c 00 00       	jmp    5e49b <<pivco::tree::PivcoTree>::parse_for_decode_into+0x16ab>
   5d7ab:	0f 1f 44 00 00       	nop    DWORD PTR [rax+rax*1+0x0]
   5d7b0:	49 89 ff             	mov    r15,rdi
   5d7b3:	48 8b 45 c8          	mov    rax,QWORD PTR [rbp-0x38]
   5d7b7:	48 83 f8 0b          	cmp    rax,0xb
   5d7bb:	0f 83 5d 08 00 00    	jae    5e01e <<pivco::tree::PivcoTree>::parse_for_decode_into+0x122e>
   5d7c1:	41 0f b7 cd          	movzx  ecx,r13w
   5d7c5:	81 f9 00 01 00 00    	cmp    ecx,0x100
   5d7cb:	0f 83 0c 09 00 00    	jae    5e0dd <<pivco::tree::PivcoTree>::parse_for_decode_into+0x12ed>
   5d7d1:	44 88 ac 85 82 f4 ff 	mov    BYTE PTR [rbp+rax*4-0xb7e],r13b
   5d7d8:	ff 
   5d7d9:	c6 84 85 80 f4 ff ff 	mov    BYTE PTR [rbp+rax*4-0xb80],0x2
   5d7e0:	02 
   5d7e1:	c6 84 85 83 f4 ff ff 	mov    BYTE PTR [rbp+rax*4-0xb7d],0x0
   5d7e8:	00 
   5d7e9:	48 8d 0c 49          	lea    rcx,[rcx+rcx*2]
   5d7ed:	66 c7 44 4b 04 00 00 	mov    WORD PTR [rbx+rcx*2+0x4],0x0
   5d7f4:	c7 04 4b 02 00 00 00 	mov    DWORD PTR [rbx+rcx*2],0x2
   5d7fb:	45 0f b7 ac 24 00 07 	movzx  r13d,WORD PTR [r12+0x700]
   5d802:	00 00 
   5d804:	41 ff c5             	inc    r13d
   5d807:	66 45 89 ac 24 00 07 	mov    WORD PTR [r12+0x700],r13w
   5d80e:	00 00 
   5d810:	48 ff c0             	inc    rax
   5d813:	48 89 45 c8          	mov    QWORD PTR [rbp-0x38],rax
   5d817:	0f b6 4d 98          	movzx  ecx,BYTE PTR [rbp-0x68]
   5d81b:	38 c1                	cmp    cl,al
   5d81d:	0f 47 c1             	cmova  eax,ecx
   5d820:	89 c1                	mov    ecx,eax
   5d822:	48 89 4d a0          	mov    QWORD PTR [rbp-0x60],rcx
   5d826:	48 89 45 98          	mov    QWORD PTR [rbp-0x68],rax
   5d82a:	4c 89 f8             	mov    rax,r15
   5d82d:	4c 39 c8             	cmp    rax,r9
   5d830:	0f 82 f6 fc ff ff    	jb     5d52c <<pivco::tree::PivcoTree>::parse_for_decode_into+0x73c>
   5d836:	e9 40 02 00 00       	jmp    5da7b <<pivco::tree::PivcoTree>::parse_for_decode_into+0xc8b>
   5d83b:	0f b6 06             	movzx  eax,BYTE PTR [rsi]
   5d83e:	89 c1                	mov    ecx,eax
   5d840:	c1 e9 06             	shr    ecx,0x6
   5d843:	48 8b 94 cd 90 fd ff 	mov    rdx,QWORD PTR [rbp+rcx*8-0x270]
   5d84a:	ff 
   5d84b:	48 0f ab c2          	bts    rdx,rax
   5d84f:	0f 92 c0             	setb   al
   5d852:	48 89 94 cd 90 fd ff 	mov    QWORD PTR [rbp+rcx*8-0x270],rdx
   5d859:	ff 
   5d85a:	a8 01                	test   al,0x1
   5d85c:	0f 85 39 0c 00 00    	jne    5e49b <<pivco::tree::PivcoTree>::parse_for_decode_into+0x16ab>
   5d862:	4d 89 e5             	mov    r13,r12
   5d865:	45 0f b7 a4 24 02 09 	movzx  r12d,WORD PTR [r12+0x902]
   5d86c:	00 00 
   5d86e:	49 81 fc 01 02 00 00 	cmp    r12,0x201
   5d875:	0f 83 ea 0b 00 00    	jae    5e465 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x1675>
   5d87b:	4b 8d 04 27          	lea    rax,[r15+r12*1]
   5d87f:	48 3d 01 01 00 00    	cmp    rax,0x101
   5d885:	0f 83 4d 09 00 00    	jae    5e1d8 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x13e8>
   5d88b:	48 8b 85 08 ff ff ff 	mov    rax,QWORD PTR [rbp-0xf8]
   5d892:	4a 8d 3c 20          	lea    rdi,[rax+r12*1]
   5d896:	4c 89 fa             	mov    rdx,r15
   5d899:	c5 f8 77             	vzeroupper
   5d89c:	ff 15 be db 08 00    	call   QWORD PTR [rip+0x8dbbe]        # eb460 <memcpy@GLIBC_2.14>
   5d8a2:	66 45 03 bd 02 09 00 	add    r15w,WORD PTR [r13+0x902]
   5d8a9:	00 
   5d8aa:	66 45 89 bd 02 09 00 	mov    WORD PTR [r13+0x902],r15w
   5d8b1:	00 
   5d8b2:	48 8b 95 f8 fe ff ff 	mov    rdx,QWORD PTR [rbp-0x108]
   5d8b9:	0f b7 c2             	movzx  eax,dx
   5d8bc:	3d 00 01 00 00       	cmp    eax,0x100
   5d8c1:	0f 83 57 09 00 00    	jae    5e21e <<pivco::tree::PivcoTree>::parse_for_decode_into+0x142e>
   5d8c7:	48 8b b5 00 ff ff ff 	mov    rsi,QWORD PTR [rbp-0x100]
   5d8ce:	c1 e6 08             	shl    esi,0x8
   5d8d1:	41 0f b6 cc          	movzx  ecx,r12b
   5d8d5:	c1 e1 10             	shl    ecx,0x10
   5d8d8:	09 f1                	or     ecx,esi
   5d8da:	48 83 c9 03          	or     rcx,0x3
   5d8de:	48 8d 04 40          	lea    rax,[rax+rax*2]
   5d8e2:	89 0c 43             	mov    DWORD PTR [rbx+rax*2],ecx
   5d8e5:	66 c7 44 43 04 00 00 	mov    WORD PTR [rbx+rax*2+0x4],0x0
   5d8ec:	41 0f b7 85 00 07 00 	movzx  eax,WORD PTR [r13+0x700]
   5d8f3:	00 
   5d8f4:	ff c0                	inc    eax
   5d8f6:	66 41 89 85 00 07 00 	mov    WORD PTR [r13+0x700],ax
   5d8fd:	00 
   5d8fe:	4d 85 f6             	test   r14,r14
   5d901:	4d 89 ec             	mov    r12,r13
   5d904:	41 bb 01 00 00 00    	mov    r11d,0x1
   5d90a:	0f 84 39 02 00 00    	je     5db49 <<pivco::tree::PivcoTree>::parse_for_decode_into+0xd59>
   5d910:	89 d1                	mov    ecx,edx
   5d912:	41 b0 01             	mov    r8b,0x1
   5d915:	41 89 c5             	mov    r13d,eax
   5d918:	4c 8b 4d d0          	mov    r9,QWORD PTR [rbp-0x30]
   5d91c:	49 8d 7e ff          	lea    rdi,[r14-0x1]
   5d920:	49 83 fe 0b          	cmp    r14,0xb
   5d924:	0f 87 18 0c 00 00    	ja     5e542 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x1752>
   5d92a:	48 8d 14 bd 80 f4 ff 	lea    rdx,[rdi*4-0xb80]
   5d931:	ff 
   5d932:	48 01 ea             	add    rdx,rbp
   5d935:	44 0f b6 94 bd 80 f4 	movzx  r10d,BYTE PTR [rbp+rdi*4-0xb80]
   5d93c:	ff ff 
   5d93e:	41 80 fa 02          	cmp    r10b,0x2
   5d942:	75 1c                	jne    5d960 <<pivco::tree::PivcoTree>::parse_for_decode_into+0xb70>
   5d944:	48 8d 04 bd 81 f4 ff 	lea    rax,[rdi*4-0xb7f]
   5d94b:	ff 
   5d94c:	48 01 e8             	add    rax,rbp
   5d94f:	e9 f6 00 00 00       	jmp    5da4a <<pivco::tree::PivcoTree>::parse_for_decode_into+0xc5a>
   5d954:	66 66 66 2e 0f 1f 84 	data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
   5d95b:	00 00 00 00 00 
   5d960:	41 0f b7 f5          	movzx  esi,r13w
   5d964:	44 0f b6 4a 02       	movzx  r9d,BYTE PTR [rdx+0x2]
   5d969:	41 0f b6 c1          	movzx  eax,r9b
   5d96d:	48 39 f0             	cmp    rax,rsi
   5d970:	0f 83 b5 0b 00 00    	jae    5e52b <<pivco::tree::PivcoTree>::parse_for_decode_into+0x173b>
   5d976:	44 0f b6 5a 01       	movzx  r11d,BYTE PTR [rdx+0x1]
   5d97b:	0f b6 52 03          	movzx  edx,BYTE PTR [rdx+0x3]
   5d97f:	48 8d 04 40          	lea    rax,[rax+rax*2]
   5d983:	44 88 14 43          	mov    BYTE PTR [rbx+rax*2],r10b
   5d987:	44 88 5c 43 01       	mov    BYTE PTR [rbx+rax*2+0x1],r11b
   5d98c:	44 88 44 43 02       	mov    BYTE PTR [rbx+rax*2+0x2],r8b
   5d991:	88 4c 43 03          	mov    BYTE PTR [rbx+rax*2+0x3],cl
   5d995:	40 88 7c 43 04       	mov    BYTE PTR [rbx+rax*2+0x4],dil
   5d99a:	88 54 43 05          	mov    BYTE PTR [rbx+rax*2+0x5],dl
   5d99e:	48 85 ff             	test   rdi,rdi
   5d9a1:	0f 84 a2 01 00 00    	je     5db49 <<pivco::tree::PivcoTree>::parse_for_decode_into+0xd59>
   5d9a7:	48 8d 85 78 f4 ff ff 	lea    rax,[rbp-0xb88]
   5d9ae:	4a 8d 14 b0          	lea    rdx,[rax+r14*4]
   5d9b2:	41 bb 01 00 00 00    	mov    r11d,0x1
   5d9b8:	0f 1f 84 00 00 00 00 	nop    DWORD PTR [rax+rax*1+0x0]
   5d9bf:	00 
   5d9c0:	44 0f b6 94 bd 7c f4 	movzx  r10d,BYTE PTR [rbp+rdi*4-0xb84]
   5d9c7:	ff ff 
   5d9c9:	41 80 fa 02          	cmp    r10b,0x2
   5d9cd:	74 6a                	je     5da39 <<pivco::tree::PivcoTree>::parse_for_decode_into+0xc49>
   5d9cf:	48 8d 4f ff          	lea    rcx,[rdi-0x1]
   5d9d3:	44 0f b6 84 8d 82 f4 	movzx  r8d,BYTE PTR [rbp+rcx*4-0xb7e]
   5d9da:	ff ff 
   5d9dc:	41 0f b6 c0          	movzx  eax,r8b
   5d9e0:	48 39 f0             	cmp    rax,rsi
   5d9e3:	0f 83 3f 0b 00 00    	jae    5e528 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x1738>
   5d9e9:	44 0f b6 9c 8d 81 f4 	movzx  r11d,BYTE PTR [rbp+rcx*4-0xb7f]
   5d9f0:	ff ff 
   5d9f2:	44 0f b6 b4 8d 83 f4 	movzx  r14d,BYTE PTR [rbp+rcx*4-0xb7d]
   5d9f9:	ff ff 
   5d9fb:	48 8d 04 40          	lea    rax,[rax+rax*2]
   5d9ff:	44 88 14 43          	mov    BYTE PTR [rbx+rax*2],r10b
   5da03:	44 88 5c 43 01       	mov    BYTE PTR [rbx+rax*2+0x1],r11b
   5da08:	c6 44 43 02 01       	mov    BYTE PTR [rbx+rax*2+0x2],0x1
   5da0d:	44 88 4c 43 03       	mov    BYTE PTR [rbx+rax*2+0x3],r9b
   5da12:	40 fe cf             	dec    dil
   5da15:	40 88 7c 43 04       	mov    BYTE PTR [rbx+rax*2+0x4],dil
   5da1a:	44 88 74 43 05       	mov    BYTE PTR [rbx+rax*2+0x5],r14b
   5da1f:	48 83 c2 fc          	add    rdx,0xfffffffffffffffc
   5da23:	45 89 c1             	mov    r9d,r8d
   5da26:	48 89 cf             	mov    rdi,rcx
   5da29:	48 85 c9             	test   rcx,rcx
   5da2c:	41 bb 01 00 00 00    	mov    r11d,0x1
   5da32:	75 8c                	jne    5d9c0 <<pivco::tree::PivcoTree>::parse_for_decode_into+0xbd0>
   5da34:	e9 10 01 00 00       	jmp    5db49 <<pivco::tree::PivcoTree>::parse_for_decode_into+0xd59>
   5da39:	48 8d 42 01          	lea    rax,[rdx+0x1]
   5da3d:	41 b0 01             	mov    r8b,0x1
   5da40:	44 89 c9             	mov    ecx,r9d
   5da43:	49 89 fe             	mov    r14,rdi
   5da46:	4c 8b 4d d0          	mov    r9,QWORD PTR [rbp-0x30]
   5da4a:	4c 89 75 c8          	mov    QWORD PTR [rbp-0x38],r14
   5da4e:	44 88 02             	mov    BYTE PTR [rdx],r8b
   5da51:	88 08                	mov    BYTE PTR [rax],cl
   5da53:	41 0f b7 f7          	movzx  esi,r15w
   5da57:	81 fe 01 02 00 00    	cmp    esi,0x201
   5da5d:	0f 83 d4 09 00 00    	jae    5e437 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x1647>
   5da63:	44 88 7a 03          	mov    BYTE PTR [rdx+0x3],r15b
   5da67:	4c 8b 7d b8          	mov    r15,QWORD PTR [rbp-0x48]
   5da6b:	4c 89 f8             	mov    rax,r15
   5da6e:	4c 8b 75 90          	mov    r14,QWORD PTR [rbp-0x70]
   5da72:	4c 39 c8             	cmp    rax,r9
   5da75:	0f 82 b1 fa ff ff    	jb     5d52c <<pivco::tree::PivcoTree>::parse_for_decode_into+0x73c>
   5da7b:	c5 f8 77             	vzeroupper
   5da7e:	ff 15 b4 d8 08 00    	call   QWORD PTR [rip+0x8d8b4]        # eb338 <_DYNAMIC+0x2a0>
   5da84:	bf 1b 00 00 00       	mov    edi,0x1b
   5da89:	be 01 00 00 00       	mov    esi,0x1
   5da8e:	ff 15 ac d8 08 00    	call   QWORD PTR [rip+0x8d8ac]        # eb340 <_DYNAMIC+0x2a8>
   5da94:	48 85 c0             	test   rax,rax
   5da97:	0f 84 2f 0b 00 00    	je     5e5cc <<pivco::tree::PivcoTree>::parse_for_decode_into+0x17dc>
   5da9d:	c5 f8 10 05 79 dc fb 	vmovups xmm0,XMMWORD PTR [rip+0xfffffffffffbdc79]        # 1b71e <pivco::simd::x86::P16REV_TABB0+0x235e>
   5daa4:	ff 
   5daa5:	c5 f8 11 40 0b       	vmovups XMMWORD PTR [rax+0xb],xmm0
   5daaa:	c5 fa 6f 05 61 dc fb 	vmovdqu xmm0,XMMWORD PTR [rip+0xfffffffffffbdc61]        # 1b713 <pivco::simd::x86::P16REV_TABB0+0x2353>
   5dab1:	ff 
   5dab2:	c5 fa 7f 00          	vmovdqu XMMWORD PTR [rax],xmm0
   5dab6:	48 c7 85 10 ff ff ff 	mov    QWORD PTR [rbp-0xf0],0x1b
   5dabd:	1b 00 00 00 
   5dac1:	48 89 85 18 ff ff ff 	mov    QWORD PTR [rbp-0xe8],rax
   5dac8:	48 c7 85 20 ff ff ff 	mov    QWORD PTR [rbp-0xe0],0x1b
   5dacf:	1b 00 00 00 
   5dad3:	48 8b 5d c0          	mov    rbx,QWORD PTR [rbp-0x40]
   5dad7:	e9 76 06 00 00       	jmp    5e152 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x1362>
   5dadc:	0f 1f 40 00          	nop    DWORD PTR [rax+0x0]
   5dae0:	48 83 c0 fa          	add    rax,0xfffffffffffffffa
   5dae4:	48 83 c7 ff          	add    rdi,0xffffffffffffffff
   5dae8:	0f 83 77 07 00 00    	jae    5e265 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x1475>
   5daee:	0f b6 48 fd          	movzx  ecx,BYTE PTR [rax-0x3]
   5daf2:	80 f9 01             	cmp    cl,0x1
   5daf5:	77 e9                	ja     5dae0 <<pivco::tree::PivcoTree>::parse_for_decode_into+0xcf0>
   5daf7:	f6 c1 01             	test   cl,0x1
   5dafa:	74 14                	je     5db10 <<pivco::tree::PivcoTree>::parse_for_decode_into+0xd20>
   5dafc:	0f b6 48 fe          	movzx  ecx,BYTE PTR [rax-0x2]
   5db00:	0f b6 8c 0d 80 f4 ff 	movzx  ecx,BYTE PTR [rbp+rcx*1-0xb80]
   5db07:	ff 
   5db08:	80 78 ff 00          	cmp    BYTE PTR [rax-0x1],0x0
   5db0c:	75 0a                	jne    5db18 <<pivco::tree::PivcoTree>::parse_for_decode_into+0xd28>
   5db0e:	eb 1d                	jmp    5db2d <<pivco::tree::PivcoTree>::parse_for_decode_into+0xd3d>
   5db10:	31 c9                	xor    ecx,ecx
   5db12:	80 78 ff 00          	cmp    BYTE PTR [rax-0x1],0x0
   5db16:	74 15                	je     5db2d <<pivco::tree::PivcoTree>::parse_for_decode_into+0xd3d>
   5db18:	0f b6 10             	movzx  edx,BYTE PTR [rax]
   5db1b:	0f b6 c9             	movzx  ecx,cl
   5db1e:	0f b6 94 15 80 f4 ff 	movzx  edx,BYTE PTR [rbp+rdx*1-0xb80]
   5db25:	ff 
   5db26:	38 d1                	cmp    cl,dl
   5db28:	0f 47 d1             	cmova  edx,ecx
   5db2b:	89 d1                	mov    ecx,edx
   5db2d:	48 8d 57 01          	lea    rdx,[rdi+0x1]
   5db31:	48 81 fa 01 01 00 00 	cmp    rdx,0x101
   5db38:	0f 83 65 0a 00 00    	jae    5e5a3 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x17b3>
   5db3e:	fe c1                	inc    cl
   5db40:	88 8c 3d 80 f4 ff ff 	mov    BYTE PTR [rbp+rdi*1-0xb80],cl
   5db47:	eb 97                	jmp    5dae0 <<pivco::tree::PivcoTree>::parse_for_decode_into+0xcf0>
   5db49:	4c 8b 4d d0          	mov    r9,QWORD PTR [rbp-0x30]
   5db4d:	48 8b 5d c0          	mov    rbx,QWORD PTR [rbp-0x40]
   5db51:	4c 8b 7d b8          	mov    r15,QWORD PTR [rbp-0x48]
   5db55:	4d 39 cf             	cmp    r15,r9
   5db58:	0f 85 93 01 00 00    	jne    5dcf1 <<pivco::tree::PivcoTree>::parse_for_decode_into+0xf01>
   5db5e:	41 0f b7 b4 24 02 09 	movzx  esi,WORD PTR [r12+0x902]
   5db65:	00 00 
   5db67:	48 81 fe 01 02 00 00 	cmp    rsi,0x201
   5db6e:	0f 83 c3 08 00 00    	jae    5e437 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x1647>
   5db74:	48 81 fe 00 01 00 00 	cmp    rsi,0x100
   5db7b:	41 0f 94 84 24 09 09 	sete   BYTE PTR [r12+0x909]
   5db82:	00 00 
   5db84:	41 c6 84 24 08 09 00 	mov    BYTE PTR [r12+0x908],0x0
   5db8b:	00 00 
   5db8d:	0f 85 ff 01 00 00    	jne    5dd92 <<pivco::tree::PivcoTree>::parse_for_decode_into+0xfa2>
   5db93:	66 41 83 bc 24 00 07 	cmp    WORD PTR [r12+0x700],0x0
   5db9a:	00 00 00 
   5db9d:	0f 84 15 0a 00 00    	je     5e5b8 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x17c8>
   5dba3:	31 c0                	xor    eax,eax
   5dba5:	41 80 bc 24 00 01 00 	cmp    BYTE PTR [r12+0x100],0x3
   5dbac:	00 03 
   5dbae:	0f 85 e0 01 00 00    	jne    5dd94 <<pivco::tree::PivcoTree>::parse_for_decode_into+0xfa4>
   5dbb4:	41 80 bc 24 01 01 00 	cmp    BYTE PTR [r12+0x101],0x8
   5dbbb:	00 08 
   5dbbd:	0f 85 d1 01 00 00    	jne    5dd94 <<pivco::tree::PivcoTree>::parse_for_decode_into+0xfa4>
   5dbc3:	41 80 bc 24 02 01 00 	cmp    BYTE PTR [r12+0x102],0x0
   5dbca:	00 00 
   5dbcc:	0f 85 c2 01 00 00    	jne    5dd94 <<pivco::tree::PivcoTree>::parse_for_decode_into+0xfa4>
   5dbd2:	31 c0                	xor    eax,eax
   5dbd4:	41 0f b6 8c 04 02 07 	movzx  ecx,BYTE PTR [r12+rax*1+0x702]
   5dbdb:	00 00 
   5dbdd:	48 39 c8             	cmp    rax,rcx
   5dbe0:	0f 85 ac 01 00 00    	jne    5dd92 <<pivco::tree::PivcoTree>::parse_for_decode_into+0xfa2>
   5dbe6:	48 8d 48 01          	lea    rcx,[rax+0x1]
   5dbea:	41 0f b6 94 04 03 07 	movzx  edx,BYTE PTR [r12+rax*1+0x703]
   5dbf1:	00 00 
   5dbf3:	48 39 d1             	cmp    rcx,rdx
   5dbf6:	0f 85 96 01 00 00    	jne    5dd92 <<pivco::tree::PivcoTree>::parse_for_decode_into+0xfa2>
   5dbfc:	48 8d 48 02          	lea    rcx,[rax+0x2]
   5dc00:	41 0f b6 94 04 04 07 	movzx  edx,BYTE PTR [r12+rax*1+0x704]
   5dc07:	00 00 
   5dc09:	48 39 d1             	cmp    rcx,rdx
   5dc0c:	0f 85 80 01 00 00    	jne    5dd92 <<pivco::tree::PivcoTree>::parse_for_decode_into+0xfa2>
   5dc12:	48 8d 48 03          	lea    rcx,[rax+0x3]
   5dc16:	41 0f b6 94 04 05 07 	movzx  edx,BYTE PTR [r12+rax*1+0x705]
   5dc1d:	00 00 
   5dc1f:	48 39 d1             	cmp    rcx,rdx
   5dc22:	0f 85 6a 01 00 00    	jne    5dd92 <<pivco::tree::PivcoTree>::parse_for_decode_into+0xfa2>
   5dc28:	48 8d 48 04          	lea    rcx,[rax+0x4]
   5dc2c:	41 0f b6 94 04 06 07 	movzx  edx,BYTE PTR [r12+rax*1+0x706]
   5dc33:	00 00 
   5dc35:	48 39 d1             	cmp    rcx,rdx
   5dc38:	0f 85 54 01 00 00    	jne    5dd92 <<pivco::tree::PivcoTree>::parse_for_decode_into+0xfa2>
   5dc3e:	48 8d 48 05          	lea    rcx,[rax+0x5]
   5dc42:	41 0f b6 94 04 07 07 	movzx  edx,BYTE PTR [r12+rax*1+0x707]
   5dc49:	00 00 
   5dc4b:	48 39 d1             	cmp    rcx,rdx
   5dc4e:	0f 85 3e 01 00 00    	jne    5dd92 <<pivco::tree::PivcoTree>::parse_for_decode_into+0xfa2>
   5dc54:	48 8d 48 06          	lea    rcx,[rax+0x6]
   5dc58:	41 0f b6 94 04 08 07 	movzx  edx,BYTE PTR [r12+rax*1+0x708]
   5dc5f:	00 00 
   5dc61:	48 39 d1             	cmp    rcx,rdx
   5dc64:	0f 85 28 01 00 00    	jne    5dd92 <<pivco::tree::PivcoTree>::parse_for_decode_into+0xfa2>
   5dc6a:	48 8d 48 07          	lea    rcx,[rax+0x7]
   5dc6e:	41 0f b6 94 04 09 07 	movzx  edx,BYTE PTR [r12+rax*1+0x709]
   5dc75:	00 00 
   5dc77:	48 39 d1             	cmp    rcx,rdx
   5dc7a:	0f 85 12 01 00 00    	jne    5dd92 <<pivco::tree::PivcoTree>::parse_for_decode_into+0xfa2>
   5dc80:	48 83 c0 08          	add    rax,0x8
   5dc84:	48 3d 00 01 00 00    	cmp    rax,0x100
   5dc8a:	0f 85 44 ff ff ff    	jne    5dbd4 <<pivco::tree::PivcoTree>::parse_for_decode_into+0xde4>
   5dc90:	b0 01                	mov    al,0x1
   5dc92:	e9 fd 00 00 00       	jmp    5dd94 <<pivco::tree::PivcoTree>::parse_for_decode_into+0xfa4>
   5dc97:	ff 15 9b d6 08 00    	call   QWORD PTR [rip+0x8d69b]        # eb338 <_DYNAMIC+0x2a0>
   5dc9d:	bf 32 00 00 00       	mov    edi,0x32
   5dca2:	be 01 00 00 00       	mov    esi,0x1
   5dca7:	ff 15 93 d6 08 00    	call   QWORD PTR [rip+0x8d693]        # eb340 <_DYNAMIC+0x2a8>
   5dcad:	48 85 c0             	test   rax,rax
   5dcb0:	0f 84 dd 08 00 00    	je     5e593 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x17a3>
   5dcb6:	c5 fc 10 05 b5 d8 fb 	vmovups ymm0,YMMWORD PTR [rip+0xfffffffffffbd8b5]        # 1b573 <pivco::simd::x86::P16REV_TABB0+0x21b3>
   5dcbd:	ff 
   5dcbe:	c5 fc 11 40 12       	vmovups YMMWORD PTR [rax+0x12],ymm0
   5dcc3:	c5 fe 6f 05 96 d8 fb 	vmovdqu ymm0,YMMWORD PTR [rip+0xfffffffffffbd896]        # 1b561 <pivco::simd::x86::P16REV_TABB0+0x21a1>
   5dcca:	ff 
   5dccb:	c5 fe 7f 00          	vmovdqu YMMWORD PTR [rax],ymm0
   5dccf:	48 c7 85 80 f4 ff ff 	mov    QWORD PTR [rbp-0xb80],0x32
   5dcd6:	32 00 00 00 
   5dcda:	48 89 85 88 f4 ff ff 	mov    QWORD PTR [rbp-0xb78],rax
   5dce1:	48 c7 85 90 f4 ff ff 	mov    QWORD PTR [rbp-0xb70],0x32
   5dce8:	32 00 00 00 
   5dcec:	e9 a8 05 00 00       	jmp    5e299 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x14a9>
   5dcf1:	c5 f8 77             	vzeroupper
   5dcf4:	ff 15 3e d6 08 00    	call   QWORD PTR [rip+0x8d63e]        # eb338 <_DYNAMIC+0x2a0>
   5dcfa:	bf 24 00 00 00       	mov    edi,0x24
   5dcff:	be 01 00 00 00       	mov    esi,0x1
   5dd04:	ff 15 36 d6 08 00    	call   QWORD PTR [rip+0x8d636]        # eb340 <_DYNAMIC+0x2a8>
   5dd0a:	48 85 c0             	test   rax,rax
   5dd0d:	0f 84 70 08 00 00    	je     5e583 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x1793>
   5dd13:	c5 fe 6f 05 22 d8 fb 	vmovdqu ymm0,YMMWORD PTR [rip+0xfffffffffffbd822]        # 1b53d <pivco::simd::x86::P16REV_TABB0+0x217d>
   5dd1a:	ff 
   5dd1b:	c5 fe 7f 00          	vmovdqu YMMWORD PTR [rax],ymm0
   5dd1f:	c7 40 20 64 61 74 61 	mov    DWORD PTR [rax+0x20],0x61746164
   5dd26:	48 c7 03 24 00 00 00 	mov    QWORD PTR [rbx],0x24
   5dd2d:	48 89 43 08          	mov    QWORD PTR [rbx+0x8],rax
   5dd31:	48 c7 43 10 24 00 00 	mov    QWORD PTR [rbx+0x10],0x24
   5dd38:	00 
   5dd39:	e9 7b 05 00 00       	jmp    5e2b9 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x14c9>
   5dd3e:	ff 15 f4 d5 08 00    	call   QWORD PTR [rip+0x8d5f4]        # eb338 <_DYNAMIC+0x2a0>
   5dd44:	bf 24 00 00 00       	mov    edi,0x24
   5dd49:	be 01 00 00 00       	mov    esi,0x1
   5dd4e:	ff 15 ec d5 08 00    	call   QWORD PTR [rip+0x8d5ec]        # eb340 <_DYNAMIC+0x2a8>
   5dd54:	48 85 c0             	test   rax,rax
   5dd57:	0f 84 26 08 00 00    	je     5e583 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x1793>
   5dd5d:	c5 fe 6f 05 d8 d7 fb 	vmovdqu ymm0,YMMWORD PTR [rip+0xfffffffffffbd7d8]        # 1b53d <pivco::simd::x86::P16REV_TABB0+0x217d>
   5dd64:	ff 
   5dd65:	c5 fe 7f 00          	vmovdqu YMMWORD PTR [rax],ymm0
   5dd69:	c7 40 20 64 61 74 61 	mov    DWORD PTR [rax+0x20],0x61746164
   5dd70:	48 c7 85 80 f4 ff ff 	mov    QWORD PTR [rbp-0xb80],0x24
   5dd77:	24 00 00 00 
   5dd7b:	48 89 85 88 f4 ff ff 	mov    QWORD PTR [rbp-0xb78],rax
   5dd82:	48 c7 85 90 f4 ff ff 	mov    QWORD PTR [rbp-0xb70],0x24
   5dd89:	24 00 00 00 
   5dd8d:	e9 07 05 00 00       	jmp    5e299 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x14a9>
   5dd92:	31 c0                	xor    eax,eax
   5dd94:	41 88 84 24 0a 09 00 	mov    BYTE PTR [r12+0x90a],al
   5dd9b:	00 
   5dd9c:	48 8b 45 a0          	mov    rax,QWORD PTR [rbp-0x60]
   5dda0:	41 88 84 24 06 09 00 	mov    BYTE PTR [r12+0x906],al
   5dda7:	00 
   5dda8:	41 c6 84 24 07 09 00 	mov    BYTE PTR [r12+0x907],0x0
   5ddaf:	00 00 
   5ddb1:	66 41 c7 84 24 04 09 	mov    WORD PTR [r12+0x904],0x0
   5ddb8:	00 00 00 00 
   5ddbc:	41 c6 84 24 0b 09 00 	mov    BYTE PTR [r12+0x90b],0x0
   5ddc3:	00 00 
   5ddc5:	48 c7 03 ff ff ff ff 	mov    QWORD PTR [rbx],0xffffffffffffffff
   5ddcc:	e9 16 06 00 00       	jmp    5e3e7 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x15f7>
   5ddd1:	41 80 bc 24 0a 09 00 	cmp    BYTE PTR [r12+0x90a],0x0
   5ddd8:	00 00 
   5ddda:	0f 85 d1 00 00 00    	jne    5deb1 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x10c1>
   5dde0:	c5 fc 10 05 0b d9 fb 	vmovups ymm0,YMMWORD PTR [rip+0xfffffffffffbd90b]        # 1b6f3 <pivco::simd::x86::P16REV_TABB0+0x2333>
   5dde7:	ff 
   5dde8:	c4 c1 7c 11 84 24 e2 	vmovups YMMWORD PTR [r12+0x7e2],ymm0
   5ddef:	07 00 00 
   5ddf2:	c5 fc 10 05 d9 d8 fb 	vmovups ymm0,YMMWORD PTR [rip+0xfffffffffffbd8d9]        # 1b6d3 <pivco::simd::x86::P16REV_TABB0+0x2313>
   5ddf9:	ff 
   5ddfa:	c4 c1 7c 11 84 24 c2 	vmovups YMMWORD PTR [r12+0x7c2],ymm0
   5de01:	07 00 00 
   5de04:	c5 fc 10 05 a7 d8 fb 	vmovups ymm0,YMMWORD PTR [rip+0xfffffffffffbd8a7]        # 1b6b3 <pivco::simd::x86::P16REV_TABB0+0x22f3>
   5de0b:	ff 
   5de0c:	c4 c1 7c 11 84 24 a2 	vmovups YMMWORD PTR [r12+0x7a2],ymm0
   5de13:	07 00 00 
   5de16:	c5 fc 10 05 75 d8 fb 	vmovups ymm0,YMMWORD PTR [rip+0xfffffffffffbd875]        # 1b693 <pivco::simd::x86::P16REV_TABB0+0x22d3>
   5de1d:	ff 
   5de1e:	c4 c1 7c 11 84 24 82 	vmovups YMMWORD PTR [r12+0x782],ymm0
   5de25:	07 00 00 
   5de28:	c5 fc 10 05 43 d8 fb 	vmovups ymm0,YMMWORD PTR [rip+0xfffffffffffbd843]        # 1b673 <pivco::simd::x86::P16REV_TABB0+0x22b3>
   5de2f:	ff 
   5de30:	c4 c1 7c 11 84 24 62 	vmovups YMMWORD PTR [r12+0x762],ymm0
   5de37:	07 00 00 
   5de3a:	c5 fc 10 05 11 d8 fb 	vmovups ymm0,YMMWORD PTR [rip+0xfffffffffffbd811]        # 1b653 <pivco::simd::x86::P16REV_TABB0+0x2293>
   5de41:	ff 
   5de42:	c4 c1 7c 11 84 24 42 	vmovups YMMWORD PTR [r12+0x742],ymm0
   5de49:	07 00 00 
   5de4c:	c5 fc 10 05 df d7 fb 	vmovups ymm0,YMMWORD PTR [rip+0xfffffffffffbd7df]        # 1b633 <pivco::simd::x86::P16REV_TABB0+0x2273>
   5de53:	ff 
   5de54:	c4 c1 7c 11 84 24 22 	vmovups YMMWORD PTR [r12+0x722],ymm0
   5de5b:	07 00 00 
   5de5e:	c5 fe 6f 05 ad d7 fb 	vmovdqu ymm0,YMMWORD PTR [rip+0xfffffffffffbd7ad]        # 1b613 <pivco::simd::x86::P16REV_TABB0+0x2253>
   5de65:	ff 
   5de66:	c4 c1 7e 7f 84 24 02 	vmovdqu YMMWORD PTR [r12+0x702],ymm0
   5de6d:	07 00 00 
   5de70:	66 41 c7 84 24 02 09 	mov    WORD PTR [r12+0x902],0x100
   5de77:	00 00 00 01 
   5de7b:	66 41 c7 84 24 04 01 	mov    WORD PTR [r12+0x104],0x0
   5de82:	00 00 00 00 
   5de86:	41 c7 84 24 00 01 00 	mov    DWORD PTR [r12+0x100],0x803
   5de8d:	00 03 08 00 00 
   5de92:	66 41 c7 84 24 00 07 	mov    WORD PTR [r12+0x700],0x1
   5de99:	00 00 01 00 
   5de9d:	66 41 c7 84 24 09 09 	mov    WORD PTR [r12+0x909],0x101
   5dea4:	00 00 01 01 
   5dea8:	41 c6 84 24 06 09 00 	mov    BYTE PTR [r12+0x906],0x0
   5deaf:	00 00 
   5deb1:	66 41 c7 84 24 07 09 	mov    WORD PTR [r12+0x907],0x0
   5deb8:	00 00 00 00 
   5debc:	e9 b9 03 00 00       	jmp    5e27a <<pivco::tree::PivcoTree>::parse_for_decode_into+0x148a>
   5dec1:	48 8d 85 f0 fe ff ff 	lea    rax,[rbp-0x110]
   5dec8:	48 89 85 88 f8 ff ff 	mov    QWORD PTR [rbp-0x778],rax
   5decf:	48 8b 05 da d4 08 00 	mov    rax,QWORD PTR [rip+0x8d4da]        # eb3b0 <_DYNAMIC+0x318>
   5ded6:	48 89 85 90 f8 ff ff 	mov    QWORD PTR [rbp-0x770],rax
   5dedd:	48 8d 35 98 3a fb ff 	lea    rsi,[rip+0xfffffffffffb3a98]        # 1197c <anon.ed4aaf67fea9048922c1f9d94f22fc29.1.llvm.9575416224847191975+0x1a3>
   5dee4:	48 8d bd 80 f4 ff ff 	lea    rdi,[rbp-0xb80]
   5deeb:	48 8d 95 88 f8 ff ff 	lea    rdx,[rbp-0x778]
   5def2:	c5 f8 77             	vzeroupper
   5def5:	ff 15 6d d5 08 00    	call   QWORD PTR [rip+0x8d56d]        # eb468 <_DYNAMIC+0x3d0>
   5defb:	4c 89 eb             	mov    rbx,r13
   5defe:	e9 96 03 00 00       	jmp    5e299 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x14a9>
   5df03:	48 8d 45 c8          	lea    rax,[rbp-0x38]
   5df07:	48 89 85 88 f8 ff ff 	mov    QWORD PTR [rbp-0x778],rax
   5df0e:	48 8b 05 cb d5 08 00 	mov    rax,QWORD PTR [rip+0x8d5cb]        # eb4e0 <_DYNAMIC+0x448>
   5df15:	48 89 85 90 f8 ff ff 	mov    QWORD PTR [rbp-0x770],rax
   5df1c:	48 8d 4d b0          	lea    rcx,[rbp-0x50]
   5df20:	48 89 8d 98 f8 ff ff 	mov    QWORD PTR [rbp-0x768],rcx
   5df27:	48 89 85 a0 f8 ff ff 	mov    QWORD PTR [rbp-0x760],rax
   5df2e:	48 8d 35 85 2c fb ff 	lea    rsi,[rip+0xfffffffffffb2c85]        # 10bba <anon.1a4268ba53f4b7af731bca2039dac76c.4.llvm.1645961879308212591+0x36d>
   5df35:	48 8d bd 80 f4 ff ff 	lea    rdi,[rbp-0xb80]
   5df3c:	48 8d 95 88 f8 ff ff 	lea    rdx,[rbp-0x778]
   5df43:	c5 f8 77             	vzeroupper
   5df46:	ff 15 1c d5 08 00    	call   QWORD PTR [rip+0x8d51c]        # eb468 <_DYNAMIC+0x3d0>
   5df4c:	4c 89 eb             	mov    rbx,r13
   5df4f:	4d 89 fc             	mov    r12,r15
   5df52:	e9 42 03 00 00       	jmp    5e299 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x14a9>
   5df57:	c5 f8 77             	vzeroupper
   5df5a:	ff 15 d8 d3 08 00    	call   QWORD PTR [rip+0x8d3d8]        # eb338 <_DYNAMIC+0x2a0>
   5df60:	bf 41 00 00 00       	mov    edi,0x41
   5df65:	be 01 00 00 00       	mov    esi,0x1
   5df6a:	ff 15 d0 d3 08 00    	call   QWORD PTR [rip+0x8d3d0]        # eb340 <_DYNAMIC+0x2a8>
   5df70:	48 85 c0             	test   rax,rax
   5df73:	48 8b 5d c0          	mov    rbx,QWORD PTR [rbp-0x40]
   5df77:	0f 84 5f 06 00 00    	je     5e5dc <<pivco::tree::PivcoTree>::parse_for_decode_into+0x17ec>
   5df7d:	c5 fc 10 05 ef d7 fb 	vmovups ymm0,YMMWORD PTR [rip+0xfffffffffffbd7ef]        # 1b774 <anon.9c2fa047014653a4dd4e8b50de0884b6.26.llvm.9556927159668288488+0x46>
   5df84:	ff 
   5df85:	c5 fc 11 40 20       	vmovups YMMWORD PTR [rax+0x20],ymm0
   5df8a:	c5 fc 10 05 c2 d7 fb 	vmovups ymm0,YMMWORD PTR [rip+0xfffffffffffbd7c2]        # 1b754 <anon.9c2fa047014653a4dd4e8b50de0884b6.26.llvm.9556927159668288488+0x26>
   5df91:	ff 
   5df92:	c5 fc 11 00          	vmovups YMMWORD PTR [rax],ymm0
   5df96:	c6 40 40 74          	mov    BYTE PTR [rax+0x40],0x74
   5df9a:	48 c7 85 10 ff ff ff 	mov    QWORD PTR [rbp-0xf0],0x41
   5dfa1:	41 00 00 00 
   5dfa5:	48 89 85 18 ff ff ff 	mov    QWORD PTR [rbp-0xe8],rax
   5dfac:	48 c7 85 20 ff ff ff 	mov    QWORD PTR [rbp-0xe0],0x41
   5dfb3:	41 00 00 00 
   5dfb7:	e9 96 01 00 00       	jmp    5e152 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x1362>
   5dfbc:	c5 f8 77             	vzeroupper
   5dfbf:	ff 15 73 d3 08 00    	call   QWORD PTR [rip+0x8d373]        # eb338 <_DYNAMIC+0x2a0>
   5dfc5:	bf 25 00 00 00       	mov    edi,0x25
   5dfca:	be 01 00 00 00       	mov    esi,0x1
   5dfcf:	ff 15 6b d3 08 00    	call   QWORD PTR [rip+0x8d36b]        # eb340 <_DYNAMIC+0x2a8>
   5dfd5:	48 85 c0             	test   rax,rax
   5dfd8:	0f 84 0e 06 00 00    	je     5e5ec <<pivco::tree::PivcoTree>::parse_for_decode_into+0x17fc>
   5dfde:	c5 fc 10 05 49 d7 fb 	vmovups ymm0,YMMWORD PTR [rip+0xfffffffffffbd749]        # 1b72f <anon.9c2fa047014653a4dd4e8b50de0884b6.26.llvm.9556927159668288488+0x1>
   5dfe5:	ff 
   5dfe6:	c5 fc 11 00          	vmovups YMMWORD PTR [rax],ymm0
   5dfea:	48 b9 72 65 65 20 6c 	movabs rcx,0x6661656c20656572
   5dff1:	65 61 66 
   5dff4:	48 89 48 1d          	mov    QWORD PTR [rax+0x1d],rcx
   5dff8:	48 c7 85 10 ff ff ff 	mov    QWORD PTR [rbp-0xf0],0x25
   5dfff:	25 00 00 00 
   5e003:	48 89 85 18 ff ff ff 	mov    QWORD PTR [rbp-0xe8],rax
   5e00a:	48 c7 85 20 ff ff ff 	mov    QWORD PTR [rbp-0xe0],0x25
   5e011:	25 00 00 00 
   5e015:	48 8b 5d c0          	mov    rbx,QWORD PTR [rbp-0x40]
   5e019:	e9 34 01 00 00       	jmp    5e152 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x1362>
   5e01e:	48 8d 45 c8          	lea    rax,[rbp-0x38]
   5e022:	48 89 85 88 f8 ff ff 	mov    QWORD PTR [rbp-0x778],rax
   5e029:	48 8b 05 80 d3 08 00 	mov    rax,QWORD PTR [rip+0x8d380]        # eb3b0 <_DYNAMIC+0x318>
   5e030:	48 89 85 90 f8 ff ff 	mov    QWORD PTR [rbp-0x770],rax
   5e037:	48 8d 05 f0 d6 fb ff 	lea    rax,[rip+0xfffffffffffbd6f0]        # 1b72e <anon.9c2fa047014653a4dd4e8b50de0884b6.26.llvm.9556927159668288488>
   5e03e:	48 89 85 98 f8 ff ff 	mov    QWORD PTR [rbp-0x768],rax
   5e045:	48 8b 05 c4 d3 08 00 	mov    rax,QWORD PTR [rip+0x8d3c4]        # eb410 <_DYNAMIC+0x378>
   5e04c:	48 89 85 a0 f8 ff ff 	mov    QWORD PTR [rbp-0x760],rax
   5e053:	48 8d 35 36 17 fb ff 	lea    rsi,[rip+0xfffffffffffb1736]        # f790 <GCC_except_table146+0x5b8>
   5e05a:	e9 c6 00 00 00       	jmp    5e125 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x1335>
   5e05f:	48 8d 45 c8          	lea    rax,[rbp-0x38]
   5e063:	48 89 85 88 f8 ff ff 	mov    QWORD PTR [rbp-0x778],rax
   5e06a:	48 8b 05 3f d3 08 00 	mov    rax,QWORD PTR [rip+0x8d33f]        # eb3b0 <_DYNAMIC+0x318>
   5e071:	48 89 85 90 f8 ff ff 	mov    QWORD PTR [rbp-0x770],rax
   5e078:	48 8d 85 90 fe ff ff 	lea    rax,[rbp-0x170]
   5e07f:	48 89 85 98 f8 ff ff 	mov    QWORD PTR [rbp-0x768],rax
   5e086:	48 8b 05 83 d3 08 00 	mov    rax,QWORD PTR [rip+0x8d383]        # eb410 <_DYNAMIC+0x378>
   5e08d:	48 89 85 a0 f8 ff ff 	mov    QWORD PTR [rbp-0x760],rax
   5e094:	48 8d 0d 93 d6 fb ff 	lea    rcx,[rip+0xfffffffffffbd693]        # 1b72e <anon.9c2fa047014653a4dd4e8b50de0884b6.26.llvm.9556927159668288488>
   5e09b:	48 89 8d a8 f8 ff ff 	mov    QWORD PTR [rbp-0x758],rcx
   5e0a2:	48 89 85 b0 f8 ff ff 	mov    QWORD PTR [rbp-0x750],rax
   5e0a9:	49 89 ff             	mov    r15,rdi
   5e0ac:	48 8d 35 75 19 fb ff 	lea    rsi,[rip+0xfffffffffffb1975]        # fa28 <anon.3ab221ec42ab45aa452915d2c86d2769.34.llvm.13517518111793334379+0x1ee>
   5e0b3:	eb 70                	jmp    5e125 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x1335>
   5e0b5:	48 8d 85 90 fe ff ff 	lea    rax,[rbp-0x170]
   5e0bc:	48 89 85 88 f8 ff ff 	mov    QWORD PTR [rbp-0x778],rax
   5e0c3:	48 8b 05 46 d3 08 00 	mov    rax,QWORD PTR [rip+0x8d346]        # eb410 <_DYNAMIC+0x378>
   5e0ca:	48 89 85 90 f8 ff ff 	mov    QWORD PTR [rbp-0x770],rax
   5e0d1:	49 89 ff             	mov    r15,rdi
   5e0d4:	48 8d 35 e0 34 fb ff 	lea    rsi,[rip+0xfffffffffffb34e0]        # 115bb <anon.6e1334d42dd614ea68da7003cd0387db.16.llvm.14924792548411838574+0x108>
   5e0db:	eb 48                	jmp    5e125 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x1335>
   5e0dd:	48 8d 05 3c 3e fb ff 	lea    rax,[rip+0xfffffffffffb3e3c]        # 11f20 <anon.e73ff94a9e80cde64eb70bfb1094555c.24.llvm.8852629815384774019+0x216>
   5e0e4:	48 89 85 88 f8 ff ff 	mov    QWORD PTR [rbp-0x778],rax
   5e0eb:	48 8b 05 be d2 08 00 	mov    rax,QWORD PTR [rip+0x8d2be]        # eb3b0 <_DYNAMIC+0x318>
   5e0f2:	48 89 85 90 f8 ff ff 	mov    QWORD PTR [rbp-0x770],rax
   5e0f9:	48 8d 35 ba 3b fb ff 	lea    rsi,[rip+0xfffffffffffb3bba]        # 11cba <anon.ed4aaf67fea9048922c1f9d94f22fc29.1.llvm.9575416224847191975+0x4e1>
   5e100:	eb 23                	jmp    5e125 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x1335>
   5e102:	48 8d 85 90 fe ff ff 	lea    rax,[rbp-0x170]
   5e109:	48 89 85 88 f8 ff ff 	mov    QWORD PTR [rbp-0x778],rax
   5e110:	48 8b 05 f9 d2 08 00 	mov    rax,QWORD PTR [rip+0x8d2f9]        # eb410 <_DYNAMIC+0x378>
   5e117:	48 89 85 90 f8 ff ff 	mov    QWORD PTR [rbp-0x770],rax
   5e11e:	48 8d 35 b6 23 fb ff 	lea    rsi,[rip+0xfffffffffffb23b6]        # 104db <anon.1a4268ba53f4b7af731bca2039dac76c.0.llvm.1645961879308212591+0x10a>
   5e125:	48 8d bd 10 ff ff ff 	lea    rdi,[rbp-0xf0]
   5e12c:	48 8d 95 88 f8 ff ff 	lea    rdx,[rbp-0x778]
   5e133:	c5 f8 77             	vzeroupper
   5e136:	ff 15 2c d3 08 00    	call   QWORD PTR [rip+0x8d32c]        # eb468 <_DYNAMIC+0x3d0>
   5e13c:	4c 8b 4d d0          	mov    r9,QWORD PTR [rbp-0x30]
   5e140:	48 83 bd 10 ff ff ff 	cmp    QWORD PTR [rbp-0xf0],0xffffffffffffffff
   5e147:	ff 
   5e148:	48 8b 5d c0          	mov    rbx,QWORD PTR [rbp-0x40]
   5e14c:	0f 84 03 fa ff ff    	je     5db55 <<pivco::tree::PivcoTree>::parse_for_decode_into+0xd65>
   5e152:	48 8b 85 20 ff ff ff 	mov    rax,QWORD PTR [rbp-0xe0]
   5e159:	48 89 43 10          	mov    QWORD PTR [rbx+0x10],rax
   5e15d:	48 8b 85 10 ff ff ff 	mov    rax,QWORD PTR [rbp-0xf0]
   5e164:	48 89 03             	mov    QWORD PTR [rbx],rax
   5e167:	0f b6 85 18 ff ff ff 	movzx  eax,BYTE PTR [rbp-0xe8]
   5e16e:	88 43 08             	mov    BYTE PTR [rbx+0x8],al
   5e171:	0f b6 85 19 ff ff ff 	movzx  eax,BYTE PTR [rbp-0xe7]
   5e178:	88 43 09             	mov    BYTE PTR [rbx+0x9],al
   5e17b:	8b 85 1a ff ff ff    	mov    eax,DWORD PTR [rbp-0xe6]
   5e181:	89 43 0a             	mov    DWORD PTR [rbx+0xa],eax
   5e184:	0f b7 85 1e ff ff ff 	movzx  eax,WORD PTR [rbp-0xe2]
   5e18b:	66 89 43 0e          	mov    WORD PTR [rbx+0xe],ax
   5e18f:	e9 25 01 00 00       	jmp    5e2b9 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x14c9>
   5e194:	41 0f b7 c5          	movzx  eax,r13w
   5e198:	3d 00 01 00 00       	cmp    eax,0x100
   5e19d:	4c 8b 7d b8          	mov    r15,QWORD PTR [rbp-0x48]
   5e1a1:	0f 83 65 03 00 00    	jae    5e50c <<pivco::tree::PivcoTree>::parse_for_decode_into+0x171c>
   5e1a7:	0f b6 c9             	movzx  ecx,cl
   5e1aa:	c1 e1 08             	shl    ecx,0x8
   5e1ad:	48 83 c9 02          	or     rcx,0x2
   5e1b1:	48 8d 04 40          	lea    rax,[rax+rax*2]
   5e1b5:	89 0c 43             	mov    DWORD PTR [rbx+rax*2],ecx
   5e1b8:	66 c7 44 43 04 00 00 	mov    WORD PTR [rbx+rax*2+0x4],0x0
   5e1bf:	66 41 ff 84 24 00 07 	inc    WORD PTR [r12+0x700]
   5e1c6:	00 00 
   5e1c8:	48 c7 85 10 ff ff ff 	mov    QWORD PTR [rbp-0xf0],0xffffffffffffffff
   5e1cf:	ff ff ff ff 
   5e1d3:	e9 68 ff ff ff       	jmp    5e140 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x1350>
   5e1d8:	48 8d 05 41 3d fb ff 	lea    rax,[rip+0xfffffffffffb3d41]        # 11f20 <anon.e73ff94a9e80cde64eb70bfb1094555c.24.llvm.8852629815384774019+0x216>
   5e1df:	48 89 85 88 f8 ff ff 	mov    QWORD PTR [rbp-0x778],rax
   5e1e6:	48 8b 05 c3 d1 08 00 	mov    rax,QWORD PTR [rip+0x8d1c3]        # eb3b0 <_DYNAMIC+0x318>
   5e1ed:	48 89 85 90 f8 ff ff 	mov    QWORD PTR [rbp-0x770],rax
   5e1f4:	48 8d 35 4f 21 fb ff 	lea    rsi,[rip+0xfffffffffffb214f]        # 1034a <anon.9c2fa047014653a4dd4e8b50de0884b6.119.llvm.9556927159668288488+0xc3>
   5e1fb:	48 8d bd 10 ff ff ff 	lea    rdi,[rbp-0xf0]
   5e202:	48 8d 95 88 f8 ff ff 	lea    rdx,[rbp-0x778]
   5e209:	c5 f8 77             	vzeroupper
   5e20c:	ff 15 56 d2 08 00    	call   QWORD PTR [rip+0x8d256]        # eb468 <_DYNAMIC+0x3d0>
   5e212:	4c 8b 7d a8          	mov    r15,QWORD PTR [rbp-0x58]
   5e216:	4d 89 ec             	mov    r12,r13
   5e219:	e9 1e ff ff ff       	jmp    5e13c <<pivco::tree::PivcoTree>::parse_for_decode_into+0x134c>
   5e21e:	48 8d 05 fb 3c fb ff 	lea    rax,[rip+0xfffffffffffb3cfb]        # 11f20 <anon.e73ff94a9e80cde64eb70bfb1094555c.24.llvm.8852629815384774019+0x216>
   5e225:	48 89 85 88 f8 ff ff 	mov    QWORD PTR [rbp-0x778],rax
   5e22c:	48 8b 05 7d d1 08 00 	mov    rax,QWORD PTR [rip+0x8d17d]        # eb3b0 <_DYNAMIC+0x318>
   5e233:	48 89 85 90 f8 ff ff 	mov    QWORD PTR [rbp-0x770],rax
   5e23a:	48 8d 35 79 3a fb ff 	lea    rsi,[rip+0xfffffffffffb3a79]        # 11cba <anon.ed4aaf67fea9048922c1f9d94f22fc29.1.llvm.9575416224847191975+0x4e1>
   5e241:	48 8d bd 10 ff ff ff 	lea    rdi,[rbp-0xf0]
   5e248:	48 8d 95 88 f8 ff ff 	lea    rdx,[rbp-0x778]
   5e24f:	ff 15 13 d2 08 00    	call   QWORD PTR [rip+0x8d213]        # eb468 <_DYNAMIC+0x3d0>
   5e255:	4d 89 ec             	mov    r12,r13
   5e258:	4c 8b 4d d0          	mov    r9,QWORD PTR [rbp-0x30]
   5e25c:	4c 8b 7d b8          	mov    r15,QWORD PTR [rbp-0x48]
   5e260:	e9 db fe ff ff       	jmp    5e140 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x1350>
   5e265:	44 0f b6 b5 80 f4 ff 	movzx  r14d,BYTE PTR [rbp-0xb80]
   5e26c:	ff 
   5e26d:	eb 03                	jmp    5e272 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x1482>
   5e26f:	4c 89 eb             	mov    rbx,r13
   5e272:	45 88 b4 24 06 09 00 	mov    BYTE PTR [r12+0x906],r14b
   5e279:	00 
   5e27a:	66 41 c7 84 24 04 09 	mov    WORD PTR [r12+0x904],0x0
   5e281:	00 00 00 00 
   5e285:	41 c6 84 24 0b 09 00 	mov    BYTE PTR [r12+0x90b],0x1
   5e28c:	00 01 
   5e28e:	48 c7 85 80 f4 ff ff 	mov    QWORD PTR [rbp-0xb80],0xffffffffffffffff
   5e295:	ff ff ff ff 
   5e299:	48 8b 85 90 f4 ff ff 	mov    rax,QWORD PTR [rbp-0xb70]
   5e2a0:	48 89 43 10          	mov    QWORD PTR [rbx+0x10],rax
   5e2a4:	48 8b 85 80 f4 ff ff 	mov    rax,QWORD PTR [rbp-0xb80]
   5e2ab:	48 89 03             	mov    QWORD PTR [rbx],rax
   5e2ae:	48 8b 85 88 f4 ff ff 	mov    rax,QWORD PTR [rbp-0xb78]
   5e2b5:	48 89 43 08          	mov    QWORD PTR [rbx+0x8],rax
   5e2b9:	48 83 3b ff          	cmp    QWORD PTR [rbx],0xffffffffffffffff
   5e2bd:	0f 84 24 01 00 00    	je     5e3e7 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x15f7>
   5e2c3:	41 c6 04 24 00       	mov    BYTE PTR [r12],0x0
   5e2c8:	c5 fd 76 c0          	vpcmpeqd ymm0,ymm0,ymm0
   5e2cc:	c4 c1 7e 7f 44 24 01 	vmovdqu YMMWORD PTR [r12+0x1],ymm0
   5e2d3:	c4 c1 7e 7f 44 24 21 	vmovdqu YMMWORD PTR [r12+0x21],ymm0
   5e2da:	c4 c1 7e 7f 44 24 41 	vmovdqu YMMWORD PTR [r12+0x41],ymm0
   5e2e1:	c4 c1 7e 7f 44 24 61 	vmovdqu YMMWORD PTR [r12+0x61],ymm0
   5e2e8:	c4 c1 7e 7f 84 24 81 	vmovdqu YMMWORD PTR [r12+0x81],ymm0
   5e2ef:	00 00 00 
   5e2f2:	c4 c1 7e 7f 84 24 a1 	vmovdqu YMMWORD PTR [r12+0xa1],ymm0
   5e2f9:	00 00 00 
   5e2fc:	c4 c1 7e 7f 84 24 c1 	vmovdqu YMMWORD PTR [r12+0xc1],ymm0
   5e303:	00 00 00 
   5e306:	c4 c1 7e 7f 84 24 e0 	vmovdqu YMMWORD PTR [r12+0xe0],ymm0
   5e30d:	00 00 00 
   5e310:	66 41 c7 84 24 00 01 	mov    WORD PTR [r12+0x100],0x2
   5e317:	00 00 02 00 
   5e31b:	66 41 c7 84 24 00 07 	mov    WORD PTR [r12+0x700],0x1
   5e322:	00 00 01 00 
   5e326:	c5 f9 ef c0          	vpxor  xmm0,xmm0,xmm0
   5e32a:	c4 c1 7e 7f 84 24 02 	vmovdqu YMMWORD PTR [r12+0x702],ymm0
   5e331:	07 00 00 
   5e334:	c4 c1 7e 7f 84 24 22 	vmovdqu YMMWORD PTR [r12+0x722],ymm0
   5e33b:	07 00 00 
   5e33e:	c4 c1 7e 7f 84 24 42 	vmovdqu YMMWORD PTR [r12+0x742],ymm0
   5e345:	07 00 00 
   5e348:	c4 c1 7e 7f 84 24 62 	vmovdqu YMMWORD PTR [r12+0x762],ymm0
   5e34f:	07 00 00 
   5e352:	c4 c1 7e 7f 84 24 82 	vmovdqu YMMWORD PTR [r12+0x782],ymm0
   5e359:	07 00 00 
   5e35c:	c4 c1 7e 7f 84 24 a2 	vmovdqu YMMWORD PTR [r12+0x7a2],ymm0
   5e363:	07 00 00 
   5e366:	c4 c1 7e 7f 84 24 c2 	vmovdqu YMMWORD PTR [r12+0x7c2],ymm0
   5e36d:	07 00 00 
   5e370:	c4 c1 7e 7f 84 24 e2 	vmovdqu YMMWORD PTR [r12+0x7e2],ymm0
   5e377:	07 00 00 
   5e37a:	c4 c1 7e 7f 84 24 02 	vmovdqu YMMWORD PTR [r12+0x802],ymm0
   5e381:	08 00 00 
   5e384:	c4 c1 7e 7f 84 24 22 	vmovdqu YMMWORD PTR [r12+0x822],ymm0
   5e38b:	08 00 00 
   5e38e:	c4 c1 7e 7f 84 24 42 	vmovdqu YMMWORD PTR [r12+0x842],ymm0
   5e395:	08 00 00 
   5e398:	c4 c1 7e 7f 84 24 62 	vmovdqu YMMWORD PTR [r12+0x862],ymm0
   5e39f:	08 00 00 
   5e3a2:	c4 c1 7e 7f 84 24 82 	vmovdqu YMMWORD PTR [r12+0x882],ymm0
   5e3a9:	08 00 00 
   5e3ac:	c4 c1 7e 7f 84 24 a2 	vmovdqu YMMWORD PTR [r12+0x8a2],ymm0
   5e3b3:	08 00 00 
   5e3b6:	c4 c1 7e 7f 84 24 c2 	vmovdqu YMMWORD PTR [r12+0x8c2],ymm0
   5e3bd:	08 00 00 
   5e3c0:	c4 c1 7e 7f 84 24 e2 	vmovdqu YMMWORD PTR [r12+0x8e2],ymm0
   5e3c7:	08 00 00 
   5e3ca:	48 b8 01 00 00 00 00 	movabs rax,0x1000000000001
   5e3d1:	00 01 00 
   5e3d4:	49 89 84 24 02 09 00 	mov    QWORD PTR [r12+0x902],rax
   5e3db:	00 
   5e3dc:	66 41 c7 84 24 0a 09 	mov    WORD PTR [r12+0x90a],0x0
   5e3e3:	00 00 00 00 
   5e3e7:	48 89 d8             	mov    rax,rbx
   5e3ea:	48 81 c4 58 0b 00 00 	add    rsp,0xb58
   5e3f1:	5b                   	pop    rbx
   5e3f2:	41 5c                	pop    r12
   5e3f4:	41 5d                	pop    r13
   5e3f6:	41 5e                	pop    r14
   5e3f8:	41 5f                	pop    r15
   5e3fa:	5d                   	pop    rbp
   5e3fb:	c5 f8 77             	vzeroupper
   5e3fe:	c3                   	ret
   5e3ff:	48 8b b5 92 f8 ff ff 	mov    rsi,QWORD PTR [rbp-0x76e]
   5e406:	48 8b bd 98 f8 ff ff 	mov    rdi,QWORD PTR [rbp-0x768]
   5e40d:	48 89 bd 20 ff ff ff 	mov    QWORD PTR [rbp-0xe0],rdi
   5e414:	48 89 b5 1a ff ff ff 	mov    QWORD PTR [rbp-0xe6],rsi
   5e41b:	48 89 95 10 ff ff ff 	mov    QWORD PTR [rbp-0xf0],rdx
   5e422:	88 8d 18 ff ff ff    	mov    BYTE PTR [rbp-0xe8],cl
   5e428:	88 85 19 ff ff ff    	mov    BYTE PTR [rbp-0xe7],al
   5e42e:	48 8b 5d c0          	mov    rbx,QWORD PTR [rbp-0x40]
   5e432:	e9 1b fd ff ff       	jmp    5e152 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x1362>
   5e437:	48 8d 0d 42 6a 08 00 	lea    rcx,[rip+0x86a42]        # e4e80 <anon.1a4268ba53f4b7af731bca2039dac76c.68.llvm.1645961879308212591+0x48>
   5e43e:	ba 00 02 00 00       	mov    edx,0x200
   5e443:	31 ff                	xor    edi,edi
   5e445:	c5 f8 77             	vzeroupper
   5e448:	ff 15 22 d0 08 00    	call   QWORD PTR [rip+0x8d022]        # eb470 <_DYNAMIC+0x3d8>
   5e44e:	48 8d 0d a3 72 08 00 	lea    rcx,[rip+0x872a3]        # e56f8 <anon.9c2fa047014653a4dd4e8b50de0884b6.138.llvm.9556927159668288488+0x60>
   5e455:	48 8b 75 b8          	mov    rsi,QWORD PTR [rbp-0x48]
   5e459:	4c 89 ca             	mov    rdx,r9
   5e45c:	c5 f8 77             	vzeroupper
   5e45f:	ff 15 0b d0 08 00    	call   QWORD PTR [rip+0x8d00b]        # eb470 <_DYNAMIC+0x3d8>
   5e465:	48 8d 0d 14 6a 08 00 	lea    rcx,[rip+0x86a14]        # e4e80 <anon.1a4268ba53f4b7af731bca2039dac76c.68.llvm.1645961879308212591+0x48>
   5e46c:	ba 00 02 00 00       	mov    edx,0x200
   5e471:	31 ff                	xor    edi,edi
   5e473:	4c 89 e6             	mov    rsi,r12
   5e476:	c5 f8 77             	vzeroupper
   5e479:	ff 15 f1 cf 08 00    	call   QWORD PTR [rip+0x8cff1]        # eb470 <_DYNAMIC+0x3d8>
   5e47f:	48 8d 3d 45 d3 fb ff 	lea    rdi,[rip+0xfffffffffffbd345]        # 1b7cb <anon.9c2fa047014653a4dd4e8b50de0884b6.26.llvm.9556927159668288488+0x9d>
   5e486:	48 8d 15 73 70 08 00 	lea    rdx,[rip+0x87073]        # e5500 <anon.1a4268ba53f4b7af731bca2039dac76c.68.llvm.1645961879308212591+0x6c8>
   5e48d:	be 33 00 00 00       	mov    esi,0x33
   5e492:	c5 f8 77             	vzeroupper
   5e495:	ff 15 5d ce 08 00    	call   QWORD PTR [rip+0x8ce5d]        # eb2f8 <_DYNAMIC+0x260>
   5e49b:	48 8d bd 10 ff ff ff 	lea    rdi,[rbp-0xf0]
   5e4a2:	b9 00 01 00 00       	mov    ecx,0x100
   5e4a7:	4c 89 fa             	mov    rdx,r15
   5e4aa:	c5 f8 77             	vzeroupper
   5e4ad:	e8 5e 10 00 00       	call   5f510 <pivco::tree::flat_symbol_error>
   5e4b2:	4c 8b 7d a8          	mov    r15,QWORD PTR [rbp-0x58]
   5e4b6:	e9 81 fc ff ff       	jmp    5e13c <<pivco::tree::PivcoTree>::parse_for_decode_into+0x134c>
   5e4bb:	48 8d 0d 56 70 08 00 	lea    rcx,[rip+0x87056]        # e5518 <anon.1a4268ba53f4b7af731bca2039dac76c.68.llvm.1645961879308212591+0x6e0>
   5e4c2:	48 89 d6             	mov    rsi,rdx
   5e4c5:	ba 00 02 00 00       	mov    edx,0x200
   5e4ca:	31 ff                	xor    edi,edi
   5e4cc:	c5 f8 77             	vzeroupper
   5e4cf:	ff 15 9b cf 08 00    	call   QWORD PTR [rip+0x8cf9b]        # eb470 <_DYNAMIC+0x3d8>
   5e4d5:	c5 f8 77             	vzeroupper
   5e4d8:	ff 15 5a cf 08 00    	call   QWORD PTR [rip+0x8cf5a]        # eb438 <_DYNAMIC+0x3a0>
   5e4de:	c5 f8 57 c0          	vxorps xmm0,xmm0,xmm0
   5e4e2:	48 83 c8 01          	or     rax,0x1
   5e4e6:	48 89 03             	mov    QWORD PTR [rbx],rax
   5e4e9:	e9 c6 e9 ff ff       	jmp    5ceb4 <<pivco::tree::PivcoTree>::parse_for_decode_into+0xc4>
   5e4ee:	48 8d bd 80 f4 ff ff 	lea    rdi,[rbp-0xb80]
   5e4f5:	48 8d b5 90 fd ff ff 	lea    rsi,[rbp-0x270]
   5e4fc:	c5 f8 77             	vzeroupper
   5e4ff:	e8 bc c0 00 00       	call   6a5c0 <pivco::tree::canonical_nibble_len_error>
   5e504:	4c 89 eb             	mov    rbx,r13
   5e507:	e9 8d fd ff ff       	jmp    5e299 <<pivco::tree::PivcoTree>::parse_for_decode_into+0x14a9>
   5e50c:	48 8d 3d 9d d2 fb ff 	lea    rdi,[rip+0xfffffffffffbd29d]        # 1b7b0 <anon.9c2fa047014653a4dd4e8b50de0884b6.26.llvm.9556927159668288488+0x82>
   5e513:	48 8d 15 6e 6f 08 00 	lea    rdx,[rip+0x86f6e]        # e5488 <anon.1a4268ba53f4b7af731bca2039dac76c.68.llvm.1645961879308212591+0x650>
   5e51a:	be 37 00 00 00       	mov    esi,0x37
   5e51f:	c5 f8 77             	vzeroupper
   5e522:	ff 15 d0 cd 08 00    	call   QWORD PTR [rip+0x8cdd0]        # eb2f8 <_DYNAMIC+0x260>
   5e528:	49 89 fe             	mov    r14,rdi
   5e52b:	4c 89 75 c8          	mov    QWORD PTR [rbp-0x38],r14
   5e52f:	48 8d 15 aa 71 08 00 	lea    rdx,[rip+0x871aa]        # e56e0 <anon.9c2fa047014653a4dd4e8b50de0884b6.138.llvm.9556927159668288488+0x48>
   5e536:	48 89 c7             	mov    rdi,rax
   5e539:	c5 f8 77             	vzeroupper
   5e53c:	ff 15 ce cd 08 00    	call   QWORD PTR [rip+0x8cdce]        # eb310 <_DYNAMIC+0x278>
   5e542:	4c 89 75 c8          	mov    QWORD PTR [rbp-0x38],r14
   5e546:	48 8d 15 7b 71 08 00 	lea    rdx,[rip+0x8717b]        # e56c8 <anon.9c2fa047014653a4dd4e8b50de0884b6.138.llvm.9556927159668288488+0x30>
   5e54d:	be 0b 00 00 00       	mov    esi,0xb
   5e552:	c5 f8 77             	vzeroupper
   5e555:	ff 15 b5 cd 08 00    	call   QWORD PTR [rip+0x8cdb5]        # eb310 <_DYNAMIC+0x278>
   5e55b:	bf 01 00 00 00       	mov    edi,0x1
   5e560:	be 18 00 00 00       	mov    esi,0x18
   5e565:	ff 15 7d cd 08 00    	call   QWORD PTR [rip+0x8cd7d]        # eb2e8 <_DYNAMIC+0x250>
   5e56b:	48 8d 15 3e 69 08 00 	lea    rdx,[rip+0x8693e]        # e4eb0 <anon.1a4268ba53f4b7af731bca2039dac76c.68.llvm.1645961879308212591+0x78>
   5e572:	be 0c 00 00 00       	mov    esi,0xc
   5e577:	48 89 c7             	mov    rdi,rax
   5e57a:	c5 f8 77             	vzeroupper
   5e57d:	ff 15 8d cd 08 00    	call   QWORD PTR [rip+0x8cd8d]        # eb310 <_DYNAMIC+0x278>
   5e583:	bf 01 00 00 00       	mov    edi,0x1
   5e588:	be 24 00 00 00       	mov    esi,0x24
   5e58d:	ff 15 55 cd 08 00    	call   QWORD PTR [rip+0x8cd55]        # eb2e8 <_DYNAMIC+0x250>
   5e593:	bf 01 00 00 00       	mov    edi,0x1
   5e598:	be 32 00 00 00       	mov    esi,0x32
   5e59d:	ff 15 45 cd 08 00    	call   QWORD PTR [rip+0x8cd45]        # eb2e8 <_DYNAMIC+0x250>
   5e5a3:	48 8d 15 76 73 08 00 	lea    rdx,[rip+0x87376]        # e5920 <anon.9c2fa047014653a4dd4e8b50de0884b6.151.llvm.9556927159668288488+0x198>
   5e5aa:	be 00 01 00 00       	mov    esi,0x100
   5e5af:	c5 f8 77             	vzeroupper
   5e5b2:	ff 15 58 cd 08 00    	call   QWORD PTR [rip+0x8cd58]        # eb310 <_DYNAMIC+0x278>
   5e5b8:	48 8d 15 d9 68 08 00 	lea    rdx,[rip+0x868d9]        # e4e98 <anon.1a4268ba53f4b7af731bca2039dac76c.68.llvm.1645961879308212591+0x60>
   5e5bf:	31 ff                	xor    edi,edi
   5e5c1:	31 f6                	xor    esi,esi
   5e5c3:	c5 f8 77             	vzeroupper
   5e5c6:	ff 15 44 cd 08 00    	call   QWORD PTR [rip+0x8cd44]        # eb310 <_DYNAMIC+0x278>
   5e5cc:	bf 01 00 00 00       	mov    edi,0x1
   5e5d1:	be 1b 00 00 00       	mov    esi,0x1b
   5e5d6:	ff 15 0c cd 08 00    	call   QWORD PTR [rip+0x8cd0c]        # eb2e8 <_DYNAMIC+0x250>
   5e5dc:	bf 01 00 00 00       	mov    edi,0x1
   5e5e1:	be 41 00 00 00       	mov    esi,0x41
   5e5e6:	ff 15 fc cc 08 00    	call   QWORD PTR [rip+0x8ccfc]        # eb2e8 <_DYNAMIC+0x250>
   5e5ec:	bf 01 00 00 00       	mov    edi,0x1
   5e5f1:	be 25 00 00 00       	mov    esi,0x25
   5e5f6:	ff 15 ec cc 08 00    	call   QWORD PTR [rip+0x8ccec]        # eb2e8 <_DYNAMIC+0x250>
   5e5fc:	cc                   	int3
   5e5fd:	cc                   	int3
   5e5fe:	cc                   	int3
   5e5ff:	cc                   	int3

