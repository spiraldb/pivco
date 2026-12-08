<pivco::simd::neon::dp_sweep_row_neon_general>:
   5a980:	d101c3ff 	sub	sp, sp, #0x70
   5a984:	a9017bfd 	stp	x29, x30, [sp, #16]
   5a988:	a9026ffc 	stp	x28, x27, [sp, #32]
   5a98c:	a90367fa 	stp	x26, x25, [sp, #48]
   5a990:	a9045ff8 	stp	x24, x23, [sp, #64]
   5a994:	a90557f6 	stp	x22, x21, [sp, #80]
   5a998:	a9064ff4 	stp	x20, x19, [sp, #96]
   5a99c:	910043fd 	add	x29, sp, #0x10
   5a9a0:	aa0403f3 	mov	x19, x4
   5a9a4:	eb03009f 	cmp	x4, x3
   5a9a8:	54001742 	b.cs	5ac90 <pivco::simd::neon::dp_sweep_row_neon_general+0x310>  // b.hs, b.nlast
   5a9ac:	91000679 	add	x25, x19, #0x1
   5a9b0:	aa0203f6 	mov	x22, x2
   5a9b4:	aa0703f4 	mov	x20, x7
   5a9b8:	aa0603f8 	mov	x24, x6
   5a9bc:	aa0503f5 	mov	x21, x5
   5a9c0:	aa0003f7 	mov	x23, x0
   5a9c4:	d37ffb22 	lsl	x2, x25, #1
   5a9c8:	aa1603e0 	mov	x0, x22
   5a9cc:	2a1f03e1 	mov	w1, wzr
   5a9d0:	3d8003e0 	str	q0, [sp]
   5a9d4:	97fed6c7 	bl	104f0 <memset@plt>
   5a9d8:	3dc003f9 	ldr	q25, [sp]
   5a9dc:	b40014b8 	cbz	x24, 5ac70 <pivco::simd::neon::dp_sweep_row_neon_general+0x2f0>
   5a9e0:	f94043a8 	ldr	x8, [x29, #128]
   5a9e4:	a946a7a1 	ldp	x1, x9, [x29, #104]
   5a9e8:	f94033aa 	ldr	x10, [x29, #96]
   5a9ec:	4e040734 	dup	v20.4s, v25.s[0]
   5a9f0:	8b1306cc 	add	x12, x22, x19, lsl #1
   5a9f4:	6f03d7f5 	mvni	v21.4s, #0x7f, msl #16
   5a9f8:	8b180eab 	add	x11, x21, x24, lsl #3
   5a9fc:	d100398c 	sub	x12, x12, #0xe
   5aa00:	d37ef66d 	lsl	x13, x19, #2
   5aa04:	d10072ee 	sub	x14, x23, #0x1c
   5aa08:	52800031 	mov	w17, #0x1                   	// #1
   5aa0c:	d37ef50f 	lsl	x15, x8, #2
   5aa10:	d1007130 	sub	x16, x9, #0x1c
   5aa14:	14000005 	b	5aa28 <pivco::simd::neon::dp_sweep_row_neon_general+0xa8>
   5aa18:	d503201f 	nop
   5aa1c:	d503201f 	nop
   5aa20:	eb0b02bf 	cmp	x21, x11
   5aa24:	54001260 	b.eq	5ac70 <pivco::simd::neon::dp_sweep_row_neon_general+0x2f0>  // b.none
   5aa28:	f84086a0 	ldr	x0, [x21], #8
   5aa2c:	eb14001f 	cmp	x0, x20
   5aa30:	54ffff88 	b.hi	5aa20 <pivco::simd::neon::dp_sweep_row_neon_general+0xa0>  // b.pmore
   5aa34:	51000412 	sub	w18, w0, #0x1
   5aa38:	9ad22232 	lsl	x18, x17, x18
   5aa3c:	eb12027f 	cmp	x19, x18
   5aa40:	54ffff03 	b.cc	5aa20 <pivco::simd::neon::dp_sweep_row_neon_general+0xa0>  // b.lo, b.ul, b.last
   5aa44:	eb01001f 	cmp	x0, x1
   5aa48:	54001322 	b.cs	5acac <pivco::simd::neon::dp_sweep_row_neon_general+0x32c>  // b.hs, b.nlast
   5aa4c:	bc607956 	ldr	s22, [x10, x0, lsl #2]
   5aa50:	92400c02 	and	x2, x0, #0xf
   5aa54:	cb120323 	sub	x3, x25, x18
   5aa58:	1ac22222 	lsl	w2, w17, w2
   5aa5c:	4e020c57 	dup	v23.8h, w2
   5aa60:	4e0406d8 	dup	v24.4s, v22.s[0]
   5aa64:	f100207f 	cmp	x3, #0x8
   5aa68:	54000563 	b.cc	5ab14 <pivco::simd::neon::dp_sweep_row_neon_general+0x194>  // b.lo, b.ul, b.last
   5aa6c:	9b007de5 	mul	x5, x15, x0
   5aa70:	cb120584 	sub	x4, x12, x18, lsl #1
   5aa74:	cb120a06 	sub	x6, x16, x18, lsl #2
   5aa78:	cb1209c7 	sub	x7, x14, x18, lsl #2
   5aa7c:	d10072f8 	sub	x24, x23, #0x1c
   5aa80:	aa0c03fa 	mov	x26, x12
   5aa84:	8b0d00dc 	add	x28, x6, x13
   5aa88:	8b0d00fb 	add	x27, x7, x13
   5aa8c:	8b0d031e 	add	x30, x24, x13
   5aa90:	d1002063 	sub	x3, x3, #0x8
   5aa94:	d1008318 	sub	x24, x24, #0x20
   5aa98:	d10080c6 	sub	x6, x6, #0x20
   5aa9c:	8b05039c 	add	x28, x28, x5
   5aaa0:	ad400760 	ldp	q0, q1, [x27]
   5aaa4:	ad400f82 	ldp	q2, q3, [x28]
   5aaa8:	ad4017c4 	ldp	q4, q5, [x30]
   5aaac:	3dc00086 	ldr	q6, [x4]
   5aab0:	3dc00347 	ldr	q7, [x26]
   5aab4:	6e38dc42 	fmul	v2.4s, v2.4s, v24.4s
   5aab8:	6e38dc63 	fmul	v3.4s, v3.4s, v24.4s
   5aabc:	6eb5e410 	fcmgt	v16.4s, v0.4s, v21.4s
   5aac0:	6eb5e431 	fcmgt	v17.4s, v1.4s, v21.4s
   5aac4:	4e22d402 	fadd	v2.4s, v0.4s, v2.4s
   5aac8:	4e23d423 	fadd	v3.4s, v1.4s, v3.4s
   5aacc:	4eb71cc6 	orr	v6.16b, v6.16b, v23.16b
   5aad0:	4e34d442 	fadd	v2.4s, v2.4s, v20.4s
   5aad4:	4e34d463 	fadd	v3.4s, v3.4s, v20.4s
   5aad8:	6ea2e492 	fcmgt	v18.4s, v4.4s, v2.4s
   5aadc:	6ea3e4b3 	fcmgt	v19.4s, v5.4s, v3.4s
   5aae0:	4e321e10 	and	v16.16b, v16.16b, v18.16b
   5aae4:	4e331e31 	and	v17.16b, v17.16b, v19.16b
   5aae8:	6ef01c82 	bif	v2.16b, v4.16b, v16.16b
   5aaec:	6ef11ca3 	bif	v3.16b, v5.16b, v17.16b
   5aaf0:	4e511a10 	uzp1	v16.8h, v16.8h, v17.8h
   5aaf4:	6e671cd0 	bsl	v16.16b, v6.16b, v7.16b
   5aaf8:	ad000fc2 	stp	q2, q3, [x30]
   5aafc:	3d800350 	str	q16, [x26]
   5ab00:	d1004084 	sub	x4, x4, #0x10
   5ab04:	d100435a 	sub	x26, x26, #0x10
   5ab08:	d10080e7 	sub	x7, x7, #0x20
   5ab0c:	f1001c7f 	cmp	x3, #0x7
   5ab10:	54fffba8 	b.hi	5aa84 <pivco::simd::neon::dp_sweep_row_neon_general+0x104>  // b.pmore
   5ab14:	9b087c00 	mul	x0, x0, x8
   5ab18:	8b000920 	add	x0, x9, x0, lsl #2
   5ab1c:	f1000c7f 	cmp	x3, #0x3
   5ab20:	54000369 	b.ls	5ab8c <pivco::simd::neon::dp_sweep_row_neon_general+0x20c>  // b.plast
   5ab24:	d1001063 	sub	x3, x3, #0x4
   5ab28:	d37ef464 	lsl	x4, x3, #2
   5ab2c:	d37ff866 	lsl	x6, x3, #1
   5ab30:	3ce46801 	ldr	q1, [x0, x4]
   5ab34:	3ce46ae0 	ldr	q0, [x23, x4]
   5ab38:	8b120064 	add	x4, x3, x18
   5ab3c:	fc666ac3 	ldr	d3, [x22, x6]
   5ab40:	8b040ae5 	add	x5, x23, x4, lsl #2
   5ab44:	8b0406c4 	add	x4, x22, x4, lsl #1
   5ab48:	3dc000a2 	ldr	q2, [x5]
   5ab4c:	fd400084 	ldr	d4, [x4]
   5ab50:	4f989021 	fmul	v1.4s, v1.4s, v24.s[0]
   5ab54:	6eb5e406 	fcmgt	v6.4s, v0.4s, v21.4s
   5ab58:	4e21d401 	fadd	v1.4s, v0.4s, v1.4s
   5ab5c:	6ea0e6a0 	fcmgt	v0.4s, v21.4s, v0.4s
   5ab60:	4e21d681 	fadd	v1.4s, v20.4s, v1.4s
   5ab64:	4ea61c00 	orr	v0.16b, v0.16b, v6.16b
   5ab68:	6ea1e445 	fcmgt	v5.4s, v2.4s, v1.4s
   5ab6c:	6e205800 	mvn	v0.16b, v0.16b
   5ab70:	4ee51c00 	orn	v0.16b, v0.16b, v5.16b
   5ab74:	0e612805 	xtn	v5.4h, v0.4s
   5ab78:	6e611c40 	bsl	v0.16b, v2.16b, v1.16b
   5ab7c:	0eb71c61 	orr	v1.8b, v3.8b, v23.8b
   5ab80:	2ea51c81 	bit	v1.8b, v4.8b, v5.8b
   5ab84:	3d8000a0 	str	q0, [x5]
   5ab88:	fd000081 	str	d1, [x4]
   5ab8c:	f1000c7f 	cmp	x3, #0x3
   5ab90:	54000263 	b.cc	5abdc <pivco::simd::neon::dp_sweep_row_neon_general+0x25c>  // b.lo, b.ul, b.last
   5ab94:	bd400ae0 	ldr	s0, [x23, #8]
   5ab98:	1e260003 	fmov	w3, s0
   5ab9c:	53177863 	ubfx	w3, w3, #23, #8
   5aba0:	7103f87f 	cmp	w3, #0xfe
   5aba4:	54000228 	b.hi	5abe8 <pivco::simd::neon::dp_sweep_row_neon_general+0x268>  // b.pmore
   5aba8:	bd400801 	ldr	s1, [x0, #8]
   5abac:	91000a43 	add	x3, x18, #0x2
   5abb0:	1e210ac1 	fmul	s1, s22, s1
   5abb4:	1e212800 	fadd	s0, s0, s1
   5abb8:	bc637ae1 	ldr	s1, [x23, x3, lsl #2]
   5abbc:	1e202b20 	fadd	s0, s25, s0
   5abc0:	1e212000 	fcmp	s0, s1
   5abc4:	54000125 	b.pl	5abe8 <pivco::simd::neon::dp_sweep_row_neon_general+0x268>  // b.nfrst
   5abc8:	79400ac4 	ldrh	w4, [x22, #4]
   5abcc:	bc237ae0 	str	s0, [x23, x3, lsl #2]
   5abd0:	2a020084 	orr	w4, w4, w2
   5abd4:	78237ac4 	strh	w4, [x22, x3, lsl #1]
   5abd8:	14000004 	b	5abe8 <pivco::simd::neon::dp_sweep_row_neon_general+0x268>
   5abdc:	b4fff223 	cbz	x3, 5aa20 <pivco::simd::neon::dp_sweep_row_neon_general+0xa0>
   5abe0:	f100087f 	cmp	x3, #0x2
   5abe4:	54000241 	b.ne	5ac2c <pivco::simd::neon::dp_sweep_row_neon_general+0x2ac>  // b.any
   5abe8:	bd4006e0 	ldr	s0, [x23, #4]
   5abec:	1e260003 	fmov	w3, s0
   5abf0:	53177863 	ubfx	w3, w3, #23, #8
   5abf4:	7103f87f 	cmp	w3, #0xfe
   5abf8:	540001a8 	b.hi	5ac2c <pivco::simd::neon::dp_sweep_row_neon_general+0x2ac>  // b.pmore
   5abfc:	bd400401 	ldr	s1, [x0, #4]
   5ac00:	91000643 	add	x3, x18, #0x1
   5ac04:	1e210ac1 	fmul	s1, s22, s1
   5ac08:	1e212800 	fadd	s0, s0, s1
   5ac0c:	bc637ae1 	ldr	s1, [x23, x3, lsl #2]
   5ac10:	1e202b20 	fadd	s0, s25, s0
   5ac14:	1e212000 	fcmp	s0, s1
   5ac18:	540000a5 	b.pl	5ac2c <pivco::simd::neon::dp_sweep_row_neon_general+0x2ac>  // b.nfrst
   5ac1c:	794006c4 	ldrh	w4, [x22, #2]
   5ac20:	bc237ae0 	str	s0, [x23, x3, lsl #2]
   5ac24:	2a020084 	orr	w4, w4, w2
   5ac28:	78237ac4 	strh	w4, [x22, x3, lsl #1]
   5ac2c:	bd4002e0 	ldr	s0, [x23]
   5ac30:	1e260003 	fmov	w3, s0
   5ac34:	53177863 	ubfx	w3, w3, #23, #8
   5ac38:	7103f87f 	cmp	w3, #0xfe
   5ac3c:	54ffef28 	b.hi	5aa20 <pivco::simd::neon::dp_sweep_row_neon_general+0xa0>  // b.pmore
   5ac40:	bd400001 	ldr	s1, [x0]
   5ac44:	1e210ac1 	fmul	s1, s22, s1
   5ac48:	1e212800 	fadd	s0, s0, s1
   5ac4c:	bc727ae1 	ldr	s1, [x23, x18, lsl #2]
   5ac50:	1e202b20 	fadd	s0, s25, s0
   5ac54:	1e212000 	fcmp	s0, s1
   5ac58:	54ffee45 	b.pl	5aa20 <pivco::simd::neon::dp_sweep_row_neon_general+0xa0>  // b.nfrst
   5ac5c:	794002c0 	ldrh	w0, [x22]
   5ac60:	bc327ae0 	str	s0, [x23, x18, lsl #2]
   5ac64:	2a020000 	orr	w0, w0, w2
   5ac68:	78327ac0 	strh	w0, [x22, x18, lsl #1]
   5ac6c:	17ffff6d 	b	5aa20 <pivco::simd::neon::dp_sweep_row_neon_general+0xa0>
   5ac70:	a9464ff4 	ldp	x20, x19, [sp, #96]
   5ac74:	a94557f6 	ldp	x22, x21, [sp, #80]
   5ac78:	a9445ff8 	ldp	x24, x23, [sp, #64]
   5ac7c:	a94367fa 	ldp	x26, x25, [sp, #48]
   5ac80:	a9426ffc 	ldp	x28, x27, [sp, #32]
   5ac84:	a9417bfd 	ldp	x29, x30, [sp, #16]
   5ac88:	9101c3ff 	add	sp, sp, #0x70
   5ac8c:	d65f03c0 	ret
   5ac90:	b0000588 	adrp	x8, 10b000 <anon.d8e089e396ab69f05a3dd6af4fa53e23.1.llvm.16937330601394640870+0x440>
   5ac94:	9126e108 	add	x8, x8, #0x9b8
   5ac98:	aa1f03e0 	mov	x0, xzr
   5ac9c:	aa1303e1 	mov	x1, x19
   5aca0:	aa0303e2 	mov	x2, x3
   5aca4:	aa0803e3 	mov	x3, x8
   5aca8:	97fef074 	bl	16e78 <core::slice::index::slice_index_fail>
   5acac:	b0000582 	adrp	x2, 10b000 <anon.d8e089e396ab69f05a3dd6af4fa53e23.1.llvm.16937330601394640870+0x440>
   5acb0:	91274042 	add	x2, x2, #0x9d0
   5acb4:	97fef00a 	bl	16cdc <core::panicking::panic_bounds_check>
   5acb8:	d503201f 	nop
   5acbc:	d503201f 	nop
